"""
PySight - Flask backend.

Serves the dashboard frontend and exposes the defect-prediction API:
    POST /api/analyze-zip    (multipart field "file": .zip project or single .py file)
    POST /api/analyze-github (JSON {"url": "https://github.com/owner/repo", "branch": "optional"})
    POST /api/analyze-code   (JSON {"code": "...", "filename": "optional.py"} or form field "code")
    GET  /api/health         (model status)
    GET  /api/model-info     (training results & feature metadata)
"""

from __future__ import annotations

import http.client
import io
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from extractor import (
    DEFECT_THRESHOLD, MEDIUM_THRESHOLD, METRIC_INFO, RADON_15,
    analyze_files, load_model,
)

ROOT_DIR = BASE_DIR.parent
FRONTEND_DIR = ROOT_DIR / "frontend"
MODEL_PATH = Path(os.environ.get("PYSIGHT_MODEL") or os.environ.get("DEVINSIGHT_MODEL") or ROOT_DIR / "model.pkl")
SAMPLE_ZIP = ROOT_DIR / "sample_project.zip"

IGNORED_DIRS = {
    "venv", ".venv", "env", ".env", "__pycache__", ".git", "node_modules",
    "site-packages", ".tox", ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "__MACOSX",
}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024        # 50 MB upload limit
MAX_FILE_BYTES = 2 * 1024 * 1024           # skip single .py files larger than 2 MB
MAX_TOTAL_UNCOMPRESSED = 200 * 1024 * 1024 # zip-bomb guard
MAX_PY_FILES = 3000
MAX_CODE_CHARS = 500_000

MODEL_INFO = {
    "name": "Random Forest Classifier (Regularized)",
    "library": "scikit-learn (joblib)",
    "dataset": "NASA JM1 (PROMISE repository, leak-free split)",
    "records": 7717,
    "features": RADON_15,
    "feature_descriptions": METRIC_INFO,
    "threshold": DEFECT_THRESHOLD,
    "medium_threshold": MEDIUM_THRESHOLD,
    "results": [
        {"model": "Random Forest (selected)", "cv_accuracy": 79.65, "cv_roc_auc": 0.7086, "cv_f1": 0.221, "test_accuracy_050": 79.79, "test_accuracy_026": 74.35, "test_roc_auc": 0.7038, "test_defect_f1": 0.45, "selected": True},
        {"model": "Extra Trees", "cv_accuracy": 79.59, "cv_roc_auc": 0.7100, "cv_f1": 0.094, "selected": False},
        {"model": "Logistic Regression", "cv_accuracy": 79.51, "cv_roc_auc": 0.6955, "cv_f1": 0.177, "selected": False},
        {"model": "Decision Tree", "cv_accuracy": 77.26, "cv_roc_auc": 0.6566, "cv_f1": 0.239, "selected": False},
    ],
}

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.json.sort_keys = False  # keep RADON_15 metric order in responses

print(f"[PySight] Loading model from {MODEL_PATH} ...")
_t0 = time.time()
MODEL = load_model(MODEL_PATH)
print(f"[PySight] Model loaded: {type(MODEL).__name__} "
      f"({getattr(MODEL, 'n_estimators', '?')} trees) in {time.time() - _t0:.1f}s")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _decode(data: bytes) -> str:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


class ZipReadError(Exception):
    """User-facing error while reading entries inside a zip archive."""


def _is_ignored(path: str) -> bool:
    parts = PurePosixPath(path.replace("\\", "/")).parts
    if not parts:
        return True
    return any(p in IGNORED_DIRS for p in parts[:-1]) or parts[-1].startswith("._")


def _collect_from_zip(
    data: bytes, strip_root: bool = False, subpath: str | None = None
) -> tuple[list[tuple[str, str]], dict]:
    """Read .py files from a zip archive in memory (never extracted to disk)."""
    files: list[tuple[str, str]] = []
    stats = {"ignored": 0, "skipped_large": 0, "non_python": 0, "truncated": False}
    total = 0
    prefix = subpath.strip("/") if subpath else ""
    prefix_slash = prefix + "/" if prefix else ""

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        use_strip = False
        if strip_root and infos:
            roots = {
                PurePosixPath(i.filename.replace("\\", "/")).parts[0]
                for i in infos
                if len(PurePosixPath(i.filename.replace("\\", "/")).parts) > 1
            }
            use_strip = len(roots) == 1

        for info in infos:
            name = info.filename.replace("\\", "/")
            if use_strip:
                parts = PurePosixPath(name).parts
                name = "/".join(parts[1:]) if len(parts) > 1 else name
            if prefix and not (name == prefix or name.startswith(prefix_slash)):
                continue
            if _is_ignored(name):
                if name.lower().endswith(".py"):
                    stats["ignored"] += 1
                continue
            if not name.lower().endswith(".py"):
                stats["non_python"] += 1
                continue
            if info.file_size > MAX_FILE_BYTES:
                stats["skipped_large"] += 1
                continue
            if len(files) >= MAX_PY_FILES:
                stats["truncated"] = True
                break
            total += info.file_size
            if total > MAX_TOTAL_UNCOMPRESSED:
                raise ValueError("Archive is too large to analyze (uncompressed size limit exceeded).")
            try:
                raw_bytes = zf.read(info)
            except RuntimeError as exc:
                raise ZipReadError("Password-protected or unreadable zip archives are not supported.") from exc
            except NotImplementedError as exc:
                raise ZipReadError("This zip uses an unsupported compression method. Please re-zip with standard compression.") from exc
            except (zlib.error, EOFError) as exc:
                raise ZipReadError("The zip archive appears to be corrupted or truncated.") from exc
            files.append((name, _decode(raw_bytes)))
    files.sort(key=lambda x: x[0])
    return files, stats


def _run_analysis(files: list[tuple[str, str]], source_name: str, stats: dict | None = None):
    t0 = time.time()
    report = analyze_files(files, MODEL)
    report["meta"] = {
        "source": source_name,
        "elapsed_ms": round((time.time() - t0) * 1000, 1),
        "ignored_files": (stats or {}).get("ignored", 0),
        "skipped_large_files": (stats or {}).get("skipped_large", 0),
        "non_python_files": (stats or {}).get("non_python", 0),
        "truncated": bool((stats or {}).get("truncated", False)),
        "ignored_dirs": sorted(IGNORED_DIRS),
    }
    return jsonify(report)


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #

@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.get("/<path:asset>")
def frontend_asset(asset: str):
    if asset in ("style.css", "script.js", "favicon.svg"):
        return send_from_directory(FRONTEND_DIR, asset)
    return _error("Not found", 404)


@app.get("/sample_project.zip")
def sample_zip():
    if not SAMPLE_ZIP.exists():
        return _error("sample_project.zip not found", 404)
    return send_from_directory(ROOT_DIR, "sample_project.zip", as_attachment=True)


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model": type(MODEL).__name__,
        "n_estimators": getattr(MODEL, "n_estimators", None),
        "n_features": getattr(MODEL, "n_features_in_", None),
        "threshold": DEFECT_THRESHOLD,
    })


@app.get("/api/model-info")
def model_info():
    return jsonify(MODEL_INFO)


@app.post("/api/analyze-zip")
def analyze_zip():
    upload = request.files.get("file")
    if upload is None or not upload.filename:
        return _error("No file uploaded. Send a .zip or .py file in the 'file' form field.")

    filename = upload.filename
    data = upload.read()
    if not data:
        return _error("The uploaded file is empty.")

    lower = filename.lower()
    if lower.endswith(".py"):
        if len(data) > MAX_FILE_BYTES:
            return _error(f"Python file is too large (max {MAX_FILE_BYTES // (1024 * 1024)} MB).", 413)
        return _run_analysis([(Path(filename).name, _decode(data))], filename)

    if lower.endswith(".zip") or zipfile.is_zipfile(io.BytesIO(data)):
        try:
            files, stats = _collect_from_zip(data)
        except zipfile.BadZipFile:
            return _error("The uploaded file is not a valid .zip archive.")
        except ZipReadError as exc:
            return _error(str(exc), 400)
        except ValueError as exc:
            return _error(str(exc), 413)
        if not files:
            return _error("No Python (.py) files found in the archive "
                          f"(ignored folders: {', '.join(sorted(IGNORED_DIRS))}).")
        return _run_analysis(files, filename, stats)

    return _error("Unsupported file type. Please upload a .zip project or a .py file.")


_GH_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_GH_BRANCH_RE = re.compile(r"^[A-Za-z0-9._/-]+$")
GITHUB_TIMEOUT_SEC = 25


def _parse_github_url(
    raw_url: str, branch_override: str | None = None
) -> tuple[str, str, list[tuple[str, str | None]]]:
    """Validate and extract (owner, repo, ref_candidates) from a public GitHub URL or 'owner/repo'.

    Each item in ref_candidates is (branch_name, optional_subpath). An empty list means
    auto-detect the repository's default branch.
    """
    text = (raw_url or "").strip()
    if not text:
        raise ValueError("Please enter a public GitHub repository URL (e.g., https://github.com/owner/repo).")

    # Allow shorthand 'owner/repo' or scheme-less 'github.com/...' / 'www.github.com/...'
    lower_text = text.lower()
    if "://" not in text and not lower_text.startswith(("github.com/", "www.github.com/")):
        if text.count("/") == 1 and _GH_NAME_RE.match(text.split("/")[0]) and _GH_NAME_RE.match(text.split("/")[1].removesuffix(".git")):
            text = f"https://github.com/{text}"
        else:
            raise ValueError("Invalid GitHub URL. Use https://github.com/owner/repo or owner/repo.")
    elif lower_text.startswith(("github.com/", "www.github.com/")):
        text = "https://" + text

    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https") or parsed.netloc.lower() not in ("github.com", "www.github.com"):
        raise ValueError("Only public github.com repository URLs are supported.")

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError("GitHub URL must include both owner and repository name (github.com/owner/repo).")

    owner = parts[0]
    repo = parts[1].removesuffix(".git")

    if not _GH_NAME_RE.match(owner) or not _GH_NAME_RE.match(repo) or owner in (".", "..") or repo in (".", ".."):
        raise ValueError("Invalid GitHub owner or repository name.")

    if branch_override and branch_override.strip():
        branch = branch_override.strip()
        if not _GH_BRANCH_RE.match(branch) or ".." in branch or branch.startswith("/"):
            raise ValueError("Invalid branch name.")
        return owner, repo, [(branch, None)]

    ref_candidates: list[tuple[str, str | None]] = []
    if len(parts) >= 4 and parts[2] in ("tree", "blob"):
        ref_parts = [urllib.parse.unquote(p) for p in parts[3:]]
        if any(p in ("", ".", "..") or "\\" in p or "\x00" in p for p in ref_parts):
            raise ValueError("Invalid branch or path in GitHub URL.")

        is_blob = parts[2] == "blob"
        max_depth = min(max(len(ref_parts) - (1 if is_blob else 0), 1), 3)
        for depth in range(max_depth, 0, -1):
            branch_cand = "/".join(ref_parts[:depth])
            subpath_cand = "/".join(ref_parts[depth:]) or None
            if _GH_BRANCH_RE.match(branch_cand) and ".." not in branch_cand and not branch_cand.startswith("/"):
                ref_candidates.append((branch_cand, subpath_cand))

        if not ref_candidates:
            raise ValueError("Invalid branch name.")

    return owner, repo, ref_candidates


def _download_github_zip(
    owner: str, repo: str, ref_candidates: list[tuple[str, str | None]]
) -> tuple[bytes, str, str | None]:
    """Download a public GitHub repo zip into memory with strict size and timeout caps."""
    q_owner = urllib.parse.quote(owner, safe="")
    q_repo = urllib.parse.quote(repo, safe="")

    candidates: list[tuple[str, str, str | None]] = []
    if ref_candidates:
        for branch, subpath in ref_candidates:
            q_branch = urllib.parse.quote(branch, safe="/")
            candidates.append((f"https://codeload.github.com/{q_owner}/{q_repo}/zip/refs/heads/{q_branch}", branch, subpath))
        for branch, subpath in ref_candidates:
            q_branch = urllib.parse.quote(branch, safe="/")
            candidates.append((f"https://codeload.github.com/{q_owner}/{q_repo}/zip/refs/tags/{q_branch}", branch, subpath))
    else:
        candidates.append((f"https://codeload.github.com/{q_owner}/{q_repo}/zip/refs/heads/main", "main", None))
        candidates.append((f"https://codeload.github.com/{q_owner}/{q_repo}/zip/refs/heads/master", "master", None))
        candidates.append((f"https://api.github.com/repos/{q_owner}/{q_repo}/zipball", "default", None))

    headers = {"User-Agent": "PySight-Analyzer/1.0"}
    last_status: int | None = None

    for url, used_branch, used_subpath in candidates:
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=GITHUB_TIMEOUT_SEC) as resp:
                buf = io.BytesIO()
                downloaded = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    downloaded += len(chunk)
                    if downloaded > MAX_UPLOAD_BYTES:
                        raise OverflowError(
                            f"Repository archive exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
                        )
                    buf.write(chunk)
                return buf.getvalue(), used_branch, used_subpath
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            if exc.code == 404:
                continue
            if exc.code == 403:
                raise RuntimeError("GitHub rate limit reached or repository is private.") from exc
            raise RuntimeError(f"GitHub returned HTTP {exc.code} while fetching the repository.") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach GitHub: {exc.reason}") from exc
        except (TimeoutError, http.client.HTTPException) as exc:
            raise RuntimeError("GitHub timed out or dropped the connection. Please try again.") from exc

    if last_status == 404:
        if ref_candidates:
            shown_branch = ref_candidates[-1][0]
            raise FileNotFoundError(
                f"Repository '{owner}/{repo}' or branch '{shown_branch}' not found (or repository is private)."
            )
        raise FileNotFoundError(f"Repository '{owner}/{repo}' not found (or repository is private).")
    raise RuntimeError("Failed to download repository archive from GitHub.")


def _get_json_dict() -> dict:
    """Return parsed JSON object or empty dict; raise ValueError if JSON body is not an object."""
    raw = request.get_json(silent=True)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("Request body must be a JSON object.")
    return raw


@app.post("/api/analyze-github")
def analyze_github():
    try:
        payload = _get_json_dict()
    except ValueError as exc:
        return _error(str(exc), 400)

    raw_url = payload.get("url") if "url" in payload else request.form.get("url")
    branch_override = payload.get("branch") if "branch" in payload else request.form.get("branch")

    if raw_url is not None and not isinstance(raw_url, str):
        return _error("Field 'url' must be a string.", 400)
    if branch_override is not None and not isinstance(branch_override, str):
        return _error("Field 'branch' must be a string.", 400)

    try:
        owner, repo, ref_candidates = _parse_github_url(raw_url or "", branch_override)
    except ValueError as exc:
        return _error(str(exc), 400)

    try:
        data, used_branch, used_subpath = _download_github_zip(owner, repo, ref_candidates)
    except OverflowError as exc:
        return _error(str(exc), 413)
    except FileNotFoundError as exc:
        return _error(str(exc), 404)
    except RuntimeError as exc:
        return _error(str(exc), 502)

    try:
        files, stats = _collect_from_zip(data, strip_root=True, subpath=used_subpath)
    except (zipfile.BadZipFile, ZipReadError):
        return _error("GitHub returned an invalid archive. Please check the repository URL.", 502)
    except ValueError as exc:
        return _error(str(exc), 413)

    if not files:
        target = f"{owner}/{repo}/{used_subpath}" if used_subpath else f"{owner}/{repo}"
        return _error(
            f"No Python (.py) files found in {target} "
            f"(ignored folders: {', '.join(sorted(IGNORED_DIRS))})."
        )

    target = f"{owner}/{repo}/{used_subpath}" if used_subpath else f"{owner}/{repo}"
    label = f"github:{target}" + (f" ({used_branch})" if used_branch != "default" else "")
    return _run_analysis(files, label, stats)


@app.post("/api/analyze-code")
def analyze_code_route():
    try:
        payload = _get_json_dict()
    except ValueError as exc:
        return _error(str(exc), 400)

    code = payload.get("code") if "code" in payload else request.form.get("code")
    raw_filename = payload.get("filename") if "filename" in payload else request.form.get("filename")
    if raw_filename is not None and not isinstance(raw_filename, str):
        return _error("Field 'filename' must be a string.", 400)
    filename = (raw_filename or "").strip() or "pasted_code.py"

    if not isinstance(code, str) or not code.strip():
        return _error("Please provide some Python code to analyze.")
    if len(code) > MAX_CODE_CHARS:
        return _error(f"Code is too long (max {MAX_CODE_CHARS:,} characters).", 413)
    return _run_analysis([(filename, code)], filename)


@app.errorhandler(413)
def too_large(_):
    return _error(f"Upload too large (max {MAX_UPLOAD_BYTES // (1024 * 1024)} MB).", 413)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[PySight] Dashboard running at http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)

