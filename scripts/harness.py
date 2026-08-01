"""Small, local-only ARDY verification harness.

The harness deliberately coordinates a few bounded checks instead of becoming a
second orchestration framework:

* Python unit/contract tests;
* Python compilation;
* the repository's no-Git-LFS policy;
* a SHA-256 ledger for large local/runtime artifacts;
* optional HTTP reachability for the local viewer.

It never downloads, uploads, rewrites the manifest, or changes Git state.
"""

from __future__ import annotations

import argparse
import compileall
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from urllib.error import URLError
from urllib.request import Request, urlopen


MANIFEST_SCHEMA = "ardy.large-file-manifest.v1"
HASH_ALGORITHM = "sha256"
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "docs" / "large-files.json"


class HarnessError(RuntimeError):
    """A deterministic local harness contract failure."""


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(manifest_path: Path) -> dict:
    try:
        document = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise HarnessError(f"large-file manifest is missing: {manifest_path}") from error
    except json.JSONDecodeError as error:
        raise HarnessError(f"large-file manifest is not valid JSON: {manifest_path}: {error}") from error

    if document.get("schema") != MANIFEST_SCHEMA:
        raise HarnessError(f"unsupported large-file manifest schema: {document.get('schema')!r}")
    if str(document.get("hash_algorithm", "")).lower() != HASH_ALGORITHM:
        raise HarnessError("large-file manifest must use SHA-256")
    if document.get("lfs") != "forbidden":
        raise HarnessError("large-file manifest must declare lfs=forbidden")
    if not isinstance(document.get("threshold_bytes"), int) or document["threshold_bytes"] <= 0:
        raise HarnessError("large-file manifest threshold_bytes must be a positive integer")
    if document.get("path_base") not in {"local-motion", "ardy"}:
        raise HarnessError("large-file manifest path_base must be 'local-motion' or 'ardy'")
    entries = document.get("entries")
    if not isinstance(entries, list):
        raise HarnessError("large-file manifest entries must be a list")

    paths: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise HarnessError("each large-file manifest entry must be an object")
        relative = entry.get("path")
        digest = entry.get("sha256")
        byte_count = entry.get("bytes")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise HarnessError(f"large-file manifest path must be relative: {relative!r}")
        if relative in paths:
            raise HarnessError(f"duplicate large-file manifest path: {relative}")
        paths.add(relative)
        if not isinstance(digest, str) or len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest.lower()):
            raise HarnessError(f"invalid SHA-256 for {relative}")
        if not isinstance(byte_count, int) or byte_count < 0:
            raise HarnessError(f"invalid byte count for {relative}")
        if entry.get("scope") not in {"tracked", "external-runtime"}:
            raise HarnessError(f"invalid scope for {relative}")

    return document


def check_no_lfs_policy(repo_root: Path) -> None:
    """Reject Git attributes that would make large files LFS-managed."""

    attributes = repo_root / ".gitattributes"
    if not attributes.exists():
        return
    for line_number, raw_line in enumerate(attributes.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].lower()
        if any(token in line for token in ("filter=lfs", "diff=lfs", "merge=lfs")):
            raise HarnessError(f"Git LFS is forbidden: {attributes}:{line_number}")


def _manifest_root(repo_root: Path, path_base: str) -> Path:
    return repo_root if path_base == "ardy" else repo_root.parent


def _resolve_manifest_entry(repo_root: Path, path_base: str, relative: str) -> Path:
    root = _manifest_root(repo_root, path_base).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise HarnessError(f"large-file manifest path escapes its declared root: {relative}")
    return candidate


def _tracked_large_paths(repo_root: Path, threshold_bytes: int) -> list[str]:
    """Return repo-relative tracked files above the threshold when Git is available."""

    try:
        result = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=repo_root,
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []

    large_paths = []
    for raw_path in result.stdout.split(b"\0"):
        if not raw_path:
            continue
        relative = raw_path.decode("utf-8")
        path = repo_root / relative
        if path.is_file() and path.stat().st_size >= threshold_bytes:
            large_paths.append(relative.replace("\\", "/"))
    return large_paths


def verify_large_file_manifest(
    repo_root: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    *,
    verify_hashes: bool = False,
    require_files: bool = False,
    raise_on_error: bool = False,
) -> dict[str, list | int]:
    """Validate the immutable large-file ledger without changing it.

    Missing external artifacts are warnings in the fast/default layer.
    ``require_files=True`` turns every missing entry into an error, which is
    appropriate for this workstation's full local inference check.
    """

    document = _load_manifest(manifest_path)
    entries = document["entries"]
    entry_by_path = {entry["path"]: entry for entry in entries}
    errors: list[str] = []
    warnings: list[str] = []
    verified = 0
    present = 0

    for relative, entry in entry_by_path.items():
        try:
            artifact = _resolve_manifest_entry(repo_root, document["path_base"], relative)
        except HarnessError as error:
            errors.append(str(error))
            continue
        if not artifact.exists():
            message = f"large-file artifact is missing: {relative}"
            if require_files:
                errors.append(message)
            else:
                warnings.append(message)
            continue
        if not artifact.is_file():
            errors.append(f"large-file artifact is not a file: {relative}")
            continue

        present += 1
        actual_bytes = artifact.stat().st_size
        if actual_bytes != entry["bytes"]:
            errors.append(f"byte count mismatch for {relative}: expected {entry['bytes']}, got {actual_bytes}")
        if verify_hashes:
            actual_sha = sha256_file(artifact)
            if actual_sha != entry["sha256"]:
                errors.append(f"sha256 mismatch for {relative}: expected {entry['sha256']}, got {actual_sha}")
            else:
                verified += 1

    manifest_tracked_paths = {
        entry["path"]
        for entry in entries
        if entry.get("scope") == "tracked"
    }
    for tracked_relative in _tracked_large_paths(repo_root, document["threshold_bytes"]):
        manifest_path_key = f"ardy/{tracked_relative}" if document["path_base"] == "local-motion" else tracked_relative
        if manifest_path_key not in manifest_tracked_paths:
            errors.append(f"tracked large file is absent from manifest: {tracked_relative}")

    report: dict[str, list | int] = {
        "present": present,
        "verified": verified,
        "warnings": warnings,
        "errors": errors,
    }
    if errors and raise_on_error:
        raise HarnessError("; ".join(errors))
    return report


def check_viewer_http(url: str) -> dict[str, int | str]:
    """Perform a read-only HTTP health check for the local viewer."""

    request = Request(url, headers={"User-Agent": "ardy-local-harness/1"})
    try:
        with urlopen(request, timeout=5) as response:
            body = response.read(4096)
            status = int(response.status)
    except (OSError, URLError) as error:
        raise HarnessError(f"viewer HTTP health check failed for {url}: {error}") from error
    if status != 200:
        raise HarnessError(f"viewer HTTP health check returned {status} for {url}")
    if not body:
        raise HarnessError(f"viewer HTTP health check returned an empty body for {url}")
    return {"url": url, "status": status, "bytes_read": len(body)}


def run_python_tests(repo_root: Path) -> bool:
    suite = unittest.defaultTestLoader.discover(str(repo_root / "tests"), pattern="test_*.py")
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


def run_harness(
    repo_root: Path,
    manifest_path: Path,
    *,
    verify_hashes: bool,
    require_files: bool,
    viewer_url: str | None,
    skip_tests: bool,
    skip_compile: bool,
) -> int:
    try:
        check_no_lfs_policy(repo_root)
        report = verify_large_file_manifest(
            repo_root,
            manifest_path,
            verify_hashes=verify_hashes,
            require_files=require_files,
            raise_on_error=True,
        )
        print(f"[PASS] no Git LFS attributes; large-file entries present={report['present']} verified={report['verified']}")
        for warning in report["warnings"]:
            print(f"[WARN] {warning}")

        if not skip_compile:
            compile_targets = [repo_root / "ardy", repo_root / "scripts", repo_root / "tests"]
            if not all(compileall.compile_dir(str(target), quiet=1) for target in compile_targets):
                raise HarnessError("compileall failed")
            print("[PASS] compileall ardy scripts tests")

        if not skip_tests and not run_python_tests(repo_root):
            raise HarnessError("unittest contract suite failed")
        if not skip_tests:
            print("[PASS] unittest contract suite")

        if viewer_url:
            health = check_viewer_http(viewer_url)
            print(f"[PASS] viewer HTTP {health['status']} {health['url']} ({health['bytes_read']} bytes read)")
    except HarnessError as error:
        print(f"[FAIL] {error}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded local ARDY tests and artifact checks.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--verify-large-files", action="store_true", help="recompute SHA-256 for every present manifest entry")
    parser.add_argument("--require-large-files", action="store_true", help="fail when a manifest artifact is not present")
    parser.add_argument("--viewer-url", help="optional read-only HTTP health check, e.g. http://localhost:2334/")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-compile", action="store_true")
    args = parser.parse_args()
    return run_harness(
        args.repo_root.resolve(),
        args.manifest.resolve(),
        verify_hashes=args.verify_large_files,
        require_files=args.require_large_files,
        viewer_url=args.viewer_url,
        skip_tests=args.skip_tests,
        skip_compile=args.skip_compile,
    )


if __name__ == "__main__":
    raise SystemExit(main())
