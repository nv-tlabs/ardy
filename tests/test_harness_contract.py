"""TDD contracts for the local ARDY harness and large-file ledger."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


SCRIPTS_ROOT = Path(__file__).parents[1] / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from harness import HarnessError, check_no_lfs_policy, verify_large_file_manifest  # noqa: E402


class HarnessContractTests(unittest.TestCase):
    def _workspace(self, temp_dir: Path) -> tuple[Path, Path, Path]:
        local_motion = temp_dir / "local-motion"
        repo_root = local_motion / "ardy"
        manifest = repo_root / "docs" / "large-files.json"
        manifest.parent.mkdir(parents=True)
        return temp_dir, local_motion, manifest

    def _write_manifest(self, manifest: Path, path: str, payload: bytes, required: bool = True) -> Path:
        artifact = manifest.parents[2] / path
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_bytes(payload)
        document = {
            "schema": "ardy.large-file-manifest.v1",
            "hash_algorithm": "sha256",
            "lfs": "forbidden",
            "threshold_bytes": 4,
            "path_base": "local-motion",
            "entries": [
                {
                    "path": path,
                    "scope": "external-runtime",
                    "required": required,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            ],
        }
        manifest.write_text(json.dumps(document), encoding="utf-8")
        return artifact

    def test_manifest_verifies_bytes_and_sha256(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ardy-harness-test-") as temp:
            _temp_dir, _local_motion, manifest = self._workspace(Path(temp))
            self._write_manifest(manifest, "hf-cache/toy.bin", b"verified artifact")

            report = verify_large_file_manifest(manifest.parents[1], manifest, verify_hashes=True, require_files=True)

            self.assertEqual(report["verified"], 1)
            self.assertEqual(report["errors"], [])

    def test_manifest_rejects_sha256_drift(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ardy-harness-test-") as temp:
            _temp_dir, local_motion, manifest = self._workspace(Path(temp))
            artifact = self._write_manifest(manifest, "hf-cache/toy.bin", b"before")
            artifact.write_bytes(b"after")

            report = verify_large_file_manifest(local_motion / "ardy", manifest, verify_hashes=True, require_files=True)

            self.assertTrue(any("sha256 mismatch" in error for error in report["errors"]))
            with self.assertRaises(HarnessError):
                verify_large_file_manifest(
                    local_motion / "ardy", manifest, verify_hashes=True, require_files=True, raise_on_error=True
                )

    def test_missing_optional_artifact_is_a_warning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ardy-harness-test-") as temp:
            _temp_dir, local_motion, manifest = self._workspace(Path(temp))
            document = {
                "schema": "ardy.large-file-manifest.v1",
                "hash_algorithm": "sha256",
                "lfs": "forbidden",
                "threshold_bytes": 4,
                "path_base": "local-motion",
                "entries": [
                    {
                        "path": "hf-cache/not-installed.bin",
                        "scope": "external-runtime",
                        "required": False,
                        "bytes": 10,
                        "sha256": "0" * 64,
                    }
                ],
            }
            manifest.write_text(json.dumps(document), encoding="utf-8")

            report = verify_large_file_manifest(local_motion / "ardy", manifest, require_files=False)

            self.assertEqual(report["errors"], [])
            self.assertEqual(len(report["warnings"]), 1)

    def test_missing_external_artifact_requires_explicit_full_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ardy-harness-test-") as temp:
            _temp_dir, local_motion, manifest = self._workspace(Path(temp))
            document = {
                "schema": "ardy.large-file-manifest.v1",
                "hash_algorithm": "sha256",
                "lfs": "forbidden",
                "threshold_bytes": 4,
                "path_base": "local-motion",
                "entries": [
                    {
                        "path": "hf-cache/not-installed.bin",
                        "scope": "external-runtime",
                        "required": True,
                        "bytes": 10,
                        "sha256": "0" * 64,
                    }
                ],
            }
            manifest.write_text(json.dumps(document), encoding="utf-8")

            fast_report = verify_large_file_manifest(local_motion / "ardy", manifest)
            self.assertEqual(fast_report["errors"], [])
            self.assertEqual(len(fast_report["warnings"]), 1)

            full_report = verify_large_file_manifest(
                local_motion / "ardy", manifest, require_files=True
            )
            self.assertEqual(len(full_report["errors"]), 1)

    def test_lfs_attributes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ardy-harness-test-") as temp:
            _temp_dir, local_motion, manifest = self._workspace(Path(temp))
            repo_root = local_motion / "ardy"
            (repo_root / ".gitattributes").write_text(
                "*.safetensors filter=lfs diff=lfs merge=lfs\n", encoding="utf-8"
            )

            with self.assertRaises(HarnessError):
                check_no_lfs_policy(repo_root)


if __name__ == "__main__":
    unittest.main()
