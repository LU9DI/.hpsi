"""Binary/fixture manifest: hashes verifiable, drift fails, no GO claim."""
import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "binary_fixture_manifest", ROOT / "tools" / "binary_fixture_manifest.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


class TestManifestTool(unittest.TestCase):
    def test_tree_hashes_categories_and_external_dedupe(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "tests" / "fixtures").mkdir(parents=True)
            (root / "benchmarks" / "results").mkdir(parents=True)
            (root / "keep.zip").write_bytes(b"zip-bytes")
            (root / "tests" / "fixtures" / "case.json").write_text("{}")
            sha = "a" * 64
            for name in ("r1.json", "r2.json"):
                (root / "benchmarks" / "results" / name).write_text(json.dumps(
                    {"model": "org/m", "revision": "rev1",
                     "license": "Apache-2.0", "sha256": sha}))
            m = M.build_manifest(root)
            by_path = {e["path"]: e for e in m["entries"]}
            self.assertEqual(by_path["keep.zip"]["category"], "binary")
            self.assertEqual(by_path["keep.zip"]["sha256"],
                             hashlib.sha256(b"zip-bytes").hexdigest())
            self.assertEqual(
                by_path["tests/fixtures/case.json"]["category"], "fixture")
            self.assertEqual(len(m["external_references"]), 1)
            ref = m["external_references"][0]
            self.assertEqual(ref["referenced_by_count"], 2)
            self.assertEqual(ref["license"], "Apache-2.0")
            self.assertFalse(m["g9_approved"])
            self.assertFalse(m["final_go"])
            self.assertIn("owner gate", m["repo_license_status"])

    def test_committed_manifest_matches_tree(self):
        committed = json.loads(
            (ROOT / M.MANIFEST_REL).read_text(encoding="utf-8"))
        self.assertEqual(committed, M.build_manifest(ROOT))


if __name__ == "__main__":
    unittest.main()
