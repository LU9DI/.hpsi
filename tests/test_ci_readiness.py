"""Fail-closed tests for the CI-installation readiness verifier.

Drifted workflow bytes, undue green/GO claims, and record/filesystem
disagreement must be refused. No CI green and no GO is declared
here; temp copies only, no network.
"""
import importlib.util
import json
import pathlib
import shutil
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "ci_readiness", ROOT / "tools" / "ci_readiness.py")
ci_readiness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_readiness)
COPIED = ("docs/ci/tests.yml", "docs/gates/g9-go-status.json",
          "docs/gates/ci-readiness.json")


class TestCiReadiness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        for rel in COPIED:
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dest)
        # Baseline since 2026-12-16: owner installed the workflow
        # (experiment/alloc81-83, PR #120 CI green); records say
        # READY-LOCAL. Mirror the installed copy in the temp root.
        dest = self.root / ".github/workflows/tests.yml"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "docs/ci/tests.yml", dest)

    def tearDown(self):
        self.tmp.cleanup()

    def _json(self, rel):
        return json.loads((self.root / rel).read_text(encoding="utf-8"))

    def _write_json(self, rel, data):
        (self.root / rel).write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def _install(self):
        dest = self.root / ".github/workflows/tests.yml"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / "docs/ci/tests.yml", dest)
        return dest

    def _mark_installed(self):
        status = self._json("docs/gates/g9-go-status.json")
        status["ci"]["workflow_installed_path"] = (
            ".github/workflows/tests.yml")
        self._write_json("docs/gates/g9-go-status.json", status)
        record = self._json("docs/gates/ci-readiness.json")
        record["state"] = "READY-LOCAL"
        record["workflow_installed_path"] = (
            ".github/workflows/tests.yml")
        self._write_json("docs/gates/ci-readiness.json", record)

    def test_recorded_state_ready_local_no_green_no_go(self):
        for root in (ROOT, self.root):
            result = ci_readiness.validate(root)
            self.assertEqual(result["state"], "READY-LOCAL")
            self.assertIs(result["ci_green"], False)
            self.assertIs(result["final_go"], False)
        self.assertEqual(
            ci_readiness.main(["--root", str(self.root)]), 0)

    def test_exact_install_with_records_updated_ready_local(self):
        self._install()
        self._mark_installed()
        result = ci_readiness.validate(self.root)
        self.assertEqual(result["state"], "READY-LOCAL")
        self.assertIs(result["ci_green"], False)
        self.assertEqual(
            ci_readiness.main(["--root", str(self.root)]), 0)

    def test_install_without_record_update_is_drift(self):
        # Installed file present but records reverted: drift.
        status = self._json("docs/gates/g9-go-status.json")
        status["ci"]["workflow_installed_path"] = None
        self._write_json("docs/gates/g9-go-status.json", status)
        record = self._json("docs/gates/ci-readiness.json")
        record["state"] = "NOT-INSTALLED"
        record["workflow_installed_path"] = None
        self._write_json("docs/gates/ci-readiness.json", record)
        with self.assertRaises(ci_readiness.ReadinessError):
            ci_readiness.validate(self.root)
        self.assertEqual(
            ci_readiness.main(["--root", str(self.root)]), 1)

    def test_records_claiming_install_without_file_is_drift(self):
        (self.root / ".github/workflows/tests.yml").unlink()
        with self.assertRaises(ci_readiness.ReadinessError):
            ci_readiness.validate(self.root)

    def test_workflow_mutations_fail_closed(self):
        source = self.root / "docs/ci/tests.yml"
        original = source.read_bytes()
        mutations = [
            original.replace(b"actions/checkout@v4",
                             b"actions/checkout@main"),
            original.replace(b"discover -s tests",
                             b"discover -s tests || true"),
            original + b"      - run: curl https://example.invalid\n",
            original.replace(b"on: [push, pull_request]",
                             b"on: [pull_request_target]"),
            original.replace(b'"3.12"', b'"3.11"'),
            original[:-1],
        ]
        for mutated in mutations:
            source.write_bytes(mutated)
            with self.assertRaises(ci_readiness.ReadinessError):
                ci_readiness.validate(self.root)
        source.write_bytes(original)
        ci_readiness.validate(self.root)

    def test_installed_copy_drift_and_symlink_refused(self):
        dest = self._install()
        self._mark_installed()
        dest.write_bytes(dest.read_bytes().replace(
            b"timeout-minutes: 60", b"timeout-minutes: 61"))
        with self.assertRaises(ci_readiness.ReadinessError):
            ci_readiness.validate(self.root)
        dest.unlink()
        dest.symlink_to(self.root / "docs/ci/tests.yml")
        with self.assertRaises(ci_readiness.ReadinessError):
            ci_readiness.validate(self.root)

    def test_undue_green_or_go_claims_refused(self):
        record = self._json("docs/gates/ci-readiness.json")
        for key in ("ci_green", "final_go"):
            mutated = dict(record, **{key: True})
            self._write_json("docs/gates/ci-readiness.json", mutated)
            with self.assertRaises(ci_readiness.ReadinessError):
                ci_readiness.validate(self.root)
        self._write_json("docs/gates/ci-readiness.json", record)
        status = self._json("docs/gates/g9-go-status.json")
        status["ci"]["status"] = "green"
        self._write_json("docs/gates/g9-go-status.json", status)
        with self.assertRaises(ci_readiness.ReadinessError):
            ci_readiness.validate(self.root)


if __name__ == "__main__":
    unittest.main()
