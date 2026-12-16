"""Fail-closed pin for docs/gates/g9-go-status.json via tools/g9_gate.

No GO is declared here: every affirmative flip, drift, or malformed
shape must be refused. The fixture checks use temp files only; the
real canonical fixture is never required, downloaded, or invented.
"""
import copy
import importlib.util
import json
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "g9_gate", ROOT / "tools" / "g9_gate.py")
g9_gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g9_gate)


def load():
    return json.loads((ROOT / "docs/gates/g9-go-status.json")
                      .read_text(encoding="utf-8"))


class TestG9Gate(unittest.TestCase):
    def test_recorded_status_validates_no_go(self):
        data = g9_gate.validate(load())
        self.assertIs(data["final_go"], False)
        self.assertEqual(data["g9"]["status"], "reopened_not_approved")
        self.assertEqual(data["ci"]["status"], "not_green")

    def test_affirmative_flips_fail_closed(self):
        mutations = [
            lambda d: d.update(final_go=True),
            lambda d: d.update(final_go="false"),
            lambda d: d["g9"].update(status="approved"),
            lambda d: d["g9"].update(approved=True),
            lambda d: d["g9"].update(executed=1),
            lambda d: d["ci"].update(status="green"),
            lambda d: d["ci"].update(check_runs_on_pr120_head=1),
            lambda d: d["ci"].update(
                workflow_installed_path=".github/workflows/other.yml"),
            lambda d: d.update(extra=True),
            lambda d: d.pop("ci"),
            lambda d: d["canonical_fixture"].update(sha256="0" * 64),
            lambda d: d["canonical_fixture"].update(size_bytes=1),
            lambda d: d["canonical_fixture"].update(
                presence_verified=True),
            lambda d: d["canonical_fixture"].update(
                synthetic_is_evidence=True),
            lambda d: d["canonical_fixture"].update(in_git=True),
        ]
        for mutate in mutations:
            data = copy.deepcopy(load())
            mutate(data)
            with self.assertRaises(g9_gate.GateError):
                g9_gate.validate(data)

    def test_fixture_file_check_refuses_wrong_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            wrong = pathlib.Path(tmp) / "model.safetensors"
            wrong.write_bytes(b"not the canonical fixture")
            with self.assertRaises(g9_gate.GateError):
                g9_gate.check_fixture_file(wrong)
            with self.assertRaises(g9_gate.GateError):
                g9_gate.check_fixture_file(
                    pathlib.Path(tmp) / "missing.safetensors")

    def test_cli_ok_and_fail_closed_exit_codes(self):
        self.assertEqual(g9_gate.main([]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "status.json"
            data = load()
            data["final_go"] = True
            bad.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(g9_gate.main(["--status", str(bad)]), 2)


if __name__ == "__main__":
    unittest.main()
