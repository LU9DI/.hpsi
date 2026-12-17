import copy, hashlib, json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import evidence_package as ep

WF = (b'name: tests\non: [push, pull_request]\njobs:\n  unittest:\n'
      b'    runs-on: ubuntu-latest\n    timeout-minutes: 60\n    steps:\n'
      b'      - uses: actions/checkout@v4\n'
      b'      - uses: actions/setup-python@v5\n        with:\n'
      b'          python-version: "3.12"\n'
      b'      - run: pip install "numpy>=1.26,<3" "cryptography>=51,<52"\n'
      b'      - run: python -m unittest discover -s tests\n')
PKG = json.loads((Path(__file__).resolve().parents[1]
                  / "docs/gates/evidence-package-20261216.json").read_text())

def make_root(pkg=None, mutate=None):
    d = Path(tempfile.mkdtemp())
    (d / "docs/gates").mkdir(parents=True); (d / "docs/ci").mkdir(parents=True)
    (d / "docs/ci/tests.yml").write_bytes(WF)
    (d / ".github/workflows").mkdir(parents=True)
    (d / ".github/workflows/tests.yml").write_bytes(WF)
    files = {
        "docs/gates/evidence-package-20261216.json": pkg or copy.deepcopy(PKG),
        "docs/gates/g9-go-status.json": {"final_go": False,
            "ci": {"status": "not_green"},
            "canonical_fixture": {"sha256": ep.FIXTURE_SHA,
                                  "presence_verified": False}},
        "docs/gates/ci-readiness.json": {"state": "READY-LOCAL",
            "ci_green": False, "workflow_sha256": ep.WORKFLOW_SHA},
        "docs/gates/fixture-readiness.json": {"state": "NOT-PRESENT",
            "sha256": ep.FIXTURE_SHA, "g0_approved": False,
            "final_go": False},
    }
    if mutate: mutate(files, d)
    for rel, obj in files.items():
        (d / rel).write_text(json.dumps(obj))
    return d

class EvidencePackage(unittest.TestCase):
    def test_workflow_fixture_matches_pin(self):
        self.assertEqual(len(WF), 351)
        self.assertEqual(hashlib.sha256(WF).hexdigest(), ep.WORKFLOW_SHA)
    def test_consistent_no_go_package(self):
        r = ep.verify(make_root())
        self.assertEqual(r["claims"]["ci_green"], "NO-GO")
        self.assertEqual(r["local_directed_tests_total_recorded"], 65)
    def test_go_verificado_refused(self):
        p = copy.deepcopy(PKG); p["claims"]["ci_green"] = "GO-VERIFICADO"
        with self.assertRaises(ValueError): ep.verify(make_root(p))
    def test_final_go_flip_refused(self):
        p = copy.deepcopy(PKG); p["final_go"] = True
        with self.assertRaises(ValueError): ep.verify(make_root(p))
    def test_ci_green_flip_refused(self):
        p = copy.deepcopy(PKG); p["ci"]["ci_green"] = True; p["ci"]["check_runs"] = 1
        with self.assertRaises(ValueError): ep.verify(make_root(p))
    def test_fixture_present_flip_refused(self):
        p = copy.deepcopy(PKG); p["canonical_fixture"]["presence_verified"] = True
        with self.assertRaises(ValueError): ep.verify(make_root(p))
    def test_stack_drift_refused(self):
        p = copy.deepcopy(PKG); p["stack"] = p["stack"][:-1]
        with self.assertRaises(ValueError): ep.verify(make_root(p))
    def test_record_drift_refused(self):
        def m(files, d): files["docs/gates/ci-readiness.json"]["ci_green"] = True
        with self.assertRaises(ValueError): ep.verify(make_root(mutate=m))
    def test_installed_workflow_drift_refused(self):
        def m(files, d):
            (d / ".github/workflows/tests.yml").write_bytes(WF + b"#x\n")
        with self.assertRaises(ValueError): ep.verify(make_root(mutate=m))
    def test_workflow_bytes_drift_refused(self):
        def m(files, d): (d / "docs/ci/tests.yml").write_bytes(WF + b"#x\n")
        with self.assertRaises(ValueError): ep.verify(make_root(mutate=m))

if __name__ == "__main__":
    unittest.main()
