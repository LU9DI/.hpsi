"""Negative tests for tools/fixture_readiness.py.

The tiny safetensors built here is a test double for verifier logic
only (pins monkeypatched); it is not fixture evidence --
synthetic_is_evidence stays false in every record.
"""
import hashlib, json, struct, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fixture_readiness as fr

def blob(tensor=True):
    data = b"\x00" * (512 * 2048 * 2)
    meta = {fr.TENSOR: {"dtype": "F16", "shape": [512, 2048],
                        "data_offsets": [0, len(data)]}} if tensor else {}
    head = json.dumps(meta).encode()
    return struct.pack("<Q", len(head)) + head + data

class FixtureReadiness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name) / "repo"
        (self.root / "docs/gates").mkdir(parents=True)
        self.data = blob()
        self._old = (fr.SIZE, fr.SHA256)
        fr.SIZE, fr.SHA256 = len(self.data), hashlib.sha256(self.data).hexdigest()
        self.write_records("NOT-PRESENT")
        self.out = Path(self.tmp.name) / "model.safetensors"; self.out.write_bytes(self.data)
    def tearDown(self):
        fr.SIZE, fr.SHA256 = self._old; self.tmp.cleanup()
    def write_records(self, state, **over):
        pin = fr._pin(); verified = state == "PRESENT-LOCAL"
        status = {"final_go": False, "canonical_fixture": {**pin, "in_git": False,
                  "presence_verified": verified, "synthetic_is_evidence": False}}
        record = {"state": state, "presence_verified": verified, "in_git": False,
                  "synthetic_is_evidence": False, "g0_approved": False,
                  "final_go": False, **pin}
        record.update(over)
        (self.root / fr.STATUS).write_text(json.dumps(status))
        (self.root / fr.RECORD).write_text(json.dumps(record))
    def test_absent_recorded(self):
        self.assertEqual(fr.verify(self.root), "NOT-PRESENT")
    def test_present_verified(self):
        self.write_records("PRESENT-LOCAL")
        self.assertEqual(fr.verify(self.root, self.out), "PRESENT-LOCAL")
    def test_present_but_records_not_present_is_drift(self):
        with self.assertRaises(fr.FixtureError): fr.verify(self.root, self.out)
    def test_record_present_without_file_refused(self):
        self.write_records("PRESENT-LOCAL")
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)
    def test_wrong_bytes_and_name_and_symlink_refused(self):
        self.write_records("PRESENT-LOCAL")
        bad = Path(self.tmp.name) / "x"; bad.mkdir()
        p = bad / "model.safetensors"; p.write_bytes(self.data[:-1] + b"\x01")
        with self.assertRaises(fr.FixtureError): fr.verify(self.root, p)
        q = Path(self.tmp.name) / "synthetic.safetensors"; q.write_bytes(self.data)
        with self.assertRaises(fr.FixtureError): fr.verify(self.root, q)
        link = bad / "link"; link.mkdir(); s = link / "model.safetensors"; s.symlink_to(self.out)
        with self.assertRaises(fr.FixtureError): fr.verify(self.root, s)
    def test_missing_target_tensor_refused_even_if_repinned(self):
        self.write_records("PRESENT-LOCAL")
        d = blob(tensor=False); fr.SIZE = len(d); fr.SHA256 = hashlib.sha256(d).hexdigest()
        self.write_records("PRESENT-LOCAL"); self.out.write_bytes(d)
        with self.assertRaises(fr.FixtureError): fr.verify(self.root, self.out)
    def test_inside_repo_not_gitignored_refused(self):
        self.write_records("PRESENT-LOCAL")
        inside = self.root / "model.safetensors"; inside.write_bytes(self.data)
        with self.assertRaises(fr.FixtureError): fr.verify(self.root, inside)
        (self.root / ".gitignore").write_text("*.safetensors\n")
        self.assertEqual(fr.verify(self.root, inside), "PRESENT-LOCAL")
    def test_pin_drift_and_go_flip_refused(self):
        self.write_records("NOT-PRESENT", sha256="0" * 64)
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)
        self.write_records("NOT-PRESENT", final_go=True)
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)
        self.write_records("NOT-PRESENT", g0_approved=True)
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)

if __name__ == "__main__":
    unittest.main()
