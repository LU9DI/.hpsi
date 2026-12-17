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
        status = {"schema": "hpsi-g9-go-status/1", "final_go": False, "canonical_fixture": {**pin, "in_git": False,
                  "presence_verified": verified, "synthetic_is_evidence": False}}
        record = {"schema": "hpsi-fixture-readiness/1", "state": state, "presence_verified": verified, "in_git": False,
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

    # --- Gemini mutation gate: every mutation must fail closed ---
    def _candidate(self, data, name="mut"):
        d = Path(self.tmp.name) / name; d.mkdir(exist_ok=True)
        p = d / "model.safetensors"; p.write_bytes(data); return p
    def test_mutation_corruption_truncation_extension_refused(self):
        self.write_records("PRESENT-LOCAL")
        flip_data = self.data[:-1] + bytes([self.data[-1] ^ 1])
        flip_head = self.data[:12] + bytes([self.data[12] ^ 1]) + self.data[13:]
        variants = {"flip_data": flip_data, "flip_header": flip_head,
                    "trunc_1": self.data[:-1], "trunc_half": self.data[:len(self.data)//2],
                    "appended": self.data + b"\x00", "empty": b"", "seven_bytes": self.data[:7]}
        for name, data in variants.items():
            with self.subTest(mutation=name):
                with self.assertRaises(fr.FixtureError):
                    fr.verify(self.root, self._candidate(data, name))
    def test_mutation_invalid_version_and_identity_refused(self):
        cases = {"schema_v2": {"schema": "hpsi-fixture-readiness/2"},
                 "schema_none": {"schema": None},
                 "revision_swapped": {"revision": "0" * 40},
                 "model_swapped": {"model": "other/model"},
                 "license_swapped": {"license": "MIT"},
                 "file_swapped": {"file": "other.safetensors"},
                 "size_off_by_one": {"size_bytes": fr.SIZE + 1},
                 "presence_flip": {"presence_verified": True},
                 "in_git_true": {"in_git": True},
                 "synthetic_evidence_true": {"synthetic_is_evidence": True}}
        for name, over in cases.items():
            with self.subTest(mutation=name):
                over = dict(over)
                self.write_records(over.pop("state", "NOT-PRESENT"), **over)
                with self.assertRaises(fr.FixtureError): fr.verify(self.root)
        self.write_records("NOT-PRESENT")
        doc = json.loads((self.root / fr.RECORD).read_text())
        doc["state"] = "PRESENT"
        (self.root / fr.RECORD).write_text(json.dumps(doc))
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)
        # schema key deleted outright (record and status)
        for rel in (fr.RECORD, fr.STATUS):
            with self.subTest(mutation=f"schema_deleted:{rel}"):
                self.write_records("NOT-PRESENT")
                doc = json.loads((self.root / rel).read_text()); del doc["schema"]
                (self.root / rel).write_text(json.dumps(doc))
                with self.assertRaises(fr.FixtureError): fr.verify(self.root)
    def test_mutation_hash_absent_or_swapped_refused(self):
        for name, val in {"hash_none": None, "hash_empty": "",
                          "hash_zero": "0" * 64,
                          "hash_uppercase": fr.SHA256.upper(),
                          "hash_swapped_revision": fr.REVISION}.items():
            with self.subTest(mutation=name):
                self.write_records("NOT-PRESENT", sha256=val)
                with self.assertRaises(fr.FixtureError): fr.verify(self.root)
        self.write_records("NOT-PRESENT")
        doc = json.loads((self.root / fr.RECORD).read_text()); del doc["sha256"]
        (self.root / fr.RECORD).write_text(json.dumps(doc))
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)
        self.write_records("NOT-PRESENT")
        doc = json.loads((self.root / fr.STATUS).read_text())
        doc["canonical_fixture"]["sha256"] = "f" * 64
        (self.root / fr.STATUS).write_text(json.dumps(doc))
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)
    def test_mutation_integrity_fields_absent_refused(self):
        for key in ("final_go", "g0_approved", "presence_verified"):
            with self.subTest(mutation=f"record_{key}_deleted"):
                self.write_records("NOT-PRESENT")
                doc = json.loads((self.root / fr.RECORD).read_text()); del doc[key]
                (self.root / fr.RECORD).write_text(json.dumps(doc))
                with self.assertRaises(fr.FixtureError): fr.verify(self.root)
        self.write_records("NOT-PRESENT")
        doc = json.loads((self.root / fr.STATUS).read_text())
        del doc["canonical_fixture"]
        (self.root / fr.STATUS).write_text(json.dumps(doc))
        with self.assertRaises(fr.FixtureError): fr.verify(self.root)
    def test_mutation_repinned_header_variants_refused(self):
        # Even with SIZE/SHA256 repinned to the mutated blob (records
        # rewritten to match), header/tensor checks must still refuse:
        # no false PRESENT-LOCAL, hence no false GO downstream.
        data = b"\x00" * (512 * 2048 * 2)
        def make(meta=None, head=None):
            h = head if head is not None else json.dumps(meta).encode()
            return struct.pack("<Q", len(h)) + h + data
        def meta(**kw):
            t = {"dtype": "F16", "shape": [512, 2048],
                 "data_offsets": [0, len(data)]}; t.update(kw)
            return {fr.TENSOR: t}
        variants = {"dtype_f32": make(meta(dtype="F32")),
                    "shape_swapped": make(meta(shape=[2048, 512])),
                    "offsets_short": make(meta(data_offsets=[0, len(data) - 2])),
                    "offsets_beyond": make(meta(data_offsets=[0, len(data) + 2])),
                    "tensor_renamed": make({"other.weight": meta()[fr.TENSOR]}),
                    "header_not_json": make(head=b"not json"),
                    "header_len_zero": struct.pack("<Q", 0) + data,
                    "header_len_huge": struct.pack("<Q", fr.HEADER_MAX + 1) + data}
        for name, blob_bytes in variants.items():
            with self.subTest(mutation=name):
                fr.SIZE = len(blob_bytes)
                fr.SHA256 = hashlib.sha256(blob_bytes).hexdigest()
                self.write_records("PRESENT-LOCAL")
                with self.assertRaises(fr.FixtureError):
                    fr.verify(self.root, self._candidate(blob_bytes, name))

if __name__ == "__main__":
    unittest.main()
