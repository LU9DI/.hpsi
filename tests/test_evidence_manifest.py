import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from hpsi.evidence_manifest import assert_valid, load_and_validate, validate_manifest

VALID = {
    "schema": "hpsi-evidence-manifest/1",
    "slice": "example-slice",
    "verdict": "PASSOU",
    "final_go": "BLOCKED",
    "g9": "PASS_WITH_RESTRICTIONS",
    "synthetic_only": True,
    "downloaded_bytes": 0,
    "gate": {"max_abs_err_lte": 1e-5, "dense_bytes_eq": 0},
    "metrics": {"max_abs_err": 1.27e-07, "dense_bytes": 0},
    "sha256": {"out": hashlib.sha256(b"out").hexdigest()},
}


class TestEvidenceManifest(unittest.TestCase):
    def mutated(self, **kw):
        m = copy.deepcopy(VALID)
        for k, v in kw.items():
            if v is ...:
                m.pop(k, None)
            else:
                m[k] = v
        return m

    def test_valid_passes(self):
        self.assertEqual(validate_manifest(VALID), [])
        self.assertIs(assert_valid(VALID), VALID)

    def test_legacy_ad_hoc_shape_rejected(self):
        legacy = {"slice": "qwen-gateup-fusion", "synthetic_only": True,
                  "downloaded_bytes": 0, "final_go": "BLOCKED"}
        self.assertTrue(any("schema" in e for e in validate_manifest(legacy)))

    def test_go_claim_rejected(self):
        self.assertTrue(validate_manifest(self.mutated(final_go="GO")))
        self.assertTrue(validate_manifest(self.mutated(g9=...)))

    def test_synthetic_with_downloads_rejected(self):
        self.assertTrue(validate_manifest(self.mutated(downloaded_bytes=10)))
        self.assertTrue(validate_manifest(self.mutated(downloaded_bytes=True)))
        self.assertTrue(validate_manifest(self.mutated(synthetic_only=1)))

    def test_unknown_and_missing_fields_rejected(self):
        self.assertTrue(validate_manifest(self.mutated(extra=1)))
        self.assertTrue(validate_manifest(self.mutated(metrics=...)))

    def test_non_finite_and_bad_hash_rejected(self):
        self.assertTrue(validate_manifest(self.mutated(metrics={"x": float("nan")})))
        self.assertTrue(validate_manifest(self.mutated(metrics={"x": float("inf")})))
        self.assertTrue(validate_manifest(self.mutated(sha256={"x": "ZZZ"})))
        self.assertTrue(validate_manifest(self.mutated(gate={})))
        self.assertTrue(validate_manifest(self.mutated(verdict="OK")))

    def test_load_rejects_nan_constant_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            p.write_text(json.dumps(VALID))
            self.assertEqual(load_and_validate(p)["slice"], "example-slice")
            p.write_text('{"schema": "hpsi-evidence-manifest/1", "metrics": {"x": NaN}}')
            with self.assertRaises(ValueError):
                load_and_validate(p)
            p.write_text('{"slice": "a", "slice": "b"}')
            with self.assertRaises(ValueError):
                load_and_validate(p)


if __name__ == "__main__":
    unittest.main()
