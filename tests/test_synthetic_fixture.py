"""Deterministic synthetic fixture: pre-G0 execution only, not evidence."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import synthetic_fixture as F
from hpsi.experimental_pipeline import encode_model, load_encoded, write_encoded


class TestSyntheticFixture(unittest.TestCase):
    def test_deterministic_and_seed_sensitive(self):
        a, b = F.synthetic_weights(), F.synthetic_weights()
        self.assertEqual(F.manifest(a), F.manifest(b))
        for name in a:
            np.testing.assert_array_equal(a[name], b[name])
        self.assertNotEqual(F.manifest(a)["tensors"],
                            F.manifest(F.synthetic_weights(seed=1))["tensors"])
        np.testing.assert_array_equal(F.synthetic_ids(32), F.synthetic_ids(32))
        self.assertTrue(((F.synthetic_ids() >= 0)
                         & (F.synthetic_ids() < F.VOCAB)).all())

    def test_labelled_not_g0_evidence(self):
        m = F.manifest(F.synthetic_weights())
        self.assertEqual(m["kind"], "synthetic-pre-g0")
        self.assertFalse(m["g0_evidence"])
        self.assertIn("PRE-G0 ONLY", F.__doc__)
        self.assertIn("cannot approve G0", F.__doc__)

    def test_end_to_end_execution_without_external_inputs(self):
        weights, ids = F.synthetic_weights(), F.synthetic_ids(64)
        encoded = encode_model(weights, ids[:32], stages=1, group=128,
                               sample_size=1024, iterations=1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "synthetic.hpsi"
            write_encoded(path, encoded)
            model = load_encoded(path)
            ppl, nll = model.perplexity(ids)
        self.assertTrue(np.isfinite(ppl) and ppl > 1 and np.isfinite(nll))
        self.assertEqual(
            int(model.stats.dense_weight_bytes_materialized), 0)


if __name__ == "__main__":
    unittest.main()
