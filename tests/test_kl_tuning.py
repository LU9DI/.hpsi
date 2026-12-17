import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))

from hpsi import codec
from hpsi.kl_tuning import mean_kl, tune_codebooks_kl
from kl_pv_tuning_bench import build


class TestKlTuning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w, cls.x_cal, cls.x_held, cls.rep = build()
        cls.teacher_cal = cls.x_cal @ cls.w.T
        cls.teacher_held = cls.x_held @ cls.w.T
        rms = float(np.sqrt(np.mean(
            cls.rep.codebooks.astype(np.float64) ** 2)))
        cls.tuned, cls.stats = tune_codebooks_kl(
            cls.rep, cls.x_cal, cls.teacher_cal, steps=150,
            lr=0.05 * rms, anchor_weight=1e-4)

    def test_same_bytes_codes_frozen(self):
        self.assertEqual(self.stats.bytes_before, self.stats.bytes_after)
        self.assertTrue(self.stats.codes_unchanged)
        self.assertTrue(np.array_equal(self.tuned.codes, self.rep.codes))
        self.assertEqual(self.tuned.codebooks.shape,
                         self.rep.codebooks.shape)
        self.assertEqual(self.tuned.codebooks.dtype, np.float16)

    def test_preregistered_gate_synthetic(self):
        # Gate from docs/decisions/2026-12-16-kl-pv-tuning-
        # preregistration.md: cal KL -0.01, held-out KL improves,
        # argmax agreement not worse. Synthetic only, not G0 evidence.
        self.assertGreaterEqual(
            self.stats.initial_kl - self.stats.final_kl, 0.01)
        before = codec.additive_lookup_kernel(self.x_held, self.rep)
        after = codec.additive_lookup_kernel(self.x_held, self.tuned)
        self.assertLess(mean_kl(self.teacher_held, after),
                        mean_kl(self.teacher_held, before))
        agree = lambda z: np.mean(np.argmax(z, 1)
                                  == np.argmax(self.teacher_held, 1))
        self.assertGreaterEqual(agree(after), agree(before))

    def test_calibration_never_regresses(self):
        # Even a destructive lr returns a rep no worse on calibration.
        tuned, stats = tune_codebooks_kl(
            self.rep, self.x_cal, self.teacher_cal, steps=5, lr=10.0)
        self.assertLessEqual(stats.final_kl, stats.initial_kl + 1e-12)
        self.assertTrue(np.array_equal(tuned.codes, self.rep.codes))

    def test_deterministic(self):
        a, _ = tune_codebooks_kl(self.rep, self.x_cal, self.teacher_cal,
                                 steps=20, lr=1e-4)
        b, _ = tune_codebooks_kl(self.rep, self.x_cal, self.teacher_cal,
                                 steps=20, lr=1e-4)
        self.assertTrue(np.array_equal(a.codebooks, b.codebooks))

    def test_rejects_bad_inputs(self):
        bad = [
            dict(steps=0), dict(steps=1.5), dict(lr=0.0), dict(lr=-1.0),
            dict(temperature=0.0), dict(anchor_weight=-1.0),
        ]
        for kw in bad:
            with self.assertRaises(ValueError):
                tune_codebooks_kl(self.rep, self.x_cal,
                                  self.teacher_cal, **kw)
        with self.assertRaises(ValueError):
            tune_codebooks_kl(self.rep, self.x_cal[:, :8],
                              self.teacher_cal)
        with self.assertRaises(ValueError):
            tune_codebooks_kl(self.rep, self.x_cal,
                              self.teacher_cal[:, :8])
        x = self.x_cal.copy()
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            tune_codebooks_kl(self.rep, x, self.teacher_cal)
        with self.assertRaises(ValueError):
            mean_kl(self.teacher_cal, self.teacher_cal[:, :8])


if __name__ == "__main__":
    unittest.main()
