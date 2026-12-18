import dataclasses
import math
import unittest

from hpsi.subtractive_dither_quant import (
    DitherQuantError,
    baseline_roundtrip,
    decode,
    dither_value,
    encode,
    verify_entry,
)

STEP = 0.0625


class TestSubtractiveDither(unittest.TestCase):
    def enc(self, vals, **kw):
        kw.setdefault("step", STEP)
        kw.setdefault("bits", 6)
        kw.setdefault("seed", 86)
        kw.setdefault("enabled", True)
        return encode(vals, **kw)

    def test_dead_zone_unbiased_baseline_biased(self):
        x = 0.3 * STEP
        entry = self.enc([x] * 4096)
        recon = decode(entry.codes, step=STEP, bits=6, seed=86, enabled=True)
        _, base = baseline_roundtrip([x] * 16, step=STEP, bits=6, enabled=True)
        self.assertTrue(all(r == 0.0 for r in base))
        self.assertLessEqual(abs(sum(recon) / len(recon) - x), 0.02 * STEP)

    def test_error_bound_and_variance_theory(self):
        entry = self.enc([0.3 * STEP] * 4096)
        self.assertLessEqual(entry.max_abs_error, STEP / 2 + 1e-12)
        recon = decode(entry.codes, step=STEP, bits=6, seed=86, enabled=True)
        errs = [r - 0.3 * STEP for r in recon]
        mean = sum(errs) / len(errs)
        var = sum((e - mean) ** 2 for e in errs) / len(errs)
        self.assertTrue(0.85 <= var / (STEP * STEP / 12) <= 1.15)

    def test_negative_grid_aligned_and_tiny(self):
        grid = [((i % 17) - 8) * STEP for i in range(1024)]
        e = self.enc(grid)
        self.assertEqual(e.baseline_mse, 0.0)
        self.assertGreater(e.mse, 0.5 * STEP * STEP / 12)
        tiny = self.enc([0.1 * STEP] * 1024)
        self.assertGreater(tiny.mse, 5 * tiny.baseline_mse)

    def test_dither_range_and_determinism(self):
        for i in range(500):
            d = dither_value(7, i, STEP)
            self.assertTrue(-STEP / 2 <= d < STEP / 2)
            self.assertEqual(d, dither_value(7, i, STEP))
        self.assertNotEqual(dither_value(7, 0, STEP), dither_value(8, 0, STEP))

    def test_roundtrip_codes_reencode_identical(self):
        vals = [math.sin(i) * 0.5 for i in range(256)]
        e1, e2 = self.enc(vals), self.enc(vals)
        self.assertEqual(e1, e2)
        self.assertTrue(verify_entry(e1, vals, enabled=True))

    def test_wrong_seed_decode_degrades(self):
        x = 0.3 * STEP
        e = self.enc([x] * 1024)
        wrong = decode(e.codes, step=STEP, bits=6, seed=87, enabled=True)
        mae = sum(abs(r - x) for r in wrong) / len(wrong)
        self.assertGreater(mae, 0.35 * STEP)  # theory ~0.44*step

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(DitherQuantError):
                encode([0.0], step=STEP, bits=6, seed=1, enabled=bad)
            with self.assertRaises(DitherQuantError):
                decode([0], step=STEP, bits=6, seed=1, enabled=bad)

    def test_fail_closed_values_and_params(self):
        for vals in ([], [float("nan")], [float("inf")], [True], ["x"], [0.0] * 8193):
            with self.assertRaises(DitherQuantError):
                self.enc(vals)
        for kw in ({"step": 0}, {"step": -1}, {"step": 2}, {"bits": 1},
                   {"bits": 9}, {"bits": True}, {"seed": -1}, {"seed": 1.5}):
            with self.assertRaises(DitherQuantError):
                self.enc([0.0], **kw)

    def test_overload_refused_not_clipped(self):
        # 31.4*step rounds to code 31 in baseline (bits=6, hi=31) but a
        # positive dither can push the dithered code to 32 -> refused.
        _, base = baseline_roundtrip([31.4 * STEP], step=STEP, bits=6, enabled=True)
        self.assertEqual(base, [31 * STEP])
        refused = 0
        for seed in range(50):
            try:
                self.enc([31.4 * STEP] * 64, seed=seed)
            except DitherQuantError:
                refused += 1
        self.assertGreater(refused, 0)
        with self.assertRaises(DitherQuantError):
            self.enc([100.0])

    def test_decode_and_tamper_fail_closed(self):
        e = self.enc([0.1, -0.2, 0.3])
        for codes in ([], [32], [-33], [True], [1.5]):
            with self.assertRaises(DitherQuantError):
                decode(codes, step=STEP, bits=6, seed=86, enabled=True)
        for tampered in (
            dataclasses.replace(e, downloaded_bytes=1),
            dataclasses.replace(e, shadow=False),
            dataclasses.replace(e, codes=(0, 0, 0)),
            dataclasses.replace(e, mse=0.0),
        ):
            with self.assertRaises(DitherQuantError):
                verify_entry(tampered, [0.1, -0.2, 0.3], enabled=True)


if __name__ == "__main__":
    unittest.main()
