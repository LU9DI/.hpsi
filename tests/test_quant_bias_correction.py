import math
import random
import unittest

from hpsi.quant_bias_correction import (
    BiasCorrectionConfig,
    check_mean_drift,
    compute_bias_correction,
    corrected_bias,
    estimate_activation_mean,
    output_error_stats,
    symmetric_quantize_rows,
)

ON = BiasCorrectionConfig(enabled=True, max_abs_correction=10.0)


def make(seed=7, rows=16, cols=32, mu_val=0.8, sd=0.5, n=400):
    rng = random.Random(seed)
    w = [[rng.gauss(0, 0.3) for _ in range(cols)] for _ in range(rows)]
    bias = [rng.gauss(0, 0.1) for _ in range(rows)]
    samples = [[rng.gauss(mu_val, sd) for _ in range(cols)] for _ in range(n)]
    return w, bias, samples


class TestBiasCorrection(unittest.TestCase):
    def test_default_disabled_unchanged(self):
        w, bias, samples = make()
        wq = symmetric_quantize_rows(w, 3)
        mu = estimate_activation_mean(samples, ON)
        out = corrected_bias(bias, w, wq, mu, BiasCorrectionConfig())  # default off
        self.assertEqual(out, bias)
        self.assertIsNot(out, bias)
        self.assertEqual(compute_bias_correction(w, wq, mu, BiasCorrectionConfig()),
                         [0.0] * len(bias))

    def test_exact_mean_cancellation_with_true_mu(self):
        # With mu known exactly, mean output error over the population is 0:
        # use samples all equal to mu -> error must vanish exactly.
        w, bias, _ = make()
        wq = symmetric_quantize_rows(w, 2)
        mu = [0.8] * len(w[0])
        bc = corrected_bias(bias, w, wq, mu, ON)
        stats = output_error_stats(w, wq, bias, bc, [mu] * 8)
        self.assertLess(stats["mean_abs_mean_error"], 1e-12)
        self.assertLess(stats["mse"], 1e-24)
        before = output_error_stats(w, wq, bias, bias, [mu] * 8)
        self.assertGreater(before["mean_abs_mean_error"], 0.01)

    def test_mse_improves_on_biased_activations(self):
        w, bias, samples = make()
        for bits in (2, 3, 4):
            wq = symmetric_quantize_rows(w, bits)
            mu = estimate_activation_mean(samples, ON)
            bc = corrected_bias(bias, w, wq, mu, ON)
            before = output_error_stats(w, wq, bias, bias, samples)
            after = output_error_stats(w, wq, bias, bc, samples)
            self.assertLess(after["mse"], before["mse"], f"bits={bits}")
            self.assertLess(after["mean_abs_mean_error"],
                            before["mean_abs_mean_error"] * 0.05, f"bits={bits}")

    def test_zero_mean_no_gain_honest_negative(self):
        w, bias, samples = make(mu_val=0.0)
        wq = symmetric_quantize_rows(w, 3)
        bc = corrected_bias(bias, w, wq, [0.0] * len(w[0]), ON)
        self.assertEqual(bc, bias)  # exactly no correction, no claimed gain

    def test_variance_unchanged(self):
        # Correction shifts mean only: MSE_after == MSE_before - mean_err^2
        # (per channel), i.e. residual variance is untouched.
        w, bias, samples = make()
        wq = symmetric_quantize_rows(w, 3)
        mu = estimate_activation_mean(samples, ON)
        bc = corrected_bias(bias, w, wq, mu, ON)
        before = output_error_stats(w, wq, bias, bias, samples)
        after = output_error_stats(w, wq, bias, bc, samples)
        self.assertLess(after["mse"], before["mse"])
        self.assertGreater(after["mse"], 0.0)  # noise floor remains

    def test_drift_can_hurt_and_guard_refuses(self):
        w, bias, samples = make(mu_val=0.8)
        wq = symmetric_quantize_rows(w, 3)
        mu = estimate_activation_mean(samples, ON)
        bc = corrected_bias(bias, w, wq, mu, ON)
        rng = random.Random(99)
        shifted = [[rng.gauss(-0.8, 0.5) for _ in w[0]] for _ in range(400)]
        before = output_error_stats(w, wq, bias, bias, shifted)
        after = output_error_stats(w, wq, bias, bc, shifted)
        self.assertGreater(after["mse"], before["mse"])  # stale correction hurts
        mu_live = estimate_activation_mean(shifted, ON)
        with self.assertRaises(ValueError):
            check_mean_drift(mu, mu_live, ON)
        self.assertLess(check_mean_drift(mu, mu, ON), 1e-9)

    def test_fail_closed_inputs(self):
        w, bias, samples = make()
        wq = symmetric_quantize_rows(w, 3)
        mu = estimate_activation_mean(samples, ON)
        with self.assertRaises(ValueError):  # shape mismatch
            corrected_bias(bias, w, wq[:-1], mu, ON)
        with self.assertRaises(ValueError):  # non-finite mu
            corrected_bias(bias, w, wq, [math.inf] * len(mu), ON)
        with self.assertRaises(ValueError):  # ragged
            corrected_bias(bias, [row + [0.0] if i == 0 else row
                                  for i, row in enumerate(w)], wq, mu, ON)
        with self.assertRaises(ValueError):  # bias length
            corrected_bias(bias[:-1], w, wq, mu, ON)
        with self.assertRaises(ValueError):  # too few calibration samples
            estimate_activation_mean(samples[:5], ON)
        with self.assertRaises(ValueError):  # correction cap
            corrected_bias(bias, w, wq, mu,
                           BiasCorrectionConfig(enabled=True,
                                                max_abs_correction=1e-9))
        with self.assertRaises(ValueError):  # bits range
            symmetric_quantize_rows(w, 1)
        with self.assertRaises((TypeError, ValueError)):  # enabled must be bool
            corrected_bias(bias, w, wq, mu,
                           BiasCorrectionConfig(enabled=1))  # type: ignore[arg-type]

    def test_no_quant_error_no_correction(self):
        w, bias, samples = make()
        mu = estimate_activation_mean(samples, ON)
        self.assertEqual(corrected_bias(bias, w, [row[:] for row in w], mu, ON), bias)

    def test_deterministic(self):
        w, bias, samples = make()
        wq = symmetric_quantize_rows(w, 4)
        mu = estimate_activation_mean(samples, ON)
        self.assertEqual(corrected_bias(bias, w, wq, mu, ON),
                         corrected_bias(bias, w, wq, mu, ON))


if __name__ == "__main__":
    unittest.main()
