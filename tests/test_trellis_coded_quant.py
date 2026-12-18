"""Local tests for the opt-in trellis-coded quantizer (stdlib only)."""

import itertools
import math
import random
import unittest

from hpsi import trellis_coded_quant as tcq

STEP = 0.0625  # range [-4.0, 3.9375]; baseline step 0.125, 6 bits/weight


def truncated_gauss(rng, n, bound=3.9):
    out = []
    while len(out) < n:
        v = rng.gauss(0.0, 1.0)
        if -bound <= v <= bound:
            out.append(v)
    return out


def brute_force_mse(xs, step):
    """Enumerate every branch-bit sequence; exact optimum by exhaustion."""
    best = None
    for bits in itertools.product((0, 1), repeat=len(xs)):
        state, total = 0, 0.0
        for x, b in zip(xs, bits):
            subset = ((state << 1) | b) % 4
            k, err = tcq._nearest_in_subset(x, step, subset)
            total += err
            state = ((state << 1) | b) & 3
        if best is None or total < best:
            best = total
    return best / len(xs)


class TestTrellisCodedQuant(unittest.TestCase):
    def test_viterbi_matches_brute_force(self):
        rng = random.Random(85)
        for _ in range(25):
            xs = truncated_gauss(rng, 8)
            entry = tcq.encode(xs, STEP, enabled=True)
            self.assertAlmostEqual(entry["mse"], brute_force_mse(xs, STEP),
                                   places=12)

    def test_round_trip_decode_reproduces_mse(self):
        rng = random.Random(86)
        xs = truncated_gauss(rng, 512)
        entry = tcq.encode(xs, STEP, enabled=True)
        decoded = tcq.decode(entry["branch_bits"], entry["subset_indices"],
                             STEP, enabled=True)
        mse = sum((x - d) ** 2 for x, d in zip(xs, decoded)) / len(xs)
        self.assertAlmostEqual(mse, entry["mse"], places=12)
        self.assertEqual(entry["total_bits"], 6 * len(xs))
        self.assertEqual(entry["downloaded_bytes"], 0)
        self.assertTrue(entry["shadow"])

    def test_gaussian_beats_equal_rate_scalar(self):
        rng = random.Random(85)
        xs = truncated_gauss(rng, 4096)
        entry = tcq.encode(xs, STEP, enabled=True)
        base = tcq.baseline_equal_rate_mse(xs, STEP, enabled=True)
        self.assertLessEqual(entry["mse"] / base, 0.95)

    def test_honest_negative_baseline_grid_and_fine_codebook(self):
        # Values alternating on the baseline grid (0, 2*step): scalar
        # baseline is exact, the trellis cannot hit both subsets in
        # alternation and is strictly worse.
        xs = [0.0, 2 * STEP] * 64
        entry = tcq.encode(xs, STEP, enabled=True)
        base = tcq.baseline_equal_rate_mse(xs, STEP, enabled=True)
        self.assertEqual(base, 0.0)
        self.assertGreater(entry["mse"], 0.0)
        # The unconstrained fine codebook (7 bits) always wins or ties.
        rng = random.Random(87)
        xs = truncated_gauss(rng, 1024)
        entry = tcq.encode(xs, STEP, enabled=True)
        fine = tcq.unconstrained_fine_mse(xs, STEP, enabled=True)
        self.assertGreaterEqual(entry["mse"], fine)

    def test_determinism(self):
        rng = random.Random(88)
        xs = truncated_gauss(rng, 256)
        a = tcq.encode(xs, STEP, enabled=True)
        b = tcq.encode(list(xs), STEP, enabled=True)
        self.assertEqual(a, b)

    def test_verify_entry_and_tamper(self):
        rng = random.Random(89)
        xs = truncated_gauss(rng, 128)
        entry = tcq.encode(xs, STEP, enabled=True)
        self.assertTrue(tcq.verify_entry(entry, xs, STEP, enabled=True))
        for field, bad in (("mse", entry["mse"] + 1e-9),
                           ("downloaded_bytes", 1),
                           ("shadow", False),
                           ("kind", "other"),
                           ("total_bits", entry["total_bits"] + 1)):
            tampered = dict(entry, **{field: bad})
            with self.assertRaises(tcq.TCQError):
                tcq.verify_entry(tampered, xs, STEP, enabled=True)
        tampered = dict(entry)
        tampered["branch_bits"] = [1 - entry["branch_bits"][0]] + \
            entry["branch_bits"][1:]
        with self.assertRaises(tcq.TCQError):
            tcq.verify_entry(tampered, xs, STEP, enabled=True)

    def test_fail_closed_opt_in(self):
        for bad in (False, None, 1, "yes"):
            with self.assertRaises(tcq.TCQError):
                tcq.encode([0.1], STEP, enabled=bad)
            with self.assertRaises(tcq.TCQError):
                tcq.decode([0], [16], STEP, enabled=bad)
            with self.assertRaises(tcq.TCQError):
                tcq.baseline_equal_rate_mse([0.1], STEP, enabled=bad)

    def test_fail_closed_values_and_step(self):
        for bad_values in ([], [float("nan")], [float("inf")], [True],
                           ["0.1"], [4.5], [-4.5], [0.0] * (tcq.MAX_LEN + 1),
                           "not-a-list"):
            with self.assertRaises(tcq.TCQError):
                tcq.encode(bad_values, STEP, enabled=True)
        for bad_step in (0.0, -STEP, float("nan"), float("inf"), True, 2.0):
            with self.assertRaises(tcq.TCQError):
                tcq.encode([0.1], bad_step, enabled=True)

    def test_fail_closed_decode(self):
        for bits, idx in (([2], [16]), ([True], [16]), ([0], [32]),
                          ([0], [-1]), ([0], [True]), ([0, 1], [16]),
                          ([], [])):
            with self.assertRaises(tcq.TCQError):
                tcq.decode(bits, idx, STEP, enabled=True)


if __name__ == "__main__":
    unittest.main()
