"""Tests for the opt-in E8 lattice quantizer (stdlib unittest)."""
import itertools
import math
import random
import unittest

from hpsi.e8_lattice_quant import (
    E8Error, decode_points2, quantize_e8_groups, verify_entry)

KW = dict(scale=0.5, max_coord=8.0, enabled=True)


def brute_nearest_e8(y):
    """Enumerate E8 points in a box around y; return min squared err."""
    best = None
    ranges = [range(math.floor(v) - 1, math.floor(v) + 3) for v in y]
    for ints in itertools.product(*ranges):
        for shift in (0.0, 0.5):
            p = [c + shift for c in ints]
            if round(sum(p)) % 2 != 0:
                continue
            err = sum((a - b) ** 2 for a, b in zip(p, y))
            if best is None or err < best:
                best = err
    return best


class TestE8(unittest.TestCase):
    def test_nearest_matches_brute_force(self):
        rng = random.Random(84)
        for _ in range(30):
            y = [rng.uniform(-2, 2) for _ in range(8)]
            e = quantize_e8_groups([y], scale=1.0, max_coord=8.0,
                                   enabled=True)
            got = decode_points2(e["points2"], 1.0, enabled=True)[0]
            err = sum((a - b) ** 2 for a, b in zip(got, y))
            self.assertAlmostEqual(err, brute_nearest_e8(y), places=9)

    def test_membership_and_roundtrip(self):
        rng = random.Random(1)
        groups = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(50)]
        e = quantize_e8_groups(groups, **KW)
        for p in e["points2"]:
            self.assertEqual(len({c % 2 for c in p}), 1)
            self.assertEqual(sum(p) % 4, 0)
        dec = decode_points2(e["points2"], KW["scale"], enabled=True)
        mse = sum((a - b) ** 2 for g, d in zip(groups, dec)
                  for a, b in zip(g, d)) / (len(groups) * 8)
        self.assertAlmostEqual(mse, e["mse_e8"], places=12)
        self.assertTrue(verify_entry(e, groups, enabled=True))

    def test_known_points(self):
        # (1,0,...) sum odd: not in E8; nearest E8 point is distance 1
        # away (e.g. origin), so per-dim MSE = 1/8.
        e = quantize_e8_groups([[1.0] + [0.0] * 7], scale=1.0,
                               max_coord=8.0, enabled=True)
        self.assertAlmostEqual(e["mse_e8"], 1 / 8)
        # (2,0,...) is in E8 exactly.
        e = quantize_e8_groups([[2.0] + [0.0] * 7], scale=1.0,
                               max_coord=8.0, enabled=True)
        self.assertEqual(e["points2"][0], [4] + [0] * 7)
        self.assertEqual(e["mse_e8"], 0.0)

    def test_scalar_grid_negative(self):
        # Weights already on the scalar grid with odd parity sum:
        # scalar MSE = 0, E8 MSE > 0 (honest negative, no free lunch).
        e = quantize_e8_groups([[0.5] + [0.0] * 7], **KW)
        self.assertEqual(e["mse_scalar_same_scale"], 0.0)
        self.assertGreater(e["mse_e8"], 0.0)
        self.assertIsNone(e["mse_ratio_e8_over_scalar"])

    def test_gaussian_beats_scalar_same_scale(self):
        rng = random.Random(84)
        groups = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(512)]
        e = quantize_e8_groups(groups, **KW)
        self.assertLess(e["mse_ratio_e8_over_scalar"], 0.95)

    def test_deterministic(self):
        g = [[0.3, -1.2, 0.7, 2.1, -0.4, 0.9, -1.7, 0.1]]
        a = quantize_e8_groups(g, **KW)
        b = quantize_e8_groups(g, **KW)
        self.assertEqual(a, b)

    def test_tamper_rejected(self):
        groups = [[0.1 * i for i in range(8)]]
        e = quantize_e8_groups(groups, **KW)
        for mutate in (
                lambda x: x.update(downloaded_bytes=1),
                lambda x: x.update(shadow=False),
                lambda x: x.update(mse_e8=0.0),
                lambda x: x["points2"][0].__setitem__(0, 999),
                lambda x: x.update(extra=1)):
            import copy
            bad = copy.deepcopy(e)
            mutate(bad)
            with self.assertRaises(E8Error):
                verify_entry(bad, groups, enabled=True)

    def test_decode_rejects_non_e8(self):
        for bad in ([[2] + [0] * 7],          # sum 2, not divisible by 4
                    [[1] + [0] * 7],          # mixed parity
                    [[0] * 7],                # wrong dim
                    [[True] + [0] * 7]):      # bool
            with self.assertRaises(E8Error):
                decode_points2(bad, 1.0, enabled=True)

    def test_fail_closed(self):
        good = [[0.0] * 8]
        cases = [
            lambda: quantize_e8_groups(good, scale=0.5, max_coord=8.0),
            lambda: quantize_e8_groups(good, scale=0.5, max_coord=8.0,
                                       enabled=1),
            lambda: quantize_e8_groups([], **KW),
            lambda: quantize_e8_groups([[0.0] * 7], **KW),
            lambda: quantize_e8_groups([[float("nan")] * 8], **KW),
            lambda: quantize_e8_groups([[True] * 8], **KW),
            lambda: quantize_e8_groups(good, scale=0, max_coord=8.0,
                                       enabled=True),
            lambda: quantize_e8_groups(good, scale=-1, max_coord=8.0,
                                       enabled=True),
            # outlier beyond declared range: refused, not clipped
            lambda: quantize_e8_groups([[100.0] + [0.0] * 7], **KW),
            lambda: quantize_e8_groups([[0.0] * 8] * 4097, **KW),
        ]
        for fn in cases:
            with self.assertRaises(E8Error):
                fn()


if __name__ == "__main__":
    unittest.main()
