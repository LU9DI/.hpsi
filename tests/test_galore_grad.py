import copy
import math
import random
import unittest

from hpsi.galore_grad import (
    GaLoreError, adam_state_bytes, back_project, capture_ratio,
    compute_projector, project_gradient, projector_from_entry,
    projector_to_entry,
)


def rand_mat(rng, m, n, scale=1.0):
    return [[rng.gauss(0, scale) for _ in range(n)] for _ in range(m)]


def low_rank(rng, m, n, r, scale=1.0):
    a, b = rand_mat(rng, m, r, scale), rand_mat(rng, r, n, scale)
    return [[sum(a[i][k] * b[k][j] for k in range(r)) for j in range(n)]
            for i in range(m)]


class TestGaLore(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(78)
        self.g = low_rank(self.rng, 32, 48, 4)

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(GaLoreError):
                compute_projector(self.g, 8, enabled=bad)

    def test_projector_orthonormal(self):
        p, _ = compute_projector(self.g, 8, enabled=True)
        self.assertEqual((len(p), len(p[0])), (48, 8))
        for i in range(8):
            for j in range(8):
                dot = sum(p[k][i] * p[k][j] for k in range(48))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=9)

    def test_exact_when_rank_covers_gradient(self):
        p, capture = compute_projector(self.g, 8, enabled=True)  # true rank 4
        self.assertAlmostEqual(capture, 1.0, places=9)
        back = back_project(project_gradient(self.g, p, enabled=True), p, enabled=True)
        err = max(abs(back[i][j] - self.g[i][j]) for i in range(32) for j in range(48))
        self.assertLess(err, 1e-9)

    def test_capture_matches_oracle(self):
        g = rand_mat(self.rng, 24, 40)
        p, capture = compute_projector(g, 6, enabled=True)
        self.assertAlmostEqual(capture, capture_ratio(g, p, enabled=True), places=9)
        self.assertTrue(0.0 < capture < 1.0)

    def test_zero_gradient(self):
        p, capture = compute_projector([[0.0] * 16 for _ in range(16)], 4, enabled=True)
        self.assertEqual(capture, 0.0)
        self.assertEqual(capture_ratio([[0.0] * 16 for _ in range(16)], p, enabled=True), 0.0)

    def test_stale_projector_captures_nothing(self):
        # Gradient living entirely in coordinates 0..7; new gradient in 8..15.
        g_old = [[self.rng.gauss(0, 1) if j < 8 else 0.0 for j in range(16)]
                 for _ in range(16)]
        g_new = [[self.rng.gauss(0, 1) if j >= 8 else 0.0 for j in range(16)]
                 for _ in range(16)]
        p, _ = compute_projector(g_old, 4, enabled=True)
        self.assertLess(capture_ratio(g_new, p, enabled=True), 1e-9)

    def test_bytes_formula(self):
        out = adam_state_bytes(3584, 3584, 128, enabled=True)
        self.assertEqual(out["full_bytes"], 2 * 3584 * 3584 * 4)
        self.assertEqual(out["projected_bytes"], 2 * 3584 * 128 * 4 + 3584 * 128 * 2)
        self.assertGreater(out["ratio"], 20.0)
        self.assertEqual(out["downloaded_bytes"], 0)

    def test_entry_roundtrip(self):
        p, _ = compute_projector(self.g, 8, enabled=True)
        entry = projector_to_entry(p, enabled=True)
        self.assertEqual(projector_from_entry(entry, enabled=True), p)

    def test_fail_closed_gradient(self):
        for bad in ([[1.0, float("nan")]] * 4, [[1.0, True]] * 4,
                    [[1.0, 2.0], [1.0]], [], [[float("inf")] * 4] * 4):
            with self.assertRaises(GaLoreError):
                compute_projector(bad, 2, enabled=True)

    def test_fail_closed_rank(self):
        for bad in (0, -1, 32, 100, 2.5, True, "8"):
            with self.assertRaises(GaLoreError):
                compute_projector(self.g, bad, enabled=True)

    def test_fail_closed_projector_and_shapes(self):
        p, _ = compute_projector(self.g, 8, enabled=True)
        scaled = [[2.0 * v for v in row] for row in p]  # not orthonormal
        with self.assertRaises(GaLoreError):
            project_gradient(self.g, scaled, enabled=True)
        with self.assertRaises(GaLoreError):  # cols mismatch
            project_gradient(rand_mat(self.rng, 4, 10), p, enabled=True)
        with self.assertRaises(GaLoreError):  # update width != rank
            back_project(rand_mat(self.rng, 32, 7), p, enabled=True)

    def test_fail_closed_entry(self):
        p, _ = compute_projector(self.g, 8, enabled=True)
        entry = projector_to_entry(p, enabled=True)
        for mutate in (
            lambda e: e.update(extra=1),
            lambda e: e.pop("rank"),
            lambda e: e.update(kind="other"),
            lambda e: e.update(n=999),
            lambda e: e.update(downloaded_bytes=5),
            lambda e: e["p"].__setitem__(0, [9.0] * 8),
        ):
            bad = copy.deepcopy(entry)
            mutate(bad)
            with self.assertRaises(GaLoreError):
                projector_from_entry(bad, enabled=True)

    def test_deterministic(self):
        p1, c1 = compute_projector(self.g, 8, enabled=True)
        p2, c2 = compute_projector(self.g, 8, enabled=True)
        self.assertEqual(p1, p2)
        self.assertEqual(c1, c2)

    def test_dim_cap(self):
        with self.assertRaises(GaLoreError):
            compute_projector([[0.0] * 4 for _ in range(300)], 2, enabled=True)


if __name__ == "__main__":
    unittest.main()
