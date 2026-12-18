"""Tests for opt-in exact speculative-decoding verification (night13).

Synthetic distributions only; downloaded_bytes=0, no weights.
"""

import unittest

import numpy as np

from hpsi.qwen_speculative import (
    acceptance_probability,
    expected_tokens_per_round,
    verify_greedy,
    verify_sampled,
)


class TestGreedy(unittest.TestCase):
    def test_all_accepted_plus_bonus(self):
        r = verify_greedy([3, 1, 4], [3, 1, 4, 2], vocab_size=8)
        self.assertEqual(r.tokens, (3, 1, 4, 2))
        self.assertEqual((r.accepted, r.rejected), (3, False))
        self.assertEqual((r.target_forwards, r.draft_forwards), (1, 3))

    def test_reject_midway_replaces_and_stops(self):
        r = verify_greedy([3, 1, 4], [3, 7, 4, 2], vocab_size=8)
        self.assertEqual(r.tokens, (3, 7))
        self.assertEqual((r.accepted, r.rejected), (1, True))

    def test_reject_first_emits_target_argmax(self):
        r = verify_greedy([3], [5, 5], vocab_size=8)
        self.assertEqual(r.tokens, (5,))
        self.assertEqual(r.accepted, 0)


class TestSampled(unittest.TestCase):
    def test_identical_distributions_always_accept_all(self):
        rng = np.random.default_rng(0)
        row = [0.1, 0.2, 0.3, 0.4]
        for _ in range(50):
            draft = [int(rng.choice(4, p=row)) for _ in range(3)]
            r = verify_sampled(draft, [row] * 3, [row] * 4, rng)
            self.assertEqual(r.accepted, 3)
            self.assertFalse(r.rejected)
            self.assertEqual(r.tokens[:3], tuple(draft))
            self.assertEqual(len(r.tokens), 4)

    def test_disjoint_distributions_always_reject_first(self):
        rng = np.random.default_rng(1)
        q = [[1.0, 0.0, 0.0, 0.0]]
        p = [[0.0, 0.5, 0.5, 0.0], [0.25] * 4]
        for _ in range(50):
            r = verify_sampled([0], q, p, rng)
            self.assertEqual((r.accepted, r.rejected), (0, True))
            self.assertIn(r.tokens[0], (1, 2))  # residual == p exactly

    def test_first_token_distribution_matches_target(self):
        # Exactness claim: emitted first token ~ p0 regardless of q.
        rng = np.random.default_rng(42)
        p0 = np.array([0.4, 0.3, 0.2, 0.1])
        q0 = np.array([0.1, 0.2, 0.3, 0.4])  # draft is "wrong" on purpose
        n = 40000
        counts = np.zeros(4)
        for _ in range(n):
            draft = [int(rng.choice(4, p=q0))]
            r = verify_sampled(draft, [q0], [p0, p0], rng)
            counts[r.tokens[0]] += 1
        np.testing.assert_allclose(counts / n, p0, atol=0.012)

    def test_deterministic_under_seed(self):
        def run():
            rng = np.random.default_rng(7)
            q = [[0.5, 0.5, 0.0, 0.0]] * 2
            p = [[0.25] * 4] * 3
            return [verify_sampled([0, 1], q, p, rng).tokens for _ in range(20)]

        self.assertEqual(run(), run())


class TestHelpers(unittest.TestCase):
    def test_acceptance_probability(self):
        self.assertAlmostEqual(
            acceptance_probability([0.5, 0.5], [0.25, 0.75]), 0.75
        )
        self.assertAlmostEqual(acceptance_probability([0.3, 0.7], [0.3, 0.7]), 1.0)
        self.assertAlmostEqual(acceptance_probability([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_expected_tokens(self):
        self.assertEqual(expected_tokens_per_round(0.0, 4), 1.0)
        self.assertEqual(expected_tokens_per_round(1.0, 4), 5.0)
        self.assertAlmostEqual(expected_tokens_per_round(0.5, 3), 1.875)
        self.assertAlmostEqual(expected_tokens_per_round(0.9, 4), 4.0951, places=4)


class TestFailClosed(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)
        self.q = [[0.5, 0.5]]
        self.p = [[0.5, 0.5], [0.5, 0.5]]

    def test_truncated_row_rejected(self):
        with self.assertRaises(ValueError):  # top-1 row, sums to 0.5
            verify_sampled([0], [[0.5, 0.0]], self.p, self.rng)

    def test_negative_nan_and_shape(self):
        with self.assertRaises(ValueError):
            verify_sampled([0], [[1.5, -0.5]], self.p, self.rng)
        with self.assertRaises(ValueError):
            verify_sampled([0], [[np.nan, 1.0]], self.p, self.rng)
        with self.assertRaises(ValueError):  # target needs k+1 rows
            verify_sampled([0], self.q, [[0.5, 0.5]], self.rng)
        with self.assertRaises(ValueError):  # vocab mismatch
            verify_sampled([0], self.q, [[0.5, 0.25, 0.25]] * 2, self.rng)

    def test_inconsistent_draft_and_bad_tokens(self):
        with self.assertRaises(ValueError):  # q(1) == 0 but draft says 1
            verify_sampled([1], [[1.0, 0.0]], self.p, self.rng)
        with self.assertRaises(ValueError):
            verify_sampled([2], self.q, self.p, self.rng)
        with self.assertRaises(TypeError):
            verify_sampled([True], self.q, self.p, self.rng)
        with self.assertRaises(ValueError):
            verify_sampled([], [], [[0.5, 0.5]], self.rng)

    def test_rng_must_be_explicit_generator(self):
        with self.assertRaises(TypeError):
            verify_sampled([0], self.q, self.p, rng=None)

    def test_greedy_and_helper_validation(self):
        with self.assertRaises(ValueError):
            verify_greedy([0], [0], vocab_size=2)  # needs k+1
        with self.assertRaises(ValueError):
            verify_greedy([0], [0, 2], vocab_size=2)
        with self.assertRaises(ValueError):
            expected_tokens_per_round(1.5, 4)
        with self.assertRaises(ValueError):
            expected_tokens_per_round(0.5, 0)


if __name__ == "__main__":
    unittest.main()
