import math
import random
import unittest

from hpsi.certified_layer_skip import (
    LayerSkipError, LayerSpec, plan_skip)


def make_stack(rng, n_layers, dim, scales):
    """Linear residual layers delta(h)=A h with Frobenius-certified bounds."""
    mats, specs = [], []
    for l in range(n_layers):
        s = scales[l]
        a_mat = [[rng.gauss(0, s / math.sqrt(dim)) for _ in range(dim)]
                 for _ in range(dim)]
        frob = math.sqrt(sum(v * v for row in a_mat for v in row))
        mats.append(a_mat)
        specs.append(LayerSpec(f"L{l}", frob, 0.0, 1.0 + frob, 1000 + l))
    head = [[rng.gauss(0, 1 / math.sqrt(dim)) for _ in range(dim)]
            for _ in range(16)]
    r = max(math.sqrt(sum(v * v for v in row)) for row in head)
    return mats, specs, head, r


def forward(mats, head, h, skipped=frozenset()):
    for l, a_mat in enumerate(mats):
        if l in skipped:
            continue
        h = [h[i] + sum(a_mat[i][j] * h[j] for j in range(len(h)))
             for i in range(len(h))]
    return [sum(row[j] * h[j] for j in range(len(h))) for row in head]


class TestCertifiedLayerSkip(unittest.TestCase):
    def test_opt_in_strict(self):
        spec = [LayerSpec("a", 0.0, 0.0, 1.0, 10)]
        for bad in (False, 1, "yes", None):
            with self.assertRaises(LayerSkipError):
                plan_skip(spec, 1.0, 1.0, 0.1, enabled=bad)

    def test_identity_layer_zero_cost_always_skipped(self):
        layers = [LayerSpec("id", 0.0, 0.0, 1.0, 500),
                  LayerSpec("big", 2.0, 0.0, 3.0, 500)]
        cert = plan_skip(layers, 1.0, 1.0, 1e-9, enabled=True)
        self.assertEqual(cert.skipped, (0,))
        self.assertEqual(cert.logit_bound, 0.0)
        self.assertTrue(cert.certifies(0.0) is False)  # margin 0: tie, no proof
        self.assertTrue(cert.certifies(1e-12))
        self.assertEqual(cert.bytes_saved, 500)
        self.assertEqual(cert.dense_materialized, 0)

    def test_strong_layers_none_skipped(self):
        layers = [LayerSpec(f"L{i}", 1.0, 0.1, 2.0, 100) for i in range(8)]
        cert = plan_skip(layers, 5.0, 2.0, 0.01, enabled=True)
        self.assertEqual(cert.skipped, ())
        self.assertEqual(cert.logit_bound, 0.0)

    def test_bound_holds_and_argmax_certified_vs_oracle(self):
        rng = random.Random(41)
        certified = checked = 0
        for trial in range(60):
            dim, n = 24, 10
            scales = [rng.choice([0.001, 0.01, 0.05, 0.3]) for _ in range(n)]
            mats, specs, head, r = make_stack(rng, n, dim, scales)
            h = [rng.gauss(0, 1) for _ in range(dim)]
            h_norm = math.sqrt(sum(v * v for v in h))
            cert = plan_skip(specs, h_norm, r, 0.05, enabled=True)
            full = forward(mats, head, h)
            skipped_logits = forward(mats, head, h, set(cert.skipped))
            actual = max(abs(a - b) for a, b in zip(full, skipped_logits))
            self.assertLessEqual(actual, cert.logit_bound + 1e-9)
            self.assertLessEqual(cert.logit_bound, 0.05)
            top = sorted(skipped_logits, reverse=True)
            margin = top[0] - top[1]
            if cert.certifies(margin):
                certified += 1
                self.assertEqual(
                    max(range(len(full)), key=lambda i: full[i]),
                    max(range(len(full)), key=lambda i: skipped_logits[i]))
            checked += 1
        self.assertEqual(checked, 60)
        self.assertGreater(certified, 0)

    def test_greedy_prefers_bytes_per_cost(self):
        # Same cost, different bytes: only one fits, the bigger must win.
        layers = [LayerSpec("small", 0.01, 0.0, 1.01, 100),
                  LayerSpec("huge", 0.01, 0.0, 1.01, 10_000)]
        # standalone cost each ~= 0.01*1*1.01... pick epsilon between
        # one-skip and two-skip exact bounds
        one = plan_skip(layers, 1.0, 1.0, 0.015, enabled=True)
        self.assertEqual(one.skipped, (1,))

    def test_deterministic(self):
        rng = random.Random(7)
        _, specs, _, r = make_stack(rng, 12, 16, [0.02] * 12)
        a = plan_skip(specs, 3.0, r, 0.1, enabled=True)
        b = plan_skip(specs, 3.0, r, 0.1, enabled=True)
        self.assertEqual(a, b)

    def test_invalid_inputs_fail_closed(self):
        good = [LayerSpec("a", 0.1, 0.0, 1.1, 10)]
        cases = [
            ([], 1.0, 1.0, 0.1),
            (good, -1.0, 1.0, 0.1),
            (good, float("nan"), 1.0, 0.1),
            (good, 1.0, 0.0, 0.1),
            (good, 1.0, 1.0, 0.0),
            (good, 1.0, 1.0, -0.1),
            (good, True, 1.0, 0.1),
            (["not-a-spec"], 1.0, 1.0, 0.1),
            ([LayerSpec("a", 0.1, 0.0, 1.1, 10),
              LayerSpec("a", 0.1, 0.0, 1.1, 10)], 1.0, 1.0, 0.1),
        ]
        for layers, hn, r, eps in cases:
            with self.assertRaises(LayerSkipError):
                plan_skip(layers, hn, r, eps, enabled=True)

    def test_invalid_layer_spec(self):
        for args in [("", 0.0, 0.0, 1.0, 10), ("a", -0.1, 0.0, 1.0, 10),
                     ("a", 0.0, float("inf"), 1.0, 10),
                     ("a", 0.0, 0.0, -1.0, 10), ("a", 0.0, 0.0, 1.0, 0),
                     ("a", 0.0, 0.0, 1.0, True), ("a", True, 0.0, 1.0, 10)]:
            with self.assertRaises(LayerSkipError):
                LayerSpec(*args)

    def test_certifies_rejects_bad_margin(self):
        cert = plan_skip([LayerSpec("a", 0.0, 0.0, 1.0, 10)],
                         1.0, 1.0, 0.1, enabled=True)
        for bad in (-1.0, float("nan"), True, "x"):
            with self.assertRaises(LayerSkipError):
                cert.certifies(bad)

    def test_bound_overflow_fail_closed(self):
        layers = [LayerSpec(f"L{i}", 10.0, 10.0, 11.0, 10)
                  for i in range(400)]
        with self.assertRaises(LayerSkipError):
            plan_skip(layers, 1.0, 1.0, 0.1, enabled=True)


if __name__ == "__main__":
    unittest.main()
