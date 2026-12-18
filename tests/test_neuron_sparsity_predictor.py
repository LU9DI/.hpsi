import math
import random
import unittest

from hpsi.neuron_sparsity_predictor import (
    FetchPlan,
    NeuronPredictorError,
    NeuronSparsityPredictor,
)


def make_mlp(hidden=32, neurons=64, seed=5):
    rng = random.Random(seed)
    gate = [[rng.gauss(0, 1 / math.sqrt(hidden)) for _ in range(hidden)]
            for _ in range(neurons)]
    up = [[rng.gauss(0, 1 / math.sqrt(hidden)) for _ in range(hidden)]
          for _ in range(neurons)]
    return gate, up


def dense_act(x, gate, up):
    out = []
    for grow, urow in zip(gate, up):
        g = sum(a * b for a, b in zip(grow, x))
        u = sum(a * b for a, b in zip(urow, x))
        out.append(g / (1 + math.exp(-g)) * u)
    return out


def clustered_xs(n, hidden=32, seed=11):
    """x from a low-dim latent manifold (planted structure)."""
    # Structure (mix/centers) is FIXED across calls; only the samples
    # vary with `seed`, so calibration and held-out xs share one
    # distribution (an earlier version regenerated the structure per
    # seed and silently made held-out data unrelated).
    struct = random.Random(20261218)
    rng = random.Random(seed)
    latent = 6
    mix = [[struct.gauss(0, 1 / math.sqrt(latent)) for _ in range(latent)]
           for _ in range(hidden)]
    centers = [[struct.gauss(0, 1.5) for _ in range(latent)] for _ in range(6)]
    xs = []
    for _ in range(n):
        c = rng.choice(centers)
        z = [c[i] + rng.gauss(0, 0.5) for i in range(latent)]
        xs.append([sum(mix[h][i] * z[i] for i in range(latent))
                   + rng.gauss(0, 0.05) for h in range(hidden)])
    return xs


class TestOptInAndValidation(unittest.TestCase):
    def test_requires_exact_true(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(NeuronPredictorError):
                NeuronSparsityPredictor(8, 16, enabled=bad)

    def test_bad_dims(self):
        for args in ((0, 16), (8, -1), (8, 16, 0), (8, 16, 65), (True, 16)):
            with self.assertRaises(NeuronPredictorError):
                NeuronSparsityPredictor(*args, enabled=True)

    def test_unfitted_plan_raises(self):
        p = NeuronSparsityPredictor(8, 16, enabled=True)
        with self.assertRaises(NeuronPredictorError):
            p.plan([0.0] * 8, 4)

    def test_fit_rejects_bad_data_and_keeps_old_head(self):
        gate, up = make_mlp(16, 32)
        xs = clustered_xs(40, hidden=16)
        acts = [dense_act(x, gate, up) for x in xs]
        p = NeuronSparsityPredictor(16, 32, rank=8, enabled=True)
        p.fit(xs, acts)
        before = p.predict_scores(xs[0])
        bad = [row[:] for row in acts]
        bad[3][0] = float("nan")
        with self.assertRaises(NeuronPredictorError):
            p.fit(xs, bad)
        self.assertEqual(before, p.predict_scores(xs[0]))  # untouched
        with self.assertRaises(NeuronPredictorError):
            p.fit(xs, acts[:-1])
        with self.assertRaises(NeuronPredictorError):
            p.fit([], [])
        with self.assertRaises(NeuronPredictorError):
            p.fit(xs, acts, ridge=0)
        with self.assertRaises(NeuronPredictorError):
            p.fit([[True] * 16], [[0.0] * 32])


class TestPlanAndApply(unittest.TestCase):
    def setUp(self):
        self.hidden, self.neurons = 32, 64
        self.gate, self.up = make_mlp(self.hidden, self.neurons)
        xs = clustered_xs(200, hidden=self.hidden)
        acts = [dense_act(x, self.gate, self.up) for x in xs]
        self.pred = NeuronSparsityPredictor(
            self.hidden, self.neurons, rank=12, enabled=True)
        self.pred.fit(xs, acts)
        self.x = clustered_xs(1, hidden=self.hidden, seed=99)[0]
        self.dense = dense_act(self.x, self.gate, self.up)

    def test_plan_deterministic_topk(self):
        p1 = self.pred.plan(self.x, 10)
        p2 = self.pred.plan(self.x, 10)
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1.neurons), 10)
        self.assertFalse(p1.dense_fallback)
        scores = self.pred.predict_scores(self.x)
        worst_in = min(scores[i] for i in p1.neurons)
        best_out = max(scores[i] for i in range(self.neurons)
                       if i not in p1.neurons)
        self.assertGreaterEqual(worst_in, best_out)

    def test_dense_fallback_above_cap(self):
        plan = self.pred.plan(self.x, 40, max_fetch_ratio=0.5)  # 40/64 > .5
        self.assertTrue(plan.dense_fallback)
        self.assertEqual(plan.neurons, tuple(range(self.neurons)))
        self.assertEqual(plan.requested_k, 40)
        self.assertEqual(self.pred.stats["dense_fallbacks"], 1)

    def test_plan_rejects_bad_k_and_x(self):
        for k in (0, -1, 65, 2.5, True):
            with self.assertRaises(NeuronPredictorError):
                self.pred.plan(self.x, k)
        with self.assertRaises(NeuronPredictorError):
            self.pred.plan([float("inf")] * self.hidden, 4)
        with self.assertRaises(NeuronPredictorError):
            self.pred.plan(self.x, 4, max_fetch_ratio=0)

    def test_apply_exact_on_fetched_zero_elsewhere(self):
        plan = self.pred.plan(self.x, 12)
        gate_rows = {i: self.gate[i] for i in plan.neurons}
        up_rows = {i: self.up[i] for i in plan.neurons}
        out = self.pred.apply_sparse(self.x, plan, gate_rows, up_rows)
        for i in range(self.neurons):
            if i in plan.neurons:
                self.assertAlmostEqual(out[i], self.dense[i], places=9)
            else:
                self.assertEqual(out[i], 0.0)

    def test_apply_dense_plan_equals_dense(self):
        plan = self.pred.plan(self.x, self.neurons, max_fetch_ratio=1.0)
        out = self.pred.apply_sparse(
            self.x, plan,
            {i: self.gate[i] for i in plan.neurons},
            {i: self.up[i] for i in plan.neurons})
        for a, b in zip(out, self.dense):
            self.assertAlmostEqual(a, b, places=9)

    def test_apply_rejects_coverage_mismatch(self):
        plan = self.pred.plan(self.x, 8)
        good_g = {i: self.gate[i] for i in plan.neurons}
        good_u = {i: self.up[i] for i in plan.neurons}
        missing = dict(good_g); missing.pop(plan.neurons[0])
        extra = dict(good_g); extra[999] = [0.0] * self.hidden
        ragged = dict(good_g); ragged[plan.neurons[0]] = [0.0] * 3
        for bad in (missing, extra, ragged):
            with self.assertRaises(NeuronPredictorError):
                self.pred.apply_sparse(self.x, plan, bad, good_u)
        with self.assertRaises(NeuronPredictorError):
            self.pred.apply_sparse(self.x, "not-a-plan", good_g, good_u)

    def test_predictor_beats_static_on_clustered(self):
        # Held-out energy capture at k~10% vs static-frequency top-k,
        # at a scale where the planted low-dim structure is learnable.
        hidden, neurons = 64, 256
        gate, up = make_mlp(hidden, neurons, seed=7)
        cal_xs = clustered_xs(300, hidden=hidden)
        cal_acts = [dense_act(x, gate, up) for x in cal_xs]
        pred = NeuronSparsityPredictor(hidden, neurons, rank=16, enabled=True)
        pred.fit(cal_xs, cal_acts)
        static_order = sorted(
            range(neurons),
            key=lambda n: -sum(abs(a[n]) for a in cal_acts))
        test_xs = clustered_xs(40, hidden=hidden, seed=123)
        k = 25
        pred_e = static_e = 0.0
        for x in test_xs:
            a = dense_act(x, gate, up)
            total = sum(abs(v) for v in a)
            plan = pred.plan(x, k)
            pred_e += sum(abs(a[i]) for i in plan.neurons) / total
            static_e += sum(abs(a[i]) for i in static_order[:k]) / total
        self.assertGreater(pred_e / len(test_xs), static_e / len(test_xs) + 0.05)

    def test_memory_plan_arithmetic(self):
        # Qwen2.5-7B-shaped arithmetic only (hidden 3584, intermediate
        # 11008): formula check, no model involved.
        p = NeuronSparsityPredictor(3584, 11008, rank=24, enabled=True)
        m = p.memory_plan(1101)  # ~10%
        self.assertEqual(m["dense_gate_up_bytes"], 2 * 11008 * 3584 * 2)
        self.assertEqual(m["fetched_gate_up_bytes"], 2 * 1101 * 3584 * 2)
        self.assertEqual(m["predictor_head_bytes"], 49 * 11008 * 2)
        self.assertEqual(m["projection_stored_bytes"], 0)
        self.assertEqual(m["dense_materialized"], 0)
        with self.assertRaises(NeuronPredictorError):
            p.memory_plan(0)


if __name__ == "__main__":
    unittest.main()
