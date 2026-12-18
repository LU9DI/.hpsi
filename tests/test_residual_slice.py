import math
import random
import unittest

from hpsi.residual_slice import (
    ResidualSliceError,
    assert_eval_energy,
    plan_residual_slice,
    project,
    reconstruct,
    retained_energy_on,
    storage_bytes,
)


def planted(hidden=32, tokens=256, rho=0.8, seed=7):
    """Activations with a planted decaying spectrum in a random basis."""
    rng = random.Random(seed)
    basis = []
    for _ in range(hidden):
        vec = [rng.gauss(0, 1) for _ in range(hidden)]
        for b in basis:
            d = sum(vec[k] * b[k] for k in range(hidden))
            vec = [vec[k] - d * b[k] for k in range(hidden)]
        norm = math.sqrt(sum(v * v for v in vec))
        basis.append([v / norm for v in vec])
    rows = []
    for _ in range(tokens):
        coeffs = [rng.gauss(0, math.sqrt(rho**i)) for i in range(hidden)]
        rows.append(
            [sum(coeffs[i] * basis[i][k] for i in range(hidden)) for k in range(hidden)]
        )
    return rows, basis


class TestResidualSlice(unittest.TestCase):
    def test_opt_in_strict(self):
        rows, _ = planted()
        for bad in (False, 1, "yes", None):
            with self.assertRaises(ResidualSliceError):
                plan_residual_slice(rows, 0.99, enabled=bad)

    def test_smallest_dim_and_certificate(self):
        rows, _ = planted()
        plan = plan_residual_slice(rows, 0.99, enabled=True)
        self.assertLess(plan.dim, plan.hidden)
        self.assertGreaterEqual(plan.retained_energy, 0.99)
        # Minimality: dropping the last kept component breaks the target.
        eig_total = sum(plan.eigenvalues)
        kept = sum(plan.eigenvalues[: plan.dim]) / eig_total
        dropped = sum(plan.eigenvalues[: plan.dim - 1]) / eig_total
        self.assertGreaterEqual(kept, 0.99)
        self.assertLess(dropped, 0.99)
        # Frobenius certificate identity: err^2 == 1 - retained.
        self.assertAlmostEqual(
            plan.rel_frobenius_error**2, 1.0 - plan.retained_energy, places=9
        )

    def test_components_orthonormal(self):
        rows, _ = planted()
        plan = plan_residual_slice(rows, 0.95, enabled=True)
        for i, a in enumerate(plan.components):
            self.assertAlmostEqual(sum(v * v for v in a), 1.0, places=9)
            for b in plan.components[i + 1 :]:
                self.assertAlmostEqual(sum(x * y for x, y in zip(a, b)), 0.0, places=9)

    def test_exact_when_full_dim(self):
        rows, _ = planted()
        plan = plan_residual_slice(rows, 1.0, enabled=True)
        self.assertEqual(plan.dim, plan.hidden)
        self.assertAlmostEqual(plan.retained_energy, 1.0, places=9)
        x = rows[0]
        back = reconstruct(plan, project(plan, x, enabled=True), enabled=True)
        for a, b in zip(x, back):
            self.assertAlmostEqual(a, b, places=9)

    def test_max_dim_unreachable_refused(self):
        rows, _ = planted()
        with self.assertRaises(ResidualSliceError):
            plan_residual_slice(rows, 0.999, max_dim=2, enabled=True)

    def test_isotropic_needs_almost_everything(self):
        rows, _ = planted(rho=1.0, seed=11)
        plan = plan_residual_slice(rows, 0.99, enabled=True)
        self.assertGreaterEqual(plan.dim, int(0.8 * plan.hidden))

    def test_shift_guard_refuses_disjoint_subspace(self):
        rows, basis = planted()
        plan = plan_residual_slice(rows, 0.99, enabled=True)
        # Eval energy planted entirely in the discarded tail directions.
        rng = random.Random(3)
        tail = basis[plan.dim + 2 :]
        eval_rows = []
        for _ in range(64):
            coeffs = [rng.gauss(0, 1) for _ in tail]
            eval_rows.append(
                [sum(coeffs[i] * tail[i][k] for i in range(len(tail))) for k in range(32)]
            )
        self.assertLess(retained_energy_on(plan, eval_rows, enabled=True), 0.2)
        with self.assertRaises(ResidualSliceError):
            assert_eval_energy(plan, eval_rows, 0.9, enabled=True)
        # Same-distribution eval passes the guard.
        self.assertGreaterEqual(
            assert_eval_energy(plan, rows, 0.98, enabled=True), 0.98
        )

    def test_rms_deviation_certificate_bounds_reconstruction(self):
        rows, _ = planted()
        plan = plan_residual_slice(rows, 0.99, enabled=True)
        for x in rows[:20]:
            back = reconstruct(plan, project(plan, x, enabled=True), enabled=True)
            rms = lambda v: math.sqrt(sum(t * t for t in v) / len(v))
            dev = abs(rms(x) - rms(back)) / rms(x)
            self.assertLessEqual(dev, plan.max_token_rms_rel_deviation + 1e-12)

    def test_storage_accounting_charges_basis(self):
        out = storage_bytes(
            hidden=1024, dim=512, linear_params_per_dim=10000,
            fixed_params=5000, bytes_per_param=2, enabled=True,
        )
        self.assertEqual(out["before_bytes"], (10000 * 1024 + 5000) * 2)
        self.assertEqual(out["basis_bytes"], 1024 * 512 * 2)
        self.assertEqual(
            out["after_bytes"], (10000 * 512 + 5000 + 1024 * 512) * 2
        )
        self.assertLess(out["ratio"], 1.0)
        with self.assertRaises(ResidualSliceError):
            storage_bytes(hidden=8, dim=9, linear_params_per_dim=1, enabled=True)
        with self.assertRaises(ResidualSliceError):
            storage_bytes(hidden=8, dim=4, linear_params_per_dim=1)  # no opt-in

    def test_invalid_inputs_refused(self):
        rows, _ = planted()
        bad_calls = [
            lambda: plan_residual_slice(rows, 0.0, enabled=True),
            lambda: plan_residual_slice(rows, 1.5, enabled=True),
            lambda: plan_residual_slice(rows, True, enabled=True),
            lambda: plan_residual_slice([[0.0] * 8] * 4, 0.9, enabled=True),  # zero energy
            lambda: plan_residual_slice([[1.0, float("nan")]] * 4, 0.9, enabled=True),
            lambda: plan_residual_slice([[1.0, True]] * 4, 0.9, enabled=True),
            lambda: plan_residual_slice([[1.0, 2.0], [1.0]], 0.9, enabled=True),
            lambda: plan_residual_slice(rows, 0.9, max_dim=0, enabled=True),
            lambda: plan_residual_slice(rows, 0.9, max_dim=True, enabled=True),
        ]
        for call in bad_calls:
            with self.assertRaises(ResidualSliceError):
                call()

    def test_project_reconstruct_validation(self):
        rows, _ = planted()
        plan = plan_residual_slice(rows, 0.9, enabled=True)
        with self.assertRaises(ResidualSliceError):
            project(plan, [0.0] * (plan.hidden - 1), enabled=True)
        with self.assertRaises(ResidualSliceError):
            reconstruct(plan, [0.0] * (plan.dim + 1), enabled=True)
        with self.assertRaises(ResidualSliceError):
            project(plan, rows[0])  # no opt-in

    def test_deterministic(self):
        rows, _ = planted()
        a = plan_residual_slice(rows, 0.99, enabled=True)
        b = plan_residual_slice(rows, 0.99, enabled=True)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
