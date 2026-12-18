import math
import random
import unittest
from dataclasses import replace

from hpsi.hessian_quant import HessianQuantError, HessianQuantizer


def correlated(rng, samples, cols, rho=0.8):
    out = []
    for _ in range(samples):
        z0 = rng.gauss(0, 1)
        out.append([math.sqrt(rho) * z0 + math.sqrt(1 - rho) * rng.gauss(0, 1)
                    for _ in range(cols)])
    return out


class HessianQuantTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(7)
        self.rows, self.cols = 16, 64
        self.w = [[rng.gauss(0, 0.05) for _ in range(self.cols)]
                  for _ in range(self.rows)]
        self.calib = correlated(rng, 256, self.cols)
        self.q = HessianQuantizer(enabled=True, bits=4, group_size=32)

    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(HessianQuantError):
                HessianQuantizer(enabled=bad)

    def test_config_invalid(self):
        for kwargs in ({"bits": 1}, {"bits": 9}, {"bits": True},
                       {"group_size": 4}, {"group_size": 1024},
                       {"damp_ratio": 0.0}, {"damp_ratio": 2.0},
                       {"damp_ratio": float("nan")}):
            with self.assertRaises(HessianQuantError):
                HessianQuantizer(enabled=True, **kwargs)

    def test_gptq_beats_rtn_on_calibration_objective(self):
        gptq = self.q.encode(self.w, activations=self.calib)
        rtn = self.q.encode_rtn(self.w)
        h = HessianQuantizer.hessian_from_activations(self.calib, self.cols)
        self.assertLess(self.q.calibration_objective(gptq, self.w, h),
                        0.8 * self.q.calibration_objective(rtn, self.w, h))
        self.assertEqual(gptq.dense_materialized, 0)

    def test_identity_hessian_is_exactly_rtn(self):
        ident = [[1.0 if i == j else 0.0 for j in range(self.cols)]
                 for i in range(self.cols)]
        # damp adds a multiple of I, still diagonal => no feedback.
        gptq = self.q.encode(self.w, hessian=ident)
        rtn = self.q.encode_rtn(self.w)
        self.assertEqual(gptq.codes, rtn.codes)

    def test_same_format_and_bytes_as_rtn(self):
        gptq = self.q.encode(self.w, activations=self.calib)
        rtn = self.q.encode_rtn(self.w)
        self.assertEqual(gptq.group_scales, rtn.group_scales)
        plan = self.q.byte_plan(self.rows, self.cols)
        self.assertAlmostEqual(plan["bits_per_weight"],
                               4 + 16 / 32, places=9)
        self.assertEqual(plan["downloaded_bytes"], 0)

    def test_matvec_matches_dequant_oracle(self):
        entry = self.q.encode(self.w, activations=self.calib)
        rng = random.Random(3)
        x = [rng.gauss(0, 1) for _ in range(self.cols)]
        want = [sum(entry.codes[r][c]
                    * entry.group_scales[r][c // entry.group_size] * x[c]
                    for c in range(self.cols)) for r in range(self.rows)]
        for a, b in zip(self.q.matvec(entry, x), want):
            self.assertAlmostEqual(a, b, places=12)

    def test_objective_matches_direct_output_error(self):
        entry = self.q.encode(self.w, activations=self.calib)
        h = HessianQuantizer.hessian_from_activations(self.calib, self.cols)
        direct = 0.0
        for x in self.calib:
            exact = [sum(self.w[r][c] * x[c] for c in range(self.cols))
                     for r in range(self.rows)]
            got = self.q.matvec(entry, x)
            direct += sum((a - b) ** 2 for a, b in zip(exact, got))
        direct /= len(self.calib)
        self.assertAlmostEqual(
            self.q.calibration_objective(entry, self.w, h), direct, places=9)

    def test_fail_closed_inputs(self):
        bad_matrices = ([], [[1.0], [1.0, 2.0]], [[float("nan")]],
                        [[True]], "nope")
        for bad in bad_matrices:
            with self.assertRaises(HessianQuantError):
                self.q.encode_rtn(bad)
        with self.assertRaises(HessianQuantError):  # both sources
            self.q.encode(self.w, hessian=[[1.0]], activations=self.calib)
        with self.assertRaises(HessianQuantError):  # neither source
            self.q.encode(self.w)
        with self.assertRaises(HessianQuantError):  # wrong Hessian shape
            self.q.encode(self.w, hessian=[[1.0, 0.0], [0.0, 1.0]])
        asym = [[1.0 if i == j else 0.0 for j in range(self.cols)]
                for i in range(self.cols)]
        asym[0][1] = 0.5
        with self.assertRaises(HessianQuantError):
            self.q.encode(self.w, hessian=asym)
        with self.assertRaises(HessianQuantError):  # activation width
            self.q.encode(self.w, activations=[[1.0, 2.0]])
        with self.assertRaises(HessianQuantError):  # cols cap
            self.q.encode([[0.01] * 513],
                          activations=[[0.1] * 513])

    def test_corrupted_entry_rejected(self):
        entry = self.q.encode(self.w, activations=self.calib)
        x = [0.1] * self.cols
        bad_code = replace(entry, codes=tuple(
            (99,) + entry.codes[0][1:],) + entry.codes[1:])
        with self.assertRaises(HessianQuantError):
            self.q.matvec(bad_code, x)
        bad_scale = replace(entry, group_scales=tuple(
            (-1.0,) + entry.group_scales[0][1:],) + entry.group_scales[1:])
        with self.assertRaises(HessianQuantError):
            self.q.matvec(bad_scale, x)
        with self.assertRaises(HessianQuantError):
            self.q.matvec(entry, x[:-1])

    def test_dead_column_and_partial_group(self):
        rng = random.Random(11)
        cols = 40  # not a multiple of group_size=32
        w = [[rng.gauss(0, 0.05) for _ in range(cols)] for _ in range(4)]
        calib = correlated(rng, 128, cols)
        for sample in calib:
            sample[5] = 0.0  # dead channel
        entry = self.q.encode(w, activations=calib)
        self.assertEqual(entry.dead_columns, 1)
        self.assertEqual(len(self.q.matvec(entry, [0.1] * cols)), 4)

    def test_determinism_and_bits_monotonic(self):
        a = self.q.encode(self.w, activations=self.calib)
        b = self.q.encode(self.w, activations=self.calib)
        self.assertEqual(a.codes, b.codes)
        h = HessianQuantizer.hessian_from_activations(self.calib, self.cols)
        objs = []
        for bits in (2, 3, 4, 8):
            q = HessianQuantizer(enabled=True, bits=bits, group_size=32)
            objs.append(q.calibration_objective(
                q.encode(self.w, activations=self.calib), self.w, h))
        self.assertEqual(objs, sorted(objs, reverse=True))


if __name__ == "__main__":
    unittest.main()
