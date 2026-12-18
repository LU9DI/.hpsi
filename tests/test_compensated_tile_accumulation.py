import math
import random
import struct
import unittest

from hpsi.compensated_tile_accumulation import (
    CompensatedAccumulationError,
    CompensatedTileAccumulator,
)

F32 = struct.Struct("f")


def f32(x):
    return F32.unpack(F32.pack(x))[0]


def naive_fp32(vectors):
    acc = [0.0] * len(vectors[0])
    for v in vectors:
        acc = [f32(a + f32(x)) for a, x in zip(acc, v)]
    return acc


class TestCompensatedTileAccumulation(unittest.TestCase):
    def test_opt_in_strict(self):
        for bad in (False, 1, "yes", None):
            with self.assertRaises(CompensatedAccumulationError):
                CompensatedTileAccumulator(4, enabled=bad)
        CompensatedTileAccumulator(4, enabled=True)

    def test_width_validation(self):
        for bad in (0, -1, 2.5, True, "4"):
            with self.assertRaises(CompensatedAccumulationError):
                CompensatedTileAccumulator(bad, enabled=True)

    def test_input_validation(self):
        acc = CompensatedTileAccumulator(3, enabled=True)
        for bad in ([1.0, 2.0], [1.0, float("nan"), 0.0],
                    [1.0, float("inf"), 0.0], [1.0, True, 0.0],
                    [1.0, "x", 0.0], "abc", 5):
            with self.assertRaises(CompensatedAccumulationError):
                acc.add(bad)
        self.assertEqual(acc.count, 0)
        self.assertEqual(acc.result(), [0.0, 0.0, 0.0])

    def test_adversarial_cancellation_exact(self):
        # 1e8 + 1000 * 1.0 - 1e8: naive fp32 swallows every 1.0
        # (ulp(1e8) = 8), compensated recovers the exact 1000.
        vectors = [[1e8]] + [[1.0]] * 1000 + [[-1e8]]
        acc = CompensatedTileAccumulator(1, enabled=True)
        for v in vectors:
            acc.add(v)
        self.assertEqual(acc.result(), [1000.0])
        self.assertEqual(naive_fp32(vectors), [0.0])

    def test_matches_exact_on_random_tiles(self):
        rng = random.Random(54)
        width, tiles = 16, 200
        vectors = [[rng.gauss(0, 10 ** rng.uniform(-3, 5))
                    for _ in range(width)] for _ in range(tiles)]
        acc = CompensatedTileAccumulator(width, enabled=True)
        for v in vectors:
            acc.add(v)
        exact = [math.fsum(f32(v[i]) for v in vectors) for i in range(width)]
        bound = acc.error_bound()
        for got, ex, b in zip(acc.result(), exact, bound):
            self.assertLessEqual(abs(got - ex), b)

    def test_bound_holds_adversarial_and_merge(self):
        rng = random.Random(7)
        for trial in range(30):
            width = 4
            vectors = [[rng.choice([-1, 1]) * 10 ** rng.uniform(-2, 7)
                        for _ in range(width)] for _ in range(60)]
            left = CompensatedTileAccumulator(width, enabled=True)
            right = CompensatedTileAccumulator(width, enabled=True)
            for v in vectors[:30]:
                left.add(v)
            for v in vectors[30:]:
                right.add(v)
            left.merge(right)
            exact = [math.fsum(f32(v[i]) for v in vectors) for i in range(width)]
            for got, ex, b in zip(left.result(), exact, left.error_bound()):
                self.assertLessEqual(abs(got - ex), b, f"trial {trial}")

    def test_merge_equals_single_stream(self):
        rng = random.Random(3)
        vectors = [[rng.gauss(0, 100) for _ in range(8)] for _ in range(50)]
        whole = CompensatedTileAccumulator(8, enabled=True)
        a = CompensatedTileAccumulator(8, enabled=True)
        b = CompensatedTileAccumulator(8, enabled=True)
        for v in vectors:
            whole.add(v)
        for v in vectors[:25]:
            a.add(v)
        for v in vectors[25:]:
            b.add(v)
        a.merge(b)
        for x, y in zip(a.result(), whole.result()):
            self.assertAlmostEqual(x, y, delta=1e-3)

    def test_merge_validation(self):
        acc = CompensatedTileAccumulator(4, enabled=True)
        with self.assertRaises(CompensatedAccumulationError):
            acc.merge(acc)
        with self.assertRaises(CompensatedAccumulationError):
            acc.merge(CompensatedTileAccumulator(5, enabled=True))
        with self.assertRaises(CompensatedAccumulationError):
            acc.merge([1.0, 2.0, 3.0, 4.0])

    def test_overflow_fail_closed_state_unchanged(self):
        acc = CompensatedTileAccumulator(2, enabled=True)
        acc.add([3.0e38, 1.0])
        before = acc.result()
        with self.assertRaises(CompensatedAccumulationError):
            acc.add([3.0e38, 1.0])
        self.assertEqual(acc.result(), before)
        self.assertEqual(acc.count, 1)
        with self.assertRaises(CompensatedAccumulationError):
            acc.add([1e39, 0.0])  # input itself overflows fp32

    def test_determinism_and_reset(self):
        def run():
            acc = CompensatedTileAccumulator(4, enabled=True)
            rng = random.Random(11)
            for _ in range(40):
                acc.add([rng.gauss(0, 1000) for _ in range(4)])
            return acc
        a, b = run(), run()
        self.assertEqual(a.result(), b.result())
        a.reset()
        self.assertEqual(a.result(), [0.0] * 4)
        self.assertEqual(a.count, 0)
        self.assertEqual(a.error_bound(), [0.0] * 4)

    def test_flops_and_state_bytes(self):
        acc = CompensatedTileAccumulator(3584, enabled=True)
        self.assertEqual(acc.state_bytes(), 2 * 3584 * 4)
        acc.add([0.5] * 3584)
        self.assertEqual(acc.flops, 4 * 3584)
        self.assertEqual(acc.count, 1)

    def test_int_inputs_accepted(self):
        acc = CompensatedTileAccumulator(2, enabled=True)
        acc.add([1, 2])
        acc.add([3, -1])
        self.assertEqual(acc.result(), [4.0, 1.0])


if __name__ == "__main__":
    unittest.main()
