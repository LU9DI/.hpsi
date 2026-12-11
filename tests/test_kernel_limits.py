"""Feature 010: opt-in kernel allocation limits (audit M-06 remainder)."""

from __future__ import annotations

import unittest

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class KernelLimitsTests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)
        cb = codec.train_codebook(self.w, dim=4, sample_size=4096,
                                  iterations=3)
        self.rep = codec.encode_codebook(self.w, cb, dim=4)
        acb = codec.train_additive_codebooks(
            self.w, stages=2, sample_size=4096, iterations=3)
        self.arep = codec.encode_additive(self.w, acb)
        self.int_rep = codec.quantize_int(self.w, bits=4)
        self.scaled = codec.fit_group_scales(self.w, self.rep, group=128)

    def _calls(self, limits):
        return [
            lambda: codec.fp16_kernel(
                self.x, self.w.astype(np.float16), limits=limits),
            lambda: codec.int_kernel(self.x, self.int_rep, limits=limits),
            lambda: codec.codebook_kernel(self.x, self.rep, limits=limits),
            lambda: codec.codebook_lookup_kernel(
                self.x, self.rep, limits=limits),
            lambda: codec.scaled_codebook_lookup_kernel(
                self.x, self.scaled, limits=limits),
            lambda: codec.additive_kernel(self.x, self.arep, limits=limits),
            lambda: codec.additive_lookup_kernel(
                self.x, self.arep, limits=limits),
        ]

    def test_default_and_strict_bit_identical(self):
        for plain, strict in zip(
                self._calls(None),
                self._calls(codec.STRICT_KERNEL_LIMITS)):
            self.assertTrue(np.array_equal(plain(), strict()))

    def test_each_cap_refuses(self):
        base = dict(max_m=10**6, max_n=10**6, max_batch=10**6,
                    max_stages=10**6, max_accumulator_bytes=10**12)
        cases = [
            ({"max_m": 127}, "m=128"),
            ({"max_n": 255}, "n=256"),
            ({"max_batch": 7}, "batch=8"),
            ({"max_accumulator_bytes": 128 * 8 * 4 - 1}, "accumulator"),
        ]
        for override, fragment in cases:
            limits = codec.KernelLimits(**{**base, **override})
            for call in self._calls(limits):
                with self.assertRaisesRegex(ValueError, fragment):
                    call()
        # stages só se aplica aos kernels aditivos
        limits = codec.KernelLimits(**{**base, "max_stages": 1})
        with self.assertRaisesRegex(ValueError, "stages=2"):
            codec.additive_lookup_kernel(self.x, self.arep, limits=limits)
        codec.codebook_lookup_kernel(self.x, self.rep, limits=limits)

    def test_strict_admits_recorded_benchmark_shape(self):
        # 4096x4096, batch 64, 4 estágios: forma dos benchmarks 002-006
        codec._check_kernel_limits(
            codec.STRICT_KERNEL_LIMITS, 4096, 4096, 64, stages=4)

    def test_validation(self):
        with self.assertRaises(ValueError):
            codec.KernelLimits(max_m=0, max_n=1, max_batch=1,
                               max_stages=1, max_accumulator_bytes=1)
        with self.assertRaises(TypeError):
            codec.KernelLimits(max_m=True, max_n=1, max_batch=1,
                               max_stages=1, max_accumulator_bytes=1)
        with self.assertRaises(TypeError):
            codec.codebook_kernel(self.x, self.rep, limits="strict")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
