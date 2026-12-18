"""Opt-in native batch-1 scaled-additive dispatch (Feature 036 wiring).

HPSI_NATIVE_KERNEL=1 routes batch-1 (036 lookup) and batch>=8
(041 dense-chunk prefill) scaled_additive_kernel through
native/scaled_additive.c (compiled with the system cc on first use,
OpenMP/SIMD when available); default and batch 2..7 stay on the
NumPy kernels, and any native failure falls back. Same
representation/rate; fp32 reassociation only; dense-chunk slab
bounded at 1 MiB (32 rows only for n > 4096).
"""
from __future__ import annotations

import os
import shutil
import unittest
from unittest import mock

try:
    import numpy as np
    from hpsi import codec
except ImportError:
    np = None


def _rep(m, n, stages=2, dim=2, group=64, seed=7):
    rng = np.random.default_rng(seed)
    rep = codec.ScaledAdditiveRepresentation(
        codes=rng.integers(0, 256, (stages, m, n // dim), dtype=np.uint8),
        codebooks=(rng.standard_normal((stages, 256, dim)) * 0.05)
        .astype(np.float16),
        scales=(1 + 0.1 * rng.standard_normal((m, n // group)))
        .astype(np.float16),
        shape=(m, n), dim=dim, group=group)
    x = (rng.standard_normal((1, n)) * 0.1).astype(np.float32)
    return rep, x


@unittest.skipIf(np is None, "NumPy not installed")
class NativeDispatchTest(unittest.TestCase):
    def test_default_is_numpy(self):
        rep, x = _rep(512, 512)
        with mock.patch.dict(os.environ, {}, clear=True):
            got = codec.scaled_additive_kernel(x, rep)
        np.testing.assert_array_equal(
            got, codec.scaled_additive_lookup_kernel(x, rep))

    @unittest.skipIf(shutil.which("cc") is None, "no C compiler")
    def test_opt_in_matches_numpy_and_stats(self):
        for m, n in [(512, 512), (2048, 512), (512, 2048)]:
            rep, x = _rep(m, n)
            stats = codec.KernelStats()
            with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}):
                got = codec.scaled_additive_kernel(x, rep, stats)
            ref = codec.scaled_additive_lookup_kernel(x, rep)
            rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            self.assertLess(rel, 1e-5, (m, n))
            self.assertEqual(stats.groups_processed, n // rep.dim)
            self.assertGreater(stats.max_lookup_table_bytes, 0)
            self.assertEqual(stats.dense_weight_bytes_materialized, 0)

    @unittest.skipIf(shutil.which("cc") is None, "no C compiler")
    def test_batch_2_to_7_never_native(self):
        rep, x = _rep(512, 512)
        x4 = np.repeat(x, 4, axis=0)
        with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}):
            got = codec.scaled_additive_kernel(x4, rep)
        np.testing.assert_array_equal(
            got, codec.scaled_additive_lookup_kernel(x4, rep))

    @unittest.skipIf(shutil.which("cc") is None, "no C compiler")
    def test_prefill_batch_matches_numpy_and_slab_bounded(self):
        # L1 gate: 1B prefill shapes at eval batch, rel err < 1e-5,
        # slab <= 1 MiB, dense never materialised.
        for m, n, batch in [(6144, 2048, 32), (2048, 8192, 32),
                            (2048, 2048, 256), (512, 512, 8)]:
            rep, x1 = _rep(m, n, stages=5, group=128)
            rng = np.random.default_rng(11)
            x = (rng.standard_normal((batch, n)) * 0.1).astype(np.float32)
            stats = codec.KernelStats()
            with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}):
                got = codec.scaled_additive_kernel(x, rep, stats)
            ref = codec.scaled_additive_lookup_kernel(x, rep)
            rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            self.assertLess(rel, 1e-5, (m, n, batch))
            self.assertLessEqual(stats.max_decoded_slab_bytes,
                                 1024 * 1024)
            self.assertEqual(stats.dense_weight_bytes_materialized, 0)

    def test_native_failure_falls_back(self):
        rep, x = _rep(512, 512)
        with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}), \
                mock.patch.object(codec, "_NATIVE_LIB", None), \
                mock.patch.object(codec, "_NATIVE_FAILED", True):
            got = codec.scaled_additive_kernel(x, rep)
        np.testing.assert_array_equal(
            got, codec.scaled_additive_lookup_kernel(x, rep))

    @unittest.skipIf(shutil.which("cc") is None, "no C compiler")
    def test_limits_still_enforced(self):
        rep, x = _rep(512, 512)
        limits = codec.KernelLimits(max_m=128, max_n=16384, max_batch=8,
                                    max_stages=8,
                                    max_accumulator_bytes=1 << 20)
        with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}):
            with self.assertRaises(ValueError):
                codec.scaled_additive_kernel(x, rep, limits=limits)


if __name__ == "__main__":
    unittest.main()
