"""Opt-in native scaled-additive dispatch (036 decode + 041 prefill).

HPSI_NATIVE_KERNEL=1 routes batch-1 (sa_kernel) and batch>=8
(sa_dense_chunk, transient row chunk) scaled_additive_kernel through
native/scaled_additive.c (compiled with the system cc on first use);
default and batch 2..7 stay on the NumPy kernels, and any native
failure falls back. Same representation/rate; fp32 reassociation
only (rel err ~1e-7 measured in Feature 041).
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


def _rep(m, n, stages=2, dim=2, group=64, seed=7, batch=1):
    rng = np.random.default_rng(seed)
    rep = codec.ScaledAdditiveRepresentation(
        codes=rng.integers(0, 256, (stages, m, n // dim), dtype=np.uint8),
        codebooks=(rng.standard_normal((stages, 256, dim)) * 0.05)
        .astype(np.float16),
        scales=(1 + 0.1 * rng.standard_normal((m, n // group)))
        .astype(np.float16),
        shape=(m, n), dim=dim, group=group)
    x = (rng.standard_normal((batch, n)) * 0.1).astype(np.float32)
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
        rep, x = _rep(512, 512, batch=4)
        with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}):
            got = codec.scaled_additive_kernel(x, rep)
        np.testing.assert_array_equal(
            got, codec.scaled_additive_lookup_kernel(x, rep))

    @unittest.skipIf(shutil.which("cc") is None, "no C compiler")
    def test_prefill_batch_ge8_matches_numpy_and_stats(self):
        # 1B-shaped ratios incl. m<n (2048x8192 scaled down) and
        # non-tile-multiple batch; chunk must stay a strict row
        # subset (never the full dense weight), dense bytes 0.
        for m, n, batch in [(512, 512, 8), (2048, 512, 64),
                            (512, 2048, 13), (1024, 1024, 512)]:
            rep, x = _rep(m, n, batch=batch)
            stats = codec.KernelStats()
            with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}):
                got = codec.scaled_additive_kernel(x, rep, stats)
            ref = codec.scaled_additive_lookup_kernel(x, rep)
            rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            self.assertLess(rel, 1e-5, (m, n, batch))
            self.assertEqual(stats.groups_processed, n // rep.dim)
            self.assertGreater(stats.max_decoded_slab_bytes, 0)
            self.assertLessEqual(
                stats.max_decoded_slab_bytes,
                codec.NATIVE_DENSE_MAX_WBUF_BYTES)
            self.assertLess(stats.max_decoded_slab_bytes, m * n * 4)
            self.assertEqual(stats.dense_weight_bytes_materialized, 0)

    @unittest.skipIf(shutil.which("cc") is None, "no C compiler")
    def test_prefill_limits_still_enforced(self):
        rep, x = _rep(512, 512, batch=8)
        limits = codec.KernelLimits(max_m=16384, max_n=16384, max_batch=4,
                                    max_stages=8,
                                    max_accumulator_bytes=1 << 26)
        with mock.patch.dict(os.environ, {"HPSI_NATIVE_KERNEL": "1"}):
            with self.assertRaises(ValueError):
                codec.scaled_additive_kernel(x, rep, limits=limits)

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
