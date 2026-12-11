"""Transposed codes layout regression tests.

Origin: converge reports 004/005 disclose a codes transpose rebuilt
inside every lookup-kernel call; docs/ideas-inventory-2026-12-11.md
lists a transposed codes layout as the high-viability kernel
follow-up. Implemented in memory only (representation construction
pays the transpose once; artifact bytes/format unchanged). Storing
the transposed layout in the artifact remains a format/descriptor
decision (spec 007) and is not tested here because it is not done.
"""

import tracemalloc
import unittest

import numpy as np

from hpsi import codec


def _codebook_rep(m=1024, n=1024, dim=4, k=256, seed=7):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, k, size=(m, n // dim), dtype=np.uint8)
    codebook = rng.standard_normal((k, dim)).astype(np.float16)
    return codes, codec.CodebookRepresentation(codes, codebook, (m, n), dim)


def _additive_rep(m=1024, n=1024, dim=8, k=256, stages=2, seed=11):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, k, size=(stages, m, n // dim), dtype=np.uint8)
    codebooks = rng.standard_normal((stages, k, dim)).astype(np.float16)
    return codes, codec.AdditiveRepresentation(codes, codebooks, (m, n), dim)


def _scaled_rep(m=1024, n=1024, dim=4, k=256, group=128, seed=13):
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, k, size=(m, n // dim), dtype=np.uint8)
    codebook = rng.standard_normal((k, dim)).astype(np.float16)
    scales = (0.5 + rng.random((m, n // group))).astype(np.float16)
    return codes, codec.ScaledCodebookRepresentation(
        codes, codebook, scales, (m, n), dim=dim, group=group)


def _plain_layout(rep):
    """Same representation with codes forced back to the old plain
    C-contiguous layout, so the kernel must copy the transpose per
    call exactly as before this change (bypass is test-only)."""
    # ascontiguousarray, not np.array(copy=True): the latter defaults
    # to order="K" and would preserve the transposed memory layout.
    plain = np.ascontiguousarray(rep.codes)
    assert plain.flags.c_contiguous and not plain.T.flags.c_contiguous
    object.__setattr__(rep, "codes", plain)
    return rep


class TransposedLayoutTests(unittest.TestCase):
    def test_codes_stored_transposed_single_readonly_buffer(self):
        for codes, rep in (_codebook_rep(), _scaled_rep()):
            self.assertEqual(rep.codes.shape, codes.shape)
            self.assertEqual(rep.codes.nbytes, codes.nbytes)
            # Logical bytes identical: artifact payload is unchanged.
            self.assertEqual(rep.codes.tobytes(), codes.tobytes())
            self.assertTrue(np.array_equal(rep.codes, codes))
            # The owned buffer is the contiguous transpose.
            self.assertTrue(rep.codes.T.flags.c_contiguous)
            self.assertTrue(np.shares_memory(rep.codes.T, rep.codes))
            self.assertFalse(rep.codes.flags.writeable)
            with self.assertRaises(ValueError):
                rep.codes[0, 0] = 1
            # Mutating the caller's array cannot leak into the rep.
            codes[0, 0] ^= 0xFF
            self.assertNotEqual(int(rep.codes[0, 0]), int(codes[0, 0]))

        codes, rep = _additive_rep()
        self.assertEqual(rep.codes.tobytes(), codes.tobytes())
        transposed = rep.codes.transpose(0, 2, 1)
        self.assertTrue(transposed.flags.c_contiguous)
        self.assertTrue(np.shares_memory(transposed, rep.codes))
        self.assertFalse(rep.codes.flags.writeable)

    def test_lookup_output_bit_identical_to_plain_layout(self):
        rng = np.random.default_rng(3)
        cases = [
            (_codebook_rep, codec.codebook_lookup_kernel, 1024),
            (_additive_rep, codec.additive_lookup_kernel, 1024),
            (_scaled_rep, codec.scaled_codebook_lookup_kernel, 1024),
        ]
        for make, kernel, n in cases:
            _, rep = make()
            x = rng.standard_normal((8, n)).astype(np.float32)
            transposed_out = kernel(x, rep)
            plain_out = kernel(x, _plain_layout(rep))
            self.assertTrue(np.array_equal(transposed_out, plain_out),
                            kernel.__name__)

    def test_slab_and_decode_unchanged_by_layout(self):
        _, rep = _codebook_rep(m=256, n=256)
        x = np.random.default_rng(5).standard_normal((4, 256)).astype(np.float32)
        slab_t = codec.codebook_kernel(x, rep)
        decode_t = codec.decode_codebook_reference(rep)
        _plain_layout(rep)
        self.assertTrue(np.array_equal(slab_t, codec.codebook_kernel(x, rep)))
        self.assertTrue(np.array_equal(
            decode_t, codec.decode_codebook_reference(rep)))

    def test_kernel_peak_excludes_codes_transpose(self):
        # Before this change the peak included the full codes transpose
        # (262144 bytes here) on top of the accumulator; now the whole
        # peak must fit under the codes size alone.
        for make, kernel in (
                (_codebook_rep, codec.codebook_lookup_kernel),
                (_additive_rep, codec.additive_lookup_kernel),
                (_scaled_rep, codec.scaled_codebook_lookup_kernel)):
            _, rep = make()
            x = np.random.default_rng(9).standard_normal(
                (8, 1024)).astype(np.float32)
            stats = codec.KernelStats()
            tracemalloc.start()
            kernel(x, rep, stats)
            tracemalloc.stop()
            self.assertLess(stats.peak_incremental_bytes, rep.codes.nbytes,
                            kernel.__name__)


if __name__ == "__main__":
    unittest.main()
