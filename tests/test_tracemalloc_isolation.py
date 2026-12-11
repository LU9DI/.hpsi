"""Audit I-04: kernels must not erase the caller's tracemalloc state.

Origem: observação I-04 da auditoria registrada em ideias-HPSI.md.
Antes, todo kernel chamava tracemalloc.clear_traces() quando tracing
estava ligado -- mesmo sem stats -- apagando as traces do chamador.
"""

from __future__ import annotations

import tracemalloc
import unittest

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class TracemallocIsolationTests(unittest.TestCase):
    def setUp(self):
        self.w = codec.generate_matrix(128, 256, seed=7)
        self.x = codec.generate_inputs(8, 256, seed=9)
        cb = codec.train_codebook(
            self.w, dim=4, sample_size=4096, iterations=3)
        self.rep = codec.encode_codebook(self.w, cb, dim=4)
        acb = codec.train_additive_codebooks(
            self.w, stages=2, sample_size=4096, iterations=3)
        self.arep = codec.encode_additive(self.w, acb)

    def _kernels(self):
        return [
            lambda stats: codec.codebook_kernel(self.x, self.rep, stats),
            lambda stats: codec.codebook_lookup_kernel(
                self.x, self.rep, stats),
            lambda stats: codec.additive_kernel(self.x, self.arep, stats),
            lambda stats: codec.additive_lookup_kernel(
                self.x, self.arep, stats),
        ]

    def test_caller_traces_survive_without_stats(self):
        for kernel in self._kernels():
            tracemalloc.start()
            try:
                keep = bytearray(1024 * 1024)
                before, _ = tracemalloc.get_traced_memory()
                kernel(None)
                after, _ = tracemalloc.get_traced_memory()
                # A alocação do chamador continua rastreada.
                self.assertGreaterEqual(after, 1024 * 1024)
                self.assertGreaterEqual(before, 1024 * 1024)
                del keep
            finally:
                tracemalloc.stop()

    def test_caller_traces_survive_with_stats_and_peak_reported(self):
        for kernel in self._kernels():
            tracemalloc.start()
            try:
                keep = bytearray(1024 * 1024)
                stats = codec.KernelStats()
                kernel(stats)
                after, _ = tracemalloc.get_traced_memory()
                self.assertGreaterEqual(after, 1024 * 1024)
                # Pico incremental é o crescimento líquido do kernel,
                # não inclui o 1 MiB pré-existente do chamador.
                self.assertGreater(stats.peak_incremental_bytes, 0)
                self.assertLess(stats.peak_incremental_bytes, 1024 * 1024)
                del keep
            finally:
                tracemalloc.stop()

    def test_output_unchanged_by_tracing(self):
        for kernel in self._kernels():
            plain = kernel(None)
            tracemalloc.start()
            try:
                traced = kernel(codec.KernelStats())
            finally:
                tracemalloc.stop()
            self.assertTrue(np.array_equal(plain, traced))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(np is None, "numpy not installed")
class EncodePeakTests(unittest.TestCase):
    def test_encode_distance_block_bounded(self):
        # Chunk de distâncias era 131072 linhas: pico rastreado de
        # ~385 MiB para matriz 1024x1024. Agora 16384 linhas.
        w = codec.generate_matrix(1024, 1024, seed=7)
        cb = codec.train_codebook(w, dim=4, sample_size=16384,
                                  iterations=3)
        tracemalloc.start()
        try:
            codec.encode_codebook(w, cb, dim=4)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 128 * 1024 * 1024)
