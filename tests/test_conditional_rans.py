"""Conditional cross-stage rANS: pre-registered gate 2026-12-17.

Lossless (quality identical by construction), selector never worse
than independent + 1 byte/plane, correlated payload <= 0.85x.
Synthetic only, no G0/GO claim.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    from hpsi import entropy
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipIf(np is None, "numpy not installed")
class ConditionalRansTests(unittest.TestCase):
    def test_roundtrip_edge_cases(self):
        rng = np.random.default_rng(3)
        cases = [
            np.zeros((3, 17, 19), np.uint8),
            rng.integers(0, 256, (4, 64, 64), dtype=np.uint8),
            np.full((2, 1, 1), 7, np.uint8),
            np.tile(np.arange(256, dtype=np.uint8), (3, 4, 1)),
        ]
        for codes in cases:
            stream, planes = entropy.encode_codes_conditional(codes)
            back = entropy.decode_codes_conditional(
                stream, planes, codes.shape)
            self.assertTrue(np.array_equal(back, codes))

    def test_tiny_plane_selector_avoids_table_overhead(self):
        rng = np.random.default_rng(5)
        codes = rng.integers(0, 8, (3, 8, 8), dtype=np.uint8)
        _, planes = entropy.encode_codes_conditional(codes)
        self.assertEqual([p["mode"] for p in planes], [0, 0, 0])
        self.assertLessEqual(
            entropy.conditional_payload_bytes(codes),
            entropy.codes_payload_bytes(codes) + 3)

    def test_bad_conditional_stream_rejected(self):
        rng = np.random.default_rng(9)
        prev = rng.integers(0, 256, (32, 32), dtype=np.uint8)
        codes = prev.copy()
        stream, freq = entropy.encode_plane_conditional(codes, prev)
        with self.assertRaises(ValueError):
            entropy.decode_plane_conditional(stream[:-1], freq, prev)
        with self.assertRaises(ValueError):
            entropy.decode_plane_conditional(stream + b"\x00", freq, prev)

    def test_spatial_mode_roundtrip_and_bad_stream(self):
        rng = np.random.default_rng(11)
        plane = np.repeat(rng.integers(0, 256, (64, 1), dtype=np.uint8),
                          64, axis=1)
        stream, freq = entropy.encode_plane_spatial(plane)
        back = entropy.decode_plane_spatial(stream, freq, plane.shape)
        self.assertTrue(np.array_equal(back, plane))
        with self.assertRaises(ValueError):
            entropy.decode_plane_spatial(stream[:-1], freq, plane.shape)
        with self.assertRaises(ValueError):
            entropy.decode_plane_spatial(stream + b"\x00", freq,
                                         plane.shape)
        with self.assertRaises(ValueError):
            entropy.encode_plane_spatial(np.zeros(8, np.uint8))

    def test_spatial_above_mode_roundtrip_and_bad_stream(self):
        rng = np.random.default_rng(13)
        plane = np.repeat(rng.integers(0, 256, (1, 64), dtype=np.uint8),
                          64, axis=0)
        stream, freq = entropy.encode_plane_spatial_above(plane)
        back = entropy.decode_plane_spatial_above(
            stream, freq, plane.shape)
        self.assertTrue(np.array_equal(back, plane))
        with self.assertRaises(ValueError):
            entropy.decode_plane_spatial_above(
                stream[:-1], freq, plane.shape)
        with self.assertRaises(ValueError):
            entropy.decode_plane_spatial_above(
                stream + b"\x00", freq, plane.shape)
        with self.assertRaises(ValueError):
            entropy.encode_plane_spatial_above(np.zeros(8, np.uint8))

    def test_compact_freq_table_roundtrip(self):
        rng = np.random.default_rng(17)
        for shape in [(256,), (32, 256)]:
            counts = rng.integers(0, 5000, shape)
            counts[rng.random(shape) < 0.3] = 0
            counts[..., 0] += 10
            if len(shape) == 1:
                freq = entropy.quantize_freq(counts)
            else:
                freq = np.stack([entropy.quantize_freq(c)
                                 for c in counts])
            table = entropy.encode_freq_table(freq)
            self.assertEqual(len(table), int(np.prod(shape)))
            back = entropy.decode_freq_table(table, shape)
            self.assertTrue((back.sum(axis=-1)
                             == entropy.FREQ_TOTAL).all())
            self.assertTrue(((back > 0) == (freq > 0)).all())
        with self.assertRaises(ValueError):
            entropy.decode_freq_table(b"\x00" * 256, (256,))
        with self.assertRaises(ValueError):
            entropy.decode_freq_table(b"\x01" * 10, (256,))
        # legacy planes without freq_bytes still decode
        codes = rng.integers(0, 256, (2, 32, 32), dtype=np.uint8)
        stream, planes = entropy.encode_codes_conditional(
            codes, compact_tables=False)
        self.assertTrue(all(p["freq_bytes"] is None for p in planes))
        back = entropy.decode_codes_conditional(
            stream, planes, codes.shape)
        self.assertTrue(np.array_equal(back, codes))

    def test_preregistered_gate_bench(self):
        proc = subprocess.run(
            [sys.executable, "benchmarks/conditional_rans_bench.py"],
            cwd=ROOT, capture_output=True, text=True, timeout=600)
        print(proc.stdout)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout)
        self.assertTrue(result["gate_pass"])
        corr, indep = result["correlated"], result["independent"]
        self.assertTrue(corr["exact_roundtrip"])
        self.assertLessEqual(corr["conditional_selector_bytes"],
                             0.85 * corr["independent_bytes"])
        self.assertLessEqual(indep["conditional_selector_bytes"],
                             indep["independent_bytes"]
                             + len(indep["modes"]))
        for key in ("correlated", "spatial", "both"):
            m = result[key]
            self.assertTrue(m["exact_roundtrip"])
            self.assertLessEqual(m["conditional_selector_bytes"],
                                 0.99 * m["noncompact_selector_bytes"])
        vert = result["vertical"]
        self.assertTrue(vert["exact_roundtrip"])
        self.assertIn(3, vert["modes"])
        self.assertLessEqual(vert["conditional_selector_bytes"],
                             0.85 * vert["independent_bytes"])
        spat = result["spatial"]
        self.assertTrue(spat["exact_roundtrip"])
        self.assertIn(2, spat["modes"])
        self.assertLessEqual(spat["conditional_selector_bytes"],
                             0.85 * spat["independent_bytes"])


if __name__ == "__main__":
    unittest.main()
