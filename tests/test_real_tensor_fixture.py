"""Feature 024: canonical-fixture identity + safetensors extraction.

Offline unit tests for benchmarks/feature024.py. The tiny
safetensors bytes built here test the parser only; they are not a
fixture substitute for any gate (the real benchmark verifies the
pinned 166,029,852-byte fixture by size + SHA-256 before use).
No network, no model file required.
"""

from __future__ import annotations

import importlib.util
import json
import struct
import unittest
from pathlib import Path

try:
    import numpy as np
    from hpsi import codec
except ImportError:  # NumPy is an optional bench dependency
    np = None

ROOT = Path(__file__).resolve().parent.parent


def _load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "feature024", ROOT / "benchmarks" / "feature024.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _safetensors(tensors: dict) -> bytes:
    header = {}
    payload = b""
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype, "shape": list(shape),
            "data_offsets": [len(payload), len(payload) + len(raw)],
        }
        payload += raw
    header_bytes = json.dumps(header).encode()
    return struct.pack("<Q", len(header_bytes)) + header_bytes + payload


@unittest.skipIf(np is None, "numpy not installed")
class FixtureIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = _load_benchmark()

    def test_pinned_identity_is_the_canonical_fixture(self):
        self.assertEqual(self.bench.EXPECTED_SIZE, 166_029_852)
        self.assertEqual(
            self.bench.EXPECTED_SHA256,
            "3da388330e4549156d76b58d6d268c63cd005e"
            "9336b4f4d2d378421e7b7a33fd")
        self.assertEqual(self.bench.MODEL_REPO,
                         "EleutherAI/pythia-70m-deduped")
        self.assertIn(self.bench.MODEL_REVISION, self.bench.MODEL_URL)

    def test_wrong_size_rejected_before_hash(self):
        with self.assertRaises(self.bench.FixtureError):
            self.bench.verify_fixture_bytes(b"\x00" * 1024)

    def test_wrong_hash_rejected_at_expected_size(self):
        with self.assertRaises(self.bench.FixtureError):
            self.bench.verify_fixture_bytes(
                b"\x00" * self.bench.EXPECTED_SIZE)


@unittest.skipIf(np is None, "numpy not installed")
class SafetensorsExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = _load_benchmark()

    def test_extract_exact_tensor(self):
        w = np.arange(32, dtype=np.float32).reshape(4, 8)
        data = _safetensors({
            "other": ("F16", (2,), np.zeros(2, dtype=np.float16).tobytes()),
            "w": ("F16", (4, 8), w.astype(np.float16).tobytes()),
        })
        got = self.bench.extract_tensor(data, name="w", shape=(4, 8))
        self.assertEqual(got.dtype, np.float16)
        np.testing.assert_array_equal(got, w.astype(np.float16))

    def test_missing_tensor_rejected(self):
        data = _safetensors(
            {"w": ("F16", (2, 2), np.zeros(4, dtype=np.float16).tobytes())})
        with self.assertRaises(self.bench.FixtureError):
            self.bench.extract_tensor(data, name="nope", shape=(2, 2))

    def test_dtype_and_shape_mismatch_rejected(self):
        raw = np.zeros(16, dtype=np.float32).tobytes()
        data = _safetensors({"w": ("F32", (4, 4), raw)})
        with self.assertRaises(self.bench.FixtureError):
            self.bench.extract_tensor(data, name="w", shape=(4, 4))
        data = _safetensors(
            {"w": ("F16", (2, 8),
                   np.zeros(16, dtype=np.float16).tobytes())})
        with self.assertRaises(self.bench.FixtureError):
            self.bench.extract_tensor(data, name="w", shape=(4, 4))

    def test_truncated_and_oversized_header_rejected(self):
        with self.assertRaises(self.bench.FixtureError):
            self.bench.parse_safetensors_header(b"\x01\x02")
        with self.assertRaises(self.bench.FixtureError):
            self.bench.parse_safetensors_header(
                struct.pack("<Q", self.bench.MAX_HEADER_BYTES + 1) + b"{}")
        header = json.dumps(
            {"w": {"dtype": "F16", "shape": [4, 4],
                   "data_offsets": [0, 10_000]}}).encode()
        data = struct.pack("<Q", len(header)) + header + b"\x00" * 32
        with self.assertRaises(self.bench.FixtureError):
            self.bench.extract_tensor(data, name="w", shape=(4, 4))


@unittest.skipIf(np is None, "numpy not installed")
class ChunkedMseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bench = _load_benchmark()

    def test_additive_mse_matches_full_decode_reference(self):
        w = codec.generate_matrix(64, 128, seed=7)
        codebooks = codec.train_additive_codebooks(
            w, stages=2, sample_size=4096, iterations=5, init="kmeans++")
        rep = codec.encode_additive(w, codebooks)
        expected = float(
            ((codec.decode_additive_reference(rep) - w) ** 2).mean())
        self.assertAlmostEqual(
            self.bench.additive_weight_mse(w, rep), expected, places=12)

    def test_int_mse_matches_kernel_output_on_identity_inputs(self):
        w = codec.generate_matrix(32, 128, seed=7)
        for bits in (2, 4):
            rep = codec.quantize_int(w, bits)
            # int_kernel with identity inputs returns dequantized W^T.
            deq = codec.int_kernel(
                np.eye(128, dtype=np.float32), rep).T
            expected = float(((deq - w) ** 2).mean())
            self.assertAlmostEqual(
                self.bench.int_weight_mse(w, rep), expected, places=10)


if __name__ == "__main__":
    unittest.main()
