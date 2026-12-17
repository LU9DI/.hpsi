"""Gate tests for LazyLoader wiring (pre-registered 2026-12-17)."""
import hashlib
import io
import unittest

from hpsi.loader import LazyLoader
from hpsi.reader import HpsiReader
from hpsi.writer import TensorInput, build_container

LAYERS = 8
LAYER_BYTES = 64 * 1024
BLOCK = 16 * 1024


def make_reader():
    tensors = [
        TensorInput(
            name=f"layer{i}.weight",
            shape=(LAYER_BYTES,),
            dtype="u8",
            data=bytes((i * 37 + j) % 251 for j in range(LAYER_BYTES)),
        )
        for i in range(LAYERS)
    ]
    return HpsiReader(io.BytesIO(build_container(tensors, block_size=BLOCK)))


class TestLazyLoader(unittest.TestCase):
    def test_exact_access_byte_identical_and_warm_zero_read(self):
        reader = make_reader()
        loader = LazyLoader(reader, budget_bytes=4 * BLOCK)
        name = "layer3.weight"
        # Ranges crossing block boundaries, incl. edges and full tensor
        # slices that fit the budget working set.
        ranges = [(0, 1), (BLOCK - 5, 10), (2 * BLOCK, BLOCK),
                  (LAYER_BYTES - 7, 7), (12345, 40000)]
        for start, length in ranges:
            self.assertEqual(
                loader.read_range(name, start, length),
                reader.read_range(name, start, length))
        for coord in (0, BLOCK - 1, BLOCK, LAYER_BYTES - 1):
            self.assertEqual(loader.read_item(name, (coord,)),
                             reader.read_item(name, (coord,)))
        for index in range(4):
            self.assertEqual(loader.read_tensor_block(name, index),
                             reader.read_tensor_block(name, index))
        before = loader.stats().bytes_read
        hits_before = loader.stats().hits
        for start, length in ranges:  # warm: working set fits budget
            loader.read_range(name, start, length)
        s = loader.stats()
        self.assertEqual(s.bytes_read, before)  # zero additional payload
        self.assertGreater(s.hits, hits_before)
        self.assertLessEqual(s.peak_resident_bytes, s.budget_bytes)
        self.assertEqual(s.dense_reconstructed_bytes, 0)

    def test_streaming_bounded_and_identical(self):
        reader = make_reader()
        names = [t.name for t in reader.tensors]
        loader = LazyLoader(reader, budget_bytes=2 * BLOCK)
        for _ in range(2):
            digest = hashlib.sha256()
            for _name, _idx, data in loader.iter_layers(names):
                digest.update(data)
                self.assertLessEqual(
                    loader.stats().resident_bytes, 2 * BLOCK)
            expected = hashlib.sha256()
            for n in names:
                expected.update(reader.read_tensor(n))
            self.assertEqual(digest.hexdigest(), expected.hexdigest())
        s = loader.stats()
        self.assertGreater(s.evictions, 0)
        self.assertLessEqual(s.peak_resident_bytes, 2 * BLOCK)

    def test_validation_mirrors_reader(self):
        reader = make_reader()
        loader = LazyLoader(reader, budget_bytes=2 * BLOCK)
        name = "layer0.weight"
        self.assertEqual(loader.read_range(name, 0, 0), b"")
        for args in [(name, True, 1), (name, 0, 1.0), (name, -1, 1),
                     (name, 0, LAYER_BYTES + 1), ("nope", 0, 1)]:
            with self.assertRaises(KeyError):
                loader.read_range(*args)
        with self.assertRaises(KeyError):
            loader.read_tensor_block(name, True)
        with self.assertRaises(KeyError):
            loader.read_tensor_block(name, 999)
        with self.assertRaises(KeyError):
            loader.read_item(name, (LAYER_BYTES,))
        with self.assertRaises(TypeError):
            LazyLoader(object(), budget_bytes=BLOCK)
        with self.assertRaises(ValueError):
            LazyLoader(reader, budget_bytes=0)

    def test_oversize_block_bypasses_via_range(self):
        reader = make_reader()
        loader = LazyLoader(reader, budget_bytes=BLOCK - 1)
        data = loader.read_range("layer1.weight", 0, BLOCK)
        self.assertEqual(data, reader.read_range("layer1.weight", 0, BLOCK))
        s = loader.stats()
        self.assertEqual((s.bypasses, s.resident_bytes), (1, 0))


if __name__ == "__main__":
    unittest.main()
