"""Gate tests for LazyBlockCache (pre-registered in issue #122)."""
import hashlib
import io
import unittest

from hpsi.lazy import LazyBlockCache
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


class TestLazyBlockCache(unittest.TestCase):
    def test_cold_warm_and_bound(self):
        reader = make_reader()
        names = [t.name for t in reader.tensors]
        total_payload = sum(b.stored_length for b in reader.blocks)
        cache = LazyBlockCache(reader, budget_bytes=total_payload)
        cold = {n: hashlib.sha256(b"".join(d for _, d in cache.iter_tensor_blocks(n))).hexdigest() for n in names}
        s = cache.stats()
        self.assertEqual(s.bytes_read, total_payload)  # cold: exactly payload
        self.assertLessEqual(s.peak_resident_bytes, s.budget_bytes)
        self.assertEqual(s.dense_reconstructed_bytes, 0)
        # byte-identical to the uncached path => identical downstream PPL
        for n in names:
            self.assertEqual(cold[n], hashlib.sha256(reader.read_tensor(n)).hexdigest())
        before = cache.stats().bytes_read
        for _ in cache.iter_layers(names):
            pass
        self.assertEqual(cache.stats().bytes_read, before)  # warm: 0 read
        self.assertGreater(cache.stats().hits, 0)

    def test_small_budget_evicts_and_stays_bounded(self):
        reader = make_reader()
        names = [t.name for t in reader.tensors]
        cache = LazyBlockCache(reader, budget_bytes=2 * BLOCK)
        for _ in range(2):
            for _name, _idx, data in cache.iter_layers(names):
                self.assertLessEqual(cache.stats().resident_bytes, 2 * BLOCK)
                self.assertEqual(len(data), BLOCK)
        s = cache.stats()
        self.assertGreater(s.evictions, 0)
        self.assertLessEqual(s.peak_resident_bytes, 2 * BLOCK)
        # working set > budget: second pass re-reads (honest thrash)
        self.assertEqual(s.bytes_read, 2 * LAYERS * LAYER_BYTES)

    def test_oversize_bypass_and_validation(self):
        reader = make_reader()
        cache = LazyBlockCache(reader, budget_bytes=BLOCK - 1)
        data = cache.get_block(reader.blocks[0].block_id)
        self.assertEqual(len(data), BLOCK)
        s = cache.stats()
        self.assertEqual((s.bypasses, s.resident_bytes), (1, 0))
        with self.assertRaises(ValueError):
            LazyBlockCache(reader, budget_bytes=0)
        with self.assertRaises(ValueError):
            LazyBlockCache(reader, budget_bytes=True)
        with self.assertRaises(KeyError):
            cache.get_block(999999)


if __name__ == "__main__":
    unittest.main()
