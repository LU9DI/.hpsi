"""KV streaming: budget, LRU eviction, bit-exact reload, telemetry."""
import os
import random
import shutil
import struct
import tempfile
import unittest

from hpsi.memory.kv_stream import KVStream, benchmark


class KVStreamTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "kv.bin")

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_evicted_kv_reloads_bit_exact(self):
        rng = random.Random(9)
        layers, tokens, row = 3, 200, 256
        original = {(layer, t): (rng.randbytes(row), rng.randbytes(row))
                    for layer in range(layers) for t in range(tokens)}
        # Payload = 3*200*512 = 307200B; budget holds ~8 chunks of 8KiB.
        with KVStream(self.path, row_bytes=row, budget_bytes=64 << 10,
                      chunk_tokens=16) as kv:
            for t in range(tokens):
                for layer in range(layers):
                    kv.append(layer, *original[(layer, t)])
            for layer in range(layers):
                k, v = kv.get(layer)
                self.assertEqual(
                    k, b"".join(original[(layer, t)][0]
                                for t in range(tokens)))
                self.assertEqual(
                    v, b"".join(original[(layer, t)][1]
                                for t in range(tokens)))
            # Second full pass: everything was evicted at least once.
            for layer in range(layers):
                k, _ = kv.get(layer, 37, 123)
                self.assertEqual(
                    k, b"".join(original[(layer, t)][0]
                                for t in range(37, 123)))
            m = kv.metrics(tokens=tokens)
        self.assertLessEqual(m["peak_resident_bytes"], m["budget_bytes"])
        self.assertGreater(m["kv_payload_bytes"], 4 * m["budget_bytes"])
        self.assertGreater(m["evictions"], 0)
        self.assertGreater(m["reloads"], 0)
        self.assertIsNotNone(m["bytes_per_token"])
        self.assertEqual(m["buffered_bytes"], 0)

    def test_float_rows_round_trip_exactly(self):
        rng = random.Random(2)
        rows = [struct.pack("<64f", *[rng.uniform(-1, 1)
                                      for _ in range(64)])
                for _ in range(50)]
        with KVStream(self.path, row_bytes=256, budget_bytes=16 << 10,
                      chunk_tokens=8) as kv:
            for r in rows:
                kv.append(0, r, r)
            k, v = kv.get(0)
        self.assertEqual(k, b"".join(rows))
        self.assertEqual(v, b"".join(rows))

    def test_partial_tail_and_ranges(self):
        with KVStream(self.path, row_bytes=4, budget_bytes=1024,
                      chunk_tokens=4) as kv:
            for t in range(10):  # not a chunk multiple
                kv.append(0, bytes([t]) * 4, bytes([255 - t]) * 4)
            self.assertEqual(kv.length(0), 10)
            self.assertGreater(kv.buffered_bytes, 0)
            k, v = kv.get(0, 8, 10)
            self.assertEqual(k, bytes([8]) * 4 + bytes([9]) * 4)
            self.assertEqual(v, bytes([247]) * 4 + bytes([246]) * 4)
            self.assertEqual(kv.get(0, 5, 5), (b"", b""))
            with self.assertRaises(ValueError):
                kv.get(0, 0, 11)
            with self.assertRaises(ValueError):
                kv.append(0, b"short", b"1234")

    def test_chunk_must_fit_budget(self):
        with self.assertRaises(ValueError):
            KVStream(self.path, row_bytes=4096, budget_bytes=8192,
                     chunk_tokens=16)

    def test_benchmark_exact_and_measured(self):
        m = benchmark(self.path)
        self.assertTrue(m["exact"])
        self.assertGreater(m["tokens_per_second"], 0)
        self.assertLessEqual(m["peak_resident_bytes"], m["budget_bytes"])
        self.assertGreater(m["evictions"], 0)


if __name__ == "__main__":
    unittest.main()
