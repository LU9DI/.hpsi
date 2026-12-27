"""P1 fixes from GPT review: CRC, single-flight, stream shutdown,
Windows resource, transactional manifest publish."""
import hashlib, sys, tempfile, threading, time, unittest, zlib
from pathlib import Path
from hpsi.memory import memory_core
from hpsi.memory.memory_core import FileBlockSource, IntegrityError, MemoryCore
from tests.test_weights_stream import make_file
from hpsi.memory.universal_format import UniversalSource, write_universal
from hpsi.memory.weights_stream import SafetensorsSource


class SlowSource:
    """Counts raw reads; each read sleeps so misses overlap."""
    def __init__(self, inner, delay=0.05):
        self.inner = inner; self.blocks = inner.blocks
        self.delay = delay; self.reads = 0; self._lock = threading.Lock()
    def read_raw(self, meta):
        with self._lock: self.reads += 1
        time.sleep(self.delay)
        return self.inner.read_raw(meta)
    def verify(self, meta, data): self.inner.verify(meta, data)


class T(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.src = FileBlockSource(Path(self.td.name) / "blocks.bin")
        for i in range(8):
            self.src.add_block(bytes([i + 1]) * 1024)
    def tearDown(self):
        self.src.close(); self.td.cleanup()

    def test_single_flight_same_block(self):
        slow = SlowSource(self.src)
        core = MemoryCore(slow, 8192)
        out, errs = [], []
        def worker():
            try: out.append(core.get(3))
            except BaseException as e: errs.append(e)
        threads = [threading.Thread(target=worker) for _ in range(16)]
        for t in threads: t.start()
        for t in threads: t.join(timeout=10)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errs, [])
        self.assertEqual(out, [bytes([4]) * 1024] * 16)
        self.assertEqual(slow.reads, 1)               # loaded once
        self.assertEqual(core.resident_bytes, 1024)   # accounted once
        self.assertEqual(core.telemetry.misses, 1)
        self.assertEqual(core.telemetry.hits, 15)

    def test_single_flight_error_shared(self):
        p = Path(self.td.name) / "blocks.bin"
        d = bytearray(p.read_bytes()); d[0] ^= 1; p.write_bytes(d)
        core = MemoryCore(SlowSource(self.src, 0.02), 8192)
        errs = []
        def worker():
            try: core.get(0)
            except IntegrityError as e: errs.append(e)
        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads: t.start()
        for t in threads: t.join(timeout=10)
        self.assertEqual(len(errs), 8)
        self.assertEqual(core.resident_bytes, 0)

    def test_stream_break_no_hang(self):
        core = MemoryCore(SlowSource(self.src, 0.02), 8192)
        gen = core.stream_concurrent(range(8), prefetch=1, workers=1)
        self.assertEqual(next(gen)[0], 0)
        t0 = time.perf_counter(); gen.close()
        self.assertLess(time.perf_counter() - t0, 5)
        deadline = time.time() + 5
        while time.time() < deadline and any(
                t.name == "hpsi-stream-producer" and t.is_alive()
                for t in threading.enumerate()):
            time.sleep(0.01)
        self.assertFalse(any(t.name == "hpsi-stream-producer"
                             and t.is_alive()
                             for t in threading.enumerate()))

    def test_stream_compute_exception_no_hang(self):
        core = MemoryCore(SlowSource(self.src, 0.02), 8192)
        def boom(bid, data): raise RuntimeError("compute boom")
        t0 = time.perf_counter()
        with self.assertRaises(RuntimeError):
            list(core.stream_concurrent(range(8), prefetch=1, workers=1,
                                        compute=boom))
        self.assertLess(time.perf_counter() - t0, 5)

    def test_resource_optional(self):
        # Import must not require POSIX resource (Windows); telemetry
        # snapshot works regardless, rlimit fails explicitly if absent.
        snap = MemoryCore(self.src, 4096).telemetry.snapshot()
        self.assertIn("rss_max_bytes", snap)
        if memory_core.resource is None:
            with self.assertRaises(RuntimeError):
                memory_core.apply_rlimit_as(1 << 30)

    def test_weights_crc_pin_detects_corruption(self):
        p = make_file(self.td.name)
        src = SafetensorsSource(p, chunk_bytes=1024)
        core = MemoryCore(src, 1024)
        a = core.get(0)
        crc, sha = src.pinned_hashes()[0]
        self.assertEqual(crc, zlib.crc32(a) & 0xffffffff)
        self.assertEqual(sha, hashlib.sha256(a).hexdigest())
        for i in range(1, len(src.blocks)): core.get(i)  # evict block 0
        raw = bytearray(p.read_bytes())
        raw[src.blocks[0].offset] ^= 1; p.write_bytes(raw)
        with self.assertRaises(IntegrityError):
            core.get(0)

    def test_weights_expected_hashes_first_read(self):
        p = make_file(self.td.name)
        bad = {0: (0, "0" * 64)}
        src = SafetensorsSource(p, chunk_bytes=1024, expected_hashes=bad)
        with self.assertRaises(IntegrityError):
            MemoryCore(src, 4096).get(0)

    def test_manifest_transactional_publish(self):
        p = make_file(self.td.name)
        out = Path(self.td.name) / "uni"
        m1 = write_universal(p, out, tensors=["w"], chunk_bytes=1024)
        self.assertEqual((out / "CURRENT").read_text().strip(),
                         m1["manifest_sha256"])
        self.assertEqual(UniversalSource(out).manifest()["tensors"], 1)
        # Interrupted next write: partial staging must not affect reader.
        staging = out / ".staging-deadbeef"; staging.mkdir()
        (staging / "payload.bin").write_bytes(b"partial")
        self.assertEqual(UniversalSource(out).manifest()["tensors"], 1)
        # Second publish switches CURRENT atomically to new generation.
        m2 = write_universal(p, out, tensors=["big"], chunk_bytes=1024)
        self.assertNotEqual(m1["manifest_sha256"], m2["manifest_sha256"])
        self.assertEqual((out / "CURRENT").read_text().strip(),
                         m2["manifest_sha256"])
        src = UniversalSource(out)
        self.assertEqual(src.dir.name, m2["manifest_sha256"])
        self.assertGreater(len(src.blocks), 1)
        # Previous generation retained, not mixed/deleted.
        self.assertTrue((out / "generations" / m1["manifest_sha256"]
                         / "manifest.json").is_file())

    def test_manifest_bad_current_failclosed(self):
        p = make_file(self.td.name)
        out = Path(self.td.name) / "uni"
        write_universal(p, out, tensors=["w"], chunk_bytes=1024)
        (out / "CURRENT").write_text("../escape\n")
        with self.assertRaises(IntegrityError):
            UniversalSource(out)


if __name__ == "__main__":
    unittest.main()
