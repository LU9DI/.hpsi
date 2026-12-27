import os, subprocess, sys, tempfile, time, unittest
from pathlib import Path
from hpsi.memory.memory_core import (AdmissionError, ExecutionCore, FileBlockSource,
                         IntegrityError, MemoryCore, Telemetry, bytes_per_token)

def make(n=8, size=1024):
    td = tempfile.TemporaryDirectory()
    src = FileBlockSource(Path(td.name)/"blocks.bin")
    for i in range(n): src.add_block(bytes([i+1])*size)
    return td, src

class T(unittest.TestCase):
    def setUp(self): self.td, self.src = make()
    def tearDown(self): self.src.close(); self.td.cleanup()
    def core(self, budget=4096, **kw): return MemoryCore(self.src, budget, **kw)
    # baseline streaming/integrity
    def test_01_get_exact(self): self.assertEqual(self.core().get(3), bytes([4])*1024)
    def test_02_hit_no_reread(self):
        c=self.core(); c.get(0); b=c.telemetry.bytes_read; c.get(0)
        self.assertEqual(c.telemetry.bytes_read,b); self.assertEqual(c.telemetry.hits,1)
    def test_03_stream_order(self):
        self.assertEqual([i for i,_ in self.core().stream([2,0,1])],[2,0,1])
    def test_04_integrity_corrupt_fails(self):
        p=Path(self.td.name)/"blocks.bin"; d=bytearray(p.read_bytes()); d[0]^=255; p.write_bytes(d)
        with self.assertRaises(IntegrityError): self.core().get(0)
    def test_05_empty_block_rejected(self):
        with self.assertRaises(ValueError): self.src.add_block(b"")
    def test_06_budget_positive(self):
        with self.assertRaises(ValueError): MemoryCore(self.src,0)
    # 1) pressure/admission/eviction/recovery
    def test_07_resident_never_exceeds(self):
        c=self.core(3072)
        for i in range(8): c.get(i); self.assertLessEqual(c.resident_bytes,3072)
    def test_08_lru_eviction(self):
        c=self.core(2048); c.get(0); c.get(1); c.get(0); c.get(2)
        self.assertGreaterEqual(c.telemetry.evictions,1)
        b=c.telemetry.bytes_read; c.get(0); self.assertEqual(c.telemetry.bytes_read,b)
    def test_09_pinned_not_evicted(self):
        c=self.core(2048); c.pin(0); c.get(0); c.get(1); c.get(2)
        b=c.telemetry.bytes_read; c.get(0); self.assertEqual(c.telemetry.bytes_read,b)
    def test_10_admission_pinned_full(self):
        c=self.core(1024); c.pin(0); c.get(0)
        with self.assertRaises(AdmissionError): c.get(1)
        self.assertEqual(c.telemetry.admissions_rejected,1)
    def test_11_oversized_rejected(self):
        with self.assertRaises(AdmissionError): self.core(512).get(0)
    def test_12_oversized_bypass_optin(self):
        c=self.core(512,allow_oversized_bypass=True)
        self.assertEqual(len(c.get(0)),1024); self.assertEqual(c.telemetry.bypasses,1)
        self.assertEqual(c.resident_bytes,0)
    def test_13_recovery_after_eviction(self):
        c=self.core(1024); a=c.get(0); c.get(1); self.assertEqual(c.get(0),a)
    def test_14_rss_guard_evicts(self):
        c=self.core(8192,rss_limit_bytes=1); c.get(0); c.get(1)
        self.assertLess(c.resident_bytes,8192)
    def test_15_unpin_allows_eviction(self):
        c=self.core(1024); c.pin(0); c.get(0); c.unpin(0); c.get(1)
        self.assertEqual(c.resident_bytes,1024)
    def test_16_rlimit_subprocess(self):
        code=("import resource,sys; sys.path.insert(0,%r);"
              "from hpsi.memory.memory_core import apply_rlimit_as; apply_rlimit_as(512*1024*1024);"
              "x=bytearray(64*1024*1024); print(len(x))") % str(Path(__file__).resolve().parents[1])
        r=subprocess.run([sys.executable,"-c",code],capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stderr)
    # 2) concurrent streaming
    def test_17_concurrent_order_exact(self):
        c=self.core(8192)
        out=[(i,r) for i,_,r in c.stream_concurrent(range(8),
             compute=lambda b,d: ExecutionCore.checksum(d))]
        seq=[(i,ExecutionCore.checksum(bytes([i+1])*1024)) for i in range(8)]
        self.assertEqual(out,seq)
    def test_18_concurrent_overlap_measured(self):
        c=self.core(8192)
        list(c.stream_concurrent(range(8),compute=lambda b,d: time.sleep(.01)))
        s=c.telemetry.snapshot()
        self.assertGreater(s["compute_s"],0); self.assertGreaterEqual(s["overlap_s"],0)
    def test_19_concurrent_error_propagates(self):
        p=Path(self.td.name)/"blocks.bin"; d=bytearray(p.read_bytes()); d[0]^=1; p.write_bytes(d)
        with self.assertRaises(IntegrityError):
            list(self.core(8192).stream_concurrent([0,1]))
    def test_20_telemetry_fields(self):
        c=self.core(); c.get(0); s=c.telemetry.snapshot()
        for k in ("rss_max_bytes","page_faults_minor","page_faults_major",
                  "bytes_read","latency_p50_s","latency_p95_s","io_blocked_s"):
            self.assertIn(k,s)
        self.assertEqual(s["bytes_read"],1024); self.assertGreater(s["rss_max_bytes"],0)
    # 3) execution core
    def test_21_checksum_deterministic(self):
        self.assertEqual(ExecutionCore.checksum(b"abc"),ExecutionCore.checksum(b"abc"))
        self.assertNotEqual(ExecutionCore.checksum(b"abc"),ExecutionCore.checksum(b"abd"))
    def test_22_matvec_i8_exact(self):
        data=bytes([1,255,2,3])  # [[1,-1],[2,3]] x [10,20] = [-10,80]
        self.assertEqual(ExecutionCore.matvec_i8(data,2,2,[10,20]),(-10,80))
    def test_23_matvec_shape_failclosed(self):
        with self.assertRaises(ValueError): ExecutionCore.matvec_i8(b"ab",2,2,[1,2])
        with self.assertRaises(ValueError): ExecutionCore.matvec_i8(b"abcd",2,2,[1])
    def test_24_sum_squares_i8(self):
        self.assertEqual(ExecutionCore.sum_squares_i8(bytes([255,2])),5)
    def test_25_execution_stream_matches_sequential(self):
        a=ExecutionCore.run_stream(self.core(8192),range(8),concurrent=True)
        b=ExecutionCore.run_stream(self.core(8192),range(8),concurrent=False)
        self.assertEqual(a,b)
    def test_27_telemetry_p99_and_bytes_per_token(self):
        t=Telemetry(bytes_read=8192, latencies_s=[i/1000 for i in range(1,101)])
        s=t.snapshot()
        self.assertEqual(s["latency_samples"],100)
        self.assertLessEqual(s["latency_p50_s"],s["latency_p95_s"])
        self.assertLessEqual(s["latency_p95_s"],s["latency_p99_s"])
        self.assertLessEqual(s["latency_p99_s"],s["latency_max_s"])
        self.assertIsNone(s["bytes_per_token"])  # no tokens recorded: honest None
        t.record_tokens(4); s=t.snapshot()
        self.assertEqual(s["tokens_processed"],4)
        self.assertEqual(s["bytes_per_token"],2048.0)
    def test_28_record_tokens_validation_and_core(self):
        c=self.core(2048)
        for bad in (0,-1,1.5):
            with self.assertRaises(ValueError): c.record_tokens(bad)
        for i in range(8): c.get(i)  # pressure: evictions under 2KiB budget
        c.record_tokens(2); s=c.telemetry.snapshot()
        self.assertGreater(s["evictions"],0)
        self.assertEqual(s["bytes_per_token"],s["bytes_read"]/2)
        self.assertIn("latency_p99_s",s)
        self.assertEqual(bytes_per_token(100,0),None)
        with self.assertRaises(ValueError): bytes_per_token(100,-1)
    def test_26_pressure_plus_execution(self):
        c=self.core(2048); out=ExecutionCore.run_stream(c,range(8),concurrent=False)
        self.assertEqual(len(out),8); self.assertLessEqual(c.resident_bytes,2048)
        self.assertGreater(c.telemetry.evictions,0)

if __name__=="__main__": unittest.main()
