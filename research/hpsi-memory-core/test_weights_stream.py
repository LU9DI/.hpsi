import json, os, struct, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from memory_core import MemoryCore
from weights_stream import SafetensorsSource, matvec_fp16_stream, run_real

def make_file(td):
    # w: [[1,-1],[2,3]] f16 ; big: 4096 f16 ones (chunking/pressure)
    w = struct.pack("<4e", 1, -1, 2, 3); big = struct.pack("<4096e", *([1.0]*4096))
    header = {"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, len(w)]},
              "big": {"dtype": "F16", "shape": [64, 64],
                      "data_offsets": [len(w), len(w)+len(big)]}}
    hb = json.dumps(header).encode(); p = Path(td)/"m.safetensors"
    p.write_bytes(struct.pack("<Q", len(hb)) + hb + w + big); return p

class T(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.p = make_file(self.td.name)
    def tearDown(self): self.td.cleanup()
    def test_01_header_and_chunks(self):
        s = SafetensorsSource(self.p, chunk_bytes=1024)
        self.assertEqual(s.manifest()["tensors"], 2)
        self.assertGreater(len(s.tensor_blocks("big")), 1)
    def test_02_matvec_exact_under_pressure(self):
        s = SafetensorsSource(self.p, chunk_bytes=1024)
        core = MemoryCore(s, 1024)
        self.assertEqual(matvec_fp16_stream(core, s, "w", [10, 20]), (-10.0, 80.0))
        self.assertLessEqual(core.resident_bytes, 1024)
    def test_03_stream_all_budget_bounded(self):
        out = run_real(self.p, budget=2048, tensor="big")
        self.assertLessEqual(out["resident_bytes"], 2048)
        self.assertGreater(out["evictions"], 0); self.assertIsNone(out["gate_claim"])
        self.assertEqual(out["matvec"]["shape"], [64, 64])
    def test_04_reread_after_eviction_integrity(self):
        s = SafetensorsSource(self.p, chunk_bytes=1024)
        core = MemoryCore(s, 1024)
        a = core.get(0)
        for i in range(1, len(s.blocks)): core.get(i)
        self.assertEqual(core.get(0), a)
    def test_05_bad_vector_failclosed(self):
        s = SafetensorsSource(self.p)
        with self.assertRaises(ValueError):
            matvec_fp16_stream(MemoryCore(s, 4096), s, "w", [1])
    @unittest.skipUnless(os.environ.get("HPSI_REAL_SAFETENSORS"), "real weights opt-in")
    def test_06_real_weights_pressure(self):
        out = run_real(os.environ["HPSI_REAL_SAFETENSORS"],
                       budget=8 << 20, max_blocks=64)
        self.assertLessEqual(out["resident_bytes"], 8 << 20)
        self.assertEqual(out["blocks_streamed"], 64)

if __name__ == "__main__": unittest.main()
