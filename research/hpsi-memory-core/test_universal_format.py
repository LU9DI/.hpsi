import json, os, struct, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from memory_core import IntegrityError, MemoryCore
from universal_format import (UniversalSource, matvec_q8_stream,
                              run_universal, write_universal)
from test_weights_stream import make_file

class T(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.p = make_file(self.td.name)
        self.out = Path(self.td.name) / "uni"
    def tearDown(self): self.td.cleanup()
    def test_01_persistent_manifest_reopen(self):
        m = write_universal(self.p, self.out, tensors=["big"], chunk_bytes=1024)
        self.assertEqual(m["magic"], "HPSI-UNIVERSAL")
        self.assertIsNone(m["gate_claim"])
        src = UniversalSource(self.out)  # fresh process-equivalent reopen
        self.assertEqual(src.manifest()["tensors"], 1)
        self.assertGreater(len(src.blocks), 1)
    def test_02_q8_matvec_close_and_deterministic(self):
        write_universal(self.p, self.out, tensors=["w"], chunk_bytes=1024)
        src = UniversalSource(self.out)
        core = MemoryCore(src, 1024)
        y1 = matvec_q8_stream(core, src, "w", [10, 20])
        y2 = matvec_q8_stream(core, src, "w", [10, 20])
        self.assertEqual(y1, y2)
        self.assertAlmostEqual(y1[0], -10.0, delta=0.2)
        self.assertAlmostEqual(y1[1], 80.0, delta=1.0)
    def test_03_pressure_budget_and_eviction(self):
        out = run_universal(self.p, self.out, "big", budget=2048)
        self.assertLessEqual(out["resident_bytes"], 2048)
        self.assertLessEqual(out["peak_resident_bytes"], 2048)
        self.assertGreater(out["evictions"], 0)
        self.assertIsNone(out["gate_claim"])
        self.assertLess(out["max_rel_err"], 0.05)
    def test_04_tamper_payload_failclosed(self):
        write_universal(self.p, self.out, tensors=["w"], chunk_bytes=1024)
        p = UniversalSource(self.out).dir / "payload.bin"
        data = bytearray(p.read_bytes()); data[0] ^= 1; p.write_bytes(data)
        with self.assertRaises(IntegrityError):
            UniversalSource(self.out)
    def test_05_tamper_manifest_failclosed(self):
        write_universal(self.p, self.out, tensors=["w"], chunk_bytes=1024)
        p = UniversalSource(self.out).dir / "manifest.json"
        m = json.loads(p.read_text()); m["version"] = 99
        p.write_text(json.dumps(m))
        with self.assertRaises((IntegrityError, ValueError)):
            UniversalSource(self.out)
    def test_06_compression_vs_fp16(self):
        out = run_universal(self.p, self.out, "big", budget=8192)
        self.assertGreater(out["ratio_vs_source"], 1.2)
    def test_07_bad_vector_failclosed(self):
        write_universal(self.p, self.out, tensors=["w"], chunk_bytes=1024)
        src = UniversalSource(self.out)
        with self.assertRaises(ValueError):
            matvec_q8_stream(MemoryCore(src, 4096), src, "w", [1])
    @unittest.skipUnless(os.environ.get("HPSI_REAL_SAFETENSORS"),
                         "real weights opt-in")
    def test_08_real_tensor_q8_under_pressure(self):
        out = run_universal(os.environ["HPSI_REAL_SAFETENSORS"], self.out,
                            "gpt_neox.layers.0.attention.dense.weight",
                            budget=8 << 20)
        self.assertLessEqual(out["peak_resident_bytes"], 8 << 20)
        self.assertGreater(out["ratio_vs_source"], 1.2)
        self.assertLess(out["max_rel_err"], 0.02)
        self.assertLessEqual(out["rms_rel_err"], out["tolerance_rms_rel"])
        self.assertTrue(out["within_tolerance"])
        self.assertGreater(out["cosine"], 0.9999)

if __name__ == "__main__":
    unittest.main()
