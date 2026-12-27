import hashlib, json, os, shutil, tempfile, unittest
import numpy as np
from hpsi.memory import attention_core as ac

CFG = dict(layers=4, hidden=64, heads=4, mlp=128, block_rows=16, group=16, seed=5)

class AttentionCoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.manifest = ac.write_dataset(self.dir, **CFG)
        self.x0 = ac.gen_input(8, CFG["hidden"], CFG["seed"])
    def tearDown(self): shutil.rmtree(self.dir)

    def _stream(self, x=None):
        ex = ac.StreamingExecutor(self.dir)
        try: return ex.run(self.x0 if x is None else x)
        finally: ex.close()

    def test_stream_vs_fp32_reference_within_1pct(self):
        y = self._stream()
        ref = ac.fp_reference(
            ac.gen_fp(CFG["layers"], CFG["hidden"], CFG["mlp"], CFG["seed"]),
            self.x0, CFG["heads"])
        rms = np.sqrt(np.mean((y - ref) ** 2)) / np.sqrt(np.mean(ref ** 2))
        self.assertLessEqual(rms, 0.01)
        yb = ac.ResidentFP32Executor(self.dir).run(self.x0)
        self.assertTrue(np.allclose(yb, ref, rtol=1e-5, atol=1e-6))

    def test_determinism_bitwise_3_reps(self):
        hashes = {hashlib.sha256(self._stream().tobytes()).hexdigest()
                  for _ in range(3)}
        self.assertEqual(len(hashes), 1)

    def test_causal_future_token_does_not_change_past(self):
        x2 = self.x0.copy(); x2[-1] += 10.0
        y1, y2 = self._stream(), self._stream(x2)
        self.assertTrue(np.array_equal(y1[:-1], y2[:-1]))
        self.assertFalse(np.array_equal(y1[-1], y2[-1]))

    def test_resident_budget_below_payload_and_fp32(self):
        c = self.manifest["config"]
        resident = ac.resident_budget(c, seq=8)
        self.assertLess(resident, self.manifest["payload_bytes"])
        self.assertLess(resident, ac.fp32_weight_bytes(c))
        ex = ac.StreamingExecutor(self.dir); ex.run(self.x0); ex.close()
        self.assertEqual(ex.peak_slots, 2)

    def test_corruption_fail_closed(self):
        p = os.path.join(self.dir, "payload.bin")
        data = bytearray(open(p, "rb").read()); data[100] ^= 0xFF
        open(p, "wb").write(data)
        ex = ac.StreamingExecutor(self.dir)
        with self.assertRaises(ValueError): ex.run(self.x0)
        ex.close()

    def test_truncation_and_missing_block_fail_closed(self):
        p = os.path.join(self.dir, "payload.bin")
        data = open(p, "rb").read(); open(p, "wb").write(data[:-10])
        with self.assertRaises(ValueError): ac.StreamingExecutor(self.dir)
        open(p, "wb").write(data)
        mp = os.path.join(self.dir, "manifest.json")
        m = json.load(open(mp)); m["blocks"] = m["blocks"][:-1]
        json.dump(m, open(mp, "w"))
        with self.assertRaises(ValueError): ac.StreamingExecutor(self.dir)

    def test_reordered_or_duplicated_block_fail_closed(self):
        mp = os.path.join(self.dir, "manifest.json")
        m = json.load(open(mp))
        m["blocks"][1], m["blocks"][2] = m["blocks"][2], m["blocks"][1]
        json.dump(m, open(mp, "w"))
        with self.assertRaises(ValueError): ac.StreamingExecutor(self.dir)
        ac.write_dataset(self.dir, **CFG)
        m = json.load(open(mp)); m["blocks"][1] = dict(m["blocks"][0])
        json.dump(m, open(mp, "w"))
        with self.assertRaises(ValueError): ac.StreamingExecutor(self.dir)

    def test_layer_alphas_manifest_reproducible_and_validated(self):
        alphas = [0.9995, 1.0, 1.001, 0.999]
        d2 = tempfile.mkdtemp()
        try:
            m1 = ac.write_dataset(self.dir, **CFG, layer_alphas=alphas)
            ac.write_dataset(d2, **CFG, layer_alphas=alphas)
            for name in ("payload.bin", "manifest.json"):
                h = lambda d: hashlib.sha256(
                    open(os.path.join(d, name), "rb").read()).hexdigest()
                self.assertEqual(h(self.dir), h(d2))
            self.assertEqual(m1["config"]["layer_alphas"], alphas)
            y = self._stream()
            self.assertEqual(int(np.isnan(y).sum()) + int(np.isinf(y).sum()), 0)
            with self.assertRaises(ValueError):
                ac.write_dataset(d2, **CFG, layer_alphas=[1.0])
            with self.assertRaises(ValueError):
                ac.write_dataset(d2, **CFG, layer_alphas=[1.0, 0.0, 1.0, 1.0])
        finally:
            shutil.rmtree(d2)

    def test_residual_topk_reproducible_same_codes_scales_and_budget(self):
        d2, d3 = tempfile.mkdtemp(), tempfile.mkdtemp()
        try:
            m_res = ac.write_dataset(d2, **CFG, residual_topk=1)
            ac.write_dataset(d3, **CFG, residual_topk=1)
            for name in ("payload.bin", "manifest.json"):
                h = lambda d: hashlib.sha256(
                    open(os.path.join(d, name), "rb").read()).hexdigest()
                self.assertEqual(h(d2), h(d3))
            self.assertEqual(m_res["config"]["residual_topk"], 1)
            # extra exato: 3 B/grupo (uint8 + FP16) em todos os blocos
            groups = sum(b["rows"] * (b["cols"] // CFG["group"])
                         for b in m_res["blocks"])
            self.assertEqual(m_res["payload_bytes"]
                             - self.manifest["payload_bytes"], 3 * groups)
            # codigos+escalas identicos ao baseline, bloco a bloco
            pb = open(os.path.join(self.dir, "payload.bin"), "rb").read()
            pr = open(os.path.join(d2, "payload.bin"), "rb").read()
            for bb, br in zip(self.manifest["blocks"], m_res["blocks"]):
                n = bb["rows"] * bb["cols"] + \
                    bb["rows"] * (bb["cols"] // CFG["group"]) * 4
                self.assertEqual(pb[bb["offset"]:bb["offset"] + n],
                                 pr[br["offset"]:br["offset"] + n])
            # residente declarado cresce so pelos 2 slots + arange
            res_base = ac.resident_budget(self.manifest["config"], seq=8)
            res_res = ac.resident_budget(m_res["config"], seq=8)
            max_ng = max(b["cols"] for b in m_res["blocks"]) // CFG["group"]
            self.assertEqual(res_res - res_base,
                             2 * CFG["block_rows"] * max_ng * 3 + max_ng * 8)
            self.assertLess(res_res, m_res["payload_bytes"])
            # streaming deterministico, sem NaN/Inf, RMS dentro de 1%
            ex = ac.StreamingExecutor(d2)
            hashes = {hashlib.sha256(ex.run(self.x0).tobytes()).hexdigest()
                      for _ in range(3)}
            y = ex.run(self.x0); ex.close()
            self.assertEqual(len(hashes), 1)
            self.assertEqual(int(np.isnan(y).sum())
                             + int(np.isinf(y).sum()), 0)
            ref = ac.fp_reference(
                ac.gen_fp(CFG["layers"], CFG["hidden"], CFG["mlp"],
                          CFG["seed"]), self.x0, CFG["heads"])
            rms = np.sqrt(np.mean((y - ref) ** 2)) / \
                np.sqrt(np.mean(ref ** 2))
            self.assertLessEqual(rms, 0.01)
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **CFG, residual_topk=2)
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **CFG, residual_topk=0)
        finally:
            shutil.rmtree(d2); shutil.rmtree(d3)

    def test_residual_topk_apply_corrects_largest_error_only(self):
        # 1 linha, 1 grupo de 4: dequant conhecido, residuo no indice 2
        rows, cols, group = 1, 4, 4
        codes = np.array([[10, -20, 30, 40]], dtype=np.int8)
        scales = np.array([[0.01]], dtype=np.float32)
        idx = np.array([[2]], dtype=np.uint8)
        resid = np.array([[0.003]], dtype=np.float16)
        raw = codes.tobytes() + scales.tobytes() + idx.tobytes() \
            + resid.tobytes()
        W = (codes.astype(np.float32) * 0.01).copy()
        ac._apply_residual_topk(memoryview(raw), rows, cols, group, W,
                                np.arange(1))
        expect = codes.astype(np.float32) * 0.01
        expect[0, 2] += np.float32(resid[0, 0])
        self.assertTrue(np.array_equal(W, expect))

    def test_residual_topk_corruption_fail_closed(self):
        d2 = tempfile.mkdtemp()
        try:
            ac.write_dataset(d2, **CFG, residual_topk=1)
            p = os.path.join(d2, "payload.bin")
            data = bytearray(open(p, "rb").read()); data[-1] ^= 0xFF
            open(p, "wb").write(data)
            ex = ac.StreamingExecutor(d2)
            with self.assertRaises(ValueError): ex.run(self.x0)
            ex.close()
        finally:
            shutil.rmtree(d2)

    def test_asymmetric_g32_same_payload_reproducible_and_validated(self):
        d2, d3 = tempfile.mkdtemp(), tempfile.mkdtemp()
        try:
            kw = dict(CFG, group=32, asymmetric=1)
            m = ac.write_dataset(d2, **kw)
            ac.write_dataset(d3, **kw)
            for name in ("payload.bin", "manifest.json"):
                h = lambda d: hashlib.sha256(
                    open(os.path.join(d, name), "rb").read()).hexdigest()
                self.assertEqual(h(d2), h(d3))
            self.assertEqual(m["config"]["asymmetric"], 1)
            # pacote byte-igual: 8 B/grupo32 == 4 B/grupo16 do baseline
            self.assertEqual(m["payload_bytes"],
                             self.manifest["payload_bytes"])
            self.assertEqual(ac.resident_budget(m["config"], seq=8),
                             ac.resident_budget(self.manifest["config"], seq=8))
            ex = ac.StreamingExecutor(d2)
            hashes = {hashlib.sha256(ex.run(self.x0).tobytes()).hexdigest()
                      for _ in range(3)}
            y = ex.run(self.x0); ex.close()
            self.assertEqual(len(hashes), 1)
            self.assertEqual(int(np.isnan(y).sum())
                             + int(np.isinf(y).sum()), 0)
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **dict(CFG, asymmetric=2))
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **dict(CFG, asymmetric=1,
                                            residual_topk=1))
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **dict(CFG, asymmetric=1,
                                            layer_alphas=[1.0] * CFG["layers"]))
        finally:
            shutil.rmtree(d2); shutil.rmtree(d3)

    def test_shared_zp_min_implicito_payload_e_validacao(self):
        d2, d3 = tempfile.mkdtemp(), tempfile.mkdtemp()
        try:
            m = ac.write_dataset(d2, **CFG, shared_zp=1)
            ac.write_dataset(d3, **CFG, shared_zp=1)
            for name in ("payload.bin", "manifest.json"):
                h = lambda d: hashlib.sha256(
                    open(os.path.join(d, name), "rb").read()).hexdigest()
                self.assertEqual(h(d2), h(d3))
            self.assertEqual(m["config"]["shared_zp"], 1)
            # metadado exato 2 B/grupo + 4 B/bloco < baseline 4 B/grupo
            groups = sum(b["rows"] * (b["cols"] // 16) for b in m["blocks"])
            weights = sum(b["rows"] * b["cols"] for b in m["blocks"])
            self.assertEqual(m["payload_bytes"] - weights,
                             2 * groups + 4 * len(m["blocks"]))
            self.assertLess(m["payload_bytes"],
                            self.manifest["payload_bytes"])
            ex = ac.StreamingExecutor(d2)
            hashes = {hashlib.sha256(ex.run(self.x0).tobytes()).hexdigest()
                      for _ in range(3)}
            y = ex.run(self.x0); ex.close()
            self.assertEqual(len(hashes), 1)
            self.assertEqual(int(np.isnan(y).sum())
                             + int(np.isinf(y).sum()), 0)
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **CFG, shared_zp=2)
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **dict(CFG, group=32), shared_zp=1)
            with self.assertRaises(ValueError):
                ac.write_dataset(d3, **CFG, shared_zp=1, asymmetric=1)
        finally:
            shutil.rmtree(d2); shutil.rmtree(d3)

    def test_shared_zp_dequant_min_derivado_sem_guardar(self):
        # 1 linha, 1 grupo de 4: u=0.001, k=10 -> s=0.01, zp=100 ->
        # min_implicito=-1.0 (nao guardado); W=(codigo-100)*0.01
        codes = np.array([[0, 100, 150, 255]], dtype=np.uint8)
        raw = (codes.tobytes() + np.array([10], dtype=np.uint8).tobytes()
               + np.array([100], dtype=np.uint8).tobytes()
               + np.float32(0.001).tobytes())
        out = np.empty((1, 4), dtype=np.float32)
        W = ac._dequant_shared_zp(memoryview(raw), 1, 4, 4, out)
        expect = (codes.astype(np.float32) - 100) * np.float32(0.01)
        self.assertTrue(np.allclose(W, expect, rtol=1e-6, atol=1e-7))

    def test_stochastic_feedback_payload_escalas_e_validacao(self):
        d_off, d_on, d_on2 = (tempfile.mkdtemp() for _ in range(3))
        try:
            stats = {}
            m_off = ac.write_dataset(d_off, **CFG, stochastic_feedback=0)
            m_on = ac.write_dataset(d_on, **CFG, stochastic_feedback=1,
                                    encode_stats=stats)
            ac.write_dataset(d_on2, **CFG, stochastic_feedback=1)
            for name in ("payload.bin", "manifest.json"):
                h = lambda d: hashlib.sha256(
                    open(os.path.join(d, name), "rb").read()).hexdigest()
                self.assertEqual(h(d_on), h(d_on2))  # seed fixa
            # payload/metadado/residente identicos ao baseline e ao controle
            self.assertEqual(m_on["payload_bytes"],
                             self.manifest["payload_bytes"])
            self.assertEqual(m_off["payload_bytes"],
                             self.manifest["payload_bytes"])
            self.assertEqual(ac.resident_budget(m_on["config"], seq=8),
                             ac.resident_budget(self.manifest["config"], seq=8))
            # escalas byte-identicas bloco a bloco (so codigos mudam)
            pb = open(os.path.join(self.dir, "payload.bin"), "rb").read()
            for d, m in ((d_off, m_off), (d_on, m_on)):
                p = open(os.path.join(d, "payload.bin"), "rb").read()
                for bb, bv in zip(self.manifest["blocks"], m["blocks"]):
                    n_codes = bb["rows"] * bb["cols"]
                    n_scales = bb["rows"] * (bb["cols"] // CFG["group"]) * 4
                    self.assertEqual(
                        pb[bb["offset"] + n_codes:
                           bb["offset"] + n_codes + n_scales],
                        p[bv["offset"] + n_codes:
                          bv["offset"] + n_codes + n_scales])
            # acumulador FP16 limitado: sem acumulo alem de 1 escala
            self.assertLessEqual(stats["max_abs_acc_sobre_escala"], 1.001)
            self.assertLessEqual(stats["max_abs_acc_final_sobre_escala"], 1.001)
            self.assertEqual(stats["acumulador_bytes"],
                             CFG["block_rows"] * (128 // CFG["group"]) * 2)
            ex = ac.StreamingExecutor(d_on)
            hashes = {hashlib.sha256(ex.run(self.x0).tobytes()).hexdigest()
                      for _ in range(3)}
            y = ex.run(self.x0); ex.close()
            self.assertEqual(len(hashes), 1)
            self.assertEqual(int(np.isnan(y).sum())
                             + int(np.isinf(y).sum()), 0)
            with self.assertRaises(ValueError):
                ac.write_dataset(d_on2, **CFG, stochastic_feedback=2)
            with self.assertRaises(ValueError):
                ac.write_dataset(d_on2, **CFG, stochastic_feedback=1,
                                 residual_topk=1)
            with self.assertRaises(ValueError):
                ac.write_dataset(d_on2, **CFG, stochastic_feedback=0,
                                 asymmetric=1)
        finally:
            shutil.rmtree(d_off); shutil.rmtree(d_on); shutil.rmtree(d_on2)

    def test_bad_input_shape_fail_closed(self):
        ex = ac.StreamingExecutor(self.dir)
        with self.assertRaises(ValueError):
            ex.run(np.zeros((8, CFG["hidden"] + 1), dtype=np.float32))
        ex.close()

if __name__ == "__main__":
    unittest.main()
