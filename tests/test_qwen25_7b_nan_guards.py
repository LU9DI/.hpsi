"""Guardas anti-NaN do gate Qwen2.5-7B Kaggle (run 2026-12-18).

Sem torch/modelo: so numpy + filesystem temporario. Cobre a causa raiz
(FP16 em modelo nativo BF16) por inspecao da selecao de dtype e o
reuso fail-closed do encodado (rerun so PPL proibido p/ artefato
contaminado com rel_mse NaN, como o da run NaN).
"""
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "qwen25_7b_kaggle",
    Path(__file__).resolve().parents[1] / "benchmarks" / "qwen25_7b_kaggle.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


class TestDtypeSelection(unittest.TestCase):
    def test_model_never_loaded_fp16(self):
        src = Path(mod.__file__).read_text()
        load = src[src.index("def load_model"):src.index("def perplexity")]
        self.assertNotIn("torch.float16", load)
        self.assertIn("bfloat16", load)   # BF16 quando suportado
        self.assertIn("float32", load)    # T4 sem BF16: FP32 + offload
        self.assertIn("is_bf16_supported", load)

    def test_ppl_and_moments_fail_closed_on_nonfinite(self):
        src = Path(mod.__file__).read_text()
        self.assertIn("math.isfinite(seq_nll)", src)
        self.assertIn("np.isfinite(m).all()", src)
        self.assertIn("math.isfinite(rel)", src)


class TestEncodeFinite(unittest.TestCase):
    def test_encode_decode_synthetic_finite(self):
        rng = np.random.default_rng(0)
        w = (rng.standard_normal((512, 256)) * 0.02).astype(np.float32)
        moments = np.abs(rng.standard_normal(256)) + 0.1
        enc = mod.encode_tensor(w, moments, np.random.default_rng(1))
        self.assertTrue(math.isfinite(enc["rel_mse"]))
        self.assertLess(enc["rel_mse"], 0.5)
        rec = mod.decode_tensor(enc, w.shape)
        self.assertTrue(np.isfinite(rec).all())

    def test_encode_rejects_nan_moments(self):
        rng = np.random.default_rng(0)
        w = (rng.standard_normal((512, 128)) * 0.02).astype(np.float32)
        moments = np.ones(128)
        moments[3] = np.nan  # momento contaminado estilo run NaN
        with self.assertRaises(RuntimeError):
            mod.encode_tensor(w, moments, np.random.default_rng(1))


class TestReuseGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self._saved = (mod.ENC_DIR, mod.SHARD_JSON_DIR)
        mod.ENC_DIR = root / "encoded"
        mod.SHARD_JSON_DIR = root / "shards"
        mod.ENC_DIR.mkdir(parents=True)
        mod.SHARD_JSON_DIR.mkdir(parents=True)
        self.tensors = {}

    def tearDown(self):
        mod.ENC_DIR, mod.SHARD_JSON_DIR = self._saved
        self.tmp.cleanup()

    def _write_artifact(self, rel_mse=0.01, sha_ok=True):
        for i in range(1, 5):
            shard = f"model-{i:05d}-of-00004.safetensors"
            name = f"model.layers.{i}.weight"
            self.tensors[name] = {"shard": shard, "shape": [512, 128],
                                  "encoded": True}
            enc = mod.ENC_DIR / shard.replace(".safetensors",
                                              ".hpsi.safetensors")
            enc.write_bytes(b"fake-encoded-" + shard.encode())
            digest = hashlib.sha256(enc.read_bytes()).hexdigest()
            (mod.SHARD_JSON_DIR / (Path(shard).stem + ".json")).write_text(
                json.dumps({"encoded_sha256": digest if sha_ok else "0" * 64,
                            "tensors": {name: {"encoded": True,
                                               "rel_mse": rel_mse}}}))
        (mod.ENC_DIR / "index.json").write_text(json.dumps(
            {"model": mod.MODEL_ID, "revision": "rev-teste",
             "tensors": self.tensors}))

    def test_reuse_ok_when_finite_and_hash_matches(self):
        self._write_artifact()
        info = mod.validate_reuse_encoded()
        self.assertEqual(info["tensors_checked"], 4)
        self.assertEqual(info["revision"], "rev-teste")

    def test_reuse_rejected_when_rel_mse_nan(self):
        self._write_artifact(rel_mse=float("nan"))  # artefato da run NaN
        with self.assertRaises(RuntimeError):
            mod.validate_reuse_encoded()

    def test_reuse_rejected_when_hash_diverges(self):
        self._write_artifact(sha_ok=False)
        with self.assertRaises(RuntimeError):
            mod.validate_reuse_encoded()

    def test_reuse_rejected_when_missing(self):
        with self.assertRaises(RuntimeError):
            mod.validate_reuse_encoded()


if __name__ == "__main__":
    unittest.main()
