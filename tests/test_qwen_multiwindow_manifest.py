"""Multi-janela + evidence_manifest do gate Qwen (sem torch/modelo)."""
import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "qwen25_7b_kaggle",
    Path(__file__).resolve().parents[1] / "benchmarks" / "qwen25_7b_kaggle.py")
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)

from hpsi.evidence_manifest import evaluate_evidence_manifest


def _win(ppl, tokens=8184):
    nll = math.log(ppl) * tokens
    return {"ppl": ppl, "mean_nll": math.log(ppl), "nll_sum": nll,
            "tokens": tokens}


class TestWindows(unittest.TestCase):
    def test_windows_disjoint_and_preregistered(self):
        seen = set()
        for w in mod.EVAL_WINDOWS:
            key = (w["split"], w["offset_seqs"], w["seqs"])
            self.assertNotIn(key, seen)
            seen.add(key)
            self.assertNotEqual(w["split"], "train")  # calibracao disjunta
        self.assertEqual(len(mod.EVAL_WINDOWS), 4)
        self.assertEqual(sum(w["seqs"] for w in mod.EVAL_WINDOWS), 32)

    def test_pool_and_deltas_margin(self):
        base = {"per_window": {"a": _win(8.0), "b": _win(10.0)}}
        enc = {"per_window": {"a": _win(8.4), "b": _win(10.6)}}  # +5%, +6%
        base["pooled"] = mod.pool_ppl(base["per_window"])
        enc["pooled"] = mod.pool_ppl(enc["per_window"])
        d = mod.window_deltas(base, enc)
        self.assertAlmostEqual(d["per_window_pct"]["b"], 6.0, places=6)
        self.assertFalse(d["all_within_ceiling"])  # janela estoura = falha
        self.assertLess(d["margin_to_ceiling_pp"], 0)

    def test_deltas_pass_with_margin(self):
        base = {"per_window": {"a": _win(8.2895)}}
        enc = {"per_window": {"a": _win(8.6870)}}  # replica +4,79%
        base["pooled"] = mod.pool_ppl(base["per_window"])
        enc["pooled"] = mod.pool_ppl(enc["per_window"])
        d = mod.window_deltas(base, enc)
        self.assertTrue(d["all_within_ceiling"])
        self.assertAlmostEqual(d["margin_to_ceiling_pp"], 0.21, delta=0.02)


class TestManifest(unittest.TestCase):
    def test_manifest_pass_with_restrictions_g0_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            saved = mod.SHARD_JSON_DIR
            mod.SHARD_JSON_DIR = Path(tmp)
            try:
                names = []
                for i in range(1, 5):
                    shard = f"model-{i:05d}-of-00004.safetensors"
                    name = Path(shard).stem + ".json"
                    names.append(name)
                    (Path(tmp) / name).write_text(json.dumps({
                        "shard": shard, "encoded_bytes": 1000 + i,
                        "encoded_sha256": hashlib.sha256(
                            shard.encode()).hexdigest()}))
                base = {"per_window": {"a": _win(8.2895)}}
                enc = {"per_window": {"a": _win(8.6870)}}
                base["pooled"] = mod.pool_ppl(base["per_window"])
                enc["pooled"] = mod.pool_ppl(enc["per_window"])
                side = lambda ppl, tok: {  # noqa: E731
                    "dtype": "float32", "ppl": ppl,
                    "generation": {"tokens_per_second": tok},
                    "gpu_peak_gb": [9.0, 8.0], "rss_peak_gb": 16.5}
                res = {
                    "compression": 3.878, "revision": "rev", "shard_jsons": names,
                    "source_shard_bytes": 15231271888,
                    "encoded_bytes": 3927584696,
                    "baseline": side(base, 14.78),
                    "encoded_model": side(enc, 14.69),
                    "env": {"hardware": {"gpus": [{"name": "Tesla T4"}]}},
                    "verdict": {"PASSOU": True, "hashes_ok": True}}
                res["ppl_deltas"] = mod.window_deltas(base, enc)
                manifest = mod.build_evidence_manifest(res)
            finally:
                mod.SHARD_JSON_DIR = saved
        verdict = evaluate_evidence_manifest(manifest)
        self.assertEqual(verdict.state, "PASS_WITH_RESTRICTIONS")
        self.assertFalse(verdict.final_go_approved)
        self.assertFalse(manifest["g0_approved"])
        self.assertIn("pendente", manifest["g0_status"])
        self.assertEqual(manifest["measurement"]["tokens_per_side"], 8184)
        self.assertEqual(manifest["measurement"]["dtype_baseline"], "float32")
        self.assertEqual(
            manifest["measurement"]["generation_tokens_per_second"]
            ["baseline"], 14.78)


if __name__ == "__main__":
    unittest.main()
