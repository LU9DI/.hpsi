"""Adaptador Pythia real do DNM: checkpoint sintetico minusculo.

Sem pesos de terceiros e sem download: o teste escreve um
safetensors GPT-NeoX minusculo (pesos aleatorios semeados) e prova
forward deterministico, fail-closed e geracao fim-a-fim
draft->servidor com RTT injetado. Qualidade/alpha de modelo real
nao sao alegados aqui (benchmark local documentado a parte).
"""
import json
import struct
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:  # extra memory ausente: skip honesto, nao PASS
    np = None


def _write_checkpoint(root: Path, *, layers=2, hidden=32, heads=4,
                      vocab=50, seed=7):
    rng = np.random.default_rng(seed)
    inter = 4 * hidden
    tensors = {}

    def add(name, shape, scale=0.05):
        tensors[name] = (rng.standard_normal(shape) * scale).astype("<f4")

    add("gpt_neox.embed_in.weight", (vocab, hidden), 0.1)
    add("embed_out.weight", (vocab, hidden), 0.1)
    for layer in range(layers):
        p = f"gpt_neox.layers.{layer}."
        for ln in ("input_layernorm", "post_attention_layernorm"):
            tensors[p + ln + ".weight"] = np.ones(hidden, dtype="<f4")
            tensors[p + ln + ".bias"] = np.zeros(hidden, dtype="<f4")
        add(p + "attention.query_key_value.weight", (3 * hidden, hidden))
        tensors[p + "attention.query_key_value.bias"] = np.zeros(
            3 * hidden, dtype="<f4")
        add(p + "attention.dense.weight", (hidden, hidden))
        tensors[p + "attention.dense.bias"] = np.zeros(hidden, dtype="<f4")
        add(p + "mlp.dense_h_to_4h.weight", (inter, hidden))
        tensors[p + "mlp.dense_h_to_4h.bias"] = np.zeros(inter, dtype="<f4")
        add(p + "mlp.dense_4h_to_h.weight", (hidden, inter))
        tensors[p + "mlp.dense_4h_to_h.bias"] = np.zeros(hidden, dtype="<f4")
    tensors["gpt_neox.final_layer_norm.weight"] = np.ones(hidden, dtype="<f4")
    tensors["gpt_neox.final_layer_norm.bias"] = np.zeros(hidden, dtype="<f4")

    header, blobs, offset = {}, [], 0
    for name, arr in tensors.items():
        data = arr.tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape),
                        "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    header_bytes = json.dumps(header).encode()
    root.mkdir(parents=True)
    (root / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(blobs))
    (root / "config.json").write_text(json.dumps({
        "model_type": "gpt_neox", "num_hidden_layers": layers,
        "hidden_size": hidden, "num_attention_heads": heads,
        "vocab_size": vocab, "rotary_pct": 0.25,
        "use_parallel_residual": True}))


@unittest.skipIf(np is None, "numpy (extra memory) ausente")
class PythiaAdapterTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        _write_checkpoint(self.root / "draft", seed=7)
        _write_checkpoint(self.root / "target", seed=11)

    def tearDown(self):
        self._tmp.cleanup()

    def test_forward_shape_deterministic(self):
        from hpsi.memory.dnm_pythia import PythiaForward
        fwd = PythiaForward(self.root / "draft")
        a = fwd([1, 2, 3])
        b = fwd([1, 2, 3])
        self.assertEqual(len(a), 3)
        self.assertEqual(len(a[0]), 50)
        self.assertEqual(a, b)

    def test_fail_closed(self):
        from hpsi.memory.dnm_pythia import PythiaAdapterError, PythiaForward
        with self.assertRaises(PythiaAdapterError):
            PythiaForward(self.root / "nao-existe")
        bad = self.root / "bad"
        bad.mkdir()
        (bad / "config.json").write_text(json.dumps({"model_type": "llama"}))
        with self.assertRaises(PythiaAdapterError):
            PythiaForward(bad)
        fwd = PythiaForward(self.root / "draft")
        with self.assertRaises(PythiaAdapterError):
            fwd([999])

    def test_projection_math(self):
        from hpsi.memory.dnm_pythia import projected_tokens_per_s
        # 3,4 tokens/rajada, RTT 50 ms + verify 5 ms -> ~61,8 tok/s teto
        self.assertAlmostEqual(
            projected_tokens_per_s(3.4, draft_s=0.0, rtt_ms=50,
                                   verify_s=0.005), 61.82, places=2)
        with self.assertRaises(ValueError):
            projected_tokens_per_s(0, draft_s=0, rtt_ms=50, verify_s=0)

    def test_benchmark_e2e_injected_rtt(self):
        from hpsi.memory.dnm_pythia import benchmark
        result = benchmark(self.root / "draft", self.root / "target",
                           [1, 2, 3, 4], rtt_ms_list=(0, 25),
                           max_tokens=8, burst_k=4)
        self.assertEqual([r["rtt_injected_ms"] for r in result["rows"]],
                         [0, 25])
        for row in result["rows"]:
            self.assertEqual(row["measured"]["tokens"], 8)
            self.assertGreater(row["measured"]["tokens_per_burst"], 0)
            self.assertGreater(row["projected_tokens_per_s"], 0)
        # RTT injetado aparece no p50 medido da rajada
        self.assertGreaterEqual(result["rows"][1]["measured"]["rtt_p50_ms"],
                                25)


if __name__ == "__main__":
    unittest.main()
