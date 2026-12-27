import json, math, os, struct, sys, tempfile, unittest
from hpsi.memory.layer_stream import FP16Backend, Q8Backend, layer_forward, deterministic_input
from hpsi.memory.universal_format import write_universal

H, HEADS, RD, INTER = 1024, 16, 16, 4096
def synth(path):
    # Tiny values but real Pythia shapes would be slow in unit tests; use
    # hidden=64 via monkey-sized tensors and matching forward params.
    h, inter, heads, rd = 64, 256, 4, 8
    tensors = {}
    def add(name, shape, scale=0.05):
        n = 1
        for d in shape: n *= d
        tensors[name] = (shape, [(((i * 37) % 89) - 44) / 44.0 * scale
                                 for i in range(n)])
    p = "gpt_neox.layers.0"
    add(f"{p}.input_layernorm.weight", [h], 0.2)
    add(f"{p}.input_layernorm.bias", [h], 0.01)
    add(f"{p}.post_attention_layernorm.weight", [h], 0.2)
    add(f"{p}.post_attention_layernorm.bias", [h], 0.01)
    add(f"{p}.attention.query_key_value.weight", [3 * h, h])
    add(f"{p}.attention.query_key_value.bias", [3 * h], 0.01)
    add(f"{p}.attention.dense.weight", [h, h])
    add(f"{p}.attention.dense.bias", [h], 0.01)
    add(f"{p}.attention.rotary_emb.inv_freq", [rd // 2], 0.5)
    add(f"{p}.mlp.dense_h_to_4h.weight", [inter, h])
    add(f"{p}.mlp.dense_h_to_4h.bias", [inter], 0.01)
    add(f"{p}.mlp.dense_4h_to_h.weight", [h, inter])
    add(f"{p}.mlp.dense_4h_to_h.bias", [h], 0.01)
    # layernorm weights near 1, inv_freq positive decreasing
    tensors[f"{p}.input_layernorm.weight"] = ([h], [1.0 + v for v in tensors[f"{p}.input_layernorm.weight"][1]])
    tensors[f"{p}.post_attention_layernorm.weight"] = ([h], [1.0 + v for v in tensors[f"{p}.post_attention_layernorm.weight"][1]])
    tensors[f"{p}.attention.rotary_emb.inv_freq"] = ([rd // 2], [1.0 / (10000 ** (i / rd)) for i in range(rd // 2)])
    header, blobs, pos = {}, [], 0
    for name in sorted(tensors):
        shape, vals = tensors[name]
        data = struct.pack(f"<{len(vals)}e", *vals)
        header[name] = {"dtype": "F16", "shape": shape,
                        "data_offsets": [pos, pos + len(data)]}
        blobs.append(data); pos += len(data)
    hj = json.dumps(header).encode(); hj += b" " * ((8 - len(hj) % 8) % 8)
    open(path, "wb").write(struct.pack("<Q", len(hj)) + hj + b"".join(blobs))
    return h, heads, rd

class LayerStreamTest(unittest.TestCase):
    def test_complete_layer_q8_vs_fp16_budget(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "layer.safetensors")
            h, heads, rd = synth(path)
            budget = 4096
            names = None
            from hpsi.memory.weights_stream import SafetensorsSource
            names = sorted(SafetensorsSource(path).tensors)
            self.assertEqual(len(names), 13)
            out = os.path.join(d, "universal")
            write_universal(path, out, tensors=names, chunk_bytes=budget)
            xs = deterministic_input(3, h)
            ref = FP16Backend(path, budget)
            y_ref = layer_forward(ref, "gpt_neox.layers.0", xs,
                                  heads=heads, rotary_dim=rd)
            q8 = Q8Backend(out, budget)
            y = layer_forward(q8, "gpt_neox.layers.0", xs,
                              heads=heads, rotary_dim=rd)
            flat = [v for r in y for v in r]
            flat_ref = [v for r in y_ref for v in r]
            rms = math.sqrt(sum((a-b)**2 for a, b in zip(flat, flat_ref)) / len(flat))
            rms_ref = math.sqrt(sum(b*b for b in flat_ref) / len(flat_ref))
            self.assertLessEqual(rms / rms_ref, 0.01)
            self.assertLessEqual(
                q8.core.telemetry.snapshot()["peak_resident_bytes"], budget)
            self.assertGreater(q8.core.telemetry.snapshot()["evictions"], 0)
    def test_deterministic_repeat(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "layer.safetensors")
            h, heads, rd = synth(path)
            xs = deterministic_input(2, h)
            a = layer_forward(FP16Backend(path, 8192), "gpt_neox.layers.0",
                              xs, heads=heads, rotary_dim=rd)
            b = layer_forward(FP16Backend(path, 8192), "gpt_neox.layers.0",
                              xs, heads=heads, rotary_dim=rd)
            self.assertEqual(a, b)

if __name__ == "__main__":
    unittest.main()

class MultiLayerTest(unittest.TestCase):
    def test_chained_layers_budget_rms(self):
        from hpsi.memory.layer_stream import run_layers
        with tempfile.TemporaryDirectory() as d:
            path=os.path.join(d,"layer.safetensors"); h,heads,rd=synth(path)
            r=run_layers([(path,os.path.join(d,"u0"),0),(path,os.path.join(d,"u1"),0)],
                         budget=4096,seq=3,heads=heads,rotary_dim=rd,hidden=h)
            self.assertEqual(len(r["per_layer"]),2)
            self.assertLessEqual(r["final_rms_rel_err"],0.01)
            self.assertTrue(r["within_tolerance"])
            self.assertEqual(len(r["hashes"]),2)
