"""Feature 029: generalized GPT-NeoX forward + safetensors loader
for larger-model evidence. Synthetic only; no real fixture."""
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

try:
    import numpy as np
    import feature027 as F27
    import feature029 as F29
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Feature029Tests(unittest.TestCase):
    def test_forward_matches_027_on_70m_config(self):
        # Same shapes/config as feature027's hardcoded forward: the
        # generalized forward must reproduce it exactly.
        rng = np.random.default_rng(29)
        cfg = dict(hidden_size=512, num_attention_heads=8,
                   num_hidden_layers=6, intermediate_size=2048,
                   vocab_size=50304, rotary_pct=0.25,
                   layer_norm_eps=1e-5)
        W = {}
        def put(name, shape, scale=0.02):
            W[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
        put('gpt_neox.embed_in.weight', (50304, 512))
        put('embed_out.weight', (50304, 512))
        put('gpt_neox.final_layer_norm.weight', (512,), 0.1)
        W['gpt_neox.final_layer_norm.weight'] += 1
        put('gpt_neox.final_layer_norm.bias', (512,), 0.01)
        for L in range(6):
            p = f'gpt_neox.layers.{L}.'
            for s, shape in (('attention.query_key_value', (1536, 512)),
                             ('attention.dense', (512, 512)),
                             ('mlp.dense_h_to_4h', (2048, 512)),
                             ('mlp.dense_4h_to_h', (512, 2048))):
                put(p + s + '.weight', shape)
                put(p + s + '.bias', (shape[0],), 0.01)
            for s in ('input_layernorm', 'post_attention_layernorm'):
                put(p + s + '.weight', (512,), 0.1)
                W[p + s + '.weight'] += 1
                put(p + s + '.bias', (512,), 0.01)
        ids = rng.integers(0, 50304, 16)
        a = F27.forward(W, ids)
        b = F29.forward(W, ids, cfg)
        self.assertTrue(np.allclose(a, b, rtol=1e-5, atol=1e-5),
                        float(np.abs(a - b).max()))

    def test_loader_verifies_size_and_sha(self):
        w = np.arange(6, dtype=np.float16).reshape(2, 3)
        header = {'w': {'dtype': 'F16', 'shape': [2, 3],
                        'data_offsets': [0, w.nbytes]}}
        hb = json.dumps(header).encode()
        blob = struct.pack('<Q', len(hb)) + hb + w.tobytes()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'model.safetensors'
            path.write_bytes(blob)
            W, size, digest = F29.load_safetensors(
                path, len(blob), hashlib.sha256(blob).hexdigest())
            self.assertEqual(size, len(blob))
            self.assertTrue(np.array_equal(W['w'], w.astype(np.float32)))
            with self.assertRaises(ValueError):
                F29.load_safetensors(path, len(blob) + 1)
            with self.assertRaises(ValueError):
                F29.load_safetensors(path, expected_sha256='0' * 64)

    def test_smoke_cli(self):
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run(
                [sys.executable, str(ROOT / 'benchmarks' / 'feature029.py'),
                 '--smoke', '--out-dir', td],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            result = json.loads((Path(td) / 'feature029.json').read_text())
            self.assertTrue(result['smoke'])
            self.assertEqual(result['moments'], 8)


if __name__ == '__main__':
    unittest.main()
