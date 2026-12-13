"""Runner: synthetic tiny fixture proves file->validate->probe->verdict
end-to-end; labelled synthetic, no real model/perplexity/G0 claim.
Pre-registered fail-closed: bad hash/size/manifest/shape/offsets/
non-finite/tokenizer => FixtureError, evaluate never called, no output."""
import hashlib, importlib.util, json, struct, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
try:
    import numpy as np
except ImportError:
    np = None
ARCH = dict(layers=2, hidden=8, intermediate=16)
VOCAB = 20

def _load():
    spec = importlib.util.spec_from_file_location(
        "run_layer_error", ROOT / "benchmarks/run_layer_error.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod

def _fixture(R, d, mutate=None):
    """Write tiny safetensors-format fixture + tokenizer; return paths,
    size, sha. mutate(header, blobs, tok) may corrupt before writing;
    size/sha are then recomputed so only the targeted check can fail."""
    rng = np.random.default_rng(7)
    shapes = {k: ((VOCAB,) + v[1:] if v[0] is None else v)
              for k, v in R.expected_shapes(**ARCH).items()}
    blobs = {k: (rng.standard_normal(s) * 0.1).astype("<f2").tobytes()
             for k, s in shapes.items()}
    aux = R.expected_aux(ARCH["layers"], ARCH["hidden"])
    for k, (dt, s) in aux.items():
        blobs[k] = (np.zeros(s, dtype=np.uint8) if dt == "U8" else
                    np.full(s, -np.inf, dtype="<f2") if k.endswith("masked_bias")
                    else (rng.standard_normal(s) * 0.1).astype("<f2")).tobytes()
    tok = {"model": {"vocab": {f"t{i}": i for i in range(VOCAB)},
                     "merges": ["t0 t1"]}}
    header, off = {}, 0
    for k, s in shapes.items():
        header[k] = {"dtype": "F16", "shape": list(s),
                     "data_offsets": [off, off + len(blobs[k])]}
        off += len(blobs[k])
    for k, (dt, s) in aux.items():
        header[k] = {"dtype": dt, "shape": list(s),
                     "data_offsets": [off, off + len(blobs[k])]}
        off += len(blobs[k])
    if mutate:
        mutate(header, blobs, tok)
    hb = json.dumps(header).encode()
    data = struct.pack("<Q", len(hb)) + hb + b"".join(
        blobs[k] for k in list(shapes) + list(aux) if k in blobs)
    m, t = Path(d) / "m.bin", Path(d) / "t.json"
    m.write_bytes(data); t.write_text(json.dumps(tok))
    return m, t, len(data), hashlib.sha256(data).hexdigest()

@unittest.skipIf(np is None, "numpy not installed")
class RunLayerErrorTests(unittest.TestCase):
    def _run(self, R, d, m, t, size, sha, calls):
        ref = {}
        def evaluate(w):
            calls.append(1)
            if not ref:
                ref.update({k: v.copy() for k, v in w.items()})
            return float(sum(((w[k] - ref[k]) ** 2).mean()
                             for k in R.linears(ARCH["layers"])))
        return R.run(m, t, Path(d) / "out", expected_size=size,
                     expected_sha256=sha, arch=ARCH, evaluate=evaluate,
                     compress=lambda n, w: (np.zeros_like(w),
                                            dict(dense_bytes=0)))

    def test_synthetic_end_to_end(self):
        R = _load()
        with tempfile.TemporaryDirectory() as d:
            m, t, size, sha = _fixture(R, d)
            calls = []
            r = self._run(R, d, m, t, size, sha, calls)
            self.assertTrue(r["synthetic"]); self.assertIn("not G0", r["scale"])
            self.assertEqual(len(r["rows"]), 8)  # 2 layers x 4 linears
            self.assertEqual(r["fixture"]["sha256"], sha)
            self.assertEqual(r["fixture"]["vocab_rows"], VOCAB)
            self.assertTrue(all(x["dense_bytes"] == 0 for x in r["rows"]))
            on_disk = json.loads(
                (Path(d) / "out/layer_error_probe.json").read_text())
            self.assertEqual(on_disk["verdict"], r["verdict"])
            self.assertGreater(len(calls), 8)

    def test_fail_closed_never_probes_or_writes(self):
        R = _load()
        def drop(h, b, tok): h.pop("embed_out.weight")
        def extra(h, b, tok):
            h["bogus.weight"] = {"dtype": "F16", "shape": [1],
                                 "data_offsets": [0, 2]}
        def shape(h, b, tok):
            h["gpt_neox.layers.0.attention.dense.weight"]["shape"] = [8, 7]
        def overlap(h, b, tok):
            e = h["gpt_neox.layers.0.attention.dense.weight"]
            e["data_offsets"] = [0, e["data_offsets"][1] - e["data_offsets"][0]]
        def oob(h, b, tok):
            e = h["embed_out.weight"]; n = e["data_offsets"][1] - e["data_offsets"][0]
            e["data_offsets"] = [10**9, 10**9 + n]
        def nonfinite(h, b, tok):
            k = "gpt_neox.layers.0.mlp.dense_h_to_4h.weight"
            b[k] = np.full((16, 8), np.inf, dtype="<f2").tobytes()
        def bad_tok(h, b, tok): tok["model"]["vocab"]["t0"] = VOCAB
        def bad_merge(h, b, tok): tok["model"]["merges"] = ["t0 nope"]
        for name, mutate in [("missing", drop), ("extra", extra),
                             ("shape", shape), ("overlap", overlap),
                             ("oob", oob), ("nonfinite", nonfinite),
                             ("tok_id", bad_tok), ("merge", bad_merge)]:
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                m, t, size, sha = _fixture(R, d, mutate)
                calls = []
                with self.assertRaises(R.FixtureError):
                    self._run(R, d, m, t, size, sha, calls)
                self.assertEqual(calls, [])
                self.assertFalse((Path(d) / "out").exists())

    def test_absent_wrong_size_wrong_hash(self):
        R = _load()
        with tempfile.TemporaryDirectory() as d:
            m, t, size, sha = _fixture(R, d)
            for mm, sz, sh in [(Path(d) / "nope.bin", size, sha),
                               (m, size + 1, sha), (m, size, "0" * 64)]:
                calls = []
                with self.assertRaises(R.FixtureError):
                    self._run(R, d, mm, t, sz, sh, calls)
                self.assertEqual(calls, [])

if __name__ == "__main__":
    unittest.main()
