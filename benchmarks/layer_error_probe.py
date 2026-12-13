"""Per-tensor error probe for Pythia-70m (refines features 027/028).

027/028 report only whole-model PPL and aggregate weight MSE. This
probe compresses ONE linear tensor at a time (rest stays FP16),
measuring delta-NLL vs the FP16 reference, relative weight MSE, and
the batch-1 kernel tracemalloc peak / dense bytes materialised
(slab/lookup kernel, never a whole decoded tensor on that path;
dense decode is used only to build the quality variant, as in 027).

Pre-registered criterion (70M scale only; approves nothing, not G0):
per-layer targeting is justified only if the top-3 tensors account
for >=50% of the summed positive single-tensor delta-NLL. Otherwise
the hypothesis FAILS and uniform allocation stands. Any kernel run
materialising dense weight bytes also fails the probe.

Integrity (rodada 14, pre-registered): duplicate/empty tensor names,
bool or non-finite delta_nll/rel_mse, and bool/negative/non-integer
dense_bytes are rejected fail-closed -- repeating one tensor must not
forge the top-3 share, and no NaN/Infinity may reach the JSON report.
Integrity (rodada 16, pre-registered): wrong-shape (broadcast) decoded
tensor, NaN/bool bpw, negative kernel_peak_bytes were accepted and a
missing dense_bytes crashed with KeyError. compress output must now be
a finite same-shape array; extra is allowlisted (dense_bytes required,
bpw/kernel_peak_bytes optional), finite non-bool numbers >= 0, byte
counts integral -- else ValueError before any measurement is recorded.
Fixture (model+tokenizer) stays outside Git and is never downloaded:
pass --model-file/--tokenizer-file, or --smoke for a synthetic check.
Usage: python3 benchmarks/layer_error_probe.py --smoke [--out-dir DIR]
       python3 benchmarks/layer_error_probe.py --model-file PATH \
           --tokenizer-file PATH [--out-dir DIR]
"""
from __future__ import annotations
import argparse, json, math, sys, tracemalloc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import feature027 as F
from hpsi import codec

TOP_K, MIN_TOP_SHARE = 3, 0.5


def _finite(x):
    return isinstance(x, (int, float, np.integer, np.floating)) \
        and not isinstance(x, (bool, np.bool_)) and math.isfinite(float(x))


def verdict(rows):
    """rows: dicts with delta_nll and dense_bytes. Pure; unit-tested."""
    for r in rows:
        if not _finite(r["delta_nll"]):
            raise ValueError(f"delta_nll must be finite number: {r!r}")
        d = r["dense_bytes"]
        if not isinstance(d, (int, np.integer)) or isinstance(d, (bool, np.bool_)) or d < 0:
            raise ValueError(f"dense_bytes must be non-negative int: {r!r}")
    pos = sorted((max(float(r["delta_nll"]), 0.0) for r in rows), reverse=True)
    total = sum(pos)
    share = sum(pos[:TOP_K]) / total if total > 0 else 0.0
    dense_ok = all(r["dense_bytes"] == 0 for r in rows)
    return dict(top_k=TOP_K, top_share=share, min_top_share=MIN_TOP_SHARE,
                dense_ok=dense_ok,
                targeting_justified=bool(total > 0 and share >= MIN_TOP_SHARE
                                         and dense_ok))


def probe(weights, names, evaluate, compress):
    """evaluate(weights)->nll; compress(name,w)->(decoded,extra dict)."""
    names = list(names)
    if not names or len(set(names)) != len(names) \
            or not all(isinstance(n, str) and n and n in weights for n in names):
        raise ValueError("names must be non-empty unique tensors in weights")
    base = evaluate(weights)
    if not _finite(base):
        raise ValueError("base NLL must be finite")
    rows = []
    for name in names:
        dec, extra = compress(name, weights[name])
        if not isinstance(dec, np.ndarray) or dec.shape != weights[name].shape \
                or dec.dtype.kind not in "fiu" or not np.isfinite(dec).all():
            raise ValueError(f"decoded tensor must be finite same-shape array: {name}")
        if not isinstance(extra, dict) \
                or not {"dense_bytes"} <= extra.keys() \
                <= {"dense_bytes", "bpw", "kernel_peak_bytes"} \
                or not all(_finite(v) and v >= 0 for v in extra.values()) \
                or any(k != "bpw" and not isinstance(v, (int, np.integer))
                       for k, v in extra.items()):
            raise ValueError("compress extra must be allowlisted finite >=0 "
                             "numbers with dense_bytes, byte counts integral")
        w2 = dict(weights); w2[name] = dec
        w = weights[name]
        delta = evaluate(w2) - base
        rel = float(((dec - w) ** 2).mean() / max(float((w ** 2).mean()), 1e-30))
        if not (_finite(delta) and _finite(rel)):
            raise ValueError(f"non-finite measurement for {name}")
        rows.append(dict(tensor=name, delta_nll=float(delta), rel_mse=rel, **extra))
    rows.sort(key=lambda r: -r["delta_nll"])
    return base, rows, verdict(rows)


def compress_real(moments):
    def compress(name, w):
        rep = codec.train_scaled_additive(
            w, 1, dim=2, group=128, moments=moments.get(name),
            moments_power=0.5 if name in moments else 1.0,
            sample_size=F.SAMPLE_SIZE, iterations=F.ITERATIONS,
            init="kmeans++")
        x = np.zeros((1, w.shape[1]), dtype=np.float32)
        stats = codec.KernelStats()
        tracemalloc.start()
        codec.scaled_additive_kernel(x, rep, stats)
        peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
        return codec.decode_scaled_additive_reference(rep), dict(
            bpw=rep.artifact_bytes * 8 / w.size,
            kernel_peak_bytes=int(peak),
            dense_bytes=int(stats.dense_weight_bytes_materialized))
    return compress


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-file"); ap.add_argument("--tokenizer-file")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    a = ap.parse_args(); out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        rng = np.random.default_rng(12)
        W = {f"t{i}": rng.standard_normal((16, 32)).astype(np.float32)
             for i in range(4)}
        # Known sensitivity: t0 dominates the toy loss.
        base, rows, v = probe(
            W, list(W),
            lambda w: float(sum((i + 1) ** 2 * ((w[f"t{i}"] - W[f"t{i}"]) ** 2).mean()
                                for i in range(4))),
            lambda n, w: (np.zeros_like(w), dict(dense_bytes=0)))
        result = dict(smoke=True, base_nll=base, rows=rows, verdict=v)
    else:
        if not a.model_file or not a.tokenizer_file:
            ap.error("--model-file and --tokenizer-file required "
                     "(outside Git; never downloaded)")
        W = F.load_weights(a.model_file)
        encode, _ = F.make_tokenizer(json.load(open(a.tokenizer_file)))
        ids = np.array(encode(F.EVAL)[:512])
        cal = np.array(encode(F.CAL)[:512])
        cap = {}; F.forward(W, cal, capture=cap)
        moments = {k: codec.diagonal_moments(v) for k, v in cap.items()}
        base, rows, v = probe(W, F.LINEARS, lambda w: F.ppl(w, ids)[1],
                              compress_real(moments))
        result = dict(smoke=False, scale="pythia-70m only, not G0",
                      eval_tokens=int(len(ids)), fp16_nll=base,
                      variant="dim2-sqrt single-tensor", rows=rows, verdict=v)
        for r in rows:
            print(r["tensor"], round(r["delta_nll"], 4), flush=True)
        print("verdict", v)
    (out / "layer_error_probe.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("wrote", out / "layer_error_probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
