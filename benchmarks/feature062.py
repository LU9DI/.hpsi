"""Feature 062: G0 evidence pack, synthetic whole-model (410m shapes).

24 layers x 6 linears (4x 1024x1024 attn + 4096x1024 + 1024x4096 mlp),
dim2/group128 synthetic reps, hybrid selector (batch1 native 036,
batch>1 dense 041). Measures decode-batch1 and prefill-16 linear-stack
latency, encoded bytes vs FP16, peak RSS, rel err vs NumPy kernel.
The real artifact is absent here; synthetic does NOT approve G0 and
does not replace perplexity on the real model.
"""
import json, resource, statistics, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpsi.codec import scaled_additive_lookup_kernel
from feature036 import Native
from feature041 import NativeDense
from feature045 import make_rep

LAYERS = 24
SHAPES = [(1024, 1024)] * 4 + [(4096, 1024), (1024, 4096)]

def build(rng):
    stack = []
    for _ in range(LAYERS):
        for shape in SHAPES:
            rep = make_rep(shape, rng)
            stack.append((shape, rep, Native(rep), NativeDense(rep)))
    return stack

def run_stack(stack, batch, rng):
    total = 0.0
    for shape, rep, native, dense in stack:
        x = rng.standard_normal((batch, shape[1]), dtype=np.float32)
        fn = native if batch == 1 else dense
        t = time.perf_counter(); fn(x); total += time.perf_counter() - t
    return total

def main(trials=3):
    rng = np.random.default_rng(62)
    stack = build(rng)
    # Correctness sample: one rep per distinct shape, both kernels.
    rel = {}
    seen = set()
    for shape, rep, native, dense in stack:
        if shape in seen:
            continue
        seen.add(shape)
        x = rng.standard_normal((4, shape[1]), dtype=np.float32)
        ref = scaled_additive_lookup_kernel(x, rep)
        rel[str(shape)] = {
            k: float(np.linalg.norm(f(x) - ref) / np.linalg.norm(ref))
            for k, f in (("native", native), ("dense", dense))}
    encoded = sum(int(rep.codes.nbytes + rep.codebooks.nbytes
                      + rep.scales.nbytes) for _, rep, _, _ in stack)
    fp16 = sum(shape[0] * shape[1] * 2 for shape, _, _, _ in stack)
    decode = statistics.median(run_stack(stack, 1, rng) for _ in range(trials))
    prefill = statistics.median(run_stack(stack, 16, rng) for _ in range(trials))
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    row = dict(layers=LAYERS, linears=len(stack), rel_err=rel,
               decode_batch1_s=decode, decode_tok_s=1.0 / decode,
               prefill16_s=prefill, encoded_bytes=encoded, fp16_bytes=fp16,
               compression=fp16 / encoded, peak_rss_mb=rss_mb,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature062.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 062 results (G0 evidence pack, synthetic 410m stack)", "",
          "24 layers x 6 linears, dim2/group128 synthetic reps, hybrid "
          "selector (batch1 native, batch>1 dense); median of "
          f"{trials}, shared VM, ratios are the signal. Real artifact "
          "absent: synthetic does NOT approve G0, perplexity on the real "
          "model still owed, G0-09 T-items undefined in this lineage.", "",
          f"- decode batch1: {decode:.2f} s/token ({1/decode:.2f} tok/s, linears only)",
          f"- prefill batch16: {prefill:.2f} s (linears only)",
          f"- encoded {encoded/1e6:.1f} MB vs FP16 {fp16/1e6:.1f} MB "
          f"({fp16/encoded:.2f}x)",
          f"- peak RSS: {rss_mb:.0f} MB",
          f"- max rel err vs NumPy: {max(v for r in rel.values() for v in r.values()):.2e}"]
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
