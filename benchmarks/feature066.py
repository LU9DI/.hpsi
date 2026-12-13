"""Feature 066: G0 decode memory-traffic evidence, analytic 410m.

Batch-1 decode re-reads every weight and the whole KV cache per
token, so bytes/token = encoded weights + KV(context) and memory
bandwidth floors latency regardless of kernel speed. Combines the
064 tied weights with the 065 KV term; analytic only, does NOT
approve G0.
"""
import json
from pathlib import Path
from feature065 import kv_bytes

CONTEXTS = (512, 1024, 2048, 4096, 8192)
BANDWIDTHS_GBS = (10, 25, 50, 100)


def bytes_per_token(context, weights_bytes):
    if weights_bytes <= 0:
        raise ValueError("weights_bytes must be positive")
    return weights_bytes + kv_bytes(context)


def latency_floor_s(context, weights_bytes, bandwidth_gbs):
    if bandwidth_gbs <= 0:
        raise ValueError("bandwidth_gbs must be positive")
    return bytes_per_token(context, weights_bytes) / (bandwidth_gbs * 1e9)


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    weights = base["whole_model_tied_bytes"]
    rows = []
    for ctx in CONTEXTS:
        rows.append(dict(
            context=ctx,
            bytes_per_token=bytes_per_token(ctx, weights),
            latency_floor_s={
                str(bw): latency_floor_s(ctx, weights, bw)
                for bw in BANDWIDTHS_GBS
            },
        ))
    row = dict(weights_tied_bytes=weights, contexts=rows,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature066.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 066 results (G0 decode traffic, analytic 410m)", "",
          "Batch-1 decode reads weights + whole KV per token; latency "
          "floor = bytes/token / bandwidth. Analytic only; does NOT "
          "approve G0. Measured decode (064) is ~1.40 s/tok, far above "
          "every floor here: decode is compute-bound, not bandwidth-bound.", ""]
    for r in rows:
        floors = ", ".join(
            f"{bw} GB/s: {r['latency_floor_s'][str(bw)]:.3f} s/tok"
            for bw in BANDWIDTHS_GBS)
        md.append(f"- ctx {r['context']}: "
                  f"{r['bytes_per_token']/1e6:.1f} MB/token; {floors}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
