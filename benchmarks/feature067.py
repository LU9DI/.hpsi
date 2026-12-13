"""Feature 067: G0 batch amortization evidence, analytic 410m.

A decode step with batch B reads the encoded weights once for B
tokens but still reads each sequence's whole KV cache, so
bytes/token = weights/B + KV(context): batching amortizes weights
only, and the gain saturates once KV dominates. Analytic only,
does NOT approve G0.
"""
import json
from pathlib import Path
from feature065 import kv_bytes

CONTEXTS = (512, 1024, 2048, 4096, 8192)
BATCHES = (1, 2, 4, 8, 16, 32)


def bytes_per_token_batch(batch, context, weights_bytes):
    if batch <= 0:
        raise ValueError("batch must be positive")
    if weights_bytes <= 0:
        raise ValueError("weights_bytes must be positive")
    return weights_bytes / batch + kv_bytes(context)


def crossover_batch(context, weights_bytes):
    """Batch where amortized weights equal the KV term."""
    if weights_bytes <= 0:
        raise ValueError("weights_bytes must be positive")
    return weights_bytes / kv_bytes(context)


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    weights = base["whole_model_tied_bytes"]
    rows = []
    for ctx in CONTEXTS:
        rows.append(dict(
            context=ctx,
            kv_bytes=kv_bytes(ctx),
            crossover_batch=crossover_batch(ctx, weights),
            bytes_per_token={
                str(b): bytes_per_token_batch(b, ctx, weights)
                for b in BATCHES
            },
        ))
    row = dict(weights_tied_bytes=weights, contexts=rows,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature067.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 067 results (G0 batch amortization, analytic 410m)",
          "",
          "Decode bytes/token = weights/batch + KV(context): batching "
          "amortizes weights only, KV is read per sequence. Analytic "
          "only; does NOT approve G0.", ""]
    for r in rows:
        cells = ", ".join(
            f"B{b}: {r['bytes_per_token'][str(b)]/1e6:.1f} MB/tok"
            for b in BATCHES)
        md.append(f"- ctx {r['context']}: crossover batch "
                  f"{r['crossover_batch']:.2f}; {cells}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
