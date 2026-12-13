"""Feature 070: G0 weights-budget solver, analytic 410m shapes.

Inverts feature069 the other way: given a resident-memory budget and
a required context, the largest encoded-weights footprint that still
fits beside the KV cache, and the compression ratio that implies
versus FP16 weights. At 512 MB with ctx2048 FP16 KV (~201 MB) the
weights ceiling is ~311 MB -- below the current 359 MB tied encoding,
so that operating point needs int8 KV or a smaller encoding, not
just optimism. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path
from feature065 import kv_bytes

BUDGETS_MB = (512, 768, 1024)
CONTEXTS = (1024, 2048, 4096)


def max_weights(budget_bytes, context, *, bytes_per_elem=2):
    if budget_bytes <= 0:
        raise ValueError("budget must be positive")
    return max(0, budget_bytes - kv_bytes(context, bytes_per_elem=bytes_per_elem))


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    weights = base["whole_model_tied_bytes"]
    rows = []
    for mb in BUDGETS_MB:
        for ctx in CONTEXTS:
            budget = int(mb * 1e6)
            ceiling = max_weights(budget, ctx)
            rows.append(dict(
                budget_mb=mb, context=ctx,
                max_weights_fp16_kv_bytes=ceiling,
                current_weights_fit=weights <= ceiling,
                max_weights_int8_kv_bytes=max_weights(
                    budget, ctx, bytes_per_elem=1),
            ))
    row = dict(weights_tied_bytes=weights, budgets=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature070.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 070 results (G0 weights-budget solver, analytic)", "",
          "Largest encoded-weights footprint fitting budget minus KV. "
          "Analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- budget {r['budget_mb']} MB ctx{r['context']}: "
                  f"weights ceiling {r['max_weights_fp16_kv_bytes']} B "
                  f"(FP16 KV), current 359 MB tied fits: "
                  f"{r['current_weights_fit']}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
