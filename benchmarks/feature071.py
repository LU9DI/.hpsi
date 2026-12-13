"""Feature 071: G0 required KV-precision solver, analytic 410m shapes.

Feature070 showed 512 MB at ctx2048 leaves a ~311 MB weights ceiling
with FP16 KV, below the current 359 MB tied encoding. This inverts
once more: given budget, current weights and context, the largest KV
bytes-per-element that still fits, and which standard precision
(FP16/int8/int4) that forces. At 512 MB ctx2048 the ceiling is
~1.52 B/elem, so int8 KV fits and FP16 does not; at ctx4096 even
int8 KV exceeds the remainder and int4 KV (or a smaller encoding)
would be required. Analytic only; no KV quantization is implemented
or claimed, and this does NOT approve G0.
"""
import json
from pathlib import Path
from feature065 import kv_bytes

BUDGETS_MB = (512, 768, 1024)
CONTEXTS = (1024, 2048, 4096)
PRECISIONS = (("fp16", 2.0), ("int8", 1.0), ("int4", 0.5))


def max_kv_bytes_per_elem(budget_bytes, weights_bytes, context):
    if budget_bytes <= 0 or weights_bytes < 0:
        raise ValueError("budget must be positive, weights non-negative")
    elems = kv_bytes(context, bytes_per_elem=1)
    return max(0.0, (budget_bytes - weights_bytes) / elems)


def required_precision(budget_bytes, weights_bytes, context):
    ceiling = max_kv_bytes_per_elem(budget_bytes, weights_bytes, context)
    for name, bpe in PRECISIONS:
        if bpe <= ceiling:
            return name
    return None


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    weights = base["whole_model_tied_bytes"]
    rows = []
    for mb in BUDGETS_MB:
        for ctx in CONTEXTS:
            budget = int(mb * 1e6)
            rows.append(dict(
                budget_mb=mb, context=ctx,
                max_kv_bytes_per_elem=max_kv_bytes_per_elem(
                    budget, weights, ctx),
                required_precision=required_precision(
                    budget, weights, ctx),
            ))
    row = dict(weights_tied_bytes=weights, budgets=rows,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature071.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 071 results (G0 required KV-precision solver, analytic)", "",
          "Largest KV bytes/elem fitting budget minus current weights. "
          "Analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- budget {r['budget_mb']} MB ctx{r['context']}: "
                  f"KV ceiling {r['max_kv_bytes_per_elem']:.2f} B/elem, "
                  f"required precision: {r['required_precision']}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
