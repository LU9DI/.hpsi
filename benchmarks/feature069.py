"""Feature 069: G0 memory-budget solver, analytic 410m shapes.

Inverts feature065: given a resident-memory budget and the tied
encoded weights (359 MB, feature064), the largest context whose
FP16 (or int8) KV cache still fits. At 512 MB the FP16 KV allows
only ~1.5k tokens -- context, not weights, is the binding term for
"very low memory" claims. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path
from feature065 import kv_bytes

BUDGETS_MB = (512, 768, 1024, 2048)


def max_context(budget_bytes, weights_bytes, *, bytes_per_elem=2):
    if budget_bytes <= 0 or weights_bytes <= 0:
        raise ValueError("budget/weights must be positive")
    per_token = kv_bytes(1, bytes_per_elem=bytes_per_elem)
    return max(0, (budget_bytes - weights_bytes) // per_token)


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    weights = base["whole_model_tied_bytes"]
    rows = []
    for mb in BUDGETS_MB:
        budget = int(mb * 1e6)
        rows.append(dict(
            budget_mb=mb,
            max_context_fp16_kv=max_context(budget, weights),
            max_context_int8_kv=max_context(budget, weights, bytes_per_elem=1),
        ))
    row = dict(weights_tied_bytes=weights, budgets=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature069.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 069 results (G0 memory-budget solver, analytic)", "",
          "Largest context fitting weights + KV in budget. Analytic "
          "only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- budget {r['budget_mb']} MB: max ctx FP16 KV "
                  f"{r['max_context_fp16_kv']}, int8 KV "
                  f"{r['max_context_int8_kv']}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
