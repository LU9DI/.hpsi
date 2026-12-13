"""Feature 078: G0 weights-rate ceiling, inverse budget solver.

077 solved max context given current weights. The codec question is
the inverse: for a target budget/context/KV scheme, how many
bytes/param may the weights encoding use and still resident-fit?
Compared against the current tied encoding (359 MB over 353.5M
params, ~1.0165 B/param, Feature 064), this states exactly which
budget/context pairs the current rate already satisfies and how far
the rate must fall for the rest. Analytic only; no encoding change
is implemented or claimed, and this does NOT approve G0.
"""
import json
from pathlib import Path
from feature077 import SCHEMES, kv_bytes_per_token

BUDGETS_MB = (512, 768, 1024)
CONTEXTS = (1024, 2048, 4096)


def max_weights_bytes_per_param(budget_bytes, context, kv_bpe, params):
    if budget_bytes <= 0 or context <= 0 or params <= 0:
        raise ValueError("budget/context/params must be positive")
    room = budget_bytes - context * kv_bytes_per_token(kv_bpe)
    return room / params


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    params = base["whole_model_fp16_bytes"] // 2
    current = base["whole_model_tied_bytes"] / params
    rows = []
    for mb in BUDGETS_MB:
        for ctx in CONTEXTS:
            for name, bpe in SCHEMES:
                ceiling = max_weights_bytes_per_param(
                    int(mb * 1e6), ctx, bpe, params)
                rows.append(dict(
                    budget_mb=mb, context=ctx, scheme=name,
                    max_weights_bytes_per_param=ceiling,
                    current_fits=ceiling >= current))
    row = dict(params=params, current_bytes_per_param=current,
               results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature078.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 078 results (weights-rate ceiling)",
          "", f"Current tied encoding {current:.4f} B/param; "
          "analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"ceiling {r['max_weights_bytes_per_param']:.4f} B/param "
                  f"({'fits' if r['current_fits'] else 'no'})")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
