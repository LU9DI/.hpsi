"""Feature 079: G0 max params / required rate cut, inverse solvers.

078 gave the weights bytes/param ceiling. Two dual readings for the
same budget/context/KV grid: (a) at the current tied rate
(~1.0165 B/param, 064), the largest parameter count that
resident-fits; (b) the fractional rate cut the current encoding
needs where it does not fit. Analytic only; no encoding change is
implemented or claimed, and this does NOT approve G0.
"""
import json
from pathlib import Path
from feature077 import SCHEMES, kv_bytes_per_token
from feature078 import BUDGETS_MB, CONTEXTS, max_weights_bytes_per_param


def max_params(budget_bytes, context, kv_bpe, rate):
    if budget_bytes <= 0 or context <= 0 or rate <= 0:
        raise ValueError("budget/context/rate must be positive")
    room = budget_bytes - context * kv_bytes_per_token(kv_bpe)
    return room / rate


def required_rate_cut(ceiling, current):
    if current <= 0:
        raise ValueError("current rate must be positive")
    return max(0.0, 1.0 - ceiling / current)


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
                    max_params=max_params(int(mb * 1e6), ctx, bpe, current),
                    current_params=params,
                    required_rate_cut=required_rate_cut(ceiling, current)))
    row = dict(params=params, current_bytes_per_param=current,
               results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature079.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 079 results (max params / required rate cut)",
          "", f"Current {params/1e6:.1f}M params at {current:.4f} B/param; "
          "analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"max {r['max_params']/1e6:.1f}M params, "
                  f"rate cut {r['required_rate_cut']*100:.1f}%")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
