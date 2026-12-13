"""Feature 081: G0 decode bandwidth requirement at fit ceiling.

Batch-1 decode re-reads the resident weights (and attends over the
KV cache) every token, so interactive rates imply a floor on memory
bandwidth: resident_bytes * tok/s. 079 gave the largest
resident-fitting parameter count per budget/context/KV point; this
maps that ceiling to required GB/s for 1 and 5 tok/s, the hardware
side of the 080 compute-time reading. Analytic only; does NOT
approve G0.
"""
import json
from pathlib import Path
from feature077 import SCHEMES, kv_bytes_per_token
from feature078 import BUDGETS_MB, CONTEXTS
from feature079 import max_params


def required_bandwidth_gb_s(resident_bytes, tok_s):
    if resident_bytes <= 0 or tok_s <= 0:
        raise ValueError("resident_bytes/tok_s must be positive")
    return resident_bytes * tok_s / 1e9


def resident_bytes(fit_params, rate, context, kv_bpe):
    if fit_params <= 0 or rate <= 0 or context <= 0:
        raise ValueError("fit_params/rate/context must be positive")
    return fit_params * rate + context * kv_bytes_per_token(kv_bpe)


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    params = base["whole_model_fp16_bytes"] // 2
    current = base["whole_model_tied_bytes"] / params
    rows = []
    for mb in BUDGETS_MB:
        for ctx in CONTEXTS:
            for name, bpe in SCHEMES:
                fit = min(params, max_params(int(mb * 1e6), ctx, bpe,
                                             current))
                resident = resident_bytes(fit, current, ctx, bpe)
                rows.append(dict(
                    budget_mb=mb, context=ctx, scheme=name,
                    fit_params=fit, resident_mb=resident / 1e6,
                    gb_s_for_1_tok_s=required_bandwidth_gb_s(resident, 1.0),
                    gb_s_for_5_tok_s=required_bandwidth_gb_s(resident, 5.0)))
    row = dict(ref_params=params, results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature081.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 081 results (decode bandwidth at fit ceiling)", "",
          "Batch-1 decode re-reads resident weights + KV per token; "
          "analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"resident {r['resident_mb']:.0f} MB, "
                  f"{r['gb_s_for_1_tok_s']:.2f} GB/s for 1 tok/s, "
                  f"{r['gb_s_for_5_tok_s']:.2f} GB/s for 5 tok/s")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
