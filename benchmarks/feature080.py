"""Feature 080: G0 decode time at the resident-fit ceiling.

066 showed measured decode (~1.40 s/tok at 353.5M params, 064) is
compute-bound, so batch-1 decode time scales ~linearly with parameter
count. 079 gave the largest resident-fitting parameter count per
budget/context/KV point; this maps that ceiling to the decode time a
model shrunk to fit would have, and the speedup still needed to reach
interactive rates (1 and 5 tok/s) at each point. Analytic scaling of
a synthetic measurement; does NOT approve G0.
"""
import json
from pathlib import Path
from feature077 import SCHEMES
from feature078 import BUDGETS_MB, CONTEXTS
from feature079 import max_params


def decode_seconds(params, ref_params, ref_seconds):
    if params <= 0 or ref_params <= 0 or ref_seconds <= 0:
        raise ValueError("params/ref must be positive")
    return ref_seconds * params / ref_params


def speedup_needed(seconds, target_tok_s):
    if seconds <= 0 or target_tok_s <= 0:
        raise ValueError("seconds/target must be positive")
    return max(1.0, seconds * target_tok_s)


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    params = base["whole_model_fp16_bytes"] // 2
    current = base["whole_model_tied_bytes"] / params
    ref_s = base["decode_batch1_with_head_s"]
    rows = []
    for mb in BUDGETS_MB:
        for ctx in CONTEXTS:
            for name, bpe in SCHEMES:
                fit = min(params, max_params(int(mb * 1e6), ctx, bpe,
                                             current))
                seconds = decode_seconds(fit, params, ref_s)
                rows.append(dict(
                    budget_mb=mb, context=ctx, scheme=name,
                    fit_params=fit, decode_s_per_token=seconds,
                    tok_s=1.0 / seconds,
                    speedup_to_1_tok_s=speedup_needed(seconds, 1.0),
                    speedup_to_5_tok_s=speedup_needed(seconds, 5.0)))
    row = dict(ref_params=params, ref_decode_s_per_token=ref_s,
               results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature080.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 080 results (decode time at fit ceiling)", "",
          f"Ref {params/1e6:.1f}M params at {ref_s:.2f} s/tok measured "
          "synthetic (064), compute-bound (066) so linear in params; "
          "analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"fit {r['fit_params']/1e6:.1f}M, "
                  f"{r['decode_s_per_token']:.2f} s/tok "
                  f"({r['tok_s']:.2f} tok/s), speedup x"
                  f"{r['speedup_to_1_tok_s']:.2f} to 1 tok/s, x"
                  f"{r['speedup_to_5_tok_s']:.2f} to 5 tok/s")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
