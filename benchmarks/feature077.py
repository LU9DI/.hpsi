"""Feature 077: G0 max context per KV scheme, true bytes/elem.

Feature 076 closed the scale-overhead accounting; 069-071 solved
budgets with nominal payload bytes/elem. This plugs the true
bytes/elem (scales included) into the budget solver: given tied
weights (359 MB, Feature 064) and a memory budget, the largest
context each KV scheme can resident-fit. The overhead moves the
answer by <1% for per-token schemes but ~12% for grouped g32 --
grouping is not free at the memory ceiling. Analytic only; no KV
quantization is implemented or claimed, and this does NOT approve
G0 (real KV/perplexity still owed).
"""
import json
from pathlib import Path
from feature076 import outlier_split_bytes, true_bytes_per_elem

LAYERS = 24
DIM = 1024
BUDGETS_MB = (512, 768, 1024)
SCHEMES = (
    ("fp16", 2.0),
    ("per_token_int8", true_bytes_per_elem(8, DIM)),
    ("per_token_int4", true_bytes_per_elem(4, DIM)),
    ("grouped_int4_g128", true_bytes_per_elem(4, 128)),
    ("grouped_int4_g32", true_bytes_per_elem(4, 32)),
    ("outlier_split_int4_keep2pct", outlier_split_bytes(4, 0.02, DIM)),
)


def kv_bytes_per_token(bytes_per_elem):
    if bytes_per_elem <= 0:
        raise ValueError("bytes_per_elem must be positive")
    return LAYERS * 2 * DIM * bytes_per_elem


def max_context(budget_bytes, weights_bytes, bytes_per_elem):
    if budget_bytes <= 0 or weights_bytes < 0:
        raise ValueError("budget must be positive, weights non-negative")
    room = budget_bytes - weights_bytes
    if room <= 0:
        return 0
    return int(room // kv_bytes_per_token(bytes_per_elem))


def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature064.json").read_text())
    weights = base["whole_model_tied_bytes"]
    rows = []
    for mb in BUDGETS_MB:
        for name, bpe in SCHEMES:
            rows.append(dict(
                budget_mb=mb, scheme=name, bytes_per_elem=bpe,
                max_context=max_context(int(mb * 1e6), weights, bpe)))
    row = dict(weights_bytes=weights, results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature077.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 077 results (max context per KV scheme, true bpe)",
          "", "Tied weights 359 MB; scale overhead included (076).",
          "Analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB {r['scheme']}: "
                  f"max ctx {r['max_context']}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
