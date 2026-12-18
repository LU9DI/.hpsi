"""Synthetic planning arithmetic for speculative verification.

Labelled synthetic: i.i.d.-alpha expected tokens per target forward
and target forwards per 1000 emitted tokens, vs 1000 autoregressive
forwards.  No latency/quality/7B claim -- draft cost, parallel-verify
cost and real acceptance are NOT modelled or measured.
downloaded_bytes=0.
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from hpsi.qwen_speculative import expected_tokens_per_round


def main() -> None:
    rows = []
    for alpha in (0.5, 0.7, 0.9):
        for k in (2, 4, 8):
            e = expected_tokens_per_round(alpha, k)
            rows.append(
                {
                    "alpha_assumed": alpha,
                    "k": k,
                    "expected_tokens_per_target_forward": round(e, 4),
                    "target_forwards_per_1000_tokens": round(1000.0 / e, 1),
                    "autoregressive_forwards_per_1000_tokens": 1000,
                }
            )
    out = {
        "label": "synthetic arithmetic only; no latency/quality/7B claim",
        "downloaded_bytes": 0,
        "weights_loaded": 0,
        "rows": rows,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
