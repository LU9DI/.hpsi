"""Feature 086: G0 required decode rate for target answer latency.

Maps 084 512-token answer seconds to current tok/s and the tok/s
required to answer 512 tokens in disclosed targets (60 s, 30 s):
required = 512 / target_s, current = 512 / answer_s. Analytic
only; does NOT approve G0.
"""
import json
from pathlib import Path

TARGETS_S = (60, 30)
ANSWER_TOKENS = 512

def required_tokps(answer_s, target_s, tokens=ANSWER_TOKENS):
    if answer_s <= 0 or target_s <= 0 or tokens <= 0:
        raise ValueError("answer_s, target_s and tokens must be positive")
    return tokens / answer_s, tokens / target_s

def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature084.json").read_text())
    rows = []
    for r in base["results"]:
        current, _ = required_tokps(r["answer_512tok_s"], TARGETS_S[0])
        rows.append(dict(
            budget_mb=r["budget_mb"], context=r["context"],
            scheme=r["scheme"], current_tokps=current,
            **{f"required_tokps_{t}s":
               required_tokps(r["answer_512tok_s"], t)[1]
               for t in TARGETS_S}))
    row = dict(targets_s=list(TARGETS_S), answer_tokens=ANSWER_TOKENS,
               results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature086.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 086 results (required decode rate)", "",
          "Required tok/s = 512 / target; current = 512 / answer "
          "seconds (084); analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"current {r['current_tokps']:.2f} tok/s, needs "
                  f"{r['required_tokps_60s']:.2f} for 60s, "
                  f"{r['required_tokps_30s']:.2f} for 30s")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
