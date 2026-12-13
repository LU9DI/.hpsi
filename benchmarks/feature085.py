"""Feature 085: G0 speedup needed for target answer latency.

Maps 084 512-token answer seconds to the multiplicative speedup
needed to reach disclosed targets (60 s, 30 s): speedup =
answer_s / target_s. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path

TARGETS_S = (60, 30)

def speedup_needed(answer_s, target_s):
    if answer_s <= 0 or target_s <= 0:
        raise ValueError("answer_s and target_s must be positive")
    return max(1.0, answer_s / target_s)

def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature084.json").read_text())
    rows = []
    for r in base["results"]:
        rows.append(dict(
            budget_mb=r["budget_mb"], context=r["context"],
            scheme=r["scheme"],
            **{f"speedup_512tok_{t}s":
               speedup_needed(r["answer_512tok_s"], t)
               for t in TARGETS_S}))
    row = dict(targets_s=list(TARGETS_S), results=rows,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature085.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 085 results (speedup for target answer latency)", "",
          "Speedup = 512-token answer seconds (084) / target; "
          "analytic only; does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"x{r['speedup_512tok_60s']:.1f} for 60s, "
                  f"x{r['speedup_512tok_30s']:.1f} for 30s")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
