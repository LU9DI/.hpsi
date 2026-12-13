"""Feature 084: G0 answer latency at fit ceiling.

Maps 080 decode s/token to wall time for disclosed answer lengths
(128/512/2048 tokens): seconds = tokens * s/token. Analytic only;
does NOT approve G0.
"""
import json
from pathlib import Path

ANSWER_TOKENS = (128, 512, 2048)

def answer_seconds(s_per_token, tokens):
    if s_per_token <= 0 or tokens <= 0:
        raise ValueError("s_per_token and tokens must be positive")
    return s_per_token * tokens

def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature080.json").read_text())
    rows = []
    for r in base["results"]:
        rows.append(dict(
            budget_mb=r["budget_mb"], context=r["context"],
            scheme=r["scheme"],
            **{f"answer_{n}tok_s":
               answer_seconds(r["decode_s_per_token"], n)
               for n in ANSWER_TOKENS}))
    row = dict(answer_tokens=list(ANSWER_TOKENS), results=rows,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature084.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 084 results (answer latency at fit ceiling)", "",
          "Seconds = tokens * decode s/token (080); analytic only; "
          "does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"128tok {r['answer_128tok_s']:.0f}s, "
                  f"512tok {r['answer_512tok_s']:.0f}s, "
                  f"2048tok {r['answer_2048tok_s']:.0f}s")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
