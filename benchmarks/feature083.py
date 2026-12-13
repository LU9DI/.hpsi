"""Feature 083: G0 battery tokens at fit ceiling.

Maps 082 J/token to tokens per kWh and per disclosed 50 Wh battery:
tokens = Wh*3600 / (J/token). Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path

BATTERY_WH = 50.0

def tokens_per_wh(joules_per_token):
    if joules_per_token <= 0:
        raise ValueError("joules_per_token must be positive")
    return 3600.0 / joules_per_token

def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature082.json").read_text())
    rows = []
    for r in base["results"]:
        rows.append(dict(
            budget_mb=r["budget_mb"], context=r["context"],
            scheme=r["scheme"],
            **{f"tokens_50wh_{w}w":
               BATTERY_WH * tokens_per_wh(r[f"j_per_token_{w}w"])
               for w in (15, 45, 65)}))
    row = dict(battery_wh=BATTERY_WH, results=rows, g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature083.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 083 results (battery tokens at fit ceiling)", "",
          "Tokens per 50 Wh = 50*3600/(J/token, 082); analytic only; "
          "does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"{r['tokens_50wh_15w']:.0f} tok/50Wh @15W, "
                  f"{r['tokens_50wh_45w']:.0f} @45W, "
                  f"{r['tokens_50wh_65w']:.0f} @65W")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
