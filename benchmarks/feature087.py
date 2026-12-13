"""Feature 087: G0 feasibility frontier (fit x decode rate).

Joins 078 current-encoding fit with 086 current decode rate per
(budget, context, scheme): a point is on the frontier only if the
current encoding fits AND decode reaches 1 tok/s. Analytic only;
does NOT approve G0.
"""
import json
from pathlib import Path

MIN_TOKPS = 1.0

def verdict(fits, tokps, min_tokps=MIN_TOKPS):
    if tokps <= 0 or min_tokps <= 0:
        raise ValueError("tokps and min_tokps must be positive")
    if fits and tokps >= min_tokps:
        return "fits_and_rate"
    return "fits_only" if fits else "does_not_fit"

def main():
    res = Path(__file__).parent / "results"
    fit = {(r["budget_mb"], r["context"], r["scheme"]): r["current_fits"]
           for r in json.loads((res / "feature078.json").read_text())["results"]}
    rows = []
    for r in json.loads((res / "feature086.json").read_text())["results"]:
        key = (r["budget_mb"], r["context"], r["scheme"])
        rows.append(dict(budget_mb=key[0], context=key[1], scheme=key[2],
                         current_fits=fit[key],
                         current_tokps=r["current_tokps"],
                         verdict=verdict(fit[key], r["current_tokps"])))
    counts = {v: sum(1 for r in rows if r["verdict"] == v)
              for v in ("fits_and_rate", "fits_only", "does_not_fit")}
    row = dict(min_tokps=MIN_TOKPS, counts=counts, results=rows,
               g0_approved=False)
    print(json.dumps(counts))
    out = res / "feature087.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 087 results (G0 feasibility frontier)", "",
          "Fit (078) x decode rate (086); frontier needs fit and "
          ">=1 tok/s; analytic only; does NOT approve G0.", "",
          f"- counts: {counts}"]
    for r in rows:
        if r["verdict"] != "does_not_fit":
            md.append(f"- {r['budget_mb']} MB ctx{r['context']} "
                      f"{r['scheme']}: {r['current_tokps']:.2f} tok/s "
                      f"{r['verdict']}")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
