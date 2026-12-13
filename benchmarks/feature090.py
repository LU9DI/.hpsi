"""Feature 090: G0 minimum kernel speedup by decode-rate target.

From 087 fitting rows: minimum hypothetical compute speedup for any
fitting point to reach 1/2/5 tok/s, and the best fitting rate per
memory budget. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path

TARGETS = (1.0, 2.0, 5.0)

def sweep(rows, targets=TARGETS):
    fitting = [r for r in rows if r["current_fits"]]
    if not fitting:
        raise ValueError("no fitting rows")
    best = max(r["current_tokps"] for r in fitting)
    per_budget = {}
    for r in fitting:
        key = str(r["budget_mb"])
        per_budget[key] = max(per_budget.get(key, 0.0),
                              r["current_tokps"])
    return {
        "fitting_points": len(fitting),
        "best_tokps": best,
        "min_speedup_by_target": {str(t): t / best for t in targets},
        "best_tokps_by_budget_mb": per_budget,
    }

def main():
    res = Path(__file__).parent / "results"
    rows = json.loads((res / "feature087.json").read_text())["results"]
    out = sweep(rows)
    out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature090.json").write_text(json.dumps(out, indent=1))
    md = ["# Feature 090 results (G0 min speedup by target)", "",
          "Hypothetical compute speedup over 087 fitting rows;",
          "analytic only; does NOT approve G0.", "",
          f"- fitting points: {out['fitting_points']}",
          f"- best tok/s: {out['best_tokps']:.3f}",
          f"- min speedup by target: {out['min_speedup_by_target']}",
          f"- best tok/s by budget MB: "
          f"{out['best_tokps_by_budget_mb']}"]
    (res / "feature090.md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
