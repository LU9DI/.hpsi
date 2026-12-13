"""Feature 091: G0 minimum speedup by memory budget and target.

From 090 best fitting rate per budget: speedup each budget needs to
reach 1/2/5 tok/s. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path

TARGETS = (1.0, 2.0, 5.0)

def sweep(best_by_budget, targets=TARGETS):
    if not best_by_budget:
        raise ValueError("no budgets")
    return {
        "budgets_mb": sorted(int(b) for b in best_by_budget),
        "min_speedup_by_budget_target": {
            str(b): {str(t): t / rate for t in targets}
            for b, rate in sorted(best_by_budget.items(),
                                  key=lambda kv: int(kv[0]))},
    }

def main():
    res = Path(__file__).parent / "results"
    best = json.loads((res / "feature090.json").read_text())[
        "best_tokps_by_budget_mb"]
    out = sweep(best)
    out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature091.json").write_text(json.dumps(out, indent=1))
    md = ["# Feature 091 results (G0 speedup by budget)", "",
          "Hypothetical compute speedup per memory budget from 090;",
          "analytic only; does NOT approve G0.", "",
          f"- budgets MB: {out['budgets_mb']}",
          f"- min speedup by budget/target: "
          f"{out['min_speedup_by_budget_target']}"]
    (res / "feature091.md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
