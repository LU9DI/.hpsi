"""Feature 089: G0 frontier sensitivity to kernel speedup.

Applies hypothetical compute speedups to 087 fitting rows: how many
reach 1/2/5 tok/s at each speedup, and the minimum speedup that puts
any fitting point at 1 tok/s. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path

SPEEDUPS = (1.0, 1.4, 2.0, 3.0, 7.0, 14.0)
TARGETS = (1.0, 2.0, 5.0)

def sweep(rows, speedups=SPEEDUPS, targets=TARGETS):
    fitting = [r for r in rows if r["current_fits"]]
    if not fitting:
        raise ValueError("no fitting rows")
    best = max(fitting, key=lambda r: r["current_tokps"])
    return {
        "fitting_points": len(fitting),
        "best_point": {k: best[k] for k in
                       ("budget_mb", "context", "scheme",
                        "current_tokps")},
        "min_speedup_to_1_tokps": 1.0 / best["current_tokps"],
        "reach": {str(s): {str(t): sum(
            1 for r in fitting if r["current_tokps"] * s >= t)
            for t in targets} for s in speedups},
    }

def main():
    res = Path(__file__).parent / "results"
    rows = json.loads((res / "feature087.json").read_text())["results"]
    out = sweep(rows)
    out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature089.json").write_text(json.dumps(out, indent=1))
    md = ["# Feature 089 results (G0 kernel-speedup sensitivity)", "",
          "Hypothetical compute speedup over 087 fitting rows;",
          "analytic only; does NOT approve G0.", "",
          f"- fitting points: {out['fitting_points']}",
          f"- best point: {out['best_point']}",
          f"- min speedup to 1 tok/s: "
          f"x{out['min_speedup_to_1_tokps']:.2f}",
          f"- reach by speedup: {out['reach']}"]
    (res / "feature089.md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
