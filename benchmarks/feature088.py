"""Feature 088: G0 frontier sensitivity to the rate threshold.

Sweeps min tok/s over 087 rows: how many fitting points reach each
threshold, the best fitting rate, and the speedup the best fitting
point still needs for 1 tok/s. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path

THRESHOLDS = (0.25, 0.5, 1.0, 2.0, 5.0)

def sweep(rows, thresholds=THRESHOLDS):
    fitting = [r for r in rows if r["current_fits"]]
    if not fitting:
        raise ValueError("no fitting rows")
    best = max(r["current_tokps"] for r in fitting)
    return {
        "fitting_points": len(fitting),
        "best_fitting_tokps": best,
        "speedup_to_1_tokps": 1.0 / best,
        "reach": {str(t): sum(1 for r in fitting
                               if r["current_tokps"] >= t)
                  for t in thresholds},
    }

def main():
    res = Path(__file__).parent / "results"
    rows = json.loads((res / "feature087.json").read_text())["results"]
    out = sweep(rows)
    out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature088.json").write_text(json.dumps(out, indent=1))
    md = ["# Feature 088 results (G0 frontier sensitivity)", "",
          "Threshold sweep over 087; analytic only; does NOT approve G0.",
          "", f"- fitting points: {out['fitting_points']}",
          f"- best fitting rate: {out['best_fitting_tokps']:.3f} tok/s",
          f"- speedup to 1 tok/s: x{out['speedup_to_1_tokps']:.2f}",
          f"- reach by threshold: {out['reach']}"]
    (res / "feature088.md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
