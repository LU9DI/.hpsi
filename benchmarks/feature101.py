"""Feature 101: G0 marginal return of uniform encode speedup.

Encode time T(s)=total/s is convex: each extra +1x of uniform
speedup saves total/s - total/(s+1) seconds, shrinking fast.
Extends 100 minimax (uniform is optimal allocation; this prices
pushing it further). Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def marginal(total_s, speedups=(1, 2, 3, 5, 10)):
    if total_s <= 0 or any(s <= 0 for s in speedups):
        raise ValueError("positive total and speedups")
    return {"total_s": total_s, "by_speedup": {
        str(s): {"encode_s": total_s / s,
                 "saved_by_next_1x_s": total_s / s - total_s / (s + 1)}
        for s in speedups}}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    out = marginal(prev["total_encode_s"]); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature101.json").write_text(json.dumps(out, indent=1))
    (res / "feature101.md").write_text(
        "# Feature 101 results (G0 marginal speedup return)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- by_speedup: {out['by_speedup']}\n")
if __name__ == "__main__":
    main()
