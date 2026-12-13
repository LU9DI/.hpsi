"""Feature 102: G0 marginal-return threshold speedup.

Inverts 101: saved_by_next_1x = total/(s(s+1)) <= epsilon iff
s >= (sqrt(1+4*total/epsilon)-1)/2. Prices where pushing uniform
encode speedup stops buying meaningful time. Analytic; does
NOT approve G0.
"""
import json, math
from pathlib import Path
def threshold(total_s, epsilons=(60.0, 30.0, 10.0, 1.0)):
    if total_s <= 0 or any(e <= 0 for e in epsilons):
        raise ValueError("positive total and epsilons")
    return {"total_s": total_s, "by_epsilon_s": {
        str(e): {"min_speedup": (math.sqrt(1 + 4 * total_s / e) - 1) / 2,
                 "encode_s_at_threshold":
                     total_s / ((math.sqrt(1 + 4 * total_s / e) - 1) / 2)}
        for e in epsilons}}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    out = threshold(prev["total_encode_s"]); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature102.json").write_text(json.dumps(out, indent=1))
    (res / "feature102.md").write_text(
        "# Feature 102 results (G0 marginal-return threshold)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- by_epsilon_s: {out['by_epsilon_s']}\n")
if __name__ == "__main__":
    main()
