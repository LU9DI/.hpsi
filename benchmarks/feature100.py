"""Feature 100: G0 minimax speedup allocation for target encode.

Minimising max(dominant speedup, rest speedup) subject to
dom/sd + rest/sr <= target gives sd = sr = total/target: no
asymmetric allocation beats uniform speedup in the worst shape.
Extends 099 grid. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def minimax(dominant_s, rest_s, targets_s=(600,450,300,150,60)):
    if dominant_s <= 0 or rest_s <= 0 or any(t <= 0 for t in targets_s):
        raise ValueError("positive times and targets")
    total = dominant_s + rest_s
    return {"dominant_s": dominant_s, "rest_s": rest_s,
            "total_s": total, "by_target_s": {
                str(t): {"minimax_speedup": total / t,
                         "dominant_speedup": total / t,
                         "rest_speedup": total / t}
                for t in targets_s}}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    enc = prev["encode_s_by_shape"]
    dom = max(enc.values()); rest = prev["total_encode_s"] - dom
    out = minimax(dom, rest); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature100.json").write_text(json.dumps(out, indent=1))
    (res / "feature100.md").write_text(
        "# Feature 100 results (G0 minimax speedup)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- by_target_s: {out['by_target_s']}\n")
if __name__ == "__main__":
    main()
