"""Feature 098: G0 combined dominant+rest speedup for target encode.

With dominant shape sped x2 (448,4 s -> 224,2 s), the remaining
386,9 s must shrink to target-224,2 s: 600 s needs rest x1,03,
450 s x1,71, 300 s x5,10; 224 s is the floor at dominant x2.
Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def combined(dominant_s, rest_s, dominant_speedup=2.0,
             targets_s=(600, 450, 400, 300)):
    if dominant_s <= 0 or rest_s <= 0 or dominant_speedup < 1:
        raise ValueError("positive times, speedup >= 1")
    dom = dominant_s / dominant_speedup
    out = {}
    for t in targets_s:
        budget = t - dom
        out[str(t)] = {"rest_budget_s": budget,
                       "required_rest_speedup": (rest_s / budget
                                                 if budget > 0 else None)}
    return {"dominant_s": dominant_s, "rest_s": rest_s,
            "dominant_speedup": dominant_speedup,
            "floor_s": dom, "by_target_s": out}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    enc = prev["encode_s_by_shape"]
    dom = max(enc.values()); rest = prev["total_encode_s"] - dom
    out = combined(dom, rest)
    out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature098.json").write_text(json.dumps(out, indent=1))
    (res / "feature098.md").write_text(
        "# Feature 098 results (G0 combined speedup)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- floor_s: {out['floor_s']}\n- by_target_s: {out['by_target_s']}\n")
if __name__ == "__main__":
    main()
