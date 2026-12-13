"""Feature 099: G0 dominant-speedup grid for target encode.

For dominant speedup in {1,2,3,5,10} and targets {600,450,300,150}s,
required rest speedup; floor is dominant/speedup (rest instant).
Extends 098 (dominant x2 only): even dominant x10 leaves floor
44,8s and 150s needs rest x3,68. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def grid(dominant_s, rest_s, dominant_speedups=(1,2,3,5,10),
         targets_s=(600,450,300,150)):
    if dominant_s <= 0 or rest_s <= 0 or any(s < 1 for s in dominant_speedups):
        raise ValueError("positive times, speedups >= 1")
    out = {}
    for sp in dominant_speedups:
        dom = dominant_s / sp
        out[str(sp)] = {"floor_s": dom, "by_target_s": {
            str(t): (rest_s / (t - dom) if t > dom else None)
            for t in targets_s}}
    return {"dominant_s": dominant_s, "rest_s": rest_s, "grid": out}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    enc = prev["encode_s_by_shape"]
    dom = max(enc.values()); rest = prev["total_encode_s"] - dom
    out = grid(dom, rest); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature099.json").write_text(json.dumps(out, indent=1))
    (res / "feature099.md").write_text(
        "# Feature 099 results (G0 dominant speedup grid)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- grid: {out['grid']}\n")
if __name__ == "__main__":
    main()
