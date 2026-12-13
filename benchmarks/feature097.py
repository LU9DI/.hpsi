"""Feature 097: G0 uniform speedup required for target encode.

Contrast with dominant-only Amdahl (095/096): speeding every shape
uniformly has no floor, so 300 s needs x2,78 uniform while dominant-
only cannot reach it at any speedup. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def required(total_s, targets_s=(600, 450, 400, 300, 60)):
    if total_s <= 0:
        raise ValueError("total_s positive")
    if any(t <= 0 or t >= total_s for t in targets_s):
        raise ValueError("targets must be in (0,total_s)")
    return {"total_encode_s": total_s,
            "by_target_s": {str(t): {"required_uniform_speedup": total_s / t}
                            for t in targets_s}}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    out = required(prev["total_encode_s"])
    out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature097.json").write_text(json.dumps(out, indent=1))
    (res / "feature097.md").write_text(
        "# Feature 097 results (G0 uniform speedup required)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- by_target_s: {out['by_target_s']}\n")
if __name__ == "__main__":
    main()
