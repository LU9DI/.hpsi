"""Feature 096: G0 dominant-shape speedup required for target encode.

Inverse Amdahl (095): speeding only the dominant shape (53,7% of
encode time) cannot reach targets at/below the floor. Analytic
only; does NOT approve G0.
"""
import json
from pathlib import Path
def required(total_s, dominant_share, targets_s=(600, 450, 400, 300)):
    if total_s <= 0 or not 0 < dominant_share < 1:
        raise ValueError("total_s positive and share in (0,1)")
    if any(t <= 0 or t >= total_s for t in targets_s):
        raise ValueError("targets must be in (0,total_s)")
    floor_s = total_s * (1 - dominant_share)
    out = {}
    for t in targets_s:
        denom = t / total_s - (1 - dominant_share)
        out[str(t)] = {"feasible": denom > 0,
                       "required_dominant_speedup":
                           dominant_share / denom if denom > 0 else None}
    return {"total_encode_s": total_s, "dominant_share": dominant_share,
            "amdahl_floor_encode_s": floor_s, "by_target_s": out}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    share = max(prev["share_by_shape"].values())
    out = required(prev["total_encode_s"], share)
    out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature096.json").write_text(json.dumps(out, indent=1))
    (res / "feature096.md").write_text(
        "# Feature 096 results (G0 dominant speedup required)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- amdahl_floor_encode_s: {out['amdahl_floor_encode_s']}\n"
        f"- by_target_s: {out['by_target_s']}\n")
if __name__ == "__main__":
    main()
