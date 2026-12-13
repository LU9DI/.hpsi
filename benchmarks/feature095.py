"""Feature 095: G0 encode Amdahl limit by dominant shape.

Whole-model synthetic encode (063/094): speeding only the dominant
shape (53,7% of encode time) caps total encode speedup. Analytic
only; does NOT approve G0.
"""
import json
from pathlib import Path
def sweep(total_s, dominant_share, speedups=(2, 5, 10, 100)):
    if total_s <= 0 or not 0 < dominant_share < 1:
        raise ValueError("total_s positive and share in (0,1)")
    if any(s <= 1 for s in speedups):
        raise ValueError("speedups must exceed 1")
    out = {}
    for s in speedups:
        factor = (1 - dominant_share) + dominant_share / s
        out[str(s)] = {"encode_s": total_s * factor,
                       "overall_speedup": 1 / factor}
    limit = 1 / (1 - dominant_share)
    return {"total_encode_s": total_s, "dominant_share": dominant_share,
            "by_dominant_speedup": out,
            "amdahl_limit_speedup": limit,
            "amdahl_limit_encode_s": total_s / limit}
def main():
    res = Path(__file__).parent / "results"
    prev = json.loads((res / "feature094.json").read_text())
    share = max(prev["share_by_shape"].values())
    out = sweep(prev["total_encode_s"], share); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature095.json").write_text(json.dumps(out, indent=1))
    (res / "feature095.md").write_text(
        "# Feature 095 results (G0 encode Amdahl limit)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- dominant_share: {share}\n"
        f"- amdahl_limit_speedup: {out['amdahl_limit_speedup']}\n"
        f"- amdahl_limit_encode_s: {out['amdahl_limit_encode_s']}\n"
        f"- by_dominant_speedup: {out['by_dominant_speedup']}\n")
if __name__ == "__main__":
    main()
