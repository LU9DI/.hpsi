"""Feature 094: G0 encode time share by shape.

Whole-model synthetic encode (063): extrapolated time share per
linear shape. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path
def sweep(shapes):
    if not shapes:
        raise ValueError("shapes must be non-empty")
    totals = {}
    for name, v in shapes.items():
        if v["count"] <= 0 or v["encode_s"] <= 0:
            raise ValueError("count and encode_s must be positive")
        totals[name] = v["count"] * v["encode_s"]
    total = sum(totals.values())
    return {"total_encode_s": total,
            "share_by_shape": {k: v / total for k, v in totals.items()},
            "encode_s_by_shape": totals}
def main():
    res = Path(__file__).parent / "results"
    shapes = json.loads((res / "feature063.json").read_text())["shapes"]
    out = sweep(shapes); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature094.json").write_text(json.dumps(out, indent=1))
    (res / "feature094.md").write_text(
        "# Feature 094 results (G0 encode time share by shape)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- total_encode_s: {out['total_encode_s']}\n"
        f"- share_by_shape: {out['share_by_shape']}\n")
if __name__ == "__main__":
    main()
