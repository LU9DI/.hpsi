"""Feature 093: G0 encode time at kernel speedup factors.

Inverse of 092: whole-model synthetic encode (063) time at
x2/x5/x10/x14 speedup. Analytic only; does NOT approve G0.
"""
import json
from pathlib import Path
FACTORS = (2.0, 5.0, 10.0, 14.0)
def sweep(encode_s, factors=FACTORS):
    if encode_s <= 0 or any(f <= 0 for f in factors):
        raise ValueError("encode time and factors must be positive")
    return {"encode_s": encode_s,
            "encode_s_at_speedup": {str(f): encode_s / f for f in factors}}
def main():
    res = Path(__file__).parent / "results"
    encode_s = json.loads((res / "feature063.json").read_text())["extrapolated_encode_s"]
    out = sweep(encode_s); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature093.json").write_text(json.dumps(out, indent=1))
    (res / "feature093.md").write_text(
        "# Feature 093 results (G0 encode time at speedup)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- encode_s: {out['encode_s']}\n"
        f"- encode_s_at_speedup: {out['encode_s_at_speedup']}\n")
if __name__ == "__main__":
    main()
