"""Feature 103: G0 encode amortization over a decode session.

One-time synthetic encode (094, 835 s) amortized over decoded
tokens at the 084 decode rate: break-even tokens where encode
equals total decode time, and encode overhead per token / share
of session time at 128/512/2048 tokens. Analytic; does NOT
approve G0.
"""
import json
from pathlib import Path
def amortization(encode_s, decode_s_per_token, tokens=(128, 512, 2048)):
    if encode_s <= 0 or decode_s_per_token <= 0 or any(n <= 0 for n in tokens):
        raise ValueError("positive encode, decode rate and tokens")
    return {"encode_s": encode_s,
            "decode_s_per_token": decode_s_per_token,
            "breakeven_tokens": encode_s / decode_s_per_token,
            "by_tokens": {str(n): {
                "encode_overhead_s_per_token": encode_s / n,
                "encode_share_of_session": encode_s / (encode_s + decode_s_per_token * n)}
                for n in tokens}}
def main():
    res = Path(__file__).parent / "results"
    encode = json.loads((res / "feature094.json").read_text())["total_encode_s"]
    first = json.loads((res / "feature084.json").read_text())["results"][0]
    rate = first["answer_128tok_s"] / 128
    out = amortization(encode, rate); out["g0_approved"] = False
    print(json.dumps(out))
    (res / "feature103.json").write_text(json.dumps(out, indent=1))
    (res / "feature103.md").write_text(
        "# Feature 103 results (G0 encode amortization)\n\n"
        "Analytic only; does NOT approve G0.\n\n"
        f"- breakeven_tokens: {out['breakeven_tokens']}\n"
        f"- by_tokens: {out['by_tokens']}\n")
if __name__ == "__main__":
    main()
