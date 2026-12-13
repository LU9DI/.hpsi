"""Feature 110: tokens to reach a fraction of decode-only rate.

Inverts feature109: session tokens needed for the effective rate
(encode amortized in) to reach 50/75/90% of the decode-only
ceiling, by encode speedup x1/x2/x5/x10. Analytic; does NOT
approve G0.
"""
import json
from pathlib import Path
def tokens_for_fraction(encode_s, decode_s_per_token,
                        speedups=(1,2,5,10), fractions=(0.5,0.75,0.9)):
    if encode_s<=0 or decode_s_per_token<=0 or any(x<=0 for x in speedups) \
            or any(not 0<f<1 for f in fractions):
        raise ValueError("positive times/speedups, fractions in (0,1)")
    need={str(x):{str(f):f*encode_s/(x*decode_s_per_token*(1-f))
                  for f in fractions} for x in speedups}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "tokens_needed":need}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=tokens_for_fraction(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature110.json").write_text(json.dumps(out,indent=1))
    (res/"feature110.md").write_text(
      "# Feature 110 results (G0 effective-rate fraction)\n\n"
      "Analytic only; does NOT approve G0.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- tokens_needed: {out['tokens_needed']}\n")
if __name__=="__main__": main()
