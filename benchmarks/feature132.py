"""Feature 132: product needed for absolute effective rate.

Inverts 129: rate=n/(encode/p+n*decode) gives
p=encode/(n*(1/rate-decode)); rate at/above the decode-only
ceiling 1/decode is infeasible at any product (None).
Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def product_for_rate(encode_s, decode_s_per_token,
                     sessions=(128,512,2048), rates=(0.25,0.5,0.65)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(r<=0 for r in rates):
        raise ValueError("positive times/sessions/rates")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "ceiling_tok_s":round(1/decode_s_per_token,4),
      "product_needed":{str(n):{str(r):(None if r*decode_s_per_token>=1
        else round(encode_s/(n*(1/r-decode_s_per_token)),2))
        for r in rates} for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_for_rate(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature132.json").write_text(json.dumps(out,indent=1))
    (res/"feature132.md").write_text(
      "# Feature 132 results (G0 product for absolute rate)\n\n"
      "Analytic only; does NOT approve G0. Product p=x*k needed for "
      "absolute effective rate; at/above ceiling infeasible.\n\n"
      f"- ceiling_tok_s: {out['ceiling_tok_s']}\n"
      f"- product_needed: {out['product_needed']}\n")
if __name__=="__main__": main()
