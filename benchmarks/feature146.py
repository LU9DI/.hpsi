"""Feature 146: product needed for the rate share ceiling (144).

Inverse of 145: at a fixed session length, encode share falls to
the 144 ceiling s=1-target*decode only when product
p=reuse*speedup >= encode*(1-s)/(tokens*s*decode). Analytic;
does NOT approve G0.
"""
import json
from pathlib import Path
def product_for_rate_share(encode_s, decode_s_per_token,
                           targets=(0.25,0.5,0.65), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in targets) \
            or any(n<=0 for n in tokens):
        raise ValueError("positive encode/decode/targets/tokens")
    out={}
    for t in targets:
        s=1-t*decode_s_per_token
        out[str(t)]={str(n): (encode_s*(1-s)/(n*s*decode_s_per_token)
                     if s>0 else None) for n in tokens}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "product_for_rate_share":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_for_rate_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature146.json").write_text(json.dumps(out,indent=1))
    (res/"feature146.md").write_text(
      "# Feature 146 results (G0 product for rate share)\n\n"
      "Analytic only; does NOT approve G0. Product p=reuse*speedup "
      "needed for encode share to fall to the 144 ceiling for "
      "each target rate, by session tokens.\n\n"
      f"- product_for_rate_share: {out['product_for_rate_share']}\n")
if __name__=="__main__": main()
