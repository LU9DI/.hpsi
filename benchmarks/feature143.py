"""Feature 143: effective rate at encode-share threshold.

At 141's token count the encode share is s, so effective rate is
n/(encode/p + n*decode) = (1-s)/decode: a share target caps the
effective rate at (1-s) of the decode-only ceiling, whatever the
reuse*speedup product. Analytic; NOT G0.
"""
import json, math
from pathlib import Path
def rate_at_share(encode_s, decode_s_per_token,
                  shares=(0.5,0.25,0.1,0.05), products=(1,5,10,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(not 0<s<1 for s in shares) \
       or any(p<=0 for p in products):
        raise ValueError("positive times/products, shares in (0,1)")
    out={}
    for s in shares:
        out[str(s)]={}
        for p in products:
            n=math.ceil(encode_s*(1-s)/(s*p*decode_s_per_token))
            out[str(s)][str(p)]=n/(encode_s/p+n*decode_s_per_token)
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_ceiling_tok_s":1/decode_s_per_token,
      "rate_cap_tok_s":{str(s):(1-s)/decode_s_per_token for s in shares},
      "effective_rate_tok_s":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=rate_at_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature143.json").write_text(json.dumps(out,indent=1))
    (res/"feature143.md").write_text(
      "# Feature 143 results (G0 rate at encode share)\n\n"
      "Analytic only; does NOT approve G0. Effective rate at 141's "
      "required token count is at ~(1-share) of the "
      "decode-only ceiling, independent of product p=reuse*speedup.\n\n"
      f"- decode_ceiling_tok_s: {out['decode_ceiling_tok_s']}\n"
      f"- rate_cap_tok_s: {out['rate_cap_tok_s']}\n"
      f"- effective_rate_tok_s: {out['effective_rate_tok_s']}\n")
if __name__=="__main__": main()
