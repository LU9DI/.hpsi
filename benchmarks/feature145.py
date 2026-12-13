"""Feature 145: session tokens for the rate share ceiling (144).

144 caps encode share at s=1-target*decode for a target effective
rate; with product p=reuse*speedup the share falls to that ceiling
only after tokens >= encode*(1-s)/(p*s*decode). Analytic; does
NOT approve G0.
"""
import json
from pathlib import Path
def tokens_for_rate_share(encode_s, decode_s_per_token,
                          targets=(0.25,0.5,0.65), products=(1,5,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in targets) \
            or any(p<=0 for p in products):
        raise ValueError("positive encode/decode/targets/products")
    out={}
    for t in targets:
        s=1-t*decode_s_per_token
        out[str(t)]={str(p): (encode_s*(1-s)/(p*s*decode_s_per_token)
                     if s>0 else None) for p in products}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "tokens_for_rate_share":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=tokens_for_rate_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature145.json").write_text(json.dumps(out,indent=1))
    (res/"feature145.md").write_text(
      "# Feature 145 results (G0 tokens for rate share)\n\n"
      "Analytic only; does NOT approve G0. Session tokens needed "
      "for encode share to fall to the 144 ceiling for each "
      "target rate, by product p=reuse*speedup.\n\n"
      f"- tokens_for_rate_share: {out['tokens_for_rate_share']}\n")
if __name__=="__main__": main()
