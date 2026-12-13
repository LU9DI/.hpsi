"""Feature 140: product required for encode-share ceiling.

Inverse of 139: share s=(encode/p)/(encode/p+n*decode) solves to
p=encode*(1-s)/(s*n*decode). Short deliveries need large product
just to make encode a minor share of wall time. Analytic; NOT G0.
"""
import json
from pathlib import Path
def product_for_share(encode_s, decode_s_per_token,
                      shares=(0.5,0.25,0.1,0.05), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(not 0<s<1 for s in shares) \
       or any(n<=0 for n in tokens):
        raise ValueError("positive times/tokens, shares in (0,1)")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "required_product":{str(s):{str(n):round(
        encode_s*(1-s)/(s*n*decode_s_per_token),2) for n in tokens}
        for s in shares}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_for_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature140.json").write_text(json.dumps(out,indent=1))
    (res/"feature140.md").write_text(
      "# Feature 140 results (G0 product for encode share)\n\n"
      "Analytic only; does NOT approve G0. Product p=reuse*speedup "
      "required for encode share of wall time at/below target "
      "(inverse of 139).\n\n"
      f"- required_product: {out['required_product']}\n")
if __name__=="__main__": main()
