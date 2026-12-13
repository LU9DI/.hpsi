"""Feature 129: effective tok/s by reuse-speedup product.

rate = n/(encode/p + n*decode), p=x*k; ceiling 1/decode.
Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def product_rate(encode_s, decode_s_per_token,
                 sessions=(128,512,2048), products=(1,2,5,10,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(p<=0 for p in products):
        raise ValueError("positive times/sessions/products")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "ceiling_tok_s":round(1/decode_s_per_token,4),
      "rate_tok_s":{str(n):{str(p):round(
        n/(encode_s/p+n*decode_s_per_token),4) for p in products}
        for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_rate(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature129.json").write_text(json.dumps(out,indent=1))
    (res/"feature129.md").write_text(
      "# Feature 129 results (G0 product effective rate)\n\n"
      "Analytic only; does NOT approve G0. Effective rate "
      "n/(encode/p+n*decode), p=x*k; ceiling 1/decode.\n\n"
      f"- ceiling_tok_s: {out['ceiling_tok_s']}\n"
      f"- rate_tok_s: {out['rate_tok_s']}\n")
if __name__=="__main__": main()
