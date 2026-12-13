"""Feature 130: reuse-speedup product for rate fraction of ceiling.

rate/ceiling = 1/m, m=1+encode/(p*n*decode), so
p = encode/(n*decode*(1/f-1)). Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def product_for_fraction(encode_s, decode_s_per_token,
                         sessions=(128,512,2048),
                         fractions=(0.5,0.75,0.9,0.95)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(not 0<f<1 for f in fractions):
        raise ValueError("positive times/sessions, fractions in (0,1)")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "product_needed":{str(n):{str(f):round(
        encode_s/(n*decode_s_per_token*(1/f-1)),2) for f in fractions}
        for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_for_fraction(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature130.json").write_text(json.dumps(out,indent=1))
    (res/"feature130.md").write_text(
      "# Feature 130 results (G0 product for rate fraction)\n\n"
      "Analytic only; does NOT approve G0. Product p=x*k needed for "
      "effective rate to reach fraction f of decode-only ceiling.\n\n"
      f"- product_needed: {out['product_needed']}\n")
if __name__=="__main__": main()
