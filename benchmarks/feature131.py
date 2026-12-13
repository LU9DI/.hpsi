"""Feature 131: fraction of decode-only ceiling by product.

f = rate/ceiling = 1/(1+encode/(p*n*decode)), p=x*k.
Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def product_fraction(encode_s, decode_s_per_token,
                     sessions=(128,512,2048), products=(1,2,5,10,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(p<=0 for p in products):
        raise ValueError("positive times/sessions/products")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "fraction_of_ceiling":{str(n):{str(p):round(
        1/(1+encode_s/(p*n*decode_s_per_token)),4) for p in products}
        for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_fraction(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature131.json").write_text(json.dumps(out,indent=1))
    (res/"feature131.md").write_text(
      "# Feature 131 results (G0 fraction by product)\n\n"
      "Analytic only; does NOT approve G0. Fraction of decode-only "
      "ceiling 1/(1+encode/(p*n*decode)), p=x*k.\n\n"
      f"- fraction_of_ceiling: {out['fraction_of_ceiling']}\n")
if __name__=="__main__": main()
