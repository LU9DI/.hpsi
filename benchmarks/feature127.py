"""Feature 127: reuse x speedup product needed for overhead target.

m = 1 + encode/(x*k*n*decode), so only product p=x*k matters:
p = encode/((m-1)*n*decode). Any split of p between reuse sessions
and encode speedup gives same overhead. Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def reuse_speedup_product(encode_s, decode_s_per_token,
                          sessions=(128,512,2048), targets=(1.25,1.1,1.05)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(m<=1 for m in targets):
        raise ValueError("positive times/sessions, targets>1")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "product_needed":{str(n):{str(m):round(
        encode_s/((m-1)*n*decode_s_per_token),4) for m in targets}
        for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_speedup_product(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature127.json").write_text(json.dumps(out,indent=1))
    (res/"feature127.md").write_text(
      "# Feature 127 results (G0 reuse-speedup product)\n\n"
      "Analytic only; does NOT approve G0. Only product p=x*k of "
      "encode speedup and reuse sessions matters: "
      "p = encode/((m-1)*n*decode).\n\n"
      f"- product_needed: {out['product_needed']}\n")
if __name__=="__main__": main()
