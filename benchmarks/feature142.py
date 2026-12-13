"""Feature 142: wall time at encode-share token threshold.

At 141's required token count n, delivery wall time is
encode/p + n*decode. Diluting encode share by generating more
tokens trades share for total latency. Analytic; NOT G0.
"""
import json, math
from pathlib import Path
def wall_time_at_share(encode_s, decode_s_per_token,
                       shares=(0.5,0.25,0.1,0.05), products=(1,5,10,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(not 0<s<1 for s in shares) \
       or any(p<=0 for p in products):
        raise ValueError("positive times/products, shares in (0,1)")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "wall_time_s":{str(s):{str(p):encode_s/p+math.ceil(
        encode_s*(1-s)/(s*p*decode_s_per_token))*decode_s_per_token
        for p in products} for s in shares}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=wall_time_at_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature142.json").write_text(json.dumps(out,indent=1))
    (res/"feature142.md").write_text(
      "# Feature 142 results (G0 wall time at encode share)\n\n"
      "Analytic only; does NOT approve G0. Delivery wall time at "
      "141's required token count for encode-share targets by "
      "product p=reuse*speedup.\n\n"
      f"- wall_time_s: {out['wall_time_s']}\n")
if __name__=="__main__": main()
