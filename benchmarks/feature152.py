"""Feature 152: reuse-product slack after whole sessions.

151 reports the excess factor (rounded over required product);
this reports the same rounding cost in absolute product units:
rounded reuse-times-speedup product minus the exact product the
target rate needs. Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def reuse_product_slack(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        speedups=(1,2,5,10)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in targets) \
            or any(n<=0 for n in tokens) or any(x<=0 for x in speedups):
        raise ValueError("positive encode/decode/targets/tokens/speedups")
    out={}
    for t in targets:
        ceiling=1-t*decode_s_per_token
        row={}
        for n in tokens:
            cells={}
            for x in speedups:
                if ceiling<=0:
                    cells[str(x)]=None
                else:
                    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
                    k=max(1, math.ceil(p/x))
                    cells[str(x)]={"sessions":k,
                                   "required_product":p,
                                   "rounded_product":k*x,
                                   "slack":k*x-p}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_product_slack":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_product_slack(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature152.json").write_text(json.dumps(out,indent=1))
    (res/"feature152.md").write_text(
      "# Feature 152 results (G0 reuse product slack)\n\n"
      "Analytic only; does NOT approve G0. Rounded reuse-times-"
      "speedup product minus the exact product the target rate "
      "needs (Feature 147 rounding), by session tokens and "
      "encode speedup.\n\n"
      f"- reuse_product_slack: {out['reuse_product_slack']}\n")
if __name__=="__main__": main()
