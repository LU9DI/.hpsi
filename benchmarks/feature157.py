"""Feature 157: provisioned amortized encode seconds.

Rounding reuse up to whole sessions provisions product k*x
(146/147), so the amortized encode time actually paid per
session is encode/(k*x). Inverse of 156: provisioned plus
headroom equals the exact threshold encode/p. Analytic; does
NOT approve G0.
"""
import json, math
from pathlib import Path
def reuse_provisioned_encode(encode_s, decode_s_per_token,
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
                                   "exact_product":p,
                                   "rounded_product":k*x,
                                   "provisioned_encode_s":
                                       encode_s/(k*x)}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_provisioned_encode":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_provisioned_encode(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature157.json").write_text(json.dumps(out,indent=1))
    (res/"feature157.md").write_text(
      "# Feature 157 results (G0 reuse provisioned encode)\n\n"
      "Analytic only; does NOT approve G0. Provisioned amortized "
      "encode seconds per session after rounding reuse up to "
      "whole sessions (encode / rounded product), by session "
      "tokens and encode speedup.\n\n"
      f"- reuse_provisioned_encode: {out['reuse_provisioned_encode']}\n")
if __name__=="__main__": main()
