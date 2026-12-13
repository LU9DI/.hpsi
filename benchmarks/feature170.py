"""Feature 170: amortized encode seconds per session at tier.

Whole-tier rounding (160) delivers product tier*cap; the encode
cost charged to each session is encode_s/(tier*cap), the wall
time (168) minus per-token decode. Analytic; NOT G0 approval.
"""
import json, math
from pathlib import Path
def reuse_capped_tier_encode_amortized(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        caps=(1,2,5,10)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in targets) \
            or any(n<=0 for n in tokens) or any(k<=0 for k in caps):
        raise ValueError("positive encode/decode/targets/tokens/caps")
    out={}
    for t in targets:
        ceiling=1-t*decode_s_per_token
        row={}
        for n in tokens:
            cells={}
            for k in caps:
                if ceiling<=0:
                    cells[str(k)]=None
                else:
                    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
                    tier=math.ceil(p/k)
                    amortized=encode_s/(tier*k)
                    cells[str(k)]={"whole_tier":tier,
                                   "exact_product":p,
                                   "delivered_product":tier*k,
                                   "encode_amortized_s":amortized,
                                   "wall_s":amortized+n*decode_s_per_token}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_encode_amortized":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_encode_amortized(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature170.json").write_text(json.dumps(out,indent=1))
    (res/"feature170.md").write_text(
      "# Feature 170 results (G0 reuse capped tier encode amortized)\n\n"
      "Analytic only; does NOT approve G0. Amortized encode "
      "seconds charged per session at the delivered whole "
      "speedup tier under a cached-encode reuse cap.\n\n"
      f"- reuse_capped_tier_encode_amortized: {out['reuse_capped_tier_encode_amortized']}\n")
if __name__=="__main__": main()
