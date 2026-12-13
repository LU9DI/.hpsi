"""Feature 164: absolute product slack of the whole speedup tier.

Absolute counterpart of the Feature 163 excess factor (as
Feature 152 was to 151): rounding the encode speedup up to
a whole tier under a reuse cap delivers product tier*k
instead of the exact product p; slack = tier*k - p (>= 0),
and excess factor = 1 + slack/p. Analytic; does NOT
approve G0.
"""
import json, math
from pathlib import Path
def reuse_capped_tier_slack(encode_s, decode_s_per_token,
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
                    cells[str(k)]={"whole_tier":tier,
                                   "exact_product":p,
                                   "delivered_product":tier*k,
                                   "product_slack":tier*k-p}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_slack":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_slack(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature164.json").write_text(json.dumps(out,indent=1))
    (res/"feature164.md").write_text(
      "# Feature 164 results (G0 reuse capped tier slack)\n\n"
      "Analytic only; does NOT approve G0. Absolute product "
      "slack delivered by rounding the encode speedup up "
      "to the whole tier of Feature 160 under a cached-"
      "encode reuse cap, by tokens.\n\n"
      f"- reuse_capped_tier_slack: {out['reuse_capped_tier_slack']}\n")
if __name__=="__main__": main()
