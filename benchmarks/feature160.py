"""Feature 160: whole encode speedup tier under a reuse cap.

Inverse/rounding of Feature 159: if encode speedup only
comes in whole tiers, tier = ceil(p/k) and the tier
delivers tier*k/p times the exact product. Analytic;
does NOT approve G0.
"""
import json, math
from pathlib import Path
def reuse_capped_speedup_tier(encode_s, decode_s_per_token,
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
                    cells[str(k)]={"exact_product":p,
                                   "min_speedup":p/k,
                                   "whole_tier":math.ceil(p/k),
                                   "product_factor":math.ceil(p/k)*k/p}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_speedup_tier":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_speedup_tier(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature160.json").write_text(json.dumps(out,indent=1))
    (res/"feature160.md").write_text(
      "# Feature 160 results (G0 reuse capped speedup tier)\n\n"
      "Analytic only; does NOT approve G0. Minimum encode "
      "whole speedup tier when cached-encode reuse is capped "
      "at k sessions (ceil of exact product / k), by tokens.\n\n"
      f"- reuse_capped_speedup_tier: {out['reuse_capped_speedup_tier']}\n")
if __name__=="__main__": main()
