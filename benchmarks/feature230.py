"""Feature 230: overshoot reduction on cap thirtyseconding.

Absolute counterpart of Feature 227 reduction share, extends Feature 224
sixteenthing reduction, complement of Feature 229 remaining.
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def _cell(encode_s, decode_s_per_token, ceiling, n, k):
    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
    tier=math.ceil(p/k)
    amortized=encode_s/(tier*k)
    return tier, tier*k, (n*decode_s_per_token)/amortized
def reuse_capped_tier_overshoot_reduction_thirtyseconding(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        caps=(32,64,160,320)):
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
                    tier,delivered,ratio=_cell(
                        encode_s,decode_s_per_token,ceiling,n,k)
                    tier2,delivered2,ratio2=_cell(
                        encode_s,decode_s_per_token,ceiling,n,k//32)
                    floor=(1-ceiling)/ceiling
                    overshoot=ratio-floor
                    thirtyseconded_overshoot=ratio2-floor
                    remaining_share=(thirtyseconded_overshoot/overshoot
                               if overshoot>0 else 1.0)
                    reduction=1-remaining_share
                    reduction_abs=overshoot-thirtyseconded_overshoot
                    cells[str(k)]={"whole_tier":tier,
                                   "delivered_product":delivered,
                                   "decode_encode_share_ratio":ratio,
                                   "thirtyseconded_cap":k//32,
                                   "thirtyseconded_whole_tier":tier2,
                                   "thirtyseconded_delivered_product":delivered2,
                                   "thirtyseconded_decode_encode_share_ratio":ratio2,
                                   "ratio_floor":floor,
                                   "ratio_overshoot":overshoot,
                                   "thirtyseconded_ratio_overshoot":thirtyseconded_overshoot,
                                   "overshoot_reduction_abs":reduction_abs,
                                   "overshoot_growth":thirtyseconded_overshoot-overshoot,
                                   "overshoot_reduction_share":reduction,
                                   "overshoot_remaining_share":remaining_share,
                                   "overshoot_growth_share":remaining_share-1,
                                   "overshoot_reduction":overshoot-thirtyseconded_overshoot,
                                   "delivered_change":delivered2-delivered,
                                   "whole_tier_change":tier2-tier}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_overshoot_reduction_thirtyseconding":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_overshoot_reduction_thirtyseconding(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature230.json").write_text(json.dumps(out,indent=1))
    (res/"feature230.md").write_text(
      "# Feature 229 results (G0 reuse capped tier overshoot reduction thirtyseconding)\n\n"
      "Analytic only; does NOT approve G0. Absolute ratio "
      "overshoot reduction after the reuse cap is reduced "
      "to a thirty-second.\n\n"
      f"- reuse_capped_tier_overshoot_reduction_thirtyseconding: {out['reuse_capped_tier_overshoot_reduction_thirtyseconding']}\n")
if __name__=="__main__": main()
