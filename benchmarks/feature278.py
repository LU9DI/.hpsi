"""Feature 278: absolute overshoot reduction on cap eightthousandonehundredninetytwothing.

Absolute counterpart of Feature 275 reduction share, extends Feature 272
fourthousandninetysixthing reduction: reduction is original minus
eightthousandonehundredninetytwohed overshoot (never negative: finer grid).
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def _cell(encode_s, decode_s_per_token, ceiling, n, k):
    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
    tier=math.ceil(p/k)
    amortized=encode_s/(tier*k)
    return tier, tier*k, (n*decode_s_per_token)/amortized
def reuse_capped_tier_overshoot_reduction_eightthousandonehundredninetytwothing(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        caps=(8192,16384,40960,81920)):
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
                        encode_s,decode_s_per_token,ceiling,n,k//8192)
                    floor=(1-ceiling)/ceiling
                    overshoot=ratio-floor
                    eightthousandonehundredninetytwohed_overshoot=ratio2-floor
                    remaining=(eightthousandonehundredninetytwohed_overshoot/overshoot
                               if overshoot>0 else 1.0)
                    growth=eightthousandonehundredninetytwohed_overshoot-overshoot
                    cells[str(k)]={"whole_tier":tier,
                                   "delivered_product":delivered,
                                   "decode_encode_share_ratio":ratio,
                                   "eightthousandonehundredninetytwohed_cap":k//8192,
                                   "eightthousandonehundredninetytwohed_whole_tier":tier2,
                                   "eightthousandonehundredninetytwohed_delivered_product":delivered2,
                                   "eightthousandonehundredninetytwohed_decode_encode_share_ratio":ratio2,
                                   "ratio_floor":floor,
                                   "ratio_overshoot":overshoot,
                                   "eightthousandonehundredninetytwohed_ratio_overshoot":eightthousandonehundredninetytwohed_overshoot,
                                   "overshoot_growth":growth,
                                   "overshoot_remaining":eightthousandonehundredninetytwohed_overshoot,
                                   "overshoot_remaining_share":remaining,
                                   "overshoot_reduction_share":1-remaining,
                                   "overshoot_growth_share":remaining-1,
                                   "overshoot_reduction":overshoot-eightthousandonehundredninetytwohed_overshoot,
                                   "delivered_change":delivered2-delivered,
                                   "whole_tier_change":tier2-tier}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_overshoot_reduction_eightthousandonehundredninetytwothing":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_overshoot_reduction_eightthousandonehundredninetytwothing(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature278.json").write_text(json.dumps(out,indent=1))
    (res/"feature278.md").write_text(
      "# Feature 278 results (G0 reuse capped tier overshoot reduction eightthousandonehundredninetytwothing)\n\n"
      "Analytic only; does NOT approve G0. Absolute ratio "
      "overshoot reduction after the reuse cap is reduced "
      "to a one-eight-thousand-one-hundred-ninety-second (never above original: finer grid).\n\n"
      f"- reuse_capped_tier_overshoot_reduction_eightthousandonehundredninetytwothing: {out['reuse_capped_tier_overshoot_reduction_eightthousandonehundredninetytwothing']}\n")
if __name__=="__main__": main()
