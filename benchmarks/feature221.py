"""Feature 221: overshoot reduction share on cap sixteenthing.

Complement of Feature 220 remaining share (reduction = 1 - remaining),
extends Feature 215 eighthing reduction share: one minus sixteenthed
overshoot over original (never below zero: finer product grid).
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def _cell(encode_s, decode_s_per_token, ceiling, n, k):
    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
    tier=math.ceil(p/k)
    amortized=encode_s/(tier*k)
    return tier, tier*k, (n*decode_s_per_token)/amortized
def reuse_capped_tier_overshoot_reduction_share_sixteenthing(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        caps=(16,32,80,160)):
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
                        encode_s,decode_s_per_token,ceiling,n,k//16)
                    floor=(1-ceiling)/ceiling
                    overshoot=ratio-floor
                    sixteenthed_overshoot=ratio2-floor
                    remaining=(sixteenthed_overshoot/overshoot
                               if overshoot>0 else 1.0)
                    reduction=1-remaining
                    growth=sixteenthed_overshoot-overshoot
                    cells[str(k)]={"whole_tier":tier,
                                   "delivered_product":delivered,
                                   "decode_encode_share_ratio":ratio,
                                   "sixteenthed_cap":k//16,
                                   "sixteenthed_whole_tier":tier2,
                                   "sixteenthed_delivered_product":delivered2,
                                   "sixteenthed_decode_encode_share_ratio":ratio2,
                                   "ratio_floor":floor,
                                   "ratio_overshoot":overshoot,
                                   "sixteenthed_ratio_overshoot":sixteenthed_overshoot,
                                   "overshoot_growth":growth,
                                   "overshoot_remaining":sixteenthed_overshoot,
                                   "overshoot_reduction_share":reduction,
                                   "overshoot_remaining_share":remaining,
                                   "overshoot_growth_share":remaining-1,
                                   "overshoot_reduction":overshoot-sixteenthed_overshoot,
                                   "delivered_change":delivered2-delivered,
                                   "whole_tier_change":tier2-tier}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_overshoot_reduction_share_sixteenthing":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_overshoot_reduction_share_sixteenthing(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature221.json").write_text(json.dumps(out,indent=1))
    (res/"feature221.md").write_text(
      "# Feature 221 results (G0 reuse capped tier overshoot reduction share sixteenthing)\n\n"
      "Analytic only; does NOT approve G0. Absolute ratio "
      "overshoot reduction share after the reuse cap is reduced "
      "to a sixteenth (never below zero: finer grid).\n\n"
      f"- reuse_capped_tier_overshoot_reduction_share_sixteenthing: {out['reuse_capped_tier_overshoot_reduction_share_sixteenthing']}\n")
if __name__=="__main__": main()
