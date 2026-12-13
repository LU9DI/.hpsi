"""Feature 257: overshoot reduction share on cap onethousandtwentyfourthing.

Complement of Feature 256 reduction share: one minus
onethousandtwentyfourthed overshoot over original (reduction = 1 - remaining); extends
Feature 251 fivehundredtwelfthing reduction share.
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def _cell(encode_s, decode_s_per_token, ceiling, n, k):
    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
    tier=math.ceil(p/k)
    amortized=encode_s/(tier*k)
    return tier, tier*k, (n*decode_s_per_token)/amortized
def reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        caps=(1024,2048,5120,10240)):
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
                        encode_s,decode_s_per_token,ceiling,n,k//1024)
                    floor=(1-ceiling)/ceiling
                    overshoot=ratio-floor
                    onethousandtwentyfourthed_overshoot=ratio2-floor
                    reduction=(1-onethousandtwentyfourthed_overshoot/overshoot
                               if overshoot>0 else 0.0)
                    growth=onethousandtwentyfourthed_overshoot-overshoot
                    cells[str(k)]={"whole_tier":tier,
                                   "delivered_product":delivered,
                                   "decode_encode_share_ratio":ratio,
                                   "onethousandtwentyfourthed_cap":k//1024,
                                   "onethousandtwentyfourthed_whole_tier":tier2,
                                   "onethousandtwentyfourthed_delivered_product":delivered2,
                                   "onethousandtwentyfourthed_decode_encode_share_ratio":ratio2,
                                   "ratio_floor":floor,
                                   "ratio_overshoot":overshoot,
                                   "onethousandtwentyfourthed_ratio_overshoot":onethousandtwentyfourthed_overshoot,
                                   "overshoot_growth":growth,
                                   "overshoot_remaining":onethousandtwentyfourthed_overshoot,
                                   "overshoot_reduction_share":reduction,
                                   "overshoot_growth_share":-reduction,
                                   "overshoot_reduction":overshoot-onethousandtwentyfourthed_overshoot,
                                   "delivered_change":delivered2-delivered,
                                   "whole_tier_change":tier2-tier}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature257.json").write_text(json.dumps(out,indent=1))
    (res/"feature257.md").write_text(
      "# Feature 257 results (G0 reuse capped tier overshoot reduction share onethousandtwentyfourthing)\n\n"
      "Analytic only; does NOT approve G0. Absolute ratio "
      "overshoot reduction share after the reuse cap is reduced "
      "to a one-thousand-twenty-fourth (never below zero: finer grid).\n\n"
      f"- reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing: {out['reuse_capped_tier_overshoot_reduction_share_onethousandtwentyfourthing']}\n")
if __name__=="__main__": main()
