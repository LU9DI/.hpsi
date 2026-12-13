"""Feature 307: absolute overshoot remaining on cap twohundredsixtytwothousandonehundredfortyfourthing.

Absolute counterpart of Feature 304 remaining share, extends Feature 301
onehundredthirtyonethousandseventytwothing remaining: the twohundredsixtytwothousandonehundredfortyfourhed overshoot itself
(complement of Feature 306 growth).
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def _cell(encode_s, decode_s_per_token, ceiling, n, k):
    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
    tier=math.ceil(p/k)
    amortized=encode_s/(tier*k)
    return tier, tier*k, (n*decode_s_per_token)/amortized
def reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        caps=(262144,524288,1310720,2621440)):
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
                        encode_s,decode_s_per_token,ceiling,n,k//262144)
                    floor=(1-ceiling)/ceiling
                    overshoot=ratio-floor
                    twohundredsixtytwothousandonehundredfortyfourhed_overshoot=ratio2-floor
                    remaining=(twohundredsixtytwothousandonehundredfortyfourhed_overshoot/overshoot
                               if overshoot>0 else 1.0)
                    growth=twohundredsixtytwothousandonehundredfortyfourhed_overshoot-overshoot
                    cells[str(k)]={"whole_tier":tier,
                                   "delivered_product":delivered,
                                   "decode_encode_share_ratio":ratio,
                                   "twohundredsixtytwothousandonehundredfortyfourhed_cap":k//262144,
                                   "twohundredsixtytwothousandonehundredfortyfourhed_whole_tier":tier2,
                                   "twohundredsixtytwothousandonehundredfortyfourhed_delivered_product":delivered2,
                                   "twohundredsixtytwothousandonehundredfortyfourhed_decode_encode_share_ratio":ratio2,
                                   "ratio_floor":floor,
                                   "ratio_overshoot":overshoot,
                                   "twohundredsixtytwothousandonehundredfortyfourhed_ratio_overshoot":twohundredsixtytwothousandonehundredfortyfourhed_overshoot,
                                   "overshoot_growth":growth,
                                   "overshoot_remaining":twohundredsixtytwothousandonehundredfortyfourhed_overshoot,
                                   "overshoot_remaining_share":remaining,
                                   "overshoot_reduction_share":1-remaining,
                                   "overshoot_growth_share":remaining-1,
                                   "overshoot_reduction":overshoot-twohundredsixtytwothousandonehundredfortyfourhed_overshoot,
                                   "delivered_change":delivered2-delivered,
                                   "whole_tier_change":tier2-tier}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature307.json").write_text(json.dumps(out,indent=1))
    (res/"feature307.md").write_text(
      "# Feature 307 results (G0 reuse capped tier overshoot remaining twohundredsixtytwothousandonehundredfortyfourthing)\n\n"
      "Analytic only; does NOT approve G0. Absolute ratio "
      "overshoot remaining after the reuse cap is reduced "
      "to a one-two-hundred-sixty-two-thousand-one-hundred-forty-fourth (complement of the growth).\n\n"
      f"- reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing: {out['reuse_capped_tier_overshoot_remaining_twohundredsixtytwothousandonehundredfortyfourthing']}\n")
if __name__=="__main__": main()
