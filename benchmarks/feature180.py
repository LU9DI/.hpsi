"""Feature 180: delivered product change on cap doubling.

Feature 179 reports how ratio ceiling attainment changes
when the reuse cap doubles; this reports the underlying
delivered product change. Doubling rounds the delivered
product to a coarser grid, so the delivered product can
only rise or hold, never fall toward the exact product.
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def _cell(encode_s, decode_s_per_token, ceiling, n, k):
    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
    tier=math.ceil(p/k)
    amortized=encode_s/(tier*k)
    return tier, tier*k, amortized/(n*decode_s_per_token)
def reuse_capped_tier_delivered_change(encode_s, decode_s_per_token,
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
                    tier,delivered,ratio=_cell(
                        encode_s,decode_s_per_token,ceiling,n,k)
                    tier2,delivered2,ratio2=_cell(
                        encode_s,decode_s_per_token,ceiling,n,2*k)
                    cells[str(k)]={"whole_tier":tier,
                                   "delivered_product":delivered,
                                   "encode_decode_share_ratio":ratio,
                                   "doubled_cap":2*k,
                                   "doubled_whole_tier":tier2,
                                   "doubled_delivered_product":delivered2,
                                   "doubled_encode_decode_share_ratio":ratio2,
                                   "ratio_change_factor":ratio2/ratio,
                                   "ratio_ceiling":ceiling/(1-ceiling),
                                   "doubled_ratio_ceiling_attainment":
                                       ratio2/(ceiling/(1-ceiling)),
                                   "ratio_ceiling_attainment":
                                       ratio/(ceiling/(1-ceiling)),
                                   "attainment_change":
                                       ratio2/(ceiling/(1-ceiling))
                                       -ratio/(ceiling/(1-ceiling)),
                                   "attainment_change_factor":
                                       ratio2/ratio,
                                   "delivered_change":
                                       delivered2-delivered,
                                   "delivered_change_factor":
                                       delivered2/delivered}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_delivered_change":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_delivered_change(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature180.json").write_text(json.dumps(out,indent=1))
    (res/"feature180.md").write_text(
      "# Feature 180 results (G0 reuse capped tier delivered change)\n\n"
      "Analytic only; does NOT approve G0. Change in "
      "delivered product when the reuse cap doubles "
      "(never negative: coarser product grid).\n\n"
      f"- reuse_capped_tier_delivered_change: {out['reuse_capped_tier_delivered_change']}\n")
if __name__=="__main__": main()
