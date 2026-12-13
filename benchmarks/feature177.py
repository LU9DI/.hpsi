"""Feature 177: ratio ceiling gap after reuse cap doubles.

Feature 176 reports the encode/decode share ratio after the
reuse cap doubles; subtracting it from the exact-product ratio
ceiling gives the remaining absolute and relative gap bought
(or not) by the larger cap. Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def _cell(encode_s, decode_s_per_token, ceiling, n, k):
    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
    tier=math.ceil(p/k)
    amortized=encode_s/(tier*k)
    return tier, tier*k, amortized/(n*decode_s_per_token)
def reuse_capped_tier_ratio_ceiling_gap(encode_s, decode_s_per_token,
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
                                   "doubled_ratio_ceiling_gap":
                                       ceiling/(1-ceiling)-ratio2,
                                   "doubled_ratio_ceiling_gap_share":
                                       1-ratio2/(ceiling/(1-ceiling))}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_ratio_ceiling_gap":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_ratio_ceiling_gap(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature177.json").write_text(json.dumps(out,indent=1))
    (res/"feature177.md").write_text(
      "# Feature 176 results (G0 reuse capped tier ratio ceiling gap)\n\n"
      "Analytic only; does NOT approve G0. Remaining gap between "
      "the encode-to-decode share ratio after the reuse cap "
      "doubles and the exact-product ratio ceiling.\n\n"
      f"- reuse_capped_tier_ratio_ceiling_gap: {out['reuse_capped_tier_ratio_ceiling_gap']}\n")
if __name__=="__main__": main()
