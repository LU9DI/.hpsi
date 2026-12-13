"""Feature 172: encode share undershoot below ceiling at delivered tier.

Whole-tier rounding (160) delivers product tier*cap; the encode
share (171) sits at or below the 144 ceiling; undershoot is
ceiling-share, bought by whole-tier rounding.
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def reuse_capped_tier_encode_share_undershoot(encode_s, decode_s_per_token,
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
                    wall=amortized+n*decode_s_per_token
                    cells[str(k)]={"whole_tier":tier,
                                   "exact_product":p,
                                   "delivered_product":tier*k,
                                   "share_ceiling":ceiling,
                                   "encode_share":amortized/wall,
                                   "share_undershoot":ceiling-amortized/wall,
                                   "share_undershoot_relative":(ceiling-amortized/wall)/ceiling,
                                   "wall_s":wall}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_capped_tier_encode_share_undershoot":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_capped_tier_encode_share_undershoot(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature172.json").write_text(json.dumps(out,indent=1))
    (res/"feature172.md").write_text(
      "# Feature 172 results (G0 reuse capped tier encode share undershoot)\n\n"
      "Analytic only; does NOT approve G0. Encode share "
      "undershoot below the 144 ceiling at the delivered whole "
      "speedup tier under a cached-encode reuse cap.\n\n"
      f"- reuse_capped_tier_encode_share_undershoot: {out['reuse_capped_tier_encode_share_undershoot']}\n")
if __name__=="__main__": main()
