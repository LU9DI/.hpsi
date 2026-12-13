"""Feature 150: effective-rate overshoot after whole reuse sessions.

149 computes the actual rate after rounding reuse up to whole
sessions; this reports how far above the target that rounding
lands, absolute and relative. Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def rate_overshoot_after_reuse(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        speedups=(1,2,5,10)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in targets) \
            or any(n<=0 for n in tokens) or any(x<=0 for x in speedups):
        raise ValueError("positive encode/decode/targets/tokens/speedups")
    out={}
    for t in targets:
        ceiling=1-t*decode_s_per_token
        row={}
        for n in tokens:
            cells={}
            for x in speedups:
                if ceiling<=0:
                    cells[str(x)]=None
                else:
                    p=encode_s*(1-ceiling)/(n*ceiling*decode_s_per_token)
                    k=max(1, math.ceil(p/x))
                    rate=n/(encode_s/(k*x)+n*decode_s_per_token)
                    cells[str(x)]={"absolute":rate-t,
                                   "relative":rate/t-1}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "rate_overshoot_after_reuse":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=rate_overshoot_after_reuse(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature150.json").write_text(json.dumps(out,indent=1))
    (res/"feature150.md").write_text(
      "# Feature 150 results (G0 rate overshoot after reuse)\n\n"
      "Analytic only; does NOT approve G0. Absolute and relative "
      "effective-rate overshoot above target after rounding reuse "
      "up to whole sessions (Feature 147), by session tokens and "
      "encode speedup.\n\n"
      f"- rate_overshoot_after_reuse: {out['rate_overshoot_after_reuse']}\n")
if __name__=="__main__": main()
