"""Feature 153: wasted fraction of the last reuse session.

152 reports product slack in absolute units; dividing by the
speedup (one session's product step) gives the fraction of the
final whole session that rounding wastes, in [0,1). Analytic;
does NOT approve G0.
"""
import json, math
from pathlib import Path
def reuse_session_waste(encode_s, decode_s_per_token,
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
                    cells[str(x)]={"sessions":k,
                                   "exact_sessions":p/x,
                                   "wasted_fraction":(k*x-p)/x}
            row[str(n)]=cells
        out[str(t)]=row
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_session_waste":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_session_waste(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature153.json").write_text(json.dumps(out,indent=1))
    (res/"feature153.md").write_text(
      "# Feature 153 results (G0 reuse session waste)\n\n"
      "Analytic only; does NOT approve G0. Fraction of the final "
      "whole reuse session wasted by rounding (Feature 152 slack "
      "over one session's product step), by session tokens and "
      "encode speedup.\n\n"
      f"- reuse_session_waste: {out['reuse_session_waste']}\n")
if __name__=="__main__": main()
