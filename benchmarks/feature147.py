"""Feature 147: reuse sessions needed for the rate share ceiling.

146 gives product p=reuse*speedup needed at fixed session length;
splitting p at a given encode speedup, whole reuse sessions needed
are ceil(p/speedup), at least 1. Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def reuse_sessions_for_rate_share(encode_s, decode_s_per_token,
        targets=(0.25,0.5,0.65), tokens=(128,512,2048),
        speedups=(1,2,5,10)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in targets) \
            or any(n<=0 for n in tokens) or any(x<=0 for x in speedups):
        raise ValueError("positive encode/decode/targets/tokens/speedups")
    out={}
    for t in targets:
        s=1-t*decode_s_per_token
        out[str(t)]={str(n): {str(x): (max(1, math.ceil(
            encode_s*(1-s)/(n*s*decode_s_per_token)/x)) if s>0 else None)
            for x in speedups} for n in tokens}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_sessions_for_rate_share":out}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_sessions_for_rate_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature147.json").write_text(json.dumps(out,indent=1))
    (res/"feature147.md").write_text(
      "# Feature 147 results (G0 reuse sessions for rate share)\n\n"
      "Analytic only; does NOT approve G0. Whole reuse sessions "
      "needed for encode share to fall to the 144 ceiling for "
      "each target rate, by session tokens and encode speedup.\n\n"
      f"- reuse_sessions_for_rate_share: {out['reuse_sessions_for_rate_share']}\n")
if __name__=="__main__": main()
