"""Feature 124: cached-encode reuse count for bounded overhead.

If the synthetic whole-model encode (feature094) is computed once and
reused across k sessions of n tokens, the overhead multiplier is
m = 1 + encode/(k*n*decode). This inverts it: sessions of reuse
needed for m <= 1.25/1.1/1.05 at n=128/512/2048, no encode speedup.
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def reuse_sessions(encode_s, decode_s_per_token,
                   sessions=(128,512,2048), targets=(1.25,1.1,1.05)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(t<=1 for t in targets):
        raise ValueError("positive times/sessions, targets > 1")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "reuse_sessions":{str(n):{str(t):math.ceil(
        encode_s/((t-1)*n*decode_s_per_token)) for t in targets}
        for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_sessions(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature124.json").write_text(json.dumps(out,indent=1))
    (res/"feature124.md").write_text(
      "# Feature 124 results (G0 cached-encode reuse)\n\n"
      "Analytic only; does NOT approve G0. Sessions of reuse of one "
      "encode for overhead multiplier <= target.\n\n"
      f"- reuse_sessions: {out['reuse_sessions']}\n")
if __name__=="__main__": main()
