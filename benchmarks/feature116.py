"""Feature 116: minimum session tokens by encode-only speedup.

Encode-side counterpart of feature115: with decode fixed
(feature084), how long must a session be for encode speedup x
alone to reach an absolute effective rate? Rates at/above the
decode-only ceiling are infeasible at any encode speedup.
Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def min_tokens(encode_s, decode_s_per_token,
               speedups=(1.,2.,5.,10.), rates=(0.25,0.5,0.65)):
    if encode_s<=0 or decode_s_per_token<=0 or any(x<=0 for x in speedups) \
            or any(r<=0 for r in rates):
        raise ValueError("positive times/speedups/rates")
    need={}
    for x in speedups:
        need[str(x)]={}
        for r in rates:
            denom=1-r*decode_s_per_token
            need[str(x)][str(r)]=(math.ceil(r*encode_s/x/denom)
                                  if denom>0 else None)
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "min_session_tokens":need}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=min_tokens(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature116.json").write_text(json.dumps(out,indent=1))
    (res/"feature116.md").write_text(
      "# Feature 116 results (G0 min session tokens, encode speedup)\n\n"
      "Analytic only; does NOT approve G0. None = rate at/above the "
      "decode-only ceiling, infeasible at any encode speedup.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- min_session_tokens: {out['min_session_tokens']}\n")
if __name__=="__main__": main()
