"""Feature 117: minimum session tokens by uniform speedup.

Uniform counterpart of features 115/116: encode and decode both
speed up by x, so effective rate scales by x. How long must a
session be to reach 1/2/5 tok/s? Infeasible when x does not beat
the decode-only ceiling scaled by x. Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def min_tokens(encode_s, decode_s_per_token,
               speedups=(1.,2.,5.,10.), rates=(1.,2.,5.)):
    if encode_s<=0 or decode_s_per_token<=0 or any(x<=0 for x in speedups) \
            or any(r<=0 for r in rates):
        raise ValueError("positive times/speedups/rates")
    need={}
    for x in speedups:
        need[str(x)]={}
        for r in rates:
            denom=x-r*decode_s_per_token
            need[str(x)][str(r)]=(math.ceil(r*encode_s/denom)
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
    (res/"feature117.json").write_text(json.dumps(out,indent=1))
    (res/"feature117.md").write_text(
      "# Feature 117 results (G0 min session tokens, uniform speedup)\n\n"
      "Analytic only; does NOT approve G0. None = rate at/above the "
      "scaled decode-only ceiling, infeasible at that speedup.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- min_session_tokens: {out['min_session_tokens']}\n")
if __name__=="__main__": main()
