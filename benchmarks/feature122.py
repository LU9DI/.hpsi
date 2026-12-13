"""Feature 122: session length for bounded overhead by encode speedup.

Inverse of feature121: at encode speedup x, overhead multiplier
m = 1 + encode/(x*n*decode), so n >= encode/((m-1)*x*decode) tokens
keep the session within m of the asymptotic floor (119). Analytic;
does NOT approve G0.
"""
import json, math
from pathlib import Path
def session_tokens_for_overhead(encode_s, decode_s_per_token,
                                speedups=(1.,2.,5.,10.),
                                multipliers=(2.,1.5,1.25,1.1)):
    if encode_s<=0 or decode_s_per_token<=0 or any(x<=0 for x in speedups) \
       or any(m<=1 for m in multipliers):
        raise ValueError("positive times/speedups, multipliers > 1")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "session_tokens":{str(x):{str(m):math.ceil(
        encode_s/((m-1)*x*decode_s_per_token))
        for m in multipliers} for x in speedups}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=session_tokens_for_overhead(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature122.json").write_text(json.dumps(out,indent=1))
    (res/"feature122.md").write_text(
      "# Feature 122 results (G0 overhead session by encode speedup)\n\n"
      "Analytic only; does NOT approve G0. Inverse of feature 121.\n\n"
      f"- session_tokens: {out['session_tokens']}\n")
if __name__=="__main__": main()
