"""Feature 120: session length for bounded encode overhead (119).

Inverts feature 119: overhead multiplier m = 1 + encode/(n*decode),
so n >= encode/((m-1)*decode) tokens before a session runs within
m of the asymptotic speedup floor. Analytic; does NOT approve G0.
"""
import json, math
from pathlib import Path
def min_tokens_for_overhead(encode_s, decode_s_per_token,
                            multipliers=(2.,1.5,1.25,1.1,1.05)):
    if encode_s<=0 or decode_s_per_token<=0 or any(m<=1 for m in multipliers):
        raise ValueError("positive times, multipliers > 1")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "min_session_tokens":{str(m):math.ceil(
          encode_s/((m-1)*decode_s_per_token)) for m in multipliers}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=min_tokens_for_overhead(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature120.json").write_text(json.dumps(out,indent=1))
    (res/"feature120.md").write_text(
      "# Feature 120 results (G0 overhead session length)\n\n"
      "Analytic only; does NOT approve G0. Inverse of feature 119.\n\n"
      f"- min_session_tokens: {out['min_session_tokens']}\n")
if __name__=="__main__": main()
