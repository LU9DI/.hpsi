"""Feature 133: session tokens needed for absolute effective rate.

Inverts 132 on the session axis: rate=n/(encode/p+n*decode) gives
n=rate*encode/(p*(1-rate*decode)); rate at/above the decode-only
ceiling 1/decode is infeasible at any session length (None).
Analytic; NOT G0 approval.
"""
import json, math
from pathlib import Path
def session_for_rate(encode_s, decode_s_per_token,
                     products=(1,5,10), rates=(0.25,0.5,0.65)):
    if encode_s<=0 or decode_s_per_token<=0 or any(p<=0 for p in products) \
       or any(r<=0 for r in rates):
        raise ValueError("positive times/products/rates")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "ceiling_tok_s":round(1/decode_s_per_token,4),
      "session_tokens_needed":{str(p):{str(r):(None if r*decode_s_per_token>=1
        else math.ceil(r*encode_s/(p*(1-r*decode_s_per_token))-1e-9))
        for r in rates} for p in products}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=session_for_rate(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature133.json").write_text(json.dumps(out,indent=1))
    (res/"feature133.md").write_text(
      "# Feature 133 results (G0 session for absolute rate)\n\n"
      "Analytic only; does NOT approve G0. Session tokens needed at "
      "product p=x*k for absolute effective rate; at/above ceiling "
      "infeasible.\n\n"
      f"- ceiling_tok_s: {out['ceiling_tok_s']}\n"
      f"- session_tokens_needed: {out['session_tokens_needed']}\n")
if __name__=="__main__": main()
