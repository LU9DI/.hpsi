"""Feature 134: wall-clock time of the session that reaches a rate.

133 gives tokens n needed at product p for absolute rate; the
session itself lasts encode/p + n*decode seconds, so reaching a
rate by lengthening the session trades rate for latency. Analytic;
NOT G0 approval.
"""
import json, math
from pathlib import Path
def session_time_at_rate(encode_s, decode_s_per_token,
                         products=(1,5,10), rates=(0.25,0.5,0.65)):
    if encode_s<=0 or decode_s_per_token<=0 or any(p<=0 for p in products) \
       or any(r<=0 for r in rates):
        raise ValueError("positive times/products/rates")
    def entry(p,r):
        if r*decode_s_per_token>=1: return None
        n=math.ceil(r*encode_s/(p*(1-r*decode_s_per_token))-1e-9)
        return {"tokens":n,
                "session_s":round(encode_s/p+n*decode_s_per_token,1)}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "ceiling_tok_s":round(1/decode_s_per_token,4),
      "session_at_rate":{str(p):{str(r):entry(p,r) for r in rates}
        for p in products}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=session_time_at_rate(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature134.json").write_text(json.dumps(out,indent=1))
    (res/"feature134.md").write_text(
      "# Feature 134 results (G0 session time at rate)\n\n"
      "Analytic only; does NOT approve G0. Wall-clock session time "
      "at the token count from 133; at/above ceiling infeasible.\n\n"
      f"- ceiling_tok_s: {out['ceiling_tok_s']}\n"
      f"- session_at_rate: {out['session_at_rate']}\n")
if __name__=="__main__": main()
