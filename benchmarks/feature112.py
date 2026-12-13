"""Feature 112: encode speedup for absolute effective session rate.

At fixed session tokens 128/512/2048, encode speedup needed for
effective rate (encode amortized in) to reach 0.25/0.5/0.65 tok/s.
Rates at/above decode-only ceiling are infeasible by encode speedup
alone. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def speedup_for_rate(encode_s, decode_s_per_token,
                     tokens=(128,512,2048), rates=(0.25,0.5,0.65)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in tokens) \
            or any(r<=0 for r in rates):
        raise ValueError("positive times/tokens/rates")
    need={}
    for n in tokens:
        need[str(n)]={}
        for r in rates:
            slack=n/r-n*decode_s_per_token
            need[str(n)][str(r)]=encode_s/slack if slack>0 else None
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,"speedup_needed":need}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=speedup_for_rate(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature112.json").write_text(json.dumps(out,indent=1))
    (res/"feature112.md").write_text(
      "# Feature 112 results (G0 speedup for absolute rate)\n\n"
      "Analytic only; does NOT approve G0.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- speedup_needed: {out['speedup_needed']}\n")
if __name__=="__main__": main()
