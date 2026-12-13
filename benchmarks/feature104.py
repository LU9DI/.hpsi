"""Feature 104: tokens needed for encode share ceiling (inverse 103).

Session tokens at which one-time synthetic encode (094, 835 s)
falls to <=50/25/10% of session time at 084 decode rate.
Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def tokens_for_share(encode_s, decode_s_per_token, shares=(0.5,0.25,0.1)):
    if encode_s<=0 or decode_s_per_token<=0 or any(not 0<s<1 for s in shares):
        raise ValueError("positive times and shares in (0,1)")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "tokens_for_share":{str(s): encode_s*(1-s)/(s*decode_s_per_token) for s in shares}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=tokens_for_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature104.json").write_text(json.dumps(out,indent=1))
    (res/"feature104.md").write_text("# Feature 104 results (G0 amortization share)\n\nAnalytic only; does NOT approve G0.\n\n"+f"- tokens_for_share: {out['tokens_for_share']}\n")
if __name__=="__main__": main()
