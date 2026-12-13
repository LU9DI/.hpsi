"""Feature 105: encode speedup for share ceiling at fixed session.

At 512-token session (084 decode), synthetic encode (094, 835 s)
must shrink so its share of session time is <=50/25/10%.
Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def speedup_for_share(encode_s, decode_s_per_token, tokens=512, shares=(0.5,0.25,0.1)):
    if encode_s<=0 or decode_s_per_token<=0 or tokens<=0 or any(not 0<s<1 for s in shares):
        raise ValueError("positive times/tokens and shares in (0,1)")
    decode=tokens*decode_s_per_token
    return {"encode_s":encode_s,"decode_s":decode,"tokens":tokens,
      "max_encode_s":{str(s): decode*s/(1-s) for s in shares},
      "speedup_needed":{str(s): encode_s*(1-s)/(decode*s) for s in shares}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=speedup_for_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature105.json").write_text(json.dumps(out,indent=1))
    (res/"feature105.md").write_text("# Feature 105 results (G0 encode speedup for share)\n\nAnalytic only; does NOT approve G0.\n\n"+f"- speedup_needed: {out['speedup_needed']}\n")
if __name__=="__main__": main()
