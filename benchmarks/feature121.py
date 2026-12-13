"""Feature 121: encode speedup for bounded overhead (119/120).

At a fixed session length n, overhead multiplier
m = 1 + encode/(x*n*decode), so encode speedup
x >= encode/((m-1)*n*decode) keeps the session within m of the
asymptotic floor. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def encode_speedup_for_overhead(encode_s, decode_s_per_token,
                                sessions=(128,512,2048),
                                multipliers=(2.,1.5,1.25,1.1)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(m<=1 for m in multipliers):
        raise ValueError("positive times/sessions, multipliers > 1")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "encode_speedup":{str(n):{str(m):encode_s/((m-1)*n*decode_s_per_token)
        for m in multipliers} for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=encode_speedup_for_overhead(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature121.json").write_text(json.dumps(out,indent=1))
    (res/"feature121.md").write_text(
      "# Feature 121 results (G0 overhead encode speedup)\n\n"
      "Analytic only; does NOT approve G0. Inverse of features 119/120.\n\n"
      f"- encode_speedup: {out['encode_speedup']}\n")
if __name__=="__main__": main()
