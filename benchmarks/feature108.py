"""Feature 108: total session time by tokens and encode speedup.

Crosses synthetic encode (094) with decode rate (084): total
session seconds at 128/512/2048 tokens and encode speedup
x1/x2/x5/x10, plus seconds saved vs x1. Analytic; does NOT
approve G0.
"""
import json
from pathlib import Path
def session_by_speedup(encode_s, decode_s_per_token,
                     speedups=(1,2,5,10), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(x<=0 for x in speedups) \
            or any(t<=0 for t in tokens):
        raise ValueError("positive times/speedups/tokens")
    total={str(x):{str(t):encode_s/x+t*decode_s_per_token
                   for t in tokens} for x in speedups}
    saved={str(x):{str(t):total["1"][str(t)]-total[str(x)][str(t)]
                   for t in tokens} for x in speedups}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "session_total_s":total,"saved_vs_x1_s":saved}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=session_by_speedup(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature108.json").write_text(json.dumps(out,indent=1))
    (res/"feature108.md").write_text(
      "# Feature 108 results (G0 session time by speedup)\n\n"
      "Analytic only; does NOT approve G0.\n\n"
      f"- session_total_s: {out['session_total_s']}\n"
      f"- saved_vs_x1_s: {out['saved_vs_x1_s']}\n")
if __name__=="__main__": main()
