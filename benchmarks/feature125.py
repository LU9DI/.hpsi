"""Feature 125: overhead multiplier by cached-encode reuse count.

Inverse of feature124: reusing one synthetic whole-model encode
(feature094) across k sessions of n tokens gives overhead
m = 1 + encode/(k*n*decode). Grid k=1/2/5/10/20, n=128/512/2048.
Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def reuse_overhead(encode_s, decode_s_per_token,
                   sessions=(128,512,2048), reuses=(1,2,5,10,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(k<=0 for k in reuses):
        raise ValueError("positive times/sessions/reuses")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "overhead_multiplier":{str(n):{str(k):round(
        1+encode_s/(k*n*decode_s_per_token),4) for k in reuses}
        for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_overhead(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature125.json").write_text(json.dumps(out,indent=1))
    (res/"feature125.md").write_text(
      "# Feature 125 results (G0 reuse overhead grid)\n\n"
      "Analytic only; does NOT approve G0. Overhead multiplier "
      "m = 1 + encode/(k*n*decode) by reuse sessions k and tokens n.\n\n"
      f"- overhead_multiplier: {out['overhead_multiplier']}\n")
if __name__=="__main__": main()
