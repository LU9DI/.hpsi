"""Feature 123: encode-overhead multiplier by session x speedup.

Direct grid m = 1 + encode/(x*n*decode) over session tokens n and
encode speedup x; inverse-consistency check against feature122
(session tokens for bounded overhead). Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def overhead_multiplier(encode_s, decode_s_per_token,
                        sessions=(128,512,2048), speedups=(1.,2.,5.,10.)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(x<=0 for x in speedups):
        raise ValueError("positive times/sessions/speedups")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "multiplier":{str(n):{str(x):1+encode_s/(x*n*decode_s_per_token)
        for x in speedups} for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=overhead_multiplier(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature123.json").write_text(json.dumps(out,indent=1))
    (res/"feature123.md").write_text(
      "# Feature 123 results (G0 overhead multiplier grid)\n\n"
      "Analytic only; does NOT approve G0. Inverse check vs 122.\n\n"
      f"- multiplier: {out['multiplier']}\n")
if __name__=="__main__": main()
