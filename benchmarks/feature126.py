"""Feature 126: encode speedup needed given cached-encode reuse.

Inverse of feature125: with one synthetic encode reused across k
sessions of n tokens, overhead m = 1 + encode/(x*k*n*decode), so
speedup x = encode/((m-1)*k*n*decode). Reuse and speedup trade
off exactly (only their product matters). Analytic; does NOT
approve G0.
"""
import json
from pathlib import Path
def reuse_encode_speedup(encode_s, decode_s_per_token,
                         sessions=(128,512,2048), reuses=(1,5,20),
                         targets=(1.25,1.1,1.05)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in sessions) \
       or any(k<=0 for k in reuses) or any(m<=1 for m in targets):
        raise ValueError("positive times/sessions/reuses, targets>1")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "speedup_needed":{str(n):{str(k):{str(m):round(
        encode_s/((m-1)*k*n*decode_s_per_token),4) for m in targets}
        for k in reuses} for n in sessions}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=reuse_encode_speedup(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature126.json").write_text(json.dumps(out,indent=1))
    (res/"feature126.md").write_text(
      "# Feature 126 results (G0 reuse encode speedup)\n\n"
      "Analytic only; does NOT approve G0. Encode speedup x = "
      "encode/((m-1)*k*n*decode) by reuse sessions k, tokens n, "
      "overhead target m (inverse of Feature 125).\n\n"
      f"- speedup_needed: {out['speedup_needed']}\n")
if __name__=="__main__": main()
