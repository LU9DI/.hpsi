"""Feature 107: encode share by session tokens and encode speedup.

Crosses synthetic encode amortization (103) with speedup (105):
encode share of session time at 128/512/2048 decoded tokens and
encode speedup x1/x2/x5/x10. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def share_by_speedup(encode_s, decode_s_per_token,
                     speedups=(1,2,5,10), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(x<=0 for x in speedups) \
            or any(t<=0 for t in tokens):
        raise ValueError("positive times/speedups/tokens")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "encode_share":{str(x):{str(t):(encode_s/x)/((encode_s/x)+t*decode_s_per_token)
                                for t in tokens} for x in speedups}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=share_by_speedup(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature107.json").write_text(json.dumps(out,indent=1))
    (res/"feature107.md").write_text(
      "# Feature 107 results (G0 encode share by speedup)\n\n"
      "Analytic only; does NOT approve G0.\n\n"
      f"- encode_share: {out['encode_share']}\n")
if __name__=="__main__": main()
