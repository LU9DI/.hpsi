"""Feature 118: uniform speedup required by session length/rate.

Inverse of feature 117: encode and decode both speed up by x, so
effective rate = N*x/(encode+N*decode). Required x for 1/2/5 tok/s
at 128/512/2048-token sessions. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def required_speedup(encode_s, decode_s_per_token,
                     tokens=(128,512,2048), rates=(1.,2.,5.)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in tokens) \
            or any(r<=0 for r in rates):
        raise ValueError("positive times/tokens/rates")
    need={str(n):{str(r):r*(encode_s+n*decode_s_per_token)/n
                  for r in rates} for n in tokens}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "required_uniform_speedup":need}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=required_speedup(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature118.json").write_text(json.dumps(out,indent=1))
    (res/"feature118.md").write_text(
      "# Feature 118 results (G0 uniform speedup by session rate)\n\n"
      "Analytic only; does NOT approve G0. Inverse of feature 117.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- required_uniform_speedup: {out['required_uniform_speedup']}\n")
if __name__=="__main__": main()
