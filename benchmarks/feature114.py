"""Feature 114: decode-only speedup for absolute effective session rate.

With encode fixed (feature094), decode speedup alone has a hard
floor: a session can never beat encode_s, so short sessions cannot
reach interactive rates at any decode speedup. Analytic; does NOT
approve G0.
"""
import json
from pathlib import Path
def decode_speedup(encode_s, decode_s_per_token,
                   tokens=(128,512,2048), rates=(1.,2.,5.)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in tokens) \
            or any(r<=0 for r in rates):
        raise ValueError("positive times/tokens/rates")
    need={}
    for n in tokens:
        need[str(n)]={}
        for r in rates:
            budget=n/r-encode_s
            need[str(n)][str(r)]=(n*decode_s_per_token/budget
                                  if budget>0 else None)
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "decode_speedup_needed":need}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=decode_speedup(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature114.json").write_text(json.dumps(out,indent=1))
    (res/"feature114.md").write_text(
      "# Feature 114 results (G0 decode-only speedup session rate)\n\n"
      "Analytic only; does NOT approve G0. None = infeasible at any "
      "decode speedup (encode floor).\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- decode_speedup_needed: {out['decode_speedup_needed']}\n")
if __name__=="__main__": main()
