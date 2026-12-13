"""Feature 113: uniform speedup for absolute effective session rate.

Encode speedup alone cannot cross the decode-only ceiling
(feature112). This computes the uniform speedup of both encode and
decode needed for a whole session to reach 1/2/5 tok/s.
Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def uniform_speedup(encode_s, decode_s_per_token,
                    tokens=(128,512,2048), rates=(1.,2.,5.)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in tokens) \
            or any(r<=0 for r in rates):
        raise ValueError("positive times/tokens/rates")
    need={str(n):{str(r):(encode_s+n*decode_s_per_token)/(n/r)
                  for r in rates} for n in tokens}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "uniform_speedup_needed":need}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=uniform_speedup(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature113.json").write_text(json.dumps(out,indent=1))
    (res/"feature113.md").write_text(
      "# Feature 113 results (G0 uniform speedup session rate)\n\n"
      "Analytic only; does NOT approve G0.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- uniform_speedup_needed: {out['uniform_speedup_needed']}\n")
if __name__=="__main__": main()
