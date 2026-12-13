"""Feature 119: asymptotic floor of uniform speedup (118).

As session length grows, required uniform speedup tends to
rate*decode_s_per_token; finite sessions pay an encode-overhead
multiplier above that floor. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def speedup_floor(encode_s, decode_s_per_token,
                  tokens=(128,512,2048), rates=(1.,2.,5.)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in tokens) \
            or any(r<=0 for r in rates):
        raise ValueError("positive times/tokens/rates")
    floor={str(r):r*decode_s_per_token for r in rates}
    overhead={str(n):{str(r):(encode_s+n*decode_s_per_token)/
                      (n*decode_s_per_token) for r in rates}
              for n in tokens}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "asymptotic_speedup_floor":floor,
      "encode_overhead_multiplier":overhead}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=speedup_floor(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature119.json").write_text(json.dumps(out,indent=1))
    (res/"feature119.md").write_text(
      "# Feature 119 results (G0 uniform speedup floor)\n\n"
      "Analytic only; does NOT approve G0. Floor of feature 118.\n\n"
      f"- asymptotic_speedup_floor: {out['asymptotic_speedup_floor']}\n"
      f"- encode_overhead_multiplier: {out['encode_overhead_multiplier']}\n")
if __name__=="__main__": main()
