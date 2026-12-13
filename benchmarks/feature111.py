"""Feature 111: encode speedup for a fraction of decode-only rate.

Inverts feature110 the other way: at fixed session tokens
128/512/2048, encode speedup needed for the effective rate
(encode amortized in) to reach 50/75/90% of the decode-only
ceiling. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def speedup_for_fraction(encode_s, decode_s_per_token,
                         tokens=(128,512,2048), fractions=(0.5,0.75,0.9)):
    if encode_s<=0 or decode_s_per_token<=0 or any(n<=0 for n in tokens) \
            or any(not 0<f<1 for f in fractions):
        raise ValueError("positive times/tokens, fractions in (0,1)")
    need={str(n):{str(f):f*encode_s/((1-f)*n*decode_s_per_token)
                  for f in fractions} for n in tokens}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "speedup_needed":need}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=speedup_for_fraction(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature111.json").write_text(json.dumps(out,indent=1))
    (res/"feature111.md").write_text(
      "# Feature 111 results (G0 speedup for rate fraction)\n\n"
      "Analytic only; does NOT approve G0.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- speedup_needed: {out['speedup_needed']}\n")
if __name__=="__main__": main()
