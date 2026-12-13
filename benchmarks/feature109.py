"""Feature 109: effective session tokens/sec by encode speedup.

Inverts feature108 totals: tokens divided by total session seconds
(encode amortized in) at 128/512/2048 tokens and encode speedup
x1/x2/x5/x10, vs the decode-only ceiling. Analytic; does NOT
approve G0.
"""
import json
from pathlib import Path
def effective_rate(encode_s, decode_s_per_token,
                   speedups=(1,2,5,10), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(x<=0 for x in speedups) \
            or any(t<=0 for t in tokens):
        raise ValueError("positive times/speedups/tokens")
    rate={str(x):{str(t):t/(encode_s/x+t*decode_s_per_token)
                  for t in tokens} for x in speedups}
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "decode_only_tok_s":1/decode_s_per_token,
      "effective_tok_s":rate}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=effective_rate(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature109.json").write_text(json.dumps(out,indent=1))
    (res/"feature109.md").write_text(
      "# Feature 109 results (G0 session effective rate)\n\n"
      "Analytic only; does NOT approve G0.\n\n"
      f"- decode_only_tok_s: {out['decode_only_tok_s']}\n"
      f"- effective_tok_s: {out['effective_tok_s']}\n")
if __name__=="__main__": main()
