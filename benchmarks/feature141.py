"""Feature 141: delivery tokens required for encode-share ceiling.

Solving 139's share s=(encode/p)/(encode/p+n*decode) for n:
n=encode*(1-s)/(s*p*decode). At product 1, encode only falls to
10% of wall time after thousands of tokens. Analytic; NOT G0.
"""
import json, math
from pathlib import Path
def tokens_for_share(encode_s, decode_s_per_token,
                     shares=(0.5,0.25,0.1,0.05), products=(1,5,10,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(not 0<s<1 for s in shares) \
       or any(p<=0 for p in products):
        raise ValueError("positive times/products, shares in (0,1)")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "required_tokens":{str(s):{str(p):math.ceil(
        encode_s*(1-s)/(s*p*decode_s_per_token)) for p in products}
        for s in shares}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=tokens_for_share(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature141.json").write_text(json.dumps(out,indent=1))
    (res/"feature141.md").write_text(
      "# Feature 141 results (G0 tokens for encode share)\n\n"
      "Analytic only; does NOT approve G0. Delivery tokens required "
      "for encode share of wall time at/below target by product "
      "p=reuse*speedup (solving 139 for tokens).\n\n"
      f"- required_tokens: {out['required_tokens']}\n")
if __name__=="__main__": main()
