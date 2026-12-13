"""Feature 138: wall-clock time to deliver N tokens at product p.

137 gives product p=reuse*speedup needed to deliver n tokens within
budget T; directly, T = encode/p + n*decode. Even at infinite
product the decode term alone bounds delivery. Analytic; NOT G0
approval.
"""
import json
from pathlib import Path
def time_for_tokens(encode_s, decode_s_per_token,
                    products=(1,2,5,10,20), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(p<=0 for p in products) \
       or any(n<=0 for n in tokens):
        raise ValueError("positive times/products/tokens")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "time_s":{str(p):{str(n):round(encode_s/p+n*decode_s_per_token,1)
        for n in tokens} for p in products},
      "decode_only_s":{str(n):round(n*decode_s_per_token,1) for n in tokens}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=time_for_tokens(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature138.json").write_text(json.dumps(out,indent=1))
    (res/"feature138.md").write_text(
      "# Feature 138 results (G0 time for tokens)\n\n"
      "Analytic only; does NOT approve G0. Wall-clock time to deliver "
      "N tokens at product p=reuse*speedup (inverse of 137); decode "
      "alone bounds delivery at any product.\n\n"
      f"- time_s: {out['time_s']}\n"
      f"- decode_only_s: {out['decode_only_s']}\n")
if __name__=="__main__": main()
