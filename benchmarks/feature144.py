"""Feature 144: encode-share ceiling for effective rate (inverse 143).

143 caps rate at (1-s)/decode for encode share s, so reaching a
target rate needs share <= 1 - target*decode, whatever the
reuse*speedup product; at/above the decode-only ceiling no share
works. Analytic; does NOT approve G0.
"""
import json
from pathlib import Path
def share_for_rate(decode_s_per_token, targets=(0.25,0.5,0.65)):
    if decode_s_per_token<=0 or any(t<=0 for t in targets):
        raise ValueError("positive decode rate and targets")
    return {"decode_s_per_token":decode_s_per_token,
      "decode_ceiling_tok_s":1/decode_s_per_token,
      "max_encode_share":{str(t): (1-t*decode_s_per_token
        if t*decode_s_per_token<1 else None) for t in targets}}
def main():
    res=Path(__file__).parent/"results"
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=share_for_rate(rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature144.json").write_text(json.dumps(out,indent=1))
    (res/"feature144.md").write_text(
      "# Feature 144 results (G0 share for rate)\n\n"
      "Analytic only; does NOT approve G0. Encode share must fall "
      "to at most 1-target*decode for the target effective rate, "
      "independent of product p=reuse*speedup.\n\n"
      f"- decode_ceiling_tok_s: {out['decode_ceiling_tok_s']}\n"
      f"- max_encode_share: {out['max_encode_share']}\n")
if __name__=="__main__": main()
