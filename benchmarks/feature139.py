"""Feature 139: encode share of wall-clock delivery time.

138 gives T = encode/p + n*decode; the encode share is
(encode/p)/T. Even at large product the share stays material for
short deliveries. Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def encode_share_wall(encode_s, decode_s_per_token,
                      products=(1,2,5,10,20), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(p<=0 for p in products) \
       or any(n<=0 for n in tokens):
        raise ValueError("positive times/products/tokens")
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "encode_share":{str(p):{str(n):round((encode_s/p)/
        (encode_s/p+n*decode_s_per_token),4) for n in tokens}
        for p in products}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=encode_share_wall(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature139.json").write_text(json.dumps(out,indent=1))
    (res/"feature139.md").write_text(
      "# Feature 139 results (G0 encode share of wall time)\n\n"
      "Analytic only; does NOT approve G0. Encode share of "
      "wall-clock delivery time by product p=reuse*speedup and "
      "tokens delivered (from 138).\n\n"
      f"- encode_share: {out['encode_share']}\\n")
if __name__=="__main__": main()
