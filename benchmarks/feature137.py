"""Feature 137: product needed to deliver N tokens in a budget.

136 gives tokens deliverable in budget T at product p; inverting,
delivering n tokens needs encode/p <= T-n*decode, so
p = encode/(T-n*decode). When decode alone fills T, infeasible at
any product. Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def product_for_tokens(encode_s, decode_s_per_token,
                       budgets=(60,300,900), tokens=(128,512,2048)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in budgets) \
       or any(n<=0 for n in tokens):
        raise ValueError("positive times/budgets/tokens")
    def entry(t,n):
        room=t-n*decode_s_per_token
        return None if room<=0 else round(encode_s/room,2)
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "product_needed":{str(t):{str(n):entry(t,n) for n in tokens}
        for t in budgets}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_for_tokens(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature137.json").write_text(json.dumps(out,indent=1))
    (res/"feature137.md").write_text(
      "# Feature 137 results (G0 product for tokens)\n\n"
      "Analytic only; does NOT approve G0. Product p=reuse*speedup "
      "needed to deliver N tokens within wall-clock budget "
      "(inverse of 136); decode alone filling the budget is "
      "infeasible at any product.\n\n"
      f"- product_needed: {out['product_needed']}\n")
if __name__=="__main__": main()
