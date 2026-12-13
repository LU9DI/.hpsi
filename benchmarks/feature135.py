"""Feature 135: product needed for a wall-clock session budget.

134 gives session time at rate for product p; inverting, a session
lasting T seconds at rate r spends T*(1-r*decode) on encode, so
p = encode/(T*(1-r*decode)). At/above decode ceiling infeasible.
Analytic; NOT G0 approval.
"""
import json
from pathlib import Path
def product_for_session_budget(encode_s, decode_s_per_token,
                               budgets=(60,300,900), rates=(0.25,0.5,0.65)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in budgets) \
       or any(r<=0 for r in rates):
        raise ValueError("positive times/budgets/rates")
    def entry(t,r):
        if r*decode_s_per_token>=1: return None
        return round(encode_s/(t*(1-r*decode_s_per_token)),2)
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "ceiling_tok_s":round(1/decode_s_per_token,4),
      "product_needed":{str(t):{str(r):entry(t,r) for r in rates}
        for t in budgets}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=product_for_session_budget(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature135.json").write_text(json.dumps(out,indent=1))
    (res/"feature135.md").write_text(
      "# Feature 135 results (G0 product for session budget)\n\n"
      "Analytic only; does NOT approve G0. Product p=reuse*speedup "
      "needed to finish at rate within wall-clock budget (inverse "
      "of 134); at/above ceiling infeasible.\n\n"
      f"- ceiling_tok_s: {out['ceiling_tok_s']}\n"
      f"- product_needed: {out['product_needed']}\n")
if __name__=="__main__": main()
