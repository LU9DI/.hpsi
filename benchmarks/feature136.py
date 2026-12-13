"""Feature 136: tokens deliverable within a wall-clock budget.

Session time is encode/p + n*decode (p=reuse*speedup), so a budget
T delivers floor((T-encode/p)/decode) tokens, zero while the
amortized encode alone exceeds T. Analytic; NOT G0 approval.
"""
import json, math
from pathlib import Path
def tokens_in_budget(encode_s, decode_s_per_token,
                     budgets=(60,300,900), products=(1,2,5,10,20)):
    if encode_s<=0 or decode_s_per_token<=0 or any(t<=0 for t in budgets) \
       or any(p<=0 for p in products):
        raise ValueError("positive times/budgets/products")
    def entry(t,p):
        room=t-encode_s/p
        return 0 if room<=0 else math.floor(room/decode_s_per_token)
    return {"encode_s":encode_s,"decode_s_per_token":decode_s_per_token,
      "tokens_in_budget":{str(t):{str(p):entry(t,p) for p in products}
        for t in budgets}}
def main():
    res=Path(__file__).parent/"results"
    encode=json.loads((res/"feature094.json").read_text())["total_encode_s"]
    rate=json.loads((res/"feature084.json").read_text())["results"][0]["answer_128tok_s"]/128
    out=tokens_in_budget(encode,rate); out["g0_approved"]=False
    print(json.dumps(out))
    (res/"feature136.json").write_text(json.dumps(out,indent=1))
    (res/"feature136.md").write_text(
      "# Feature 136 results (G0 tokens in budget)\n\n"
      "Analytic only; does NOT approve G0. Tokens deliverable within "
      "wall-clock budget by product p=reuse*speedup; zero while "
      "amortized encode alone exceeds the budget.\n\n"
      f"- tokens_in_budget: {out['tokens_in_budget']}\n")
if __name__=="__main__": main()
