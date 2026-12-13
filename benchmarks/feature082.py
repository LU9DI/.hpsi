"""Feature 082: G0 energy per token at fit ceiling.

Maps the 080 decode-time ceiling to energy per token under disclosed
package-power scenarios (15/45/65 W): J/token = W * s/token. At the
measured synthetic 1.40 s/tok, even a 15 W envelope spends ~21 J per
token -- energy, like time, is compute-bound here. Analytic only;
does NOT approve G0.
"""
import json
from pathlib import Path

POWER_W = (15.0, 45.0, 65.0)

def energy_j_per_token(watts, seconds_per_token):
    if watts <= 0 or seconds_per_token <= 0:
        raise ValueError("watts/seconds_per_token must be positive")
    return watts * seconds_per_token

def main():
    base = json.loads((Path(__file__).parent / "results" /
                       "feature080.json").read_text())
    rows = []
    for r in base["results"]:
        rows.append(dict(
            budget_mb=r["budget_mb"], context=r["context"],
            scheme=r["scheme"], seconds_per_token=r["decode_s_per_token"],
            **{f"j_per_token_{int(w)}w":
               energy_j_per_token(w, r["decode_s_per_token"])
               for w in POWER_W}))
    row = dict(power_scenarios_w=list(POWER_W), results=rows,
               g0_approved=False)
    print(json.dumps(row, indent=1))
    out = Path(__file__).parent / "results" / "feature082.json"
    out.write_text(json.dumps(row, indent=1))
    md = ["# Feature 082 results (energy per token at fit ceiling)", "",
          "J/token = package watts x s/token (080); analytic only; "
          "does NOT approve G0.", ""]
    for r in rows:
        md.append(f"- {r['budget_mb']} MB ctx{r['context']} {r['scheme']}: "
                  f"{r['seconds_per_token']:.2f} s/tok, "
                  f"{r['j_per_token_15w']:.1f} J/tok @15W, "
                  f"{r['j_per_token_45w']:.1f} J/tok @45W, "
                  f"{r['j_per_token_65w']:.1f} J/tok @65W")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")

if __name__ == "__main__":
    main()
