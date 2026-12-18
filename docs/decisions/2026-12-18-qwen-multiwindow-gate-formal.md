# Qwen2.5-7B multi-window gate — formal record (2026-12-18)

Evidence: `benchmarks/results/qwen25_7b_kaggle_multiwindow_evidence_manifest_20261218.json`
(metrics and hashes only; no weights).

- Compression **3.878x** (gate >= 3.50x), source hashes **4/4** LFS match.
- PPL deltas: w1 **+4.79%**, w2 **-1.65%**, w3 **-0.81%**,
  validation **+1.96%**, pooled **+1.04%** (gate <= +5% each and pooled).
- Verdict: **gate passed in measurement**, confirmed across four
  disjoint windows, not a single-window sample.

Status honesty: the pre-registered protocol states this gate alone does
not approve or expand G0. G0 remains as previously approved within its
stated Pythia-70m scope (README, `docs/decisions/2026-12-15-g0-validation.md`).
**FINAL_GO is not approved.** Encoded latency reported is dense
post-dequantization, not a direct HPSI kernel.

License: dual licensing recorded in `LICENSE` (restrictive public +
paid commercial, anonymous rights holder, third-party material never
relicensed). Final public text pending legal validation.
