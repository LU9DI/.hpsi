# Feature 023 — Converge

Implemented per spec: `code_usage_stats(rep)` in
`hpsi/codec.py` measures, read-only, per-stage empirical entropy,
waste vs the fixed log2 K rate, dead centers, and
perplexity for the additive, codebook, and scaled representations,
with aggregates in bits/weight. No format, rate,
training, or kernel change; D-15 G0 intact, with no synthetic fixture as a gate.
(Numbered 023 because Feature 022 beam-joint merged first, PR
#21; base rebased onto main ce1504c.)

Synthetic benchmark recorded in
`benchmarks/results/feature023.md` (script
`benchmarks/feature023.py`, separate folder): i.i.d. Gaussian matrix
`generate_matrix(512, 512, seed=7)`, greedy training with k-means++
init `sample_size=16384, iterations=10`, beam 8 encode, without
pair refinement/multi-restart (the diagnostic is about the codes,
not the pipeline), held-out batch 64:

| Stages | Entropy bits/code per stage | Dead centers | Fixed rate bits/weight | Entropic floor bits/weight | Waste bits/weight | MSE |
|---|---|---|---|---|---|---|
| 2 | 7,951 / 7,982 | 0 / 0 | 2,000 | 1,992 | 0,008 | 1,7898e-4 |
| 4 | 7,948 / 7,980 / 7,908 / 7,797 | 0 in all | 4,000 | 3,954 | 0,046 | 1,5528e-5 |

Honest reading: on this synthetic seed, code usage is almost
uniform (perplexity 222–253 of K=256, no dead center) and total
waste is 0,4% (2 stages) to 1,2% (4 stages) of the code
rate — independent per-stage entropy coding would buy at most that, before index
overhead and loss of random access; it does not pay for a format change on this
evidence. Waste grows in the late stages (stage 3:
0,203 bits/code), which is where a future format spec
would have to look first. The floor ignores cross-stage correlation
(joint entropy ≤ sum of the marginals), so the real gain from
joint coding could be larger — not measured here. Structured real
weights may have a far less uniform distribution;
nothing here measures a real tensor or 4096 scale (T006, G0).
Proven: a deterministic, read-only diagnostic with
exact entropies on known distributions. Not proven:
real-tensor waste, joint entropy across stages.

Tests: `tests/test_code_usage_entropy.py` (8 tests: uniform =
log2 K with no waste, single code = 0 with dead centers,
50/25/25 = 1,5 bits, additive aggregates, scaled representation,
non-mutation/determinism, invalid type, benchmark smoke).
Full suite OK on the previous base (258 tests) and feature tests
OK after the rebase onto ce1504c; the PR's CI runs the full
suite on current main.

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row
lookup behind the lineage decision, 4-opt, output-aware
initialization with full covariance, joint entropy across
stages and real-tensor waste (only with G0).
