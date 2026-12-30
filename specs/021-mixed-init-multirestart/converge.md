# Feature 021 — Converge

Implemented as specified: `init="mixed"` in
`train_additive_multirestart` alternates Forgy (even restart) and
k-means++ (odd restart), plain and weighted; baseline restart 0 is
Forgy, guard against the 1-restart Forgy pipeline;
mixed `restarts=1` is exactly that pipeline (equality test).
Single-codebook trainers keep rejecting `"mixed"`.
Default and pure inits reproduce 020 (the benchmark below
reproduces the 020 MSE values: 1,7828e-4/1,7799e-4 and 1,5435e-5/1,5100e-5).
Representation, rate and kernels unchanged; D-15 G0 intact, no
synthetic fixture as a gate.

Synthetic benchmark recorded in
`benchmarks/results/feature021.md` (script
`benchmarks/feature021.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, beam 8, pair 1 pass
shortlist 16, held-out batch 64, cumulative times from one
run on this shared VM (noisy):

| Stages | Pipeline | Weight MSE | vs mr4 Forgy | Held-out rel. L2 | Encode s |
|---|---|---|---|---|---|
| 2 | multi-restart 4, Forgy | 1,7828e-4 | — | 0,30182 | 45,1 |
| 2 | multi-restart 4, k-means++ | 1,7799e-4 | −0,16% | 0,30311 | 51,1 |
| 2 | multi-restart 4, mixed | 1,7799e-4 | −0,16% | 0,30311 | 44,9 |
| 2 | multi-restart 2, mixed | 1,7799e-4 | −0,16% | 0,30311 | 35,6 |
| 4 | multi-restart 4, Forgy | 1,5435e-5 | — | 0,08860 | 76,4 |
| 4 | multi-restart 4, k-means++ | 1,5100e-5 | −2,17% | 0,08830 | 67,8 |
| 4 | multi-restart 4, mixed | 1,5100e-5 | −2,17% | 0,08830 | 56,8 |
| 4 | multi-restart 2, mixed | 1,5100e-5 | −2,17% | 0,08830 | 37,9 |

Same bytes within each stage count (2,259
bits/weight at 2; 4,509 at 4). Mixed exactly ties pure
k-means++ at both stage counts — including with 2 restarts (1 Forgy +
1 k-means++): on this seed the winning restart was already a k-means++
among the first two, the same fact that made mr2 tie mr4 in
020. In other words, the diversity hypothesis gained nothing over
pure here; what mixed proves on this seed is only that it does not dilute the
winner, paying for half the k-means++ initializations (encode times
lower than pure at both stage counts, but noisy — order of
magnitude, not latency).

Honest reading: mixed is an option guarded against 1-restart Forgy
that, on this synthetic seed, delivers the same as pure k-means++ with
half the k-means++ restarts; it is not evidence that alternating does
better on another seed/scale, nor a default change. Held-out follows
the 020 pattern (slight worsening at 2 stages, improvement at 4). Structured
real weights may amplify or erase the effect, and nothing here
measures a real tensor or 4096 scale (T006, G0). Proven:
deterministic policy, guard preserved, same rate. Not proven:
transfer to a real model, diversity advantage across
seeds, survival under beam-joint/triple-joint.

Tests: `tests/test_mixed_init_multirestart.py` (6 tests:
mixed `restarts=1` identical to Forgy, guard vs Forgy,
determinism, weighted with guard, validation incl. `"mixed"`
rejected in the simple trainer, benchmark smoke). Full
suite OK: 250 tests (244 on main ed8b17b + 6 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row-wise
lookup behind the lineage decision, 4-opt, beam-joint per
restart, measuring k-means++/mixed under beam-joint/triple-joint,
output-aware initialization with full covariance and
code-entropy diagnosis (ideas researched in
`docs/ideas-inventory-2026-12-11.md`).
