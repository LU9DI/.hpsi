# Feature 022 — Converge

Implemented per spec: `joint_passes` (default 0) in
`train_additive_multirestart`; with `>= 1`, the final pipeline of
baseline and greedy finalist becomes beam -> beam-joint (012) -> pair
(013), plain and weighted. Finalist selection remains greedy;
non-finalist restarts do not pay for joint. Default reproduces 021
(the benchmark below reproduces the 021 MSEs at joint0:
1,7799e-4 and 1,5100e-5). Representation, rate and kernels unchanged;
D-15 G0 intact, with no synthetic fixture as a gate.

Synthetic benchmark recorded in
`benchmarks/results/feature022.md` (script
`benchmarks/feature022.py`, separate folder): i.i.d. Gaussian
matrix `generate_matrix(512, 512, seed=7)`, training
`sample_size=16384, iterations=10`, mr4, beam 8, pair 1 pass
shortlist 16, held-out batch 64, cumulative times from one
run on this shared VM (noisy):

| Stages | Pipeline | Weight MSE | vs mixed joint0 | Held-out rel. L2 | Encode s |
|---|---|---|---|---|---|
| 2 | mr4 mixed, joint0 (021) | 1,7799e-4 | — | 0,30311 | 63,3 |
| 2 | mr4 mixed, joint1 | 1,7219e-4 | −3,26% | 0,29649 | 82,0 |
| 2 | mr4 Forgy, joint1 | 1,7218e-4 | −3,27% | 0,29719 | 69,9 |
| 4 | mr4 mixed, joint0 (021) | 1,5100e-5 | — | 0,08830 | 77,9 |
| 4 | mr4 mixed, joint1 | 1,4279e-5 | −5,44% | 0,08584 | 139,8 |
| 4 | mr4 Forgy, joint1 | 1,4519e-5 | −3,85% | 0,08624 | 170,1 |

Same bytes within each stage count (2,259
bits/weight at 2; 4,509 at 4). Beam-joint in the final pipeline buys
−3,3%/−5,4% MSE over the 021 pipeline on this seed, with
held-out improving along with it (unlike the 019–021 pattern), paying for a
larger encode (on the order of +30%/+80% in the mixed case; noisy times, order
of magnitude only). Under joint, mixed and Forgy tie at 2
stages (Forgy 0,01% ahead) and mixed is −1,65% ahead
at 4 — that is, the mixed init is not diluted by the stronger
pipeline on this seed, but it also does not separate from Forgy at 2.

Honest reading: joint at the end is the largest encoder gain of
recent rounds on this synthetic seed, at encode cost; it remains an
option (default 0), not the standard, until more seeds/scale/real tensor
(G0). It does not measure post-joint selection (joint on all restarts),
joint_passes > 1, triple-joint at the end, nor a real tensor.
Proven: guard preserved, same rate, synthetic gain with
held-out following. Not proven: real transfer,
stability across seeds, cost at 4096.

Tests: `tests/test_beam_joint_multirestart.py` (7 tests:
default identical to the 021 pipeline, `restarts=1` joint identical to the
manual single pipeline, guard vs 1 joint restart, determinism,
weighted with guard, validation, benchmark smoke). Full
suite OK: 257 tests (250 on main 9130f38 + 7 new).

Still open: real rate-distortion and 4096 scale (G0/cost),
integrity/descriptor behind D1–D5 (Feature 007), row lookup
behind the lineage decision, 4-opt, beam-joint on all
restarts/post-joint selection, triple-joint in the multi-restart final
pipeline, output-aware initialization with full covariance
and code-entropy diagnostics (ideas researched
in `docs/ideas-inventory-2026-12-11.md`).
