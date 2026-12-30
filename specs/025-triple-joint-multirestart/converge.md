# Feature 025 — Converge

Implemented as specified: `train_additive_multirestart` gains
`triple_joint_passes: int = 0` and `triple_shortlist: int = 8`
(validated before training). With `triple_joint_passes >= 1`, the
final baseline and greedy-finalist pipeline adds, after
the pair, `refine_additive_triple_joint` (016) with the same
`moments`; non-finalist restarts do not pay for triple-joint and
selection remains greedy (014). Default 0 reproduces Feature 022 bit
for bit. Since triple-joint is guarded per pass (016) and is the last
step, the result is never worse than the same multi-restart with
`triple_joint_passes=0` (promised, unlike the joint in 022) nor
than the 1-restart pipeline with the same configuration. Below
3 stages it is a no-op inherited from 016. No format, rate,
or kernel change; D-15 G0 remains not approved and no synthetic fixture
substitutes for the gate. (Numbered 025: it was born 023, but code-usage
entropy merged as 023, PR #22, and the canonical fixture
as 024, PR #23; base rebased onto main 452f309.)

Synthetic benchmark recorded in
`benchmarks/results/feature025.md` (script
`benchmarks/feature025.py`, separate folder): i.i.d. Gaussian matrix
`generate_matrix(512, 512, seed=7)`, mr4 mixed init,
training `sample_size=16384, iterations=10`, beam 8, joint1, pair
1 pass shortlist 16, triple-joint 0 vs 1 pass shortlist 8,
held-out batch 64, same rate on both sides:

| Stages | Bits/weight | MSE triple0 | MSE triple1 | ΔMSE | Held-out rel. L2 triple0 → triple1 |
|---|---|---|---|---|---|
| 3 | 3,384 | 4,8880e-05 | 4,7916e-05 | −1,97% | 0,15866 → 0,15720 (−0,92%) |
| 4 | 4,509 | 1,4279e-05 | 1,3832e-05 | −3,13% | 0,08584 → 0,08452 (−1,54%) |

Honest interpretation: on this synthetic seed, triple-joint in the final
pipeline buys distortion at the same rate over beam-joint+pair, and
held-out improves along with it — the spec hypothesis is confirmed here,
with a larger gain at 4 stages (more triples available). The triple0
MSE at 4 stages reproduces Feature 022's exactly
(1,4279e-05), confirming default compatibility. Encode times in the report are from a shared VM under contention
(159/109 s at 3 stages — triple1 "faster" is scheduling noise,
not a gain; 266/454 s at 4) and hold only as an order
of magnitude; the structural cost is the one disclosed in the spec (2×
triple refinement + 1 refit per pass and final candidate).
Nothing here measures a real tensor: the report was generated before the
merge of Feature 024, which found the canonical fixture (G0
remains not approved); measuring triple-joint on 024's real tensor is
the natural next step and remains open, as does 4096 scale
(T006). Changing the default would require more seeds and the real tensor.

Tests: `tests/test_triple_joint_multirestart.py` (8 tests:
default bit for bit vs the 022 pipeline, restarts=1 identical to the
single pipeline, guards vs 1 restart and vs triple0, no-op below
3 stages, determinism, weighted with guard, validation,
benchmark smoke test), 8/8 OK. Full suite OK on base
452f309 (282 tests, exit 0).

Still open: triple-joint in all restarts / post-refinement
selection, 4-opt, beam-joint in all restarts,
triple-joint and other pipelines on the real tensor (024) and at 4096
scale, integrity/descriptor behind D1–D5 (Feature 007),
row lookup behind the lineage decision.
