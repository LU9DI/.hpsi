# Feature 025 — triple-joint in the multi-restart final pipeline

Origin: open item from the Feature 022 converge ("triple-joint in the
multi-restart final pipeline"). The current final pipeline (014/021/
022) is beam (011) -> optional beam-joint (012) -> pair (013) over the
baseline and the greedy finalist; no step re-optimizes code triples
or refits centers for refined codes in that pipeline, even though
triple-joint (016) does that outside it and measured a gain over
beam-joint+pair+triple in a single pipeline. Hypothesis to measure, not
assumed: adding triple-joint after the pair, only on the two
final candidates (not on every restart, due to cost), buys
distortion at the same rate over the 022 pipeline with `joint_passes=1`.
Labeled synthetic benchmark (no synthetic fixture
replaces the gate), no format/rate/kernel change, no D1–D5 or
lineage decision. Default off, reproducing 022
exactly. Below 3 stages there is no triple: triple-joint (016)
returns the input unchanged, inherited and disclosed behavior.

## Requirements

- FR-001: `triple_joint_passes: int = 0` and
  `triple_shortlist: int = 8` in `train_additive_multirestart`.
  With `triple_joint_passes >= 1`, the baseline and finalist
  final pipeline adds, after the pair (if any),
  `refine_additive_triple_joint(passes=triple_joint_passes,
  shortlist=triple_shortlist, moments=moments)`. Finalist selection
  remains greedy (014); non-finalist restarts do not pay for
  triple-joint.
- FR-002: Guards preserved and one more than 022: baseline and
  finalist use the same configuration, so the result is never
  worse than the 1-restart pipeline with the same configuration
  (incl. init/joint). Since triple-joint is guarded per pass
  (016) and is the last step, each final candidate never worsens vs
  its pre-triple result; hence the result is also never worse
  than the same multi-restart with `triple_joint_passes=0` — here the
  comparison is promised, not just measured (unlike the 022
  joint, whose subsequent pair starts from another point).
  `triple_joint_passes=0` reproduces 022 bit for bit; `restarts=1`
  with triple-joint is exactly that single pipeline; stages < 3
  with triple-joint reproduce the pipeline without it.
- FR-003: Deterministic given the seeds; plain and moments-weighted
  (009) compose.
- FR-004: Validation before training: `triple_joint_passes`
  integer `>= 0` and `triple_shortlist` integer in
  `1..MAX_CODEBOOK_K`, otherwise `ValueError`/`TypeError` like the
  other parameters — including with `triple_joint_passes=0`
  (an invalid shortlist does not pass silently).
- FR-005 (disclosed cost): encoder-only. Per final candidate and
  pass, triple-joint costs 2x triple refinement (015) + 1
  refit `O(stages*m*n)` (016); at most 2 final candidates.
  Below 3 stages the cost is zero (immediate return from 016).
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature025.py`, same rate, mixed mr4 joint1
  triple-joint0 vs triple-joint1, 3 and 4 stages (2 stages is a
  no-op by construction, covered by a test, not by a benchmark).
  No real claim.

## Clarifications

- Triple-joint on every restart / post-refinement selection,
  4-opt and beam-joint on every restart remain open; this
  feature measures the cheap version (final candidates only).
- Changing the default would require more seeds/scales and a real tensor (G0).
