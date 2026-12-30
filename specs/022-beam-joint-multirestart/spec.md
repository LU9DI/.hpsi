# Feature 022 — beam-joint in the multi-restart final pipeline

Origin: open items from the 015–021 converges ("beam-joint per
restart") and 019–021 ("measure k-means++/mixed under beam-joint"). The
multi-restart (014) final pipeline is beam (011) + pair (013) over
baseline and greedy finalist; no step refits centers for the
beam codes in that pipeline, although beam-joint (012) does so
outside it. Hypothesis to measure, not assumed: alternating beam-joint before
the pair, only on the two final candidates (not on all restarts, for
cost), buys distortion at the same rate — and the mixed init (021) keeps
or does not keep its tie with the pure init under this stronger pipeline. No real
fixture (D-15 G0 blocked; no synthetic fixture replaces the gate),
no format/rate/kernel change, no D1–D5 or lineage
decision. Default off, reproducing 021 exactly.

## Requirements

- FR-001: `joint_passes: int = 0` in `train_additive_multirestart`.
  With `joint_passes >= 1`, the final pipeline for baseline and finalist
  becomes beam -> `refine_additive_beam_joint(passes=joint_passes,
  beam_width=beam_width, moments=moments)` -> pair (if
  `pair_passes >= 1`). Finalist selection remains greedy (014);
  non-finalist restarts do not pay for beam-joint.
- FR-002: Guard preserved: baseline and finalist use the same
  `joint_passes`, so the result is never worse than the
  1-restart pipeline with the same configuration (incl. init: mixed guards
  against 1 Forgy restart with joint). `joint_passes=0` reproduces
  021 bit for bit; `restarts=1` with joint is exactly that single
  pipeline. Since beam-joint and pair are guarded, joint never worsens the
  final pipeline of a given codebook set vs `joint_passes=0`
  before the pair; against the final result with pair, the comparison is
  measured, not promised (the pair starts from different points).
- FR-003: Deterministic given the seeds; plain and moment-weighted
  (009) compose.
- FR-004: Validation before training: `joint_passes` integer
  `>= 0`, otherwise `ValueError`/`TypeError` like the other parameters.
- FR-005 (disclosed cost): encoder-only. Per final candidate,
  beam-joint costs up to `joint_passes + 1` extra beam encodes +
  refits `O(stages*m*n)` (012); at most 2 final candidates.
- FR-006: Honest measurement: labeled synthetic benchmark in
  `benchmarks/feature022.py`, same rate, mr4 mixed joint0 vs mr4
  mixed joint1 vs mr4 Forgy joint1, 2 and 4 stages. No real claim.

## Clarifications

- Beam-joint on all restarts (post-joint selection) remains open:
  cost `restarts` x beam-joint; this feature measures the cheap version.
- Changing the default would require more seeds/scales and a real tensor (G0).
