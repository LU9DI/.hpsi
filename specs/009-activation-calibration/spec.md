# Feature 009 — Activation-aware calibration (diagonal moments)

Origin: inventory `docs/ideas-inventory-2026-12-11.md` ("Activation-aware
calibration (diagonal moments) ... on main it can be tested
with correlated synthetic activations; real value requires real
activations; requires its own spec and care not to become a real claim").
This spec is that care: everything here is synthetic, no claim about a
real model, no G0 fixture, no new format.

## Idea

A row's output error is `sum_j x_j * (w_j - ŵ_j)`; under
independence, its expected variance is `sum_j E[x_j^2] * e_j^2`.
Training/encoding the VQ to minimize pure weight MSE treats every
column equally; weighting the distortion by the diagonal moments
`E[x_j^2]` estimated on a calibration split concentrates the rate on the
columns the activations actually amplify. The representation and rate
are those of Feature 004 (same codes/codebook in bytes); only
training/encode change. Moments do not go into the artifact (they are a
conversion parameter; the descriptor is Feature 007/D1-D5).

## Requirements

- FR-001: `diagonal_moments(x_cal)` returns `mean(x^2, axis=0)`
  normalized to mean 1 (invariant to the activations' global
  scale), float64, validated (2-D, finite, non-empty).
- FR-002: `train_codebook_weighted(w, moments, ...)` is the deterministic
  Lloyd of Feature 003 with per-coordinate weighted assignment and center
  updates: distance
  `sum_j a_ij (x_ij - c_kj)^2`, center
  `sum_i a_ij x_ij / sum_i a_ij` over assigned points, where `a_i` are the
  moments of subvector `i`'s columns. Empty cluster: deterministic
  reseed at the point of greatest weighted distortion.
- FR-003: `encode_codebook_weighted(w, codebook16, moments, dim)`
  assigns each subvector by the same weighted criterion.
- FR-004: Moments validated: 1-D, length `n`, finite,
  `>= 0`, not all zero. A zero moment is allowed (a column the
  calibration never activates receives no rate).
- FR-005: Honest evaluation protocol: moments only from the
  calibration split; error reported on a disjoint held-out split; weight
  MSE may worsen (that is the trade-off) and must be reported alongside.
- FR-006: No real claim: synthetic activations with heterogeneous
  per-column scales; with i.i.d. activations the expected gain is ~0.

## Out of scope

Full/off-diagonal Hessian (GPTQ etc.), calibration on a real
model, persisting moments in the format; weighted Additive and weighted joint (008 x 009) were
implemented as follow-ups in the same round (see converge).

## Acceptance

- AC-001: On synthetic data with heterogeneous scales, the weighted
  held-out error < unweighted at the same rate; weight MSE reported.
- AC-002: Uniform moments approximately reproduce the unweighted
  path; determinism; moment validation.
- AC-003: Full suite green; no benchmark artifact touched.
