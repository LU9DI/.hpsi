# Feature 028 — closing the gap at 4 bits: dim 2, moments^0,5, fast encode/kernel

Origin: Feature 027 left scaled+calibrated additive (dim 8,
4 stages) at PPL 11,24 against INT4 8,79 (FP16 5,05), bpw 4,292
against 4,125, encode ~271 s against ~3,9 s and batch-1 25,9 ms against
3,7 ms (512x2048). D-15 G0 remains NOT approved.

## Diagnosis (screening on 8 real tensors, layers 0 and 5)

Mean relative output error `||(Ŵ-W)Xᵀ||²/||WXᵀ||²` on the calibration
activations, same nominal rate of 4 bits/weight:

| Variant | bpw | mean relout | worst tensor |
|---|---:|---:|---:|
| INT4 group 128 | 4,125 | 0,00571 | 0,01063 |
| dim 8, 4 stages, moments | 4,292 | 0,00406 | 0,00700 |
| dim 4, 2 stages, moments | 4,167 | 0,00322 | 0,00565 |
| dim 2, 1 stage, moments | 4,135 | 0,00230 | 0,00425 |
| dim 4, 2 stages, moments^0,5 | 4,167 | 0,00274 | 0,00509 |
| dim 2, 1 stage, moments^0,5 | 4,135 | 0,00227 | 0,00435 |

Causes: (1) a dim 8 subvector with 4 stages spends codebook
(0,167 bpw) and approximates worse than dim 2/1 stage at the same rate —
weight MSE was already worse than INT4 on the layer 0 tensors;
(2) raw diagonal moments have max/mean in the tens to hundreds and
capture training/normalization; the square root smooths without
discarding calibration; (3) encode paid for identity refinement
(1 stage), `np.add.at`, `rng.choice(p=...)` per k-means++
center, and constant terms in the argmin; (4) the lookup kernel does
`n/dim` Python iterations — with dim 2 that is 1024 in 512x2048.

## Scope

- `train_scaled_additive(..., moments_power=1.0)`: transforms the
  moments by `m**power`, renormalized (mean 1), before
  normalizing/training/encoding/fitting scales. `power=1` is the
  027 path; `power=0,5` is the measured recommendation.
- Fast encode without changing representation/rate: k-means++ via
  quadratic expansion + `searchsorted` (same D² distribution,
  deterministic; RNG sequence differs from the previous implementation),
  center update via `bincount`, argmin without the constant term,
  refinement skipped with 1 stage (exact identity).
- `scaled_additive_slab_kernel`: decodes row blocks
  (cap of 65.536 weights/block) and multiplies via BLAS; never the whole
  dense. `scaled_additive_kernel`: measured hybrid — slab only
  with batch > 1 and `m < n`, lookup in the other cases (the
  027 benchmark timed under tracemalloc, inflating lookup; 028
  times without tracing and measures peak separately).
- Whole-model benchmark (Pythia-70m, canonical fixture
  checked, outside Git): PPL/MSE/bpw/encode of the dim
  8/4/2 and raw/root moments variants against INT4/FP16; batch 1/64 kernel
  with tracemalloc peak. Calibration and evaluation on distinct texts.
- No format/container change, no cost, nothing deleted.
  It does not approve D-15 G0 (70M/512 tokens does not prove a heavy model).

## Requirements

- FR-001: `moments_power` validated (finite, > 0); without moments it is
  ignored only if it is the default, otherwise an explicit error.
- FR-002: deterministic fast encode; skipped 1-stage refinement
  produces codes identical to the path with refinement.
- FR-003: slab/hybrid kernels check against the reference decode
  (batch 1 and >1, m<n, m=n, m>n), `dense_weight_bytes_materialized=0`,
  bounded slab recorded in `max_decoded_slab_bytes`.
- FR-004: benchmark records PPL/NLL, weight MSE, real bpw,
  artifact, encode s, latency, and peak per variant; synthetic smoke.

## Acceptance criterion

- AC-001: whole-model PPL remeasured at the same rate against
  INT4/FP16 with numbers recorded even if it stays behind;
  encode and batch-1 remeasured against INT4/FP16. G0 only changes with
  evidence of a heavy local model at very low cost.
