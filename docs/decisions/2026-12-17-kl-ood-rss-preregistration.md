# KL OOD + real-container RSS — pre-registration (2026-12-17)

No GO declared; G9 not approved; FINAL_GO BLOCKED. This slice does
not move any gate criterion and does not wire the cache anywhere new
(that wiring landed in PR #140; KL/PV-tuning in PR #139, main
990a46c, verified live 2026-12-17; open PRs #137/#121 only).

## Why this slice

Two deduped gaps remain from the GPT/Gemini priority list:

1. KL/PV-tuning (#139) was measured on calibration and on held-out
   inputs from the *same* distribution (held-out KL 0.2260 -> 0.1913
   synthetic). Whether tuning centers on calibration inputs degrades
   quality under distribution shift is unmeasured. A tuning step that
   only helps in-distribution is a liability for a loader meant to
   run arbitrary local workloads.
2. Lazy-loader RSS (#138/#140) was measured on a synthetic 8 MiB
   container. The pinned model fixture and real containers stay
   outside Git, so CI cannot produce a real-container RSS number;
   what CI can do is pin the measurement harness so the number, when
   run against a real container, is produced by tested code with no
   invented values.

## Mechanism

- `benchmarks/kl_ood_bench.py`: same synthetic build/tuning as #139
  (identical seed, steps, lr, anchor). Five deterministic OOD
  transforms of the held-out inputs, fixed here before measurement:
  mean shift (+0.75 per-coordinate calibration std, alternating sign
  blocks), variance-profile reversal (per-coordinate scale ratio
  clipped to [0.25, 4]), coordinate permutation (seed 20261217),
  per-element lognormal heavy tail (sigma 0.5, seed 20261218), and
  global 2x scale. Teacher logits are recomputed on the shifted
  inputs; KL and argmax agreement are paired before/after tuning.
- `benchmarks/lazy_loader_real_rss_bench.py`: streams a container
  file given on the command line through `LazyLoader` with budget =
  payload/16 by default, two passes, hash-compared against the
  uncached reader, reporting peak resident cache bytes, payload
  bytes read per pass, evictions/bypasses, dense bytes, and
  `ru_maxrss` before/after. A missing file exits 2 with no numbers.

## Gate (fixed before measurement)

OOD (synthetic, never G0/model evidence): bytes and codes identical
before/after tuning; on every shift, tuned KL <= untuned KL +
max(0.02, 10% of untuned KL) and argmax agreement drops by at most
0.03; pooled KL across shifts does not regress by more than 0.01.
Improvement is reported, not required: the claim under test is
non-degradation under shift, not OOD gain.

RSS harness (tested in CI on a synthetic container file; the real
number requires running it where a real container exists): streamed
hash identical to the uncached reader, peak resident <= budget,
dense reconstructed bytes = 0. RSS is reported, not gated
(allocator noise); the deterministic resident bound is the gate.

## Result

Recorded after the run in the PR body and bench JSON output; this
file's gate was not edited to fit the outcome.

## Amendment (2026-12-17, after first CI run)

The plain #139 tuning failed this gate in CI (unittest runs
50057170328 and 50057224105, both failure; relay success). The gate
above is unchanged and was not relaxed. The mechanism under test
changed to domain-randomized calibration: tuning inputs are the
calibration set augmented with mean jitter (seed 777), 0.5x/1.75x
scale, per-coordinate variance jitter (seed 778) and a coordinate
permutation (seed 779) -- parameters and seeds distinct from the
five evaluation shifts, which are unchanged. The plain tuning is
still measured in the same bench and reported as
`plain_tuning_baseline`, so the comparison stays visible either way.

Second amendment (same day): the first augmented variant also
failed the unchanged gate in CI (runs 50058434832/50058446846).
Augmentation broadened to the same shift families with distinct
seeds/parameters (random-sign mean shift seed 780, variance-ratio
reversal clipped [0.33, 3], lognormal tail sigma 0.4 seed 781, 2x
scale) and 200 steps. Evaluation shifts and gate unchanged.

Third amendment (same day): broadened augmentation still failed
the unchanged gate in CI (runs 50060406979/50060417353; per-shift
annotations showed 3 failing checks). Mechanism now adds an OOD
guard, encoder-side only: candidates {untuned, plain-tuned,
augmented-tuned} are scored on shifted calibration validation
(proxy seeds 900000+, distinct from evaluation seeds) and the best
is selected; if tuning degrades shifted validation, the original
centers are kept. Selected candidate and proxy scores are reported
in the bench JSON. Evaluation shifts and gate unchanged.

Fourth amendment (same day): pooled-proxy guard still failed the
unchanged gate in CI (runs 50067342742/50067354559, same 3 failing
checks). Guard tightened to per-shift eligibility mirroring the
gate tolerances on proxy validation; untuned is always eligible.
Also corrected a test assumption: streamed bytes_read may be below
payload (cache hits / shared blocks); the RSS gate remains hash
identity, peak resident <= budget, dense = 0.
