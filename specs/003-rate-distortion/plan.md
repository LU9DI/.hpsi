# Feature 003 — Plan

## Design

- Extend `hpsi/codec.py` (NumPy CPU reference; container core stays
  stdlib-only):
  - Reuse `train_codebook` / `encode_codebook` / `codebook_kernel` with
    `dim=4` for the VQ dim 4 variant — no new code path.
  - `AdditiveRepresentation`: codes uint8 `(stages, m, n/dim)`, codebooks
    fp16 `(stages, K, dim)`, shape, dim.
  - `train_additive_codebooks(w, stages, dim=8)`: greedy residual training;
    each stage reuses `train_codebook` on the current residual (seed
    `404 + stage`), then subtracts the greedy decode slab-by-slab.
  - `encode_additive(w, codebooks, refinement_passes=2)`: chunked over
    subvectors; greedy stage assignment, then coordinate-refinement passes
    (re-choose each stage's code against the residual of the others).
  - `additive_kernel(x, rep, stats)`: per input group, slab =
    `Σ_s C_s[codes[s, :, g]]` (`m × dim` fp32), accumulate; same
    `KernelStats` instrumentation as Feature 002.
  - `decode_additive_reference(rep)`: test-only full decode.
- `benchmarks/feature003.py`: builds FP16/INT2/INT4 baselines and the three
  variants on the Feature 002 matrix/splits, stores each in a Feature 001
  container, reloads encoded tensors from the container, times kernels,
  computes held-out error vs FP16, writes
  `benchmarks/results/feature003.json` + `.md`, including an explicit
  acceptance verdict vs same-run INT2/INT4 (AC-001/AC-002). Timing and
  container helpers are imported from `benchmarks/feature002.py`.
- `tests/test_feature003.py`: small-size correctness, determinism,
  refinement monotonicity, byte-count formulas, allocation ceiling,
  benchmark smoke (skipped cleanly if NumPy is absent).

## Direct-compute kernel

For each input group `g` (dim columns): start from a zero `m × dim` fp32
slab, add each stage's decoded slab `C_s[codes[s, :, g]]`, accumulate
`X[:, dim·g:dim·(g+1)] @ slab.T` into `Y`. No `m × n` array is allocated;
counters record max slab bytes and `dense_weight_bytes_materialized = 0`
by construction, cross-checked with tracemalloc peak.

## Deviations

- Python/NumPy CPU reference instead of Rust (no cargo/rustc in
  environment, same deviation as Features 001/002). Container contract
  unchanged; encoded tensors are raw tensors in the v0 container, still no
  registered codec id.
- This feature replaces the README's original Feature 003 (lookup
  experiment) in sequence: rate–distortion first, lookup deferred until a
  codec is quality-competitive at equal rate. README roadmap text is left
  untouched; the reordering is recorded here and in converge.md.

## Risks

- Greedy residual training + coordinate refinement may still lose to INT2
  on i.i.d. Gaussian weights; that is a reportable result (AC-001), not a
  failure to hide.
- K-means training time scales with stages (4 stages ≈ 4× Feature 002
  codebook encode); encode time is measured and reported per variant.
- NumPy BLAS threading makes latency environment-specific: record
  environment, compare only within the same run.
- Memory: encoder holds dense `W` plus one dense residual copy (fp32);
  benchmark deletes each representation before building the next.
