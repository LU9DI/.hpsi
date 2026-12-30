# Feature 024 — real-tensor evaluation of the canonical D-15 G0 fixture

Origin: the user stated they did not have the canonical fixture of
166.029.852 bytes and ordered us to find the original or arrange another
real public tensor, with broad test authorization (2026-12-11,
no cost, nothing deleted, no release/visibility/force-push).

The origin was found in the repository's own records, outside
`main`: branch `feat/hpsi-v0.2-p0-4-smollm2-t0` carries
D-15BE (`docs/audits/2026-12-09-hpsi-d15be-g0-fixture-recovery-and-validation.md`),
which identifies the canonical fixture as `model.safetensors` from
`EleutherAI/pythia-70m-deduped` at the pinned revision
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, 166.029.852 bytes,
SHA-256 `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
(model Apache-2.0 license). Branch
`audit/d15av-mobile-g0-cloud` (commit `b8e5c46`) pins the same
identity. The `main` documents that said "no hash/origin
recorded" (`docs/ideas-inventory-2026-12-11.md`, spec 007)
were out of date relative to those branches; this feature
corrects the record on `main` without erasing the history.

## Scope and limits (explicit)

- Download the canonical fixture from the pinned origin, check exact size
  and SHA-256 before any use; any divergence aborts.
- Run the G0 validation documented in D-15BE as far as this VM
  allows (identity, manifest regeneration, per-tensor
  digests, Python suites from the historical branch) and record what
  did not run (Rust with no toolchain; G0-09 remains `NOT_EXECUTED`).
  **This does not approve D-15 G0** — approval is the owner's decision,
  as D-15BE itself records.
- Real test, separate from the `main` codec, on a real tensor from the
  fixture: compression at the same rate (additive 2/4 stages =
  2/4 bits/weight vs INT2/INT4), weight and held-out output error,
  kernel speed and memory without materializing dense.
- No format, rate, training, or kernel change; no synthetic
  fixture as a gate substitute; the model does not enter Git.

## Requirements

- FR-001: `benchmarks/feature024.py` pins model, revision, URL,
  expected size and SHA-256; accepts a local `--model-file` or
  downloads to a temporary directory, and refuses a file with divergent size
  or hash before parsing any tensor.
- FR-002: minimal, bounded safetensors parser in the benchmark
  script (separate research folder): header with a size
  cap, offsets checked against file size,
  target tensor dtype/shape checked exactly
  (`gpt_neox.layers.3.mlp.dense_4h_to_h.weight`, F16, 512×2048).
- FR-003: FP16 (reference), INT2, INT4, additive
  2-stage and additive 4-stage variants (greedy k-means++ training +
  beam encode, as in Feature 023), each with real `.hpsi` artifact
  bytes (codes+codebooks / packed+scales via
  container), bits/weight with overhead, ratio vs F16 source, blockwise
  weight MSE, held-out error, median/p95 latency, and encode time.
- FR-004: HPSI path without dense: additive lookup kernel with
  `KernelStats` + tracemalloc; the report records
  `dense_weight_bytes_materialized`, largest lookup table, and incremental
  peak, and the script fails if dense is materialized.
  The encoder (offline) holds a dense fp32 copy — disclosed.
- FR-005: honest disclosures in the report: held-out activations
  are synthetic Gaussian (real weight, activation not), a single
  tensor from a small model, shared VM (latency is
  order-of-magnitude), and that none of this approves D-15 G0 nor measures
  model quality (perplexity/logits out of scope).
- FR-006: offline tests (`tests/test_real_tensor_fixture.py`)
  cover parser/validation with safetensors bytes built in the
  test (parser unit, not a gate fixture), hash/size rejection,
  tensor extraction, and blockwise MSE; no test
  downloads from the network or requires the model.

## Clarifications

- A single tensor is not a model evaluation: no calibration with
  real activations, no perplexity, no inference speedup claim.
  It is the first rate-distortion measurement on real weights
  for the `main` codec, at the same rate as the INT baselines.
- The fixture identity comes from unmerged historical
  branches; this feature records the provenance on `main` and
  reproduces the verification, without merging those branches.
