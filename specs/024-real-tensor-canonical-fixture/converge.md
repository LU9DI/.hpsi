# Feature 024 — Converge

## Canonical fixture: found, downloaded, and verified

The origin was in the repository records outside `main`:
D-15BE (branch `feat/hpsi-v0.2-p0-4-smollm2-t0`, commit `5bc36d4`)
and the pinned workflow of branch `audit/d15av-mobile-g0-cloud`
(commit `b8e5c46`) identify the canonical fixture as
`model.safetensors` from `EleutherAI/pythia-70m-deduped` at revision
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` (Apache-2.0).
Downloaded on this VM and verified before any use:
**166.029.852 exact bytes and SHA-256
`3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`**,
identical to the historical record. No substitute tensor was
needed. The `main` documents that said the fixture was
unavailable/had no origin were out of date; corrected in this
feature without erasing the history.

## G0 validation reproduced (D-15BE) on this VM

In an isolated copy of the historical branch (outside Git):

- `tools/manifest_v3_fixtures.py real <modelo>`: exit 0,
  "94 entradas, 34392 bytes" — manifest regeneration
  **byte-identical** to the versioned one (SHA-256 `95bc7e36…`) and the
  **94 per-tensor digests** recomputed match the historical
  table (`4d482651…`).
- Python: `test_manifest_v3.py` **82 passed, 2 skipped** (Rust
  CLI not built — no Rust toolchain on this VM); the fixture-dependent
  cases (P2/P2-noconfig) pass with the file
  present at the expected canonical path.
  `test_manifest_v3_fixtures.py` + alias + corpus:
  **24 passed, 1 failed, 18 skipped** — the failure is
  `test_the_fixture_inventory_is_true`: the inventory records
  `error-codes.json` with 15.479 bytes (CRLF form) and the LF
  checkout has 14.952; a pre-existing divergence of the branch, unrelated
  to the fixture. Skips: Rust CLI/container not built and
  "not a git checkout".
- **Not executed:** Rust suites (G0-01/04/05) for lack of
  cargo on this VM and G0-09, which remains `NOT_EXECUTED` as in
  D-15BE. **D-15 G0 is not approved** — approval belongs to the owner.

## Real test of the main codec (fixture tensor)

`benchmarks/feature024.py`, report in
`benchmarks/results/feature024.{json,md}`: real tensor
`gpt_neox.layers.3.mlp.dense_4h_to_h.weight` (F16 512×2048,
tensor SHA-256 `80ed0b9e…`), held-out batch 64 with synthetic Gaussian
activations, greedy k-means++ training + beam 8 encode:

| Variant | Bits/weight (artifact) | Weight MSE | Held-out rel. L2 | Median latency | Kernel peak |
|---|---:|---:|---:|---:|---:|
| FP16 | 16,004 | 0 | 0 | 304 ms | 4,33 MB |
| INT2 | 2,127 | 1,2543e-4 | 0,40666 | 199 ms | 9,04 MB |
| **Additive 2** | **2,065** | **8,3317e-5** | **0,32955** | 287 ms | **0,35 MB** |
| INT4 | 4,128 | 1,0411e-5 | 0,11728 | 234 ms | 9,04 MB |
| **Additive 4** | **4,128** | **8,5352e-6** | **0,10492** | 378 ms | **0,37 MB** |

Honest interpretation: at the same rate, additive beats INT on error —
weight MSE **−33,6%** at ~2 bits/weight and **−18,0%** at ~4
bits/weight, with held-out rel. L2 also lower — and the lookup kernel
does not materialize the dense tensor (`dense_weight_bytes_materialized=0`,
incremental peak ~0,35 MB vs 9,04 MB for the INT path that
dequantizes in blocks and 2 MB for the F16 tensor alone). In return, the
current Python kernel is **slower** than INT2/INT4 and than dense
FP16 on this shared VM, and encode costs 55 s/138 s vs
~1 s for INT. Usage entropy on real weights: waste of
0,041 bits/weight (2 stages) and 0,128 (4 stages), larger than in the
synthetic test of Feature 023 (0,008/0,046) — entropy coding
deserves re-evaluation with this data, still with no format decision.

Proven: fixture identity, G0 manifest/digests
reproduced, and codec rate-distortion on real weights at the same
rate with a dense-free kernel. Not proven: model quality
(perplexity/logits), real activations/calibration, inference
speedup, 4096 scale, Rust suites, and G0-09; D-15 G0 remains
not approved.

Tests: `tests/test_real_tensor_fixture.py` (9 offline tests:
pinned identity, rejection by size/hash, bounded parser,
exact extraction, block MSE vs reference). Full suite: `python3 -m unittest discover -s tests` exit 0
(274 tests) on this VM, with CPU contention from another agent.
