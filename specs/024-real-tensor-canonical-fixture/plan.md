# Feature 024 — Plan

- Provenance: D-15BE on branch `feat/hpsi-v0.2-p0-4-smollm2-t0`
  (fixture = Pythia-70m-deduped @ `e93a9faa…`, 166.029.852 B,
  SHA-256 `3da38833…`) and workflow on branch
  `audit/d15av-mobile-g0-cloud` (`b8e5c46`) with the same identity.
- Download to `/tmp` (outside Git), size and
  SHA-256 verification before use; D-15BE G0 validation reproduced in an
  isolated copy of the historical branch (byte-identical manifest,
  94 digests, Python suites; Rust with no toolchain on this VM).
- `benchmarks/feature024.py` (research, separate folder): bounded
  safetensors parser, extraction of
  `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` (512×2048 F16),
  FP16/INT2/INT4/additive-2/additive-4 variants at the same rate,
  real `.hpsi` artifact via Feature 002 helpers, blockwise
  MSE, Gaussian held-out error, latency, `KernelStats` +
  tracemalloc proving a kernel without dense.
- `tests/test_real_tensor_fixture.py`: offline parser/validation,
  hash/size rejection, blockwise MSE vs reference.
- `docs/ideas-inventory-2026-12-11.md`: feature update and
  correction of the "fixture unavailable/no origin" record.
- No change to `hpsi/` (production), format, or kernel.
