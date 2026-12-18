# Qwen sharded store (2026-12-18) — no GO

## Bottleneck

After the Qwen2.5-7B adapter (#167, synthetic 1-layer smoke,
`downloaded_bytes=0`), the next prerequisite for any real-model run is
reading the actual checkpoint layout: multi-shard safetensors with
`model.safetensors.index.json`. The library store
(`SafetensorsMmapStore`) reads a single file only. The sole shard
reader in the repo, `benchmarks/feature031.py` (Pythia-1.4B), opens
every shard's mmap up front, supports no BF16, and trusts
`weight_map` without validation (path traversal, missing/extra
tensors, `total_size` lies).

## Slice

`hpsi/sharded_store.py`: `ShardedSafetensorsStore` over the existing
single-file store — lazy open, at most one shard mmap resident,
fail-closed index validation (basename `*.safetensors` only, shard
tensor set must match the index exactly), BF16 via the underlying
store, shard-grouped `iter_tensors`/`iter_layer` so a layer encode
opens each shard once. Synthetic tests + smoke only
(`tests/test_sharded_store.py`, `benchmarks/qwen_shard_stream_smoke.py`):
28-layer-shaped reduced geometry, round-robin over 4 shards,
`downloaded_bytes=0`, exact round-trip, `peak_open_shards=1`.

## Not claimed / gates unchanged

- No real Qwen weights downloaded or run; quality, PPL, latency and
  RSS on the real 7B remain unmeasured. Any real run is cloud/CI
  only, never the owner's PC, and separately gated.
- Root license remains the owner's decision; nothing invented here.
- G9 `PASS_WITH_RESTRICTIONS`, `FINAL_GO` **BLOCKED**. No GO.
