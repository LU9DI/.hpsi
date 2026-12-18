# Qwen shard-a-shard tiled encode (2026-12-17) — no GO

## Bottleneck

After the Qwen adapter (#167) and sharded store (#168, one shard mmap
resident, shard-grouped iteration), no encode driver existed: encoding
a real checkpoint would materialize each tensor whole (gate/up
18944x3584 is ~271 MB as float32) with no tile bound, and collecting
tensors before encoding would hold the whole model dense.

## Slice

`hpsi/shard_encode.py` (opt-in; no default path changes):
`plan_tiles` bounds a dense row tile by a byte budget (4 MiB default:
gate/up -> 292-row tiles, 65 tiles, peak 4,186,112 B; down -> 55-row
tiles, 66 tiles) and fails closed below one row;
`encode_tensor_tiled` hands the encoder tile *views*
(`dense_copy_bytes=0`), optionally threaded (`workers>1`, order
preserved, encoder must be thread-safe); `encode_from_store` consumes
the shard-grouped store iteration, drops each dense tensor before the
next read, and reports peak tile/input bytes. Row tiling is exact for
row-independent encoders: tests assert tiled `encode_additive` codes
equal whole-tensor codes, one shard open across a 24-tensor encode,
and peak dense input = largest single tensor. Synthetic evidence:
`benchmarks/results/qwen_shard_encode_20261217.json`
(`downloaded_bytes=0`, verdict PASSOU on the pre-declared gate).

## Not claimed / gates unchanged

- No real Qwen weights downloaded or encoded; quality, PPL, latency
  and RSS on the real 7B remain unmeasured. Any real run is cloud/CI
  only, never the owner's PC, and separately gated (Kaggle path).
- Codebook training/calibration over shards is not in this slice;
  encoders with cross-row state must not use this driver.
- Root license remains the owner's decision; nothing invented here.
- G9 `PASS_WITH_RESTRICTIONS`, `FINAL_GO` **BLOCKED**. No GO.
