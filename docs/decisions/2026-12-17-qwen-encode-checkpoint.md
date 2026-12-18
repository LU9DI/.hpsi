# Qwen resumable encode checkpoint (2026-12-17) — no GO

## Bottleneck

Shard encode (#170) bounds dense residency, but a real Qwen2.5-7B
encode on a free cloud session (Kaggle path) exceeds one session
limit. With no checkpoint, an interrupted run restarts from tensor
zero: progress across sessions is zero, however bounded each tile is.

## Slice

`hpsi/encode_checkpoint.py` (opt-in, stdlib only, no default path
changes): per-tensor encoded payloads written atomically to a staging
dir under hashed filenames (tensor names never become paths); JSON
manifest `hpsi-encode-checkpoint/1` (per-tensor SHA-256 + bytes,
sorted, no timestamps) rewritten atomically after every tensor, so a
kill loses at most the tensor in flight. `run_resumable` digest-
verifies recorded payloads before skipping them and encodes only the
remaining tensors. Fail-closed by default on corrupt/foreign
manifest, missing payload, or digest mismatch
(`on_corrupt="reencode"` opts into re-encoding only the damaged
tensor); empty/non-bytes payloads rejected.

Synthetic evidence
`benchmarks/results/qwen_encode_checkpoint_20261217.json`
(`downloaded_bytes=0`): 196 fake tensors (28 layers x 7), interrupted
after 100, resume encoded 96 / skipped 100 digest-verified /
re-encoded 0 already-done, final manifest byte-identical to an
uninterrupted run. Verdict PASSOU on the pre-declared gate.

## Not claimed / gates unchanged

- No real Qwen weights downloaded, encoded, or published; quality,
  PPL, latency and RSS on the real 7B remain unmeasured. Any real
  run is cloud/CI only, never the owner's PC, separately gated
  (Kaggle account is the owner's decision).
- Container assembly from staged payloads and codebook
  training/calibration over shards are not in this slice.
- Root license remains the owner's decision; nothing invented here.
- G9 `PASS_WITH_RESTRICTIONS`, `FINAL_GO` **BLOCKED**. No GO.
