# Qwen container assembly from staged payloads (2026-12-18) — no GO

## Bottleneck

Shard encode (#170) bounds dense residency and the encode checkpoint
(#171, open) stages per-tensor payloads on disk, but
`write_container` takes every tensor's bytes in RAM: assembling a real
container would re-materialize the whole encoded model, undoing the
bounded-residency encode path at the last step.

## Slice

`hpsi/container_assembly.py` (opt-in, stdlib only, default paths
unchanged): `assemble_container` streams each `PayloadSource` file in
bounded chunks (1 MiB default), verifies an optional per-payload
SHA-256 while streaming, and publishes atomically (temp + fsync +
rename/link) only after every payload checks out. Fail-closed on
digest mismatch, payload size change mid-read, duplicate/reserved
names, symlink/non-regular payloads, and limit breaches; a failed
assembly never creates or replaces the destination. Output is
byte-identical to `build_container` for the same tensors/block size
(asserted in tests) — no format change.

Synthetic evidence (`benchmarks/results/
qwen_container_assembly_20261218.json`, `downloaded_bytes=0`): 196
staged payloads, 12,034,048 payload bytes assembled with peak chunk
65,536 B (0.54% of payload), 196/196 digests verified, byte-identical
to the in-RAM writer, reader `verify()` over all 196 blocks. Verdict
PASSOU on the pre-declared gate. Tests:
`tests/test_container_assembly.py` (5).

## Not claimed / gates unchanged

No real weights downloaded, encoded or published; no container of a
real model assembled; quality/PPL/latency/RSS unmeasured. Wiring the
checkpoint manifest (#171) and calibrated codebooks into assembly is
a later slice. G9 PASS_WITH_RESTRICTIONS, FINAL_GO BLOCKED, root
license remains the owner decision. Real 7B stays cloud/CI/Kaggle
only, never the owner PC.
