# Pre-gate purpose evidence, round 9 (2026-12-15) — NOT a gate approval

Short-read robustness fix + cross-process/threaded evidence; no
format or codec change, no criterion invented. Tests 30 → 33 in
`tests/test_pre_gate_purpose_evidence.py`.

## Fixed (production, minimal)

- `HpsiReader._read_exact_at` assumed one `read(n)` returns n bytes.
  `BinaryIO.read(n)` may return fewer (raw/unbuffered handles);
  `verify()` already looped, header/directory/block/padding reads
  did not — a seekable handle capped at 3 B/read failed open with a
  spurious `TruncatedFileError: header ... got 3`. Now loops until
  length or genuine EOF (empty read), preserving the truncation
  error and fail-closed behaviour. No byte/format change: identical
  containers accepted, identical errors on real truncation.

## Measured

- Short-read handles capped at 1/3/7 B per read: open, `verify()`
  (5 blocks, incl. 1 B alignment padding), tensor/item/range reads
  all byte-exact; EOF after 100 served bytes (seek/tell still see
  full length) raises `TruncatedFileError`, no hang, no partial data.
- Cross-process determinism: fresh interpreters with
  `PYTHONHASHSEED` 0/1/42 build the shuffled-input 2-tensor fixture
  to the identical SHA-256 as this process — reproducibility does
  not depend on hash randomization or input order.
- Threaded runtime: 8 threads, independent handles over the same
  bytes, 20 iterations each of verify/item/range interleaved — all
  byte-exact, no errors (no shared cursor state across readers).

## Important decision still awaiting owner/GPT (unchanged, rounds 5–8)

Directory integrity: option A (minor 0.2 + flag + reserved field as
CRC-32 of directories, zero byte growth, old readers fail closed)
remains the ready proposal; B major bump, C accept limitation. No
format change made pending Lucas. Round 9 does not touch that class.

Limitations: synthetic fixtures; CRC-32 integrity, not cryptographic
authenticity; raw codec only, so no compression/performance/real-model
claim; threads share one process/GIL (correctness, not speedup).
Approves no gate: R-2 not declared closed (owner decision), B3.6
undefined/blocked (no criterion invented), G9 blocked until
R-2 + B3.6 close, no general GO. CI not green (workflow push 403).
