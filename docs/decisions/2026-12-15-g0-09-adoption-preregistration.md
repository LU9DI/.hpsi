# G0-09 adoption + G0 run pre-registration (2026-12-15)

Owner (Lucas) confirmed explicitly on 2026-12-15, after a security
warning, to execute HPSI code on this VM, download the canonical
fixture and run G0. This amendment is committed and pushed **before**
any download or execution of this run. **G0 is not approved** by this
document; approval requires every threshold below to pass
reproducibly in the recorded run. No merge/deploy/release/license
change; no workflow push (GitHub App lacks Workflows permission;
`docs/ci/` stays for the owner's manual step).

## Adopted definitions

The proposal in `2026-12-15-g0-09-proposal.md` is adopted as G0-09
for this lineage (T10/T15/T15-C1/T17/T18 + CLI exit codes), because
the historical T10/T15/T17/T18 definitions do not exist in this repo
and cannot be executed or honestly claimed. Adopting waives nothing:
the D-15 substance (compression, quality, speed, memory, practical
encode) is exactly what T15/T17/T18 measure.

## Thresholds (unchanged, fixed before running)

- Compression (honest, incl. codebooks/scales/indexes/provenance):
  **>= 3.50x** vs fp16 linears. 3.5x is a claim only if G0 passes.
- T17 quality: fresh-slice ppl degradation **<= 5% each slice,
  <= 5% pooled, spread <= 3pp** (alloc83, slices V/W, selection only
  on CAL_B; burned slices never re-selected on).
- T18 speed: native kernel **>= INT and >= FP16 baselines** at the
  same rate, batch=1 decode and prefill batch=64, same-run
  interleaved median-of-rounds; full-inference peak memory measured;
  whole-model encode wall time recorded.
- T10: hostile-container/CLI test modules green in one recorded run.
- T15: kernel vs dense-decode reference rel err < 1e-4 on the real
  artifact, `dense_weight_bytes_materialized == 0`.
- T15-C1: claimed ratio recomputed from stored bytes of the artifact.
- CLI exit codes 0/1/2 as pinned by existing tests.

## Fixture and checkpoint

- Download exactly `EleutherAI/pythia-70m-deduped` @
  `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` (`model.safetensors` +
  `tokenizer.json` from the same revision), outside Git.
- Verify before use: **166,029,852 bytes** and SHA-256
  `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
  (D-15 record). Any divergence stops the gate; no substitution.
- Checkpoint alloc39 is absent on this VM; regenerate it from the
  fixture via the recorded chain (`encode_model` base ->
  `predictive_alloc34` -> `predictive_alloc39`), writing historical
  result JSONs to scratch so recorded verdicts are not overwritten,
  and compare regenerated numbers against the recorded ones.
- Then execute alloc81, alloc82, alloc83 exactly as pre-registered
  in `benchmarks/alloc81_83.py`.

## Measurement protocol (`benchmarks/g0_gate.py`, this commit)

Candidate = alloc83 signed container if alloc83 ran; otherwise the
alloc39 container is measured for T15/T18 only and T17 is recorded
as failed (no candidate), so G0 cannot pass. Speed: sum over all
coded linears, batch 1 and 64, interleaved rounds, median; variants:
native C kernel (`native/scaled_additive.c`, gcc -O3 -march=native
-fopenmp, ctypes, codes transposed once at load — disclosed),
Python HPSI kernel, INT4 group-128 Python kernel (historical D-15
comparator; 4.125 bits/weight, i.e. a lower rate than the ~4.57
bits/weight candidate — disclosed, favourable to INT), FP16 dense
NumPy matmul. Peak RSS of a full 512-token forward and encode wall
time are recorded. If T18 fails, a native-kernel optimization slice
may be pre-registered in a new commit and re-measured; thresholds
never move.

## Clarification (same day, before alloc81-83 execution)

The alloc34 top-48 search is already recorded and deterministic
(re-run joint candidate 0 reproduced the recorded NLLs exactly).
Re-running all 48 candidates on this shared VM is pure repetition,
so `benchmarks/reconstruct_alloc39.py` trains only the recorded
winner allocation with the exact alloc34 training call and aborts
unless compression, ppl degradation and joint CAL/CAL_B NLL match
the recorded alloc34 numbers to <1e-9. No selection is repeated.
