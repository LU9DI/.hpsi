# G0 formal validation (2026-12-15) — APPROVED within stated scope

Cycle: execute -> evidence -> audit -> approve/correct -> advance.
Pre-registration `dc75aaa` (before download/execution), results in
`docs/g0-run-2026-12-15.md` and `benchmarks/results/`
(predictive_alloc81/82/83/84/85/86.json, g0_gate.json,
g0_gate_v2.json, g0_gate_final.json). This approval is **not** a
general GO declaration: G1–G9, R2/R2A/R2B/R2C and B3.6 remain
ahead in dependency order, and no partial GO is final.

## G0-09 evidence (commands, results, exit codes)

Fixture: `EleutherAI/pythia-70m-deduped` @
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, verified before use:
166,029,852 bytes, SHA-256
`3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
(exact D-15 record; fixture alone approves nothing).
alloc39 checkpoint regenerated from the fixture, matching every
recorded alloc34/39 number to <1e-9.

| item | command / evidence | result | exit |
|---|---|---|---:|
| T10 hostile container + CLI | `python -m unittest tests.test_cli_fuzz tests.test_container tests.test_cli_positive_int tests.test_cli_provenance` | 22 tests OK | 0 |
| CLI exit codes | pinned by the same modules (0 ok / 1 error / 2 usage) | OK | 0 |
| T15 direct compute, no dense | `benchmarks/g0_gate.py` on alloc86 container | max rel err native 9.3e-7, python 9.5e-7 (<1e-4), dense bytes 0 | 0 |
| T15-C1 honest bytes | same run, ratio recomputed from stored payload | 3.5032x >= 3.50x | 0 |
| T17 fresh-slice quality | alloc84 PASSOU (CAL_B delta -0.020573), alloc85 FALHOU, alloc86 candidate on untouched X/Y | X +2.195%, Y -0.717%, pooled +0.728%, spread 2.912pp (limits 5%/5%/3pp) | 0 |
| T18 speed batch=1 | same gate run, all linears, interleaved median | native 24.2 ms vs INT4 67.9 / FP16 71.3 ms | 0 |
| T18 speed batch=64 | native dense-chunk dispatch (pre-registered slice) | native 106.4 ms vs INT4 1335.4 / FP16 1315.6 ms | 0 |
| T18 memory + encode | peak RSS 1,087,860 KB (measurement process); encode chain ~807 s recorded | measured | 0 |

Reproducibility: gate re-run on the same candidate passed again
(exit 0; batch1 native 24.0 ms vs INT4 66.8/FP16 73.2; batch64
native 41.0 ms vs INT4 1311.4/FP16 1328.7). Targeted tests
(`test_alloc81_83`, `test_g0_09_proposal`, `test_synthetic_fixture`):
18 tests OK, exit 0. Speed margins are far above same-run noise
on this shared VM, though absolute times vary with contention. INT4 baseline is the
historical Python INT4 group-128 kernel at 4.125 bits/weight
(lower rate than the candidate's 4.567 bits/weight, disclosed).

## Honest scope and prior failure

- The previous candidate (alloc83) **failed** T17 on fresh slices
  V/W (spread 3.268pp) and the first T18 measurement failed
  batch=64 with the tiled gather kernel. Both failures are
  recorded in `docs/g0-run-2026-12-15.md`; slices B–W are burned
  and were never re-selected on. alloc84–86 was pre-registered
  before running, selection only on CAL_B.
- Approval covers: Pythia-70m linears at 3.5032x on this VM,
  quality on two fresh 512-token slices of repeated synthetic
  prose, speed vs the disclosed baselines. It does **not**
  demonstrate larger models, GPU cost, real-corpus perplexity at
  scale, or the block-processing end goal (process blocks without
  opening the whole archive, reliable per-block summary,
  mathematical block location, exact-item location,
  integrity/traceability/reproducibility) — those are what
  G1–G9/R2/B3.6 must demonstrate gate by gate.
- Other G0 items (G0-01..G0-08, G0-10..G0-13) stand on the
  historical PASS_EVIDENCE recorded in
  `2026-12-11-d15-g0-delegated-decision.md`; G0-09 was the sole
  blocker and is now executed and passed.

## Decision

**G0 APPROVED within the scope above.** Next gate: G1
(`COMPLETE_WITH_RECORDED_DIVERGENCES`) — fix only divergences
that block a mandatory criterion; then G2–G9 in dependency
order without skipping, R2/R2A/R2B/R2C with verifiable
criterion/evidence/reproducible test/auditable result, B3.6
prerequisites only. No merge/deploy/release/license change was
made; workflow CI remains staged in `docs/ci/` for the owner's
manual step (GitHub App lacks Workflows permission).
