# HPSI reproduction campaign — prepared, NOT executed (2026-12-16)

Stacked on PR #129. No merge, no final GO, no new validator: this
reuses `tools/fixture_readiness.py`, `tools/hpsi_final_readiness.py`,
`benchmarks/alloc84_86.py` and `benchmarks/g0_gate.py`.

## Why this exists

PR #129's CI was red (unittest failure, runs 49882477354 and
49882736726). Root cause reproduced locally: the `state_invalid`
mutation case passed `state` both positionally and via `**over` to
`write_records`, raising `TypeError` before the verifier was ever
exercised. Fixed in this change; directed suite
`tests.test_fixture_readiness` = 13 tests OK locally. CI on this PR
is the execution evidence for the full suite.

## Independent states (no conflation)

- G0 historical: PASS in stated scope (Pythia-70m linears, 3.5032x,
  `docs/decisions/2026-12-15-g0-validation.md`).
- Canonical fixture presence: NOT-PRESENT. Searched 2026-12-16 in
  every local clone/snapshot under `~/workspace` (`github-projects/.hpsi`,
  `hpsi-*`): zero `model.safetensors` / `*.safetensors`, zero
  `tokenizer.json`, and `~/workspace/.hpsi-checkpoint` (alloc39
  checkpoint the benchmarks expect) does not exist. Nothing was
  downloaded or invented; the PC was not searched (no instruction
  covering it in this round).
- Current reproduction: NOT_VERIFIED. G9: NOT_APPROVED (reopened).
  FINAL_GO: BLOCKED. Stale `g0_approved=false` snapshots stay
  superseded by PR #128's STATE_RECONCILED event, not rewritten.

## Prerequisites (all outside Git, none present today)

1. `model.safetensors` — EleutherAI/pythia-70m-deduped @
   e93a9faa9c77e5d09219f6c868bfc7a1bd65593c, 166029852 bytes,
   SHA-256 3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd,
   Apache-2.0 (spec 024).
2. `tokenizer.json` from the same revision.
3. alloc39 checkpoint at `~/workspace/.hpsi-checkpoint`
   (regenerated from the fixture in the 2026-12-15 run; absent now).

Supplying/downloading 1–2 is Lucas's decision (provide the bytes
locally or authorize download from the pinned Apache-2.0 origin,
recording origin + hash). No substitute is acceptable.

## Single command (once prerequisites exist)

```bash
python3 tools/fixture_readiness.py --model-file "$MODEL" \
  && python3 benchmarks/alloc84_86.py --cycle 86 \
       --model-file "$MODEL" --tokenizer-file "$TOKENIZER" \
  && python3 benchmarks/g0_gate.py --model-file "$MODEL" \
       --container "$CONTAINER" --t17-passed \
  && python3 tools/hpsi_final_readiness.py
```

`$CONTAINER` is the alloc86 candidate container written by the
cycle-86 run. Step 1 must exit 0 (PRESENT-LOCAL) before anything runs; exit 2 =
NOT-PRESENT, exit 1 = refused — both stop the campaign. Records in
`docs/gates/` must be flipped to PRESENT-LOCAL in one reviewed
change first, or the verifier refuses the drift by design.

## Criteria (pre-registered thresholds, unchanged)

- PASS (reproduction): fixture hash exact; compression >= 3.50x
  honest incl. provenance; T17 each slice <= 5%, pooled <= 5%,
  spread <= 3pp; T15 max rel err < 1e-4, dense bytes 0; T18
  batch=1 and batch=64 native faster than INT4/FP16 baselines.
  X/Y slices are re-measured for reproduction only — no
  re-selection on them, and a PASS here is reproduction evidence,
  not G9 approval and not final GO.
- PASS_WITH_RESTRICTIONS: thresholds met but restrictions stay
  OPEN (R-G1-BLOCK, R-G467, R-G8, R-MLDSA-SKIPS — 17 ML-DSA tests
  skip in CI, R-RELEASE). Each closes only by re-run or formal
  acceptance recorded in the event log.
- FAIL: any threshold missed, hash/size mismatch, or drift
  refusal. Recorded as-is; no threshold moves after the run.

## Time budget (measured, labelled)

- Synthetic rehearsal `tools/fixture_v1_minimal.py` (NOT evidence,
  `synthetic_is_evidence=false`): 0.515 s elapsed, PASS-LOCAL-SYNTHETIC,
  measured 2026-12-16 in this workspace.
- Fixture presence check (NOT-PRESENT path): 0.068 s.
  Final-readiness projector: 0.061 s.
- Real campaign estimate from the 2026-12-15 run: encode chain
  ~807 s on the shared VM (base encode + winner training 388 s +
  recode 59 s + candidate build ~360 s), plus gate re-runs.
  Budget ~20–30 min wall on a comparable VM; absolute times vary
  with contention. This is an estimate, not a measurement.

## Only Lucas decides

Fixture supply/download authorization, ML-DSA backend vs formal
skip acceptance, G9 approval, final GO, license/security/release.
Independent final audit (R-G8) runs on the candidate SHA after the
campaign, before any GO package.
