# HPSI reproduction campaign — executed locally (2026-12-16, no GO)

Stacked on PR #132. Lucas explicitly authorized local execution.
Containment: isolated clone, `core.hooksPath=/dev/null`, no installs
(`--ignore-scripts` equivalent; NumPy 1.26.4 already present,
`cryptography` 51.0.1 with ML-DSA from the existing local pylibs).
No final GO, no G9 approval: FINAL_GO remains BLOCKED.

## Fixture verified before any campaign step

- `model.safetensors`: 166029852 bytes, SHA-256
  `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
  = pin exact.
- `tokenizer.json`: 2113710 bytes, SHA-256
  `c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624`.
- `tools/fixture_readiness.py --model-file $MODEL` exited 0:
  PRESENT-LOCAL (local byte identity only; not G0/G9/GO). The
  PRESENT-LOCAL flip was applied only in the isolated clone for
  execution; records in Git stay NOT-PRESENT because presence is
  machine-local state, not a repository fact.

## Chain executed (pre-registered criteria unchanged)

| step | exit | result |
|---|---:|---|
| fixture_readiness | 0 | PRESENT-LOCAL |
| pipeline_stability | 0 | PASSOU, worst degradation 0.02475 |
| reconstruct_alloc39 | 0 | compression/ppl/CAL/CAL_B all match recorded alloc34 to <1e-9 (3.3020x, ppl +4.6252%) |
| predictive_alloc39 | 0 | PASSOU, 3.4510x, exact roundtrip |
| alloc84 | 0 | PASSOU, best `alloc84-shrink1.5-damping3.0-affineattn0.35`, CAL_B delta -0.02057325839996338 (exact historical value) |
| alloc85 | 1 | FALHOU as recorded historically (cal8 -0.017274, affine-MLP -0.015807); no variant beat alloc81c |
| alloc86 | 0 | PASSOU, X +2.1947%, Y -0.7169%, pooled +0.7284%, spread 2.9116pp, compression 3.5032325943136593x |
| g0_gate `--t17-passed` | 0 | PASSOU, all checks true |
| hpsi_final_readiness | 0 | see states below |

`benchmarks/results/predictive_alloc84.json`,
`predictive_alloc85.json` and `predictive_alloc86.json` regenerated
byte-identical to the recorded historical results (no diff).
Timing-only fields differed in pipeline_stability/alloc39 and were
not committed.

Candidate container (outside Git):
`hpsi-predictive-alloc86.hpsi`, 113935574 bytes, SHA-256
`ca7364a4c9a7731b6d5a0b64550afbb51fa621cd4e3514fcf1bbed73feaa1021`.
Gate detail: `benchmarks/results/g0_gate_campaign_20261216.json`
(T15 max rel err native 9.35e-7 / python 9.50e-7 < 1e-4, dense 0;
T18 batch1 native 23.67ms vs INT4 66.14ms / FP16 71.16ms;
batch64 native 99.57ms vs INT4 1318.36ms / FP16 1315.42ms;
peak RSS 1088616 KB).

## Regression found and fixed

First alloc84 attempt failed signing:
`ProvenanceError: reserved tensor name
"hpsi.experimental.manifest"`. R-2 reserved-name hardening made
`sign_container_tensors` refuse the legitimate experimental
manifest tensor that `sign_container_file` must bind into the
signed provenance manifest (it already writes with
`allow_reserved_names=True`). Fix: refuse only the provenance
envelope name there (already refused as pre-existing provenance);
duplicates still refused earlier. Regression test
`test_sign_container_file_binds_experimental_manifest` added.
Directed suites `tests.test_provenance_mldsa` +
`tests.test_identity_uniqueness`: 52 tests OK locally with
ML-DSA present (0 skips in those suites locally).

## ML-DSA skips

Update (same PR): Lucas approved applying the ML-DSA backend via
the GitHub web UI. Both `.github/workflows/tests.yml` and
`docs/ci/tests.yml` now install the pinned
`cryptography>=51,<52` alongside NumPy (351 bytes, SHA-256
`6d184c5645ebd5c9c2c0e0ffab58c3a308ab6096892ffa7e89f60c404abdc2ee`),
and the guard/manifest/readiness pins were updated to those exact
bytes without weakening fail-closed checks. The first CI run with
the backend showed 0 ML-DSA skips but failed on the stale 328-byte
pins; R-MLDSA-SKIPS closes only when a green CI run on the updated
pins shows 0 skips. That green run landed (Actions run
49930079794, unittest success), so R-MLDSA-SKIPS is CLOSED in
`docs/gates/restrictions.json` with a CI_GREEN event appended to
the event log. No formal skip acceptance was used.

## States (no conflation)

- G0 historical: PASS in stated scope.
- Fixture reproduction: PASS_WITH_RESTRICTIONS (this campaign;
  restrictions R-G1-BLOCK, R-G467, R-G8, R-RELEASE remain open;
  R-MLDSA-SKIPS closed by the green cryptography CI run).
- G9: NOT_APPROVED. FINAL_GO: BLOCKED.
- PASS of reproduction is not G9 approval and not final GO.
  Independent final audit (R-G8) on the candidate SHA and Lucas's
  formal G9/GO decision remain required.
