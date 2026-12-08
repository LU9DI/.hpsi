# HPSI D-15BD — cloud G0 source verification and technical boundary review

**Date:** 2026-12-08  
**Repository:** `LU9DI/.hpsi`  
**Branch:** `audit/d15av-mobile-g0-cloud`  
**Base:** `audit/d15av-mobile` at `532eedc830360cc9ec26d28365a24791f7ab269b`  
**Scope:** isolated remote source-integrity verification and review of whether the available repository contains the authoritative G0 technical procedure.  
**Restrictions:** no merge, PR, production implementation, model publication, deployment, release, or changes to `main`.

---

## 1. Executive result

**Verdict: `SOURCE_INTEGRITY_VERIFIED_WITH_G0_EXECUTION_BLOCKED`.**

The official Pythia-70m Safetensors artifact was downloaded into an ephemeral GitHub Actions runner from an immutable Hugging Face revision. The workflow compared the downloaded byte count and SHA-256 against the official source pointer values. Both shell comparisons passed, and the temporary model file was removed by the job's cleanup step.

This proves that the selected remote source artifact is retrievable and matches its pinned source digest in the CI environment. It does **not** prove that the original D-15AE G0 procedure was executed, that the file was installed at the original local canonical path, or that the HPSI model-import pipeline successfully processed this real checkpoint.

## 2. Source identity and verification

| Field | Expected / observed |
|---|---|
| Repository | `EleutherAI/pythia-70m` |
| Immutable revision | `a39f36b100fe8a5377810d56c3f4789b9c53ac42` |
| File | `model.safetensors` |
| Expected byte count | `166029852` |
| Expected SHA-256 | `ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15` |
| Download | completed |
| Size comparison | passed |
| SHA-256 comparison | passed |
| Cleanup | completed; temporary model removed |

The workflow fails if either size or digest differs. The successful run therefore establishes equality with both pinned values. A later log-explicit run printed the observed values directly: `ACTUAL_SIZE=166029852` and `ACTUAL_SHA256=ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15`.

## 3. GitHub Actions evidence

Workflow: `.github/workflows/hpsi-g0-source-integrity.yml` (the final branch retains only this single workflow; temporary duplicate workflow files were removed).

- Initial run: [48170862767](https://github.com/LU9DI/.hpsi/actions/runs/48170862767), success. Its first revision had a shell-formatting defect in the Markdown step summary; the integrity comparisons still ran and passed.
- Corrected run: [48170963250](https://github.com/LU9DI/.hpsi/actions/runs/48170963250), success. The step summary now uses `printf` and the job completed download, both comparisons, and cleanup.
- Log-explicit run: [48171711610](https://github.com/LU9DI/.hpsi/actions/runs/48171711610), success. Its raw job log records the exact actual size and SHA-256 shown above, followed by `REMOTE_SOURCE_INTEGRITY_MATCH_CONFIRMED`; cleanup also completed.
- Runner: GitHub-hosted Ubuntu 24.04.
- Token permissions: `contents: read`.
- The model was not uploaded as a workflow artifact and was not committed to Git.

The run's successful conclusion is supported by the job logs and step results. The workflow is intentionally limited to source integrity; it is not an HPSI conversion or inference test.

## 4. Repository procedure discovery

The remote historical branch `feat/hpsi-core-container` was inspected at commit `80913dd72ce3f1681804266edc3cae073426f6ab`. Its recursive Git tree contains 152 entries and is not truncated.

Relevant findings:

1. The tree contains `crates/hpsi-ops/src/safetensors.rs`, `docs/full-model-safetensors-import-design.md`, and `docs/streaming-safetensors-import.md`.
2. It does not contain a G0-specific executable workflow, script, test target, or D-15AE report.
3. The existing Safetensors reader has bounded header parsing, duplicate-key rejection, dtype/shape checks, checked data offsets, and tensor-range validation.
4. The importer design describes rank-1 through rank-8 non-scalar tensor planning; VQ quantization is narrower (rank-2 F32/F16/BF16 under feature/group constraints), with explicit raw-preservation policy for other eligible tensors.
5. The design document expressly leaves representative-model testing as future work. The existing tests and fixtures therefore cannot be treated as evidence that the Pythia-70m checkpoint has been imported successfully.

The D-15AE G0 reconciliation artifact and its exact acceptance procedure were not present in the inspected remote branch. The D-15AE report is known from prior local audit history, but its original bytes and complete procedure were not recovered in this remote inspection.

## 5. G0 status boundary

| Claim | Status |
|---|---|
| Official source artifact exists | confirmed |
| Immutable source revision identified | confirmed |
| Cloud download succeeds | confirmed |
| Expected byte count matches | confirmed |
| Expected SHA-256 matches | confirmed |
| Original canonical local fixture path populated | not established |
| D-15AE exact G0 acceptance procedure recovered | no |
| Pythia-70m parsed by HPSI Safetensors reader | not executed |
| Pythia-70m converted to HPSI container | not executed |
| Resulting HPSI container reopened and verified | not executed |
| Real-model numerical/parity validation | not executed |
| G0 technically complete | not established |

**Operational status:** `G0_SOURCE_INTEGRITY_CONFIRMED; G0_TECHNICAL_VALIDATION_BLOCKED_PROCEDURE_RECOVERY`.

The historical `G0_STATUS=BLOCKED_EXTERNAL_FIXTURE` should not be overwritten retroactively. The external source availability problem has been resolved for the isolated cloud runner, but the original G0 gate remains open until its authoritative procedure and acceptance criteria are recovered and executed.

## 6. Required re-entry evidence

To execute G0 without inventing a substitute gate, recover at least one authoritative source for the D-15AE procedure:

1. original D-15AE report bytes or exact source path/commit;
2. the exact command(s), script(s), environment and acceptance assertions used by G0;
3. the expected output artifacts and their integrity criteria;
4. any required local-only assumptions that must be adapted explicitly for an ephemeral runner.

After that, a separate workflow can run the same procedure against the pinned model in an isolated runner. If the original procedure cannot be recovered, the owner must approve a new, explicitly versioned G0 protocol before execution.

## 7. Preservation and non-actions

- No changes to `main`.
- No PR or merge.
- No production code or HPSI runtime changes.
- No model artifact committed or uploaded to workflow artifacts.
- Temporary model removed at job end.
- No release, tag, registry publication, deployment, or production operation.
- No claim of model compatibility, successful conversion, inference, or quality.

## 8. Final conclusion

The cloud alternative successfully removed the immediate need for the user's Windows machine **for source download and cryptographic integrity verification**. It has not yet removed the need for the original G0 procedure.

The next safe step is procedure recovery, not an improvised model-import test. Until that procedure is authoritative and run, G0 remains technically open.
