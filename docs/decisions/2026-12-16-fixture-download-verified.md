# Canonical fixture downloaded and checksum-verified (2026-12-16)

Stacked on PR #130. No merge declaring GO, no G9 approval, no final
GO. Deterministic package: `docs/gates/audit-g9-package.json`
(schema `hpsi-audit-g9-package/1`, sorted keys).

## Authorization and origin (pinned only)

Lucas authorized downloading the pinned Pythia-70m fixture,
validating the checksum BEFORE the reproduction campaign, and
generating the deterministic audit-g9 gate package. Origin is the
official pinned revision only (spec 024, Apache-2.0):

- `EleutherAI/pythia-70m-deduped` @
  `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` on Hugging Face
  (`/resolve/<revision>/model.safetensors`, `.../tokenizer.json`).

## Verification (before any campaign step)

Downloaded outside Git to `~/workspace/.hpsi-fixture/`:

| file | bytes | SHA-256 | pinned |
| --- | ---: | --- | --- |
| model.safetensors | 166029852 | 3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd | exact match |
| tokenizer.json | 2113710 | c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624 | recorded, not previously pinned |

Size and SHA-256 of `model.safetensors` match the pin in
`tools/fixture_readiness.py` / spec 024 exactly. No divergence, so
the campaign was not stopped on checksum grounds.

## Containment

Isolated clone at `/tmp/hpsi-g9-run` (`--no-hardlinks`,
`core.hooksPath=/dev/null`, ignore-scripts; no installs). The
cloned content failed the workspace execution-risk check, so repo
code was NOT executed locally in this round — same limitation
recorded on PR #129, where CI is the execution evidence. Base
PR #130 CI is green 3/3 (unittest runs 49883968339, 49883896395;
relay 49883896393).

## Campaign: prepared, not executed — exact blockers

1. Local execution of the cloned repo code
   (`tools/fixture_readiness.py` -> `benchmarks/alloc84_86.py
   --cycle 86` -> `benchmarks/g0_gate.py --t17-passed` ->
   `tools/hpsi_final_readiness.py`, criteria in
   `docs/decisions/2026-12-16-reproduction-campaign.md`) requires
   Lucas's explicit go-ahead after the execution-risk check.
   Budget from the 2026-12-15 run: ~20-30 min wall.
2. Flipping `docs/gates/` records to PRESENT-LOCAL must land in
   one reviewed change together with the `g9_gate` / `g9_evidence`
   verifiers, which currently refuse `presence_verified=true` as a
   mutation. This package therefore does not flip records blind.

## Independent states (no conflation)

- G0 historical: PASS in stated scope.
- Fixture bytes: present locally, checksum exact (above).
- Fixture records in Git: NOT-PRESENT (unchanged here).
- Reproduction: NOT_VERIFIED. G9: NOT_APPROVED.
  FINAL_GO: BLOCKED (`final_go=false`).

## Only Lucas decides

Explicit go-ahead to execute repo code locally for the campaign,
ML-DSA backend vs formal skip acceptance (17 skips in CI), G9
approval, final GO, license/security/release.
