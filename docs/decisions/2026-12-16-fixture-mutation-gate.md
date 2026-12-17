# HPSI fixture/campaign + mutation gate (2026-12-16)

Stacked on PR #128 (final-readiness reconciliation). No merge, no
final GO, no new validator: this reuses `tools/fixture_readiness.py`
and its pinned records (`docs/gates/fixture-readiness.json`,
`docs/gates/g9-go-status.json`).

## Live CI (verified via GitHub check runs, 2026-12-16)
- `.github/workflows/tests.yml` is installed on main (Python 3.12,
  installs only `numpy>=1.26,<3`, runs `python -m unittest discover
  -s tests`; pytest is not required and not installed).
- PR #120: 2/2 unittest success. PR #126: 3/3 success (unittest x2 +
  relay). PR #127: 3/3 success. PR #128: 3/3 success.
- ML-DSA skips in CI (no `cryptography` backend installed):
  `ProvenanceTests` 10 + `PipelineProvenanceTests` 1
  (`tests/test_provenance_mldsa.py`) + `CliProvenanceTests` 6
  (`tests/test_cli_provenance.py`) = 17 skipped. Restriction
  R-MLDSA-SKIPS stays OPEN until a backend is added or Lucas accepts
  the skips formally.

## Fixture state (separated, no conflation)
- G0 historical: PASS in stated scope (Pythia-70m, 3.5032x).
- Canonical fixture presence: NOT-PRESENT (166029852 bytes,
  SHA-256 3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd,
  EleutherAI/pythia-70m-deduped @ e93a9faa9c77e5d09219f6c868bfc7a1bd65593c,
  Apache-2.0, provenance specs/024). Not in Git; no legitimate local
  path is recorded in the repo, and none was downloaded or invented.
- Current reproduction / real campaign: NOT_VERIFIED / NOT EXECUTED.
  Blocker is exact: the canonical bytes are absent, so a real
  campaign cannot run; synthetic fixture-v1-minimal is rehearsal
  only (`synthetic_is_evidence=false`) and is not a substitute.
- G9: NOT_APPROVED (reopened). FINAL_GO: BLOCKED.
- Stale `g0_approved=false` / CI `not_green` snapshots are superseded
  by PR #128's STATE_RECONCILED event, not rewritten.

## Gemini mutation gate (this change)
Gap found: record schema versions were not pinned by the verifier.
Fix: `tools/fixture_readiness.py` now refuses missing/invalid
`hpsi-g9-go-status/1` / `hpsi-fixture-readiness/1` schema versions.
Mutation matrix added to `tests/test_fixture_readiness.py` (test
double only, pins monkeypatched; not fixture evidence), every case
asserting FixtureError (fail-closed, 0 false PRESENT-LOCAL/GO):
- corruption/truncation/extension: data byte flip, header byte flip,
  truncate 1, truncate half, append 1, empty, 7 bytes (7);
- invalid version/identity: schema v2, schema null, schema deleted
  (record+status), revision/model/license/file swapped, size off by
  one, invalid state, presence flip, in_git/synthetic-evidence true
  (13);
- hash absent/swapped: null, empty, zero, uppercase, revision-as-hash,
  hash key deleted, status hash swapped (7). The fixture has no
  signature field; the pinned SHA-256 is its integrity anchor, and
  integrity fields final_go/g0_approved/presence_verified/
  canonical_fixture deleted are also refused (4);
- repinned-header attacks (SIZE/SHA256 and records rewritten to the
  mutated blob): dtype F32, shape swapped, offsets short, offsets
  beyond EOF, tensor renamed, header not JSON, header length 0,
  header length over cap (8).
Total 39 new mutation cases, plus pre-existing wrong-bytes/name/
symlink/missing-tensor/gitignore/pin-drift/GO-flip negatives.

## Only Lucas decides
Canonical fixture supply (provide the bytes locally or authorize
download from the pinned Apache-2.0 origin), ML-DSA backend vs skip
acceptance, G9 approval, final GO, license/security/release.
