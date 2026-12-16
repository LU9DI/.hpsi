# R-2 closure independent audit (2026-12-15) — PASS WITH RESTRICTIONS

Auditor ≠ implementer (independent agent, designated for this audit
only). No production code corrected by the auditor; no merge/deploy/
release/license/workflow push. This audit does **not** declare R-2
closed and does **not** declare any GO: per the owner decision,
R-2 closure and reopening G9 remain Lucas's decision, and G9 stays
blocked until B3.6 is also closed. B3.6 was not audited as closed —
it has no substantive definition/criterion on this branch (verified
below) and stays `BLOCKED (undefined)`; no criterion was invented.

Scope audited: closure criteria pre-registered in commit `8cd532b`
(docs only, before closure code) in
`2026-12-15-g9-owner-decision-package.md`, implemented in `c0959a7`
on `experiment/alloc81-83` (PR #120). Local tree is byte-identical
to remote `525c5a3` (snapshot-sync squash; `git diff` empty), so the
audited code is what is on the PR branch.

## Criteria vs implementation

- **R-2b** — `load_encoded` rejects duplicate `residual` entries via
  `identity.check_unique_names` (sorted scan, exact duplicate-name
  whole message, order-invariant); `write_encoded` rejects them
  before writing. Behaviour change (previously accepted
  duplicate-residual manifests now fail) disclosed in the record.
- **R-2a** — `build_container`/`write_container` reject reserved
  names (`hpsi.experimental.manifest`, `hpsi.provenance.envelope`,
  single source `identity.RESERVED_NAMES`) with the exact
  reserved-name whole message unless `allow_reserved_names=True`
  explicitly claims the namespace; internal manifest/envelope paths
  pass it. Reader unchanged; explicit claim round-trips.
- **R-2c** — `sign_container_tensors` rejects duplicate names at
  entry (exact message, as `ProvenanceError`); `write_encoded`
  validates full identity claims (sections/derived/reserved/
  residual duplicates) before writing, sharing `_identity_claims`
  with admission. Private-import boundary stated, not hidden.

No format/codec/threshold change; diagnostics keep the OD-01
whole-message rule; no criterion loosened or invented.

## Independently re-executed

- Targeted suite exactly as recorded by the implementer:
  `python3 -m unittest tests.test_identity_uniqueness
  tests.test_container tests.test_experimental_pipeline
  tests.test_cli_provenance tests.test_block_access
  tests.test_cli_fuzz tests.test_g0_09_proposal
  tests.test_synthetic_fixture tests.test_provenance_mldsa`
  → 74 tests OK, 17 skipped (pre-existing ML-DSA/environment),
  exit 0. Implementer's count/result reproduced exactly.
- Full suite re-run by the auditor (the implementer had not re-run
  it post-closure): `python3 -m unittest discover -s tests` →
  617 tests (613 at G7 + 4 new closure tests), 0 failures,
  17 skipped, 2 loader errors — both `ModuleNotFoundError: pytest`
  (`test_entropy`, `test_function_style_discovery`), the same
  pre-recorded environment restriction as G7; exit 1 from those
  loader errors only. The R2C01–18/T01–20 matrix is inside this run
  (`tests.test_identity_uniqueness`, 18 tests, green).
- Adversarial probes beyond the committed tests (auditor-written,
  all fail-closed): both reserved names among ordinary tensors
  rejected (deterministic first message); duplicate reserved name
  rejected as duplicate, also under `allow_reserved_names=True`;
  case/suffix variants of reserved names are ordinary names (no
  normalization, per OD-01); `write_container` reserved rejection
  creates no file and no temp leftover; `write_encoded` rejects
  coded-vs-raw derived collision, coded-vs-embeddings same name,
  and reserved raw identity, in each case with no file created.

## Restrictions (non-blocking, recorded, not corrected)

1. `sign_container_tensors` checks pre-existing envelope before
   duplicates, so duplicate envelope tensors (or duplicates plus an
   envelope) fail with `container already carries provenance`, not
   the exact duplicate-name message. Still rejected at entry,
   fail-closed; the exact-message criterion holds for ordinary
   duplicate names.
2. Malformed residual types fail closed but not with the whole
   message: mixed-type or `null` entries raise `TypeError` from the
   sorted scan in both `load_encoded` and `write_encoded`; a string
   residual is scanned per character. Valid string-name duplicates
   get the exact message as pre-registered.
3. `write_encoded` does not validate the residual partition itself:
   a residual entry naming a reserved name (or any name outside the
   raw QKV set) is written and then rejected by `load_encoded`'s
   partition check. No silent acceptance at admission, but the
   write side can still produce an unloadable container; the
   pre-registered criterion only required residual-duplicate and
   section/derived/reserved validation, which holds.
4. CI still not green (workflow push 403, Lucas must grant Workflows
   permission); 17 targeted-suite skips are environment-dependent
   and were not independently forced to run.

## Hashes (SHA-256, audited tree)

- `docs/decisions/2026-12-15-g9-owner-decision-package.md`
  `851db689b01bbf77ab40993953cfd379a9a48d269798a3b2d735fa209fbc3171`
- `hpsi/identity.py`
  `66f05e953b79e0f109c68ecec3267bf0b773b79acd1eb427f2c72da98a07df92`
- `hpsi/writer.py`
  `f090f6954aa867e01d3e9c5b8e23b292e4ffb862c08b1bc7c4fb14e13a6100e1`
- `hpsi/provenance.py`
  `4e02b4f3210d956ea85a5c2885d335fb6f4c9bcf712b0810d4369711e2923379`
- `hpsi/experimental_pipeline.py`
  `7154875a09f7131be3057359fa23621331cfd77a2eb319ade140166dd656cd7c`
- `tests/test_identity_uniqueness.py`
  `7e7f5b1c78d0503f95bdd0260c26282352168f1b98c66b03b52185390c849355`

## B3.6 verification

`git grep B3.6` on this branch: only `BLOCKED` state, OD-10
(release = owner's separate stage) and historical references; no
substantive definition or criterion. Confirms the closure record.
B3.6 cannot be validated or declared closed in this slice.

## Verdict

**PASS WITH RESTRICTIONS** for the R-2/R-2a/R-2b/R-2c closure
evidence against the pre-registered criteria. R-2 is not declared
closed by this audit. Next blockers, in order: (1) Lucas defines/
adopts B3.6 scope+criterion for this branch or retires the mapping;
(2) Lucas ratifies OD-01 + adoption-mandate resolutions, declares
R-2 closed (or not) and reopens G9; (3) CI green needs Workflows
permission. No GO.

## Post-audit routine fixes (2026-12-15, implementer, pending re-audit)

Restrictions 1-3 above addressed routinely, no threshold/criterion
changed: (1) `sign_container_tensors` checks duplicates before the
pre-existing-envelope check, so duplicate envelope tensors get the
exact duplicate-name whole message (single envelope unchanged);
(2) malformed residual/name lists (bare string, mixed/null/non-string
entries) fail closed with the whole message `malformed tensor name
list; one name belongs to one parameter` in both `load_encoded` and
`write_encoded`; (3) `write_encoded` validates the residual partition
(mirroring `load_encoded`, plus residual present in raw) before
writing, so it cannot produce a container `load_encoded` rejects.
Tests: `TestR2AuditRestrictions` in `tests/test_identity_uniqueness.py`.
This does **not** declare R-2 closed and is not a GO: R-2 closure,
B3.6 definition/closure and reopening G9 remain Lucas's decisions;
G9 stays blocked; CI still needs Workflows permission.

## Re-audit of restriction fixes (2026-12-15) — PASS

Independent re-auditor (distinct from the fix implementer; no
production code changed by the re-auditor). Scope: only the 3
non-blocking restrictions above, as fixed in `5f0f107` (local tree
byte-identical to remote snapshot `55b10e2` on PR #120,
`git diff` empty). This does **not** declare R-2 closed, is not a
GO, and invents no B3.6 criterion: B3.6 re-verified undefined on
this branch (`git grep B3.6`: only BLOCKED/OD-10/historical
references), G9 stays blocked by owner decision until R-2 and
B3.6 are closed.

- **Restriction 1 fixed.** `sign_container_tensors` checks
  duplicates before the pre-existing-envelope check: duplicate
  envelope tensors (and duplicates plus an envelope) now fail with
  the exact duplicate-name whole message; a single envelope still
  fails with `container already carries provenance`.
- **Restriction 2 fixed.** `identity.check_unique_names` rejects
  malformed input (not a list/tuple of strings: bare string,
  mixed/null/non-string entries, dict, int) with the whole message
  `malformed tensor name list; one name belongs to one parameter`
  in both `load_encoded` and `write_encoded` (raw residual value
  validated, no per-character scan, no bare `TypeError`); lone
  surrogates keep their whole message.
- **Restriction 3 fixed.** `write_encoded` validates the residual
  partition before writing (reserved/out-of-QKV residual, residual
  also coded, QKV neither residual nor coded, residual absent from
  raw, malformed `layers`), so it cannot produce a container
  `load_encoded` rejects; no file/temp leftover on rejection.

Re-executed by the re-auditor: targeted suite (identity/container/
pipeline/CLI provenance/block access/CLI fuzz/G0-09/synthetic/
ML-DSA) 77 tests OK, 17 skipped (pre-existing environment);
full suite `python3 -m unittest discover -s tests` 620 tests
(617 + 3 new), 0 failures, 17 skipped, 2 loader errors
(`ModuleNotFoundError: pytest`, same pre-recorded restriction).
Adversarial probes beyond the committed tests, all fail-closed
with whole messages and no file created: signer duplicate
manifest+envelope, non-string/surrogate tensor names, duplicate
order-invariance; `check_unique_names` bytes/set/generator/bool/
nested-list/None/dict/int; `write_encoded` layers
bool/negative/float/None, residual duplicate/bytes/set,
`residual=None` with QKV absent from raw, layers=0 with residual,
residual+coded overlap; valid `residual=None` and layers=0 empty
round-trip.

Remaining restrictions: only #4 above (CI not green — workflow
push 403, Lucas must grant Workflows permission; 17
environment-dependent skips not forced). No new restriction found
in this scope. Hashes (SHA-256, re-audited tree):
`hpsi/identity.py`
`ccd7a21bf2040edb5c5b80781c6e68843be4d98963aa2d64972532b3fee5f0b4`,
`hpsi/provenance.py`
`3e04beb7d7c2075a5088fd94b4d87e018927a95ce18f5e72d66934c565f275c6`,
`hpsi/experimental_pipeline.py`
`95ae64fc6a01206a2e1bbee94e5c6f158c4a22c8de5e8b26da9a5f5d52f71883`,
`tests/test_identity_uniqueness.py`
`5fbb93854e0ed930147126fa440cd77cc6cd8e6097c5c46ca0ae8edc10704510`.

**Verdict: PASS** for the 3 restriction fixes. Next blockers
unchanged, in order: (1) Lucas defines/adopts B3.6 scope+criterion
or retires the mapping; (2) Lucas declares R-2 closed (or not) and
reopens G9; (3) CI green needs Workflows permission. No GO.
