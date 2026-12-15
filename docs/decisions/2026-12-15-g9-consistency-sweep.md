# G9 package consistency sweep (2026-12-15, prep only)

Criterion pre-registered before running: (1) 0 status contradictions
among README, `docs/launch-checklist.md` and
`2026-12-15-g9-decision-package-consolidated.md` on R-2 not declared
closed, B3.6 mapping retired, OD-01 ratification pending, G9 not
executed/blocked, no general GO, CI not green (workflow push 403),
G0 approved only within stated scope (alloc86 3.5032x), proposal A
(directory CRC 0.2) implemented; (2) SHA-256 snapshot hashes in the
package match current files (a hash explicitly superseded by a later
snapshot update in the same package counts as matching, not stale);
(3) every repo path cited in the package/checklist resolves and every
cited commit exists. Meaning divergences are excluded from pass/fail
and listed as owner items, never silently "fixed".

## Result: PASS on (1)–(3), one meaning item for Lucas

- (1) 0 contradictions. Affirmative-claim scan hits were all negated
  ("CI not green", "local green ≠ CI green") or future options in the
  decision table. Stale checklist line fixed in the same commit: the
  workflow is at `docs/ci/tests.yml`, not `.github/workflows/tests.yml`
  (that path does not exist in this repo).
- (2) All decision-input hashes match (R-2 audit, B3.6 retirement,
  directory-CRC result, G8 audit, `tests/test_directory_crc.py`);
  round-14 hashes match (`tests/test_pre_gate_purpose_evidence.py`,
  `hpsi/reader.py`); the round-13 test-file hash is superseded by
  round 14 and is now annotated as such in the package.
- (3) No missing cited paths; all cited commits exist, including
  snapshot bases `f8e7307` (round 13) and `2d20a40` (round 14).
- Local/remote reconciled before the sweep: local was 15 ahead /
  4 behind `origin/experiment/alloc81-83` (`e2e1315`, rounds 3–10 +
  proposal A consolidated); merge kept the local superset (rounds
  11–14 + G9 package), tree unchanged vs `59682f6`, no force, nothing
  deleted.

## Owner item (meaning, not corrected here)

Who declares R-2 closed: README says "closure is the owner
decision"; package/checklist say "joint team+GPT declaration
pending". Related wording: README keeps "G9 stays blocked until R-2
and B3.6 are closed" while the package records B3.6 retired, reducing
G9 prerequisites to R-2. Lucas decides the intended meaning; until
then status is unchanged: `R-2 not declared closed`, B3.6 mapping
retired (not redefined), `OD-01 ratification pending`,
`G9 not executed`, `no general GO`, CI not green.
