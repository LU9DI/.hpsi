# D-15AC G4–G6 characterization (2026-12-15) — docs/tests only

No production change in G4/G6 (per D-15AC §9.5/§9.7); G5 is a
test-only oracle. Residuals stay open; nothing here uniformizes
behaviour silently or claims external compatibility.

## G4 / AC3 — intra-entry asymmetry (R-2b OPEN)

Current surfaces do not treat intra-entry duplicates uniformly,
and this round preserves that asymmetry explicitly:

| Situation | JSON manifest | Writer | Reader |
|---|---|---|---|
| Duplicate key/name inside one identity | rejected (duplicate JSON key, G2) | rejected (exact duplicate-name message, G3) | rejected (same message, G3) |
| Duplicate entry in `residual` list | **accepted** (`set()` in the partition check masks duplicates; no second identity is created) | n/a | n/a |
| Name in `residual` and also raw tensor | existing partition rule decides; not an identity cross (R2C17) | n/a | n/a |

The `residual` duplicate acceptance is the R-2b analogue: known,
characterized, not corrected in R-2. Correcting it needs its own
owner decision (OD-05, G9) and test. No document may claim the
surfaces behave identically for intra-entry duplicates.

## G5 / AC4 — `T15-C1` oracle (test-only)

`tests/test_identity_uniqueness.py::TestG5Oracle` proves
writer-accepted identity sets ≡ reader-accepted identity sets for
ASCII name sets of size 1–64, and returns `REFUSED_T15C1` outside
those conditions (empty, oversized, non-ASCII/non-string). No
production converter or API was created (OD-03); converting real
documents would need separate authorization.

## G6 / AC5 — self/reserved names (R-2a OPEN, R-2c OPEN)

- A logical identity named `hpsi.experimental.manifest` or
  `hpsi.provenance.envelope` in a manifest section is rejected
  with the D4 diagnostic (G2, R2C06/R2C13).
- `sign_container_tensors` rejects a pre-existing provenance
  tensor with its existing text (R2C07).
- The writer/reader alone accept those reserved names as ordinary
  tensors — that is how the manifest/envelope are stored. This
  self-name preservation is the R-2a analogue: accepted,
  documented, residual risk open, no migration, no external
  compatibility promise. OD-04 (accepting the residual) is
  Lucas's at G9.
- R-2c: constructing objects directly through public APIs
  (e.g. building `TensorInput` lists, calling signers with
  duplicate names that only the writer later rejects) is outside
  the parser boundary D1-A and is **not** protected by R-2.
  OD-06 is Lucas's at G9.
