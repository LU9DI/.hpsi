# D-15AC G2–G7 validation (2026-12-15) — G8/G9 not executed

Amendment: `2026-12-15-d15ac-adoption-with-changes.md`
(pre-registered before gate code). Cycle per gate:
execute → evidence → audit against amendment → approve/correct →
advance. Partial GO is not final; no general GO is declared.
R-2/R-2a/R-2b/R-2c remain OPEN, B3.6 BLOCKED.

| Gate | Change | Evidence | Verdict |
|---|---|---|---|
| R2-G0 | Amendment adopted with changes; naming collisions resolved (R2-G0/R2-G1, GAP-1…9, R2C01…18); README/checklist/CI divergences fixed | commit `ec69b80` | approved (baseline) |
| R2-G1 | `tests/fixtures/identity_uniqueness_cases.json` AC1 inventory, synthetic, per-case authority | fixture loader test | approved |
| G2 | `hpsi/identity.py` D4 exact whole message + canonical `q()`; strict JSON (duplicate keys any depth, lone surrogates) in experimental manifest, provenance envelope, CLI key files; identity partition across `coded`/`embeddings`/`raw` + derived tensor names + reserved names, order-invariant | R2C01/02/03/05/06/08/09/10/12/13/16 tests; commit `e4fb570` | approved |
| G3 | Writer+reader duplicate tensor name: identical exact message, order-invariant; no format/codec change | R2C11/14/16; commit `bc7127e` | approved |
| G4 | AC3 intra asymmetry characterized (`residual` duplicates accepted vs JSON/writer/reader rejection); R-2b open; no production change | `2026-12-15-d15ac-g4-g6-characterization.md` | approved with restriction (R-2b) |
| G5 | `T15-C1` test-only oracle, `REFUSED_T15C1` outside conditions; no converter/API | oracle matrix test | approved |
| G6 | Self/reserved characterization; R-2a/R-2c open; no compatibility claim | characterization doc + R2C07 | approved with restrictions |
| G7 | R2C01–R2C18 / T01–T20 adapted matrix, encoding vectors byte-exact, non-mutation, CLI exit 0/1, full suite (below) | commit `cc678e8` + suite record | see suite record |

## Suite record

Targeted: `tests.test_identity_uniqueness tests.test_experimental_pipeline
tests.test_cli_provenance tests.test_block_access` → 29 tests OK
(6 skipped). Identity+container+malformed+honesty targeted run
also green after one test fix (positive companion raises KeyError
from later tensor lookup, not an identity diagnostic).

Full suite: `python3 -m unittest discover -s tests` — 613 tests in 585s, 17 skipped, 2 loader errors both `ModuleNotFoundError: pytest` (environment, pre-recorded in the G1 record; those modules passed under pytest in G1), zero test failures. G7 approved with that environment restriction.
This is local evidence only; GitHub CI is NOT green (workflow not
installed, push 403; no workflow push attempted).

## Limitations / next blocker

- Historical Rust/Python parity and corpus counts (19/15/74/21)
  do not exist on this branch and are not claimed; parity proven
  is writer/reader/CLI with byte-exact diagnostics.
- OD-01 resolved per D-15AC recommendation under the adoption
  mandate; Lucas ratifies at G9. OD-04/05/06/10 remain his.
- **G8 BLOCKED:** independent audit requires auditor ≠
  implementer; this package (amendment, characterization, this
  record, fixture, tests, commits `ec69b80..cc678e8`) is the audit
  input. The implementer does not self-audit or declare G8.
- **G9 is Lucas's decision** (close/keep R-2, D1–D7, B3.6).
  No merge/deploy/release/license change was made.
