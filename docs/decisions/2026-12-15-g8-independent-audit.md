# G8 independent audit (2026-12-15) — APPROVED WITH RESTRICTIONS

Auditor ≠ implementer (independent agent, designated for G8 only).
No corrections implemented by the auditor; no merge/deploy/release/
license/workflow push. This audit does **not** declare a general GO
and does **not** decide G9 — G9 remains Lucas's decision.

Audit package: amendment
`2026-12-15-d15ac-adoption-with-changes.md`, characterization
`2026-12-15-d15ac-g4-g6-characterization.md`, validation record
`2026-12-15-d15ac-g2-g7-validation.md`, G0/G1 validation records,
fixture `tests/fixtures/identity_uniqueness_cases.json`, tests,
commits `ec69b80..2490f6e` on `experiment/alloc81-83` (PR #120).

## Independently re-executed (sampling)

- Fixture `model.safetensors` (pythia-70m-deduped, outside Git):
  166,029,852 B, SHA-256
  `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
  — exact match with G0 record.
- Container alloc86: 113,935,574 B, SHA-256
  `6a658c771e798503192712cd3b8fb38e36dd84ab4f8288a4791cfea7b5e38dc5`
  — exact match with G1 record.
- `benchmarks/block_access_evidence.py` re-run on alloc86, exit 0,
  output JSON identical to committed
  `benchmarks/results/block_access_alloc86.json` (SHA-256
  `b5b3fd8f60b03a1660e54cc9c55b5b08454568aff462098cac3b506abc2a6662`):
  open 49,152 B (0.043%), item read one block (0.23%), 574 blocks.
- Targeted suite re-run: `tests.test_identity_uniqueness
  tests.test_experimental_pipeline tests.test_cli_provenance
  tests.test_block_access tests.test_container tests.test_cli_fuzz`
  → 43 tests OK (6 skipped), exit 0.
- Artifact hashes pinned by this audit:
  `g0_gate_final.json`
  `92ac3e3fb8e244be135e158c24414f441184b6fc09315d884cff255b80a0c3d8`
  (compression 3.50323259… ≥ 3.50, fixture ok=true inside);
  `predictive_alloc86.json`
  `093aada7f72a6d40b8d97188df214e2fd8ccab96aaa87689b304ed4d8286eec6`;
  identity fixture
  `d7c44f5c16207cb323d0d25d62ab5b17f188ce32431fc3784a6ea45b62f28a57`;
  amendment
  `4eff916db0001d0be23c7a836c55fea2dd25232d6a9c43ce9887aa5d006a548c`.
- Full 613-test suite was **not** re-run by the auditor (585 s
  record); sampling above plus hash identity is the audit basis.
  The 2 loader errors are plausibly environmental
  (`tests/test_entropy.py` imports pytest, absent here).

## Gate-by-gate check (criterion → evidence → result)

- **G0** pre-registered (`dc75aaa`, ancestor of HEAD) before
  execution; thresholds unchanged (3.50x, T17 5%/5%/3pp, T15 <1e-4);
  alloc83 failure and burned slices disclosed; approved only
  within stated scope. Other G0 items rest on historical
  PASS_EVIDENCE (2026-12-11), not re-audited here — restriction.
- **G1** pre-registered block-access slice; evidence reproduced
  byte-identically above; approved with restrictions, honest.
- **R2-G0/R2-G1** amendment committed (`ec69b80`, 17:07 UTC) before
  gate code (`e4fb570`+, 17:09 UTC); naming collisions resolved;
  synthetic fixture labelled synthetic, never G0 evidence.
- **G2/G3** exact D4/duplicate-name diagnostics, strict JSON,
  partition, order-invariance — covered by re-run tests; no format/
  codec change claimed or found in commit scope.
- **G4/G6** characterization only, no production change; R-2b
  (residual duplicates accepted), R-2a (self/reserved names),
  R-2c (public-API construction) explicitly OPEN. Honest.
- **G5** test-only oracle, `REFUSED_T15C1` outside conditions; no
  production converter/API.
- **G7** adapted R2C01–18/T01–20 matrix green in sampling; full
  suite record with environment restriction; GitHub CI disclosed
  NOT green (workflow push 403, none attempted).
- No threshold loosening found; historical Rust/Python parity and
  corpus counts explicitly not claimed. R-2/R-2a/R-2b/R-2c OPEN,
  B3.6 BLOCKED, OD-04/05/06/10 reserved to Lucas.

## Findings by severity

- **High:** none.
- **Medium:** OD-01 (D4 whole-message) was resolved by the
  implementer under the adoption mandate and still needs Lucas's
  ratification at G9; G0 items other than G0-09 rest on historical
  evidence not re-executed in this audit.
- **Low:** README and `docs/launch-checklist.md` still say G2–G9
  "remain ahead"/unchecked although G2–G7 are recorded approved
  (conservative staleness, not overclaim); full suite and CI not
  independently re-run/green (disclosed in the records).

## Verdict

**G8 APPROVED WITH RESTRICTIONS** (medium/low findings above;
R-2a/R-2b/R-2c open, B3.6 blocked, CI not green, OD-01 pending
ratification). Next blocker: **G9 — Lucas's decision** (close/keep
R-2, D1–D7, OD-04/05/06/10, B3.6). No general GO is declared.
