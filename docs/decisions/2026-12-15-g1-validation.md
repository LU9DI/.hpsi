# G1 validation (2026-12-15) — divergences closed, G0 conformity

Owner criterion for this round: close G1 divergences and evidence
conformity with the approved G0; explicit restrictions; reproducible
evidence. G2–G9/R2/B3.6 were **not** started before this record.

## Divergences found and closed

1. **Stale G0 status (blocking conformity):** README (2 places),
   `docs/launch-checklist.md`, `docs/specs-index.md` +
   `tools/specs_index.py` still said "G0 is not approved" / 3.5033x
   after G0 was approved within scope at 3.5032x. Updated to the
   scoped approval with "not a general GO / no partial GO is final";
   dated historical records (2026-12-11/12, g0-run) left unchanged.
   Honesty tests updated to pin the scoped wording (not weakened:
   they now require scoped approval + general-GO denial).
2. **Missing block-access API (end-goal blocker):** reader could not
   locate an exact item mathematically, read only its block(s), or
   summarise one block from metadata. Added `locate`/`locate_flat`,
   `read_item`/`read_range`, `block_summary` to `hpsi/reader.py`
   (pre-registered in `2026-12-15-g1-block-access-preregistration.md`;
   no format/codec/architecture change, writer untouched).
3. **G1–G9/R2/B3.6 definitions absent from repo:** recorded as an
   explicit restriction below, not silently invented.

## Evidence (reproducible)

- Targeted G0-conformity + new tests:
  `python3 -m unittest tests.test_cli_fuzz tests.test_container
  tests.test_cli_positive_int tests.test_cli_provenance
  tests.test_alloc81_83 tests.test_g0_09_proposal
  tests.test_synthetic_fixture tests.test_block_access`
  → 44 tests OK (6 skipped), exit 0.
- Full suite: `python3 -m unittest discover -s tests` → 595 tests, 17 skipped, 2 loader errors both `ModuleNotFoundError: pytest` (environment, pre-recorded in G0 doc); with pytest 9.2.0 in a venv those modules pass (`tests/test_entropy.py` 5 passed, `test_function_style_discovery` OK). No test failure attributable to this slice.
- Real container block access (`benchmarks/block_access_evidence.py`
  on alloc86, SHA-256
  `6a658c771e798503192712cd3b8fb38e36dd84ab4f8288a4791cfea7b5e38dc5`,
  113,935,574 B, 160 tensors, 574 blocks): open read 49,152 B
  (0.043% of file); item `embed_out.weight[25152,256]` located
  arithmetically (flat 12,878,080 → block 98, payload offset
  25,801,776) and read with 262,144 B (one block, 0.23% of file),
  CRC-verified; `verify()` = 574/574 blocks OK. Result JSON
  reproduced byte-identically on re-run
  (`benchmarks/results/block_access_alloc86.json`, SHA-256
  `b5b3fd8f60b03a1660e54cc9c55b5b08454568aff462098cac3b506abc2a6662`).

## Restrictions (explicit)

- G1 approval here covers only: divergence closure + conformity
  with G0's stated scope + block-access slice above. It is not a
  general GO, not a launch, and CI green ≠ release.
- G2–G9, R2/R2A/R2B/R2C, B3.6 still have no in-repo definitions;
  each needs owner-adopted criterion/evidence/reproducible test
  before approval, in dependency order, without skipping.
- No merge/deploy/release/license change; experimental paths did
  not become defaults; workflow push still blocked (403, owner
  must grant Workflows permission).

## Decision

**G1 APPROVED within the restrictions above.** Next blocker: G2
definition adoption (owner brings/adopts historical definitions),
then G2–G9 → R2/R2A/R2B/R2C → B3.6 prerequisites → audit.
