# HPSI final readiness reconciliation (2026-12-16)

Event log `docs/gates/event-log.jsonl` is the append-only source of
truth; `tools/hpsi_final_readiness.py` projects it to gate states and
verify-chain fails closed on tamper, reorder, delete or duplicate.

Independent states: G0 historical PASS (stated scope only); fixture
presence NOT-PRESENT; fixture reproduction NOT_VERIFIED; G9
NOT_APPROVED; FINAL_GO BLOCKED. Dated snapshots saying
`g0_approved=false` or CI `not_green` are superseded by the
STATE_RECONCILED event, not rewritten.

Live CI: workflow installed via web on experiment/alloc81-83, merged
to main (PR #120, then #123/#124); unittest check green. Pytest
loader errors fixed in f1984f6 (pytest-free entropy tests). ML-DSA
tests still skip in CI: workflow installs NumPy only, no
cryptography ML-DSA backend. Restrictions registry:
`docs/gates/restrictions.json`.

No merge, permission change or GO declaration in this package.
Lucas blockers: canonical fixture + reproduction, ML-DSA CI backend
or formal skip acceptance, final independent audit, G9/GO decision,
license/security-contact/release.
