# G2–G9 / R2 / B3.6 — historical definitions found, NOT adopted (2026-12-15)

Search ordered before inventing any criterion. Result: definitions
exist in history, but they are **not adopted on this branch/main**,
their preconditions are unmet here, and re-adoption is the owner's
decision. No gate is declared approved by this record.

## Historical baseline (consolidated 2026-12-11, owner-recovered)

Preserve, do not restart or reinvent: **HPSI = verifiable compacted
runtime/data, blocks, and mathematical location.** Recovery is not
authorization for architectural change or for re-adoption that
contradicts prior decisions; without explicit historical
authorization, nothing is changed on that basis. The approved G0
(alloc86, stated scope) is a new milestone — evolution of the
baseline, not its replacement. This baseline guided the search
below and the pre-gate evidence (block summaries, mathematical
`locate`, bounded item reads, integrity, reproducibility); it does
not by itself adopt D-15AC or approve any G2–G9/R2/B3.6 gate.

## Where searched

- All remote branches/tags (`git fetch --all --tags`; ~120 branches,
  no tags), `git grep` over every `refs/remotes/origin/*` for
  `G-[2-9]`, `B3.6`, `R2A/R2B/R2C`; `git log --all -S/-grep`.
- This branch + `origin/main`: only mentions are the launch
  checklist/README/G0/G1 records stating definitions are absent.
- GitHub issues/PRs (`search_issues repo:LU9DI/.hpsi B3.6 OR R-2 OR
  G2`): 0 results.
- Found on `origin/feat/hpsi-v0.2-p0-4-smollm2-t0`
  (tip `5bc36d4`, 2026-12-09): the v0.2 audit trail
  `docs/audits/2026-11-22…2026-12-09-*` (B3.1–B3.5, D-15…D-15AU).

## What the historical definitions actually are

Primary source: `docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md`
(SHA-256 `c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110`,
988 lines, verdict `PLAN_READY_WITH_RESTRICTIONS`,
implementation `NOT_AUTHORIZED`). It is a plan for **R-2**, one
manifest-admission rule: a parameter name must not belong to two
identities in one manifest (parser boundary only, D1-A). Its gates:

| Gate | Definition (D-15AC §9) | Depends on |
|---|---|---|
| G0 | Baseline + owner authorization | owner |
| G1 | Fixtures + AC1 inventory | G0 |
| G2 | D4 message + v2 normalization (production) | G1 + OD-01 |
| G3 | D1-A cross-entry check in v1 (production) | G2 |
| G4 | AC3 intra-entry asymmetry (docs/tests) | G3 |
| G5 | AC4 `T15-C1` test oracle (no production API) | G4 |
| G6 | AC5 self-alias preservation (docs/tests) | G5 |
| G7 | AC6 full matrix T01–T20, Rust/Python/CLI | G6 |
| G8 | Independent audit (auditor ≠ implementer) | G7 |
| G9 | Owner decision: close/keep R-2, D1–D7, B3.6 | G8 |

Residuals: R-2a self-alias v1 (alternative A approved, risk open),
R-2b intra/`role_evidence` asymmetry + Rust/Python v2 divergence,
R-2c public-API construction outside parser scope. B3.6: `BLOCKED`,
release is OD-10, owner's separate stage. Open owner decisions
OD-01…OD-10 are listed in D-15AC §11; OD-01 (exact D4 envelope)
must be resolved before G2.

## Naming collisions (do not conflate)

- Historical G0/G1 (baseline/fixtures, D-15AD: `PARTIAL_G0_COMPLETE_G1`,
  G2–G9 `NOT_EXECUTED`) ≠ current G0 (alloc86 compression, approved
  within stated scope) and G1 (block access, approved with
  restrictions). Current approvals do **not** satisfy D-15AC G0/G1.
- `G-1…G-9` in B3.1–B3.5 are audit *gaps* (e.g. G-2 = no v3→
  `ArchitectureFacts` bridge), not the D-15AC gates.

## Why G2 was not executed now

1. Plan is not adopted on this branch/main; baseline was
   `feat/hpsi-v0.2-p0-4-smollm2-t0` @ `7fefc84`, and its code targets
   (`crates/hpsi-ops/...`, `tools/audit_hpsi_container.py`) do not
   exist on this branch — there is nothing here to apply G2/G3 to.
2. D-15AC §9.0: completing a gate never authorizes the next; an
   authorization must name the gates it covers; G8/G9 are never
   covered by a code authorization. No such authorization exists.
3. OD-01 unresolved; historical G0 only partial (golden v3 fixture
   absent, per D-15AD).

## Owner decision needed (re-adoption)

Lucas decides: (a) re-adopt D-15AC as-is (then: port/merge the v0.2
manifest code + audit trail, resolve OD-01, authorize gates by name,
G8 needs an independent auditor, G9/OD-10/B3.6 stay his); (b) adopt
with changes; or (c) define new G2–G9 for the current compression/
block-access line and retire the historical naming. Until then,
work here stays pre-gate evidence only, labelled as such
(`tests/test_pre_gate_purpose_evidence.py`).
