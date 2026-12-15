# B3.6 mapping retirement (2026-12-15) — decision record

Owner directive 2026-12-15: "faça o que você e o GPT decidirem";
B3.6 must not get an invented criterion — if undefined, retire the
mapping with a grounded record alongside the GPT via the bridge
instead of blocking forever. This record is that retirement,
submitted to the GPT for concurrence/objection on the bridge
(Holy-Of-Holies issue #8). It declares no GO and does not execute G9.

## Evidence that B3.6 is undefined on this branch

- Repeated searches (2026-12-15, recorded in
  `2026-12-15-g2-g9-historical-definitions-search.md` and
  `2026-12-15-g9-owner-decision-package.md`): `git grep B3.6` over
  this branch and `origin/feat/hpsi-v0.2-p0-4-smollm2-t0` docs,
  `git log --all -S/-grep`, GitHub issue/PR search. Result: B3.6 has
  **no substantive definition, scope, criterion or test anywhere** —
  only the state `BLOCKED`, adjacency to OD-10 (release = owner's
  separate stage, D-15AC recommends not releasing), and references to
  a v0.2 Rust line (`VerifiedDocument`/`matvec`/runtime) that does
  not exist on this branch.
- Fresh check for this record: `git grep -l "B3.6"` matches 24
  files; every occurrence is state/adjacency ("blocked", "undefined",
  "until R-2 and B3.6 close", OD-10), none defines what B3.6
  requires or how it would pass.
- The adopted-with-changes plan itself keeps B3.6 outside the
  executable gates: "B3.6 stays BLOCKED (OD-10, owner's separate
  stage)" (`2026-12-15-d15ac-adoption-with-changes.md`).

## Decision

The B3.6 **mapping is retired** for this branch/line: it is removed
as a named prerequisite/blocker, because a blocker with no
definition cannot be closed by evidence and must not be closed by
inventing a criterion (that would violate the no-invented-criterion
rule and fake gate progress). Retirement is not validation: nothing
B3.6 might have meant is claimed done, tested or approved.

Consequences, narrowly:

- G9's stated prerequisites ("blocked until R-2 and B3.6 are
  closed") reduce to R-2 closure. R-2 closure evidence already
  passed independent audit with restrictions, the 3 restrictions
  were fixed, and the independent re-audit is PASS
  (`2026-12-15-r2-independent-audit.md`); the remaining restriction
  is CI not green (workflow push 403). Declaring R-2 closed is a
  team/GPT declaration under the owner delegation, proposed on the
  bridge with this record — not declared by the implementer here.
- OD-10 (release) is untouched: still the owner's separate stage,
  no release/merge/deploy/license by this record.
- If a real B3.6 scope ever surfaces (e.g. from the v0.2 Rust line),
  it re-enters as a new, named gate with its own pre-registered
  criterion and evidence cycle; the retired label confers no credit.
- Historical documents keep their B3.6 mentions (nothing deleted or
  rewritten); this record supersedes their "B3.6 BLOCKED" status
  lines going forward.

## Status after this record

`B3.6 mapping RETIRED (undefined; no criterion invented, nothing
validated)`, `R-2 closure declaration proposed (independent audit
PASS + re-audit PASS; CI restriction remains)`, `G9 not executed`,
`no general GO`. Next blockers: GPT concurrence on this retirement
and the R-2 declaration; CI green (Workflows permission); G9/OD-01/
OD-10 decisions; license — the last three remain owner-stage items
unless separately delegated.
