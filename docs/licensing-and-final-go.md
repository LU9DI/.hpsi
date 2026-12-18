# Licensing, contributions, and the FINAL_GO gate

Status: policy recorded 2026-12-18. This document grants no license.

## Dual licensing — own code only

The intended model for code authored by this project is **dual
licensing**:

1. a **restrictive public license**, and
2. a **paid commercial license** for uses outside the public terms.

No final `LICENSE` text is adopted yet: the exact public terms are
**pending legal validation**, and no license file is added and no
rights are granted until that validation is complete. Open code does
not mean free of charge or free of restrictions.

The dual license covers **only this project's own code**. Third-party
material is never relicensed by this project:

- **Qwen2.5-7B weights remain under Apache-2.0**, with their notices
  preserved; nothing here changes those terms.
- Every dependency remains under its own license, with notices
  preserved.

Authorship is anonymous in public: no author name, legal name, or
company registration is stated, and none should be added.

## External contributions: code closed

External **code contributions are closed**. The only accepted outside
input is **bug reports and ideas** (see `CONTRIBUTING.md`). This keeps
the dual-license pool free of code with unknown provenance or terms
that would block commercial licensing. Do not submit code, patches, or
pull requests; they will not be merged.

## FINAL_GO thresholds (pre-registered)

`FINAL_GO` stays **BLOCKED** until a complete, reproducible,
held-out measurement is recorded that meets **all** of:

- honest whole-model compression **>= 3.40x** (all overhead and
  provenance bytes included);
- perplexity degradation **<= +5%** versus the reference;
- **zero cost**: no paid compute, no spend;
- no hidden dense reconstruction on the primary path.

Without such a measurement, `FINAL_GO` is blocked — see
`hpsi/release_policy.py`, which is fail-closed: no measurement, a
non-finite value, or any missed threshold returns `BLOCKED`. Meeting
every threshold only makes the project *eligible for an owner
decision*; it never approves `FINAL_GO` automatically. Thresholds are
fixed before measuring and are never relaxed after seeing results.

## Kill criteria

Any one of these kills the `FINAL_GO`/release claim for this line of
work (stop, pivot, or restart under a new pre-registration):

1. A held-out measurement under the pre-registered protocol misses
   compression >= 3.40x at PPL <= +5%.
2. Meeting the thresholds requires paid compute or any spend > 0.
3. Legal validation rejects the dual-license model, or third-party
   rights (Qwen2.5-7B Apache-2.0 weights, dependencies) cannot be
   kept cleanly separate from own code.
4. External code of unknown provenance enters the codebase,
   contaminating the dual-license pool.
5. The result is not reproducible, uses dishonest byte accounting, or
   hides dense reconstruction on the primary path.

## Evidence manifest (hard gate) and separated outcomes

Adopted review rule: **no `evidence_manifest/v1`, no claim**. Before
any result is cited, a manifest must record the held-out measurement
(compression, PPL degradation, zero cost), the pre-registered
`protocol_id`, the artifact SHA-256, reproducibility, honest byte
accounting, absence of hidden dense reconstruction, the model and its
Apache-2.0 license, and the license specification state.
`hpsi/evidence_manifest.py` validates it fail-closed: missing,
mistyped, or inconsistent fields are `BLOCKED`, never inferred.

Outcomes are kept strictly separate and none of them is `FINAL_GO`:

- `PASS` — thresholds met, no restrictions;
- `PASS_WITH_RESTRICTIONS` — thresholds met, restrictions recorded
  (for example, final `LICENSE` still pending legal validation);
- `BLOCKED` — no/invalid measurement, missed threshold, or hard rule
  violated. Without a measurement, `FINAL_GO` stays blocked.

The dual license must be **specified** (recorded with a reference in
the manifest) **before any public artifact**; a public artifact
without a specified dual license is `BLOCKED`. Specifying is not
granting: the final license text still waits for legal validation,
and until then that pending state is carried as an explicit
restriction.
