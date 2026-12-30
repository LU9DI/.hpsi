# Security policy (v1.0.0 — PASS_WITH_RESTRICTIONS)

HPSI v1.0.0 is published under the verdict **PASS_WITH_RESTRICTIONS** from the pre-GPU validation battery. This is a scoped release status, not a general security certification or final GO.

HPSI remains an alpha / research preview; the published release is scoped. Per PR #121 decisions recorded in `docs/decisions/2026-12-16-pr121-decisions.md`: R-2 is closed, OD-01 is ratified, and G9 is reopened — G9 is not approved or executed and there is no final GO; CI not green (Workflows permission missing) in that record. Gate G0 is approved within its stated scope only; that is not a general GO. No security audit has been performed. See `docs/threat-model.md`.

## Known restrictions

- **Bloco 1 (A/B CLI):** mode B reduced input tokens by 86.64% and estimated cost by 87.63% versus the fixed baseline, but first-step recall fell to 62.5% (Q3, Q5, Q6) and required three source-file expansions; recall after expansion was 100%.
- **PR #229 benchmark:** in v1.0.0, `benchmark.py` contained hardcoded local paths (`~/workspace/...`) and did not run unmodified; v1.1 removes them and bundles the corpus under `prefix-router/benchmark_docs/` (optional `--docs-dir`).
- **Public v1 proxy:** payloads are redacted; from v1.1 the proxy forwards only `Authorization` and `X-Api-Key` to the configured upstream (never logged, echoed or persisted). Other headers are not forwarded. 30x redirects are followed only within the same origin (scheme, host, port) as the configured upstream; cross-origin redirects are refused (HTTP 502) so credentials are never replayed to another host.
- **Security assurance:** continuous review, CI, and AI-assisted static review are in place; no security audit has been performed by an external third-party human reviewer. See `docs/threat-model.md`.

## Reporting a vulnerability

Please report suspected vulnerabilities privately, not in a public
issue with exploit details:

1. Preferred: GitHub private vulnerability reporting for this
   repository (Security tab → "Report a vulnerability"), once the
   owner enables it.
2. Until then: open a minimal public issue stating only that you have
   a security report and how the owner can reach you — no payloads,
   no proof-of-concept, no affected-version details in public.

Owner action still pending: enable private vulnerability reporting
and/or publish a dedicated security contact here. No contact address
is listed until the owner supplies one; do not send reports to
addresses guessed from commit metadata.

## Scope

In scope: container parsing, CLI, codec kernels, experimental
pipeline, provenance verification. Out of scope: benchmark numbers
disagreement (open a normal issue with your artifact), synthetic
fixture behaviour, and anything requiring the canonical model fixture
to be replaced or the measurement protocol to be changed
retroactively — protocol changes are owner decisions recorded in
`docs/decisions/`, never a disclosure workaround.

## Expectations

This is a single-owner research project: acknowledgement and fix
timelines are best-effort and not guaranteed. Coordinated disclosure
is appreciated; please allow a reasonable window before publishing
details.
