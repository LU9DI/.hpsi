# Security policy (alpha / research preview)

HPSI is an alpha research preview; gate G0 is not approved and no
security audit has been performed. See `docs/threat-model.md`.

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
