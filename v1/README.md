# HPSI v1 (scope locked through 2027-01-31)
One local command, stdlib only, no cost:
`python3 v1/hpsi_cli.py index <repo>` · `python3 v1/hpsi_cli.py query <repo> "<query>"` · `python3 v1/hpsi_cli.py redact "<text>"` · `python3 v1/hpsi_cli.py proxy --upstream <url>`

The proxy redacts the body and forwards to the configured upstream only the
`Authorization` and `X-Api-Key` headers (when present), never logging,
echoing, or persisting those values. Other headers are not forwarded.

Clean numbers in evidence_manifest.json: measured vs synthetic/modeled vs
open. No 100B+ claim.
