# HPSI launch checklist (not launched; owner order required)

- [x] README: alpha/research-preview label, install/usage, measured
      status, G0 not approved, ~3.5x stated as hypothesis under test
- [x] Threat model (`docs/threat-model.md`) and vulnerability
      disclosure policy (`SECURITY.md`); owner still to enable GitHub
      private vulnerability reporting / publish a security contact
- [x] Deterministic synthetic fixture for code tests only
      (`benchmarks/synthetic_fixture.py`, labelled pre-G0, never G0
      evidence; no substitute checkpoint, protocol unchanged)
- [x] Specs index (`docs/specs-index.md`, generated; 306 specs,
      nothing deleted/moved — live/dead marking is owner's call)
- [ ] CI workflow pushed and green on GitHub
      (`.github/workflows/tests.yml` exists locally; push returns
      403 "Resource not accessible by integration" until the owner
      grants the GitHub App the Workflows permission)
- [ ] Full local test suite green (see PR description for the run)
- [ ] alloc81-83 executed with fixture + checkpoint (outside Git);
      fresh-slice verdict recorded, pass or fail
- [ ] G0-09 resolved: owner adopts/amends the proposal in
      `docs/decisions/2026-12-15-g0-09-proposal.md`, brings the
      historical T10/T15/T15-C1/T17/T18 definitions into this repo,
      or formally removes/redefines the item; then passing evidence
- [ ] Native kernel speed >= INT/FP16 at same rate, full-inference
      peak memory measured (G0 decision doc, item 2)
- [ ] Final license chosen and applied by the owner (AGPL probable,
      NOT applied yet; no LICENSE file until he decides)
- [ ] Monetization route decided (none implemented; intent: earn
      without necessarily charging the end user)
- [ ] Release/tag and public announcement — only on owner order
