# HPSI launch checklist (not launched; owner order required)

- [x] README: alpha/research-preview label, install/usage, measured
      status, G0 approved within stated scope only, no general GO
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
- [x] alloc81-86 executed with fixture + checkpoint (outside Git);
      fresh-slice verdicts recorded (alloc83 failed, alloc86 passed)
- [x] G0-09 resolved and passed; G0 approved within stated scope
      (`docs/decisions/2026-12-15-g0-validation.md`)
- [ ] G1-G9, R2/R2A/R2B/R2C, B3.6 defined in-repo and passed gate
      by gate (historical D-15AC definitions found on
      feat/hpsi-v0.2-p0-4-smollm2-t0, NOT adopted here; owner
      re-adoption decision pending — see
      docs/decisions/2026-12-15-g2-g9-historical-definitions-search.md)
- [ ] Final license chosen and applied by the owner (AGPL probable,
      NOT applied yet; no LICENSE file until he decides)
- [ ] Monetization route decided (none implemented; intent: earn
      without necessarily charging the end user)
- [ ] Release/tag and public announcement — only on owner order
