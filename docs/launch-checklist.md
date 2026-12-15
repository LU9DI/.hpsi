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
      (workflow kept at `docs/ci/tests.yml`, NOT in
      `.github/workflows/` — that path does not exist in this repo;
      pushing it returns 403 "Resource not accessible by
      integration" until the owner grants the GitHub App the
      Workflows permission or installs it manually per
      `docs/ci/README.md`)
- [x] Full local test suite run: 620 tests, 17 skipped, 0 failures,
      2 loader errors only from missing pytest in this environment
      (re-audit record: docs/decisions/2026-12-15-r2-independent-audit.md;
      earlier 613-test G7 record:
      docs/decisions/2026-12-15-d15ac-g2-g7-validation.md)
- [x] alloc81-86 executed with fixture + checkpoint (outside Git);
      fresh-slice verdicts recorded (alloc83 failed, alloc86 passed)
- [x] G0-09 resolved and passed; G0 approved within stated scope
      (`docs/decisions/2026-12-15-g0-validation.md`)
- [x] G1 approved with restrictions (block access;
      docs/decisions/2026-12-15-g1-validation.md); not a general GO
- [ ] G2-G9, R-2/R-2a/R-2b/R-2c, B3.6 passed gate by gate under
      D-15AC adopted with changes
      (docs/decisions/2026-12-15-d15ac-adoption-with-changes.md);
      G2-G7 approved (G4/G6/G7 with restrictions), G8 independent
      audit approved with restrictions
      (docs/decisions/2026-12-15-g8-independent-audit.md);
      G9 BLOCKED by owner decision until R-2 and B3.6 close with
      auditable evidence (record + closure plan:
      docs/decisions/2026-12-15-g9-owner-decision-package.md);
      R-2/R-2a/R-2b/R-2c closure evidence passed independent audit
      with restrictions; 3 non-blocking restrictions fixed and
      independent re-audit of the fixes PASS (remaining restriction:
      CI not green — workflow push 403)
      (docs/decisions/2026-12-15-r2-independent-audit.md; R-2 not
      declared closed — joint team+GPT declaration pending);
      B3.6 mapping retired as undefined, no criterion invented,
      GPT concurrence via bridge
      (docs/decisions/2026-12-15-b36-mapping-retirement.md);
      consolidated G9 prep package:
      docs/decisions/2026-12-15-g9-decision-package-consolidated.md
      (consistency sweep PASS:
      docs/decisions/2026-12-15-g9-consistency-sweep.md; who declares
      R-2 closed — owner vs joint team+GPT — is an owner meaning
      item, not corrected; G9 not executed, no general GO)
- [ ] Final license chosen and applied by the owner (AGPL probable,
      NOT applied yet; no LICENSE file until he decides)
- [ ] Monetization route decided (none implemented; intent: earn
      without necessarily charging the end user)
- [ ] Release/tag and public announcement — only on owner order
