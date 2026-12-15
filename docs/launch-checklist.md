# HPSI launch checklist (not launched; owner order required)

- [x] README: install/usage, measured status, G0 not approved stated
- [x] CI workflow added (`.github/workflows/tests.yml`); green run
      still to be confirmed on GitHub after push
- [ ] Full local test suite green (see PR description for the run)
- [ ] alloc81-83 executed with fixture + checkpoint (outside Git);
      fresh-slice verdict recorded, pass or fail
- [ ] G0-09 resolved: T10/T15/T15-C1/T17/T18 definitions brought
      into this repo and passing, or formally removed by the owner
- [ ] Native kernel speed >= INT/FP16 at same rate, full-inference
      peak memory measured (G0 decision doc, item 2)
- [ ] Final license chosen and applied by the owner (AGPL probable,
      NOT applied yet; no LICENSE file until he decides)
- [ ] Monetization route decided (none implemented; intent: earn
      without necessarily charging the end user)
- [ ] Release/tag and public announcement — only on owner order
