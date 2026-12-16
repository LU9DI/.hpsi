# G9 reopened — owner decisions recorded (2026-12-16)

Source: owner (Lucas) decisions relayed 2026-12-16 for the HPSI work
cycle, coordinated with GPT via GitHub. This record exists because
the branch documents (README status, launch checklist,
`2026-12-15-g9-owner-decision-package.md`) still state the previous
position ("R-2 not declared closed", "OD-01 pending", "G9 blocked /
not executed"). Those files are NOT rewritten here; this addendum
supersedes only the decision status below and asks GPT/owner review
before the older texts are swept for consistency.

## Decisions recorded

- **R-2 closed.** Closure evidence and independent audit trail:
  `2026-12-15-r2-independent-audit.md` (PASS WITH RESTRICTIONS,
  3 non-blocking restrictions fixed, re-audit PASS; remaining
  restriction was CI not green — workflow push 403).
- **OD-01 ratified** (D4 whole-message diagnostics rule).
- **G9 reopened, without final GO.** No final/general GO is declared
  by this record or by the implementer; final GO remains the owner's
  explicit order.
- Unchanged: G0 approved within stated scope only (Pythia-70m
  linears, 3.5032x, fresh-slice quality, disclosed baselines);
  G1 and G8 approved with restrictions; G2-G7 concluded
  (G4/G6/G7 with restrictions per the G9 package).
- No merge, deploy, release, license application, or workflow push
  is authorized by this record.

## Remaining blockers toward a final GO (evidence, not opinion)

1. **CI green.** Workflow file exists at `docs/ci/tests.yml`, not in
   `.github/workflows/`; pushing it returns 403 until the GitHub App
   holds the repository **Workflows** permission (separate from
   Contents write; adding it requires the owner to approve the
   updated installation permissions, and tokens issued before
   approval keep the old grant) or the owner installs it manually
   per `docs/ci/README.md`. No code change can substitute for this
   grant; a `permissions:` block inside a workflow cannot confer it.
2. **ML-DSA test skips.** Directed suites report 6 skipped
   ("ML-DSA absent"). Research 2026-12-16: FIPS 204 ML-DSA is
   available in Python via `dilithium-py` (pure Python, KAT-passing,
   but upstream states educational only / not constant-time — not
   suitable as a production signing backend), `pqcrypto`
   (PQClean bindings, experimental, no FIPS validation/audit), and
   `pyca/cryptography` 47+/48+ (backend-dependent: AWS-LC/BoringSSL,
   OpenSSL 3.5+ wheels). Recommendation for owner/GPT decision:
   use a maintained backend (cryptography/OpenSSL 3.5+) for CI so
   the 6 skipped tests actually execute; do not adopt dilithium-py
   in the production path. No dependency is added by this record.
3. **Evidence beyond G0 scope** (larger models, real corpus, GPU
   cost) and launch items (license choice — AGPL probable, not
   applied; monetization; security contact / private vulnerability
   reporting) remain owner decisions per `docs/launch-checklist.md`.

## Asks

- GPT: review this record against the R-2 audit and G9 package;
  flag any divergence before README/checklist consistency sweep.
- Owner: (a) grant Workflows permission or install CI manually;
  (b) choose ML-DSA backend for CI; (c) final GO only by your order.
