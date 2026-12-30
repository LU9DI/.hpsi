# Release notes (English)

## v1.1.0 — HPSI v1.1

**Verdict: PASS_WITH_RESTRICTIONS** (`gate_passed=true`, `dirty=false` in the three official checkouts, 63 required metrics non-null, `metrics.dense_bytes_materialized=0`, `inputs_sha256=75bff4ce1c6411e7e6204a9bb37c4bffc68c9dbc14d39654956fb8d9980c0b03`).

### Block 1 v2 — First-step recall (no oracle expansion)
- Overall first-step recall: **93.33%** (100% originals Q1-Q6, 86.67% unseen H1-H6)
- Economy: input tokens -86.44%, cache miss -96.96%, estimated cost -94.77% ($0.122 → $0.0064)
- H3 (EN→PT): known lexical gap, recall 0.20, target document outside top-5

### Regressions
- Block 3 v2: PASS (zero stale facts + session isolation)
- Block 4 v2: PASS (zero query/serve leakage, serve accepts consulta/query)
- Public proxy redirect: PASS (cross-origin 30x → HTTP 502 without credential; same-origin preserved)

### Evidence
- `evidence/evidence_manifest.json`: `verdict=PASS_WITH_RESTRICTIONS`, 63 non-null metrics, `dense_bytes_materialized=0`
- `LICENSE` unchanged: SHA-256 `9e52374d342e0f1c1e6014d2a0f3428cd98f98dcdca7e11631707ac3297d5492`
- Fixed model: `opencode/deepseek-v4.1-flash-free`

**Tags:** `v1.0.0` (existing), `v1.1.0` (new).

## v1.0.0 — PASS_WITH_RESTRICTIONS

This release publishes tag **v1.0.0** of `LU9DI/.hpsi` with the **PASS_WITH_RESTRICTIONS** verdict from the pre-GPU validation battery. It is a scoped release status, not a general security certification. The `LICENSE` file remains unchanged.

### Battery results
- **Block 1 (CLI A/B):** **86.64%** input-token savings and **87.63%** estimated-cost savings (OpenRouter reference) in mode B; post-expansion recall **100%**.
- **Block 2 (PR #229, real multi-turn):** cache hit **89.73%** overall and **98.14%** on turns 2–10; recall **10/10**; tests **34/34**.
- **Block 3 (temporal integrity and session isolation):** **zero** stale facts after edit/removal/reindex; recall **100%** of current facts; second session recovered first-session facts.
- **Block 4 (redaction):** zero-leakage gate passed on the public `v1` surface and on the fixed CLI validated in the battery.
- **Manifest:** fail-closed `evidence_manifest/v1` validated, required metrics non-null, `dense_bytes_materialized=0`.

### Known restrictions
- **62.5% first-step recall in Block 1:** mode B fell from 100% to 62.5% on the first step (Q3, Q5, Q6) and required three source-file expansions (oracle choice); recall returned to 100% after expansions. The block passes on tokens + post-expansion recall, not as 100% direct recall.
- **PR #229 `benchmark.py`:** still contained fixed local paths (`~/workspace/...`) and did not run unadapted; validation used an equivalent harness over real repository files.
- **Public `v1` proxy:** redacted payloads but did not forward `Authorization` or `X-Api-Key` headers, limiting use with authenticated upstreams.
- **Security:** continuous review, CI, and AI-assisted static review; **no external third-party human audit**. See `SECURITY.md` and `docs/threat-model.md`.

### Scope
The caveats above are declared in `SECURITY.md`. Tag `v1.0.0` does not change `LICENSE` and is not a general security or GPU-compression GO.

## v1

Tag `v1` cut on the then-current `main` of `LU9DI/.hpsi`, after green post-merge CI in `hpsi-core-private` (CI workflow, run #5, commit `8d2fe59`).

**SECURITY — caveat:** external audit pending. Per `SECURITY.md`, no security audit has been performed; the protocol remains experimental and must not be used with real data.
