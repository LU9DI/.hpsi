# HPSI — local context, existing cloud inference

HPSI is an alpha/research **software layer designed to run inside AI agents
and model workflows** — not a platform, not a hosted service, and not another
chat product. Its job is to help an AI use less repeated context, less local
memory, fewer tokens, and less private material. The current architecture is
**local + existing cloud**: the HPSI layer indexes and selects the minimum
relevant context on the user's computer, inside the agent's workflow, and an
already-available cloud model or endpoint performs the heavy inference.
HPSI does **not** build, operate, or promise its own cloud. This integration
is the direction being built and measured; it is not claimed as finished.

> **Status:** alpha / research preview, `PASS_WITH_RESTRICTIONS` for the
> scoped public v1 line. This is not a final release PASS:
> `release_ready=false`, there is no final GO, and final performance numbers
> wait for a clean, reproducible end-to-end round. In the current release
> gate, `dense_bytes_materialized` is **not measured**, so no claim is made
> from it.

## The idea

Sending an entire repository, document set, or conversation history to a
model on every turn is slow, expensive, and exposes more private material
than the task needs. HPSI moves the preparation work to the local machine:

1. **Index locally.** Files and project context stay on the user's computer.
2. **Retrieve only what matters.** A query returns focused excerpts instead
   of whole files or the whole history.
3. **Redact before sending.** Secrets are removed locally before any excerpt
   is forwarded.
4. **Reuse exact prefixes.** Repeated prompt prefixes can be recognized and
   reused instead of being rebuilt and resent blindly.
5. **Route by difficulty.** Simple work can stay on a small/local path;
   complex work can go to a stronger existing cloud model.
6. **Verify freshness.** Edited or deleted source material must not be
   served as if it were still current.

The cloud side is an existing provider, endpoint, or model chosen by the
user. HPSI is the local context, privacy, routing, and measurement layer in
front of it — not a hosted inference network.

```text
Your computer (local)                         Existing cloud
┌──────────────────────────────┐             ┌────────────────────┐
│ files + index + secrets      │  minimum    │ model chosen by    │
│        │                     │  redacted   │ the user           │
│        ▼                     │  excerpt    │                    │
│ select relevant excerpts ────┼────────────►│ heavy inference    │
│ redact secrets               │             └─────────┬──────────┘
│ reuse exact prefixes         │◄──────────────────────┘
│ route simple vs. complex     │        answer
└──────────────────────────────┘
```

**Example.** You ask: “Where is the retry limit defined?” Instead of sending
the whole repository, the local layer finds the few relevant excerpts,
removes any secret that appears in them, and sends only that small package to
the cloud model. On the next question, unchanged prompt beginnings can be
reused, and edited files are checked again so old text is not served as
current. A trivial question may stay on the small/local path; a difficult or
risky one can be routed to the stronger cloud model.

## What it optimizes

### Speed

Less irrelevant context means fewer input tokens for the model to process and
fewer turns spent searching. Exact-prefix reuse avoids repeating identical
prompt beginnings, and difficulty routing avoids sending trivial work to the
heaviest model. Speed is measured end to end — local retrieval, network
round trips, model time, and output — never from one component alone.

### Tokens and cost

The target is a smaller, relevant prompt: focused excerpts, deduplication,
bounded payloads, and reuse of exact prefixes. Token savings only count when
answer quality and evidence recall are measured on the same tasks; a cheaper
prompt that loses the answer is a failure, not a win.

### Memory

The local side is designed to stay light: a persistent local index, bounded
caches, and focused excerpts instead of loading whole corpora into memory or
into the prompt. Heavy model weights stay where they already run — locally
only if the user chooses a local model, otherwise on the existing cloud
endpoint. HPSI does not claim that very large models run on any computer.

### Privacy

Files, tool execution, and secrets stay local by default. Only the minimum
excerpt needed for the task is sent, after local secret redaction. The public
proxy forwards only the authentication headers required by the configured
upstream and does not log, echo, or persist their values. Users should still
choose cloud providers whose retention and data policies they accept; HPSI
reduces exposure, it does not make an untrusted endpoint trustworthy.

## Public components in this repository

| Path | What it is |
|---|---|
| [`v1/hpsi_cli.py`](v1/hpsi_cli.py) | Public local CLI: incremental FTS5 index (`.gitignore`-aware, external symlinks blocked, bounded file size, freshness-checked candidates), focused query, redaction, and proxy to a configured upstream. Standard library only. |
| [`prefix-router/`](prefix-router/) | Public exact-prefix cache and deterministic difficulty router, with tests and a pre-registered benchmark. |
| [`serverless/`](serverless/) | Example adapter template for an existing serverless endpoint owned by the user. It creates no paid resource and is not a hosted HPSI service. |
| [`hpsi/`](hpsi/) | Earlier public container/runtime research code, kept for reproducibility. |
| [`benchmarks/`](benchmarks/), [`evidence/`](evidence/) | Measurement scripts and recorded evidence. Numbers are scoped to their artifacts. |
| [`docs/`](docs/), [`specs/`](specs/) | Design notes, decisions, threat model, and specifications. |

Internal implementation details that are not part of this public repository
are not documented here.

## Quick start

Requires Python 3.10 or newer. The public v1 CLI uses only the standard
library:

```bash
git clone https://github.com/LU9DI/.hpsi.git
cd .hpsi

python3 v1/hpsi_cli.py index <repo>
python3 v1/hpsi_cli.py query <repo> "<query>"
python3 v1/hpsi_cli.py redact "<text>"
python3 v1/hpsi_cli.py proxy --upstream <url>
```

The optional package install remains available for the public container/CLI
research code:

```bash
pip install .            # core + `hpsi` CLI
pip install '.[codec]'   # + NumPy codec/benchmarks
python3 -m unittest discover -s tests
```

Run the public prefix/router tests and benchmark with:

```bash
cd prefix-router
python3 -m unittest discover -s tests -v
python3 benchmark.py
```

## Measured so far — with limits

Only scoped, recorded numbers belong here:

- **Exact-prefix reuse:** the current reproducible packaged-corpus run of
  the public pre-registered 10-turn benchmark in
  [`prefix-router/`](prefix-router/) reused **82.2%** of approximate prompt
  tokens (`chars/4`, 10,112 / 12,295 including the cold first turn); warm
  turns reached 89.1%, with zero stale hits after the edit phase. Earlier
  runs on an external corpus recorded 83.6% cold / 89.8% warm
  (17,664 / 21,123); that corpus is not the packaged one, so 82.2% is the
  current headline and 83.6% is kept only as the historical record in
  [`prefix-router/README.md`](prefix-router/README.md). This is prefix
  reuse, **not** a claim of 82.2% total cost savings or model KV-cache
  savings.
- **Public v1 A/B restriction:** a recorded comparison reduced input tokens
  and estimated cost sharply, but first-step recall fell and expansions were
  needed before recall recovered. That trade-off is why the status remains
  `PASS_WITH_RESTRICTIONS`; see [`SECURITY.md`](SECURITY.md).
- **Evidence manifest:** [`v1/evidence_manifest.json`](v1/evidence_manifest.json)
  separates measured results from synthetic/modeled ones and lists open
  items. Extrapolation is explicitly not allowed.

Not claimed: final end-to-end speed, final token/cost savings, quality
equivalence across models, 100B+ or trillion-parameter operation, or running
heavy models on any PC. Those require clean measurements at the stated scale.

## Direction change: compression research is closed as the main route

Earlier HPSI work explored computing directly on compressed model weights.
That research remains in this repository for reproducibility, but it is no
longer the main architecture and no final compression/quality GO was
declared. The current route is local context selection, exact-prefix reuse,
difficulty routing, redaction, and measurement in front of existing local or
cloud models.

## Measurement rules

- Same model, configuration, tasks, and evidence rules for A/B comparisons.
- Quality, recall, turns, input/cache/output tokens, cost, local time, model
  time, memory, and index size are reported together.
- Stale-context and secret-canary checks must pass before a result counts.
- Synthetic, modeled, and projected numbers are labeled as such.
- A benchmark result is not a release PASS, and a scoped PASS is not a
  general guarantee.

## Historical research status

The earlier compression research is alpha / research preview — not a release.
Gate G0 is approved within its stated scope only; that is not a general GO,
and no partial GO is final. Synthetic fixtures are code tests only and are
never G0 evidence. Per the decision record in
`docs/decisions/2026-12-16-pr121-decisions.md`: R-2 is closed, OD-01 is
ratified, and G9 is reopened; G9 is not approved or executed, there is no
final GO, and that record states CI not green because the Workflows
permission was missing at the time.

## 12. Security, authorship, and licensing

See [`SECURITY.md`](SECURITY.md) for the scoped status, known restrictions,
and vulnerability reporting, and [`docs/threat-model.md`](docs/threat-model.md)
for the security model. No external security audit has been performed.

HPSI is developed anonymously. No author, owner, legal name, or company
registration is stated publicly here. This project's own code is
dual-licensed under the restrictive public terms in [`LICENSE`](LICENSE)
plus a separate paid commercial license; the final public license text is
pending legal validation. Third-party models, datasets, and dependencies
remain under their own licenses. External code contributions are closed; bug
reports and ideas are welcome under [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

**HPSI — keep context local, send less, measure everything.**
