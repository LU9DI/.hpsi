# HPSI DNM — Distributed Neural Memory (Portuguese: Memória Neural Distribuída)

> Idea recorded on 27/12/2026. Explanatory document: it explains the idea, what it
> solves, what it does **not** solve, how to optimize it, and how to test it without illusion.

## 1. The idea in one sentence

Keep on the user's computer only the **operational summary + index + cache of what
is used all the time**, and store the rest (rare experts, long-term
knowledge, compressed blocks) **distributed across clouds**, retrieved on demand with
prefetch. Local storage becomes 20–30× (or more) smaller; the total does not disappear, it moves.

Analogy: a giant library. You do not carry the whole library in your backpack;
you carry the catalog, a summary of each shelf, and the books you use every day. When you
need a rare book, you ask for it and it arrives. If the request takes long, you wait —
that is the central bottleneck of the idea.

## 2. What it solves and what it does not solve (honesty)

| Goal | Does DNM solve it? |
|---|---|
| **Local** memory/VRAM 20–30× smaller | Yes, if the cache hits and the network delivers |
| **Total** memory (local + cloud) 20–30× smaller with no loss | **No.** Splitting across clouds spreads information out, it does not erase it |
| Weight compression 20–30× with loss ≤5% | **Not proven by anyone** (0,53–0,80 bpw); practical PTQ ceiling ~4–8× |
| Running a giant MoE model on an ordinary PC | Yes, if tok/s works out (latency is the judge) |
| Working 100% offline | No; only partial fallback with essential local experts |

Permanent project rule: **compression metrics (weights/disk) are separate
from active VRAM metrics (MoE/streaming)**. DNM is a local VRAM/memory gain,
not miraculous compression.

## 3. Architecture in 4 tiers

### Tier 1 — Local (low latency)
- Small draft model (fast draft, speculative decoding).
- RAG/semantic index and session memory.
- L1 cache of popular experts.
- Router/scheduler: decides what stays, what is fetched, what is anticipated.
- Essential experts for partial offline fallback.

### Tier 2 — Edge / Cloud GPU (hot experts)
- Frequent experts **resident on a remote GPU**, executed there.
- Batching of requests from multiple sessions that use the same expert.
- Predictive prefetch and L2 cache shared across sessions.

### Tier 3 — Cloud storage (cold experts)
- Infrequently used experts, content-addressed compressed blocks (hash).
- Checkpoints, versions, replication, and recovery.
- L3 cache: compressed storage distributed across providers.

### Tier 4 — Recovery/resilience
- Local fallback, failover across providers, integrity verification
  (hash-chain `prev_sha256`, per-block checksums).

## 4. Central piece: Expert Residency Manager

Without it, DNM becomes "slow download". It learns continuously:
- which experts are most used and which appear together;
- which to preload, which to keep on GPU, which to unload;
- where each expert should reside to minimize cost + latency.

## 5. Optimizations (what to do and what to avoid)

1. **Never fetch an expert from the cloud on every token.** Generation is sequential
   (each token depends on the previous one); a remote call per token/layer destroys tok/s.
   Hot experts stay resident on the remote GPU; the sequence executes there.
2. **The right batching:** batch requests from **multiple sessions** on the same expert,
   rather than waiting for 8–16 future tokens from a single sequence (they depend on each other).
   Local speculative decoding (draft proposes, cloud validates in batch) is the way.
3. **Three caches:** L1 local, L2 remote GPU, L3 compressed storage.
4. **Prefetch with confidence:** only anticipate when probability × benefit
   justifies the cost; a prediction error never blocks inference.
   (Our own evidence: linear L-2→L predictor on OLMoE gave recall@8 73,75% at
   layer 8 and 66,09% at layer 4 — a real signal, layer-dependent.)
5. **Smart multi-cloud:** replicas of the hot ones, distribution of the cold ones,
   routing by latency/cost/availability. Do not slice each expert across
   providers without a criterion.
6. **Execution-oriented compression:** INT8/INT4, low-rank, codebooks, and
   residuals where worthwhile; extreme compression in the cloud is a weak link (memory there is
   cheap; RTT and quality loss are expensive). Local summary + maximum compression
   accumulate error and erase exact detail.
7. **Hierarchical summary:** global summary → summaries per domain → original
   blocks. A summary is an **index**, never a substitute for knowledge/weights.
8. **Measure cost/token and privacy** from the start; without that, the product breaks
   even if the technique works.

## 6. Two kinds of "memory" that must not be confused

- **Knowledge/context:** can be summarized, indexed, and retrieved (RAG).
- **Model weights:** cannot be replaced by a summary without changing the
  network's behavior; they must be loaded or executed in compressed
  representation. In MoE, remote rare experts are plausible; in a dense network,
  fetching weights per layer from the cloud creates prohibitive latency.

## 7. Build order in HPSI

1. Memory Runtime (integrity, cache, streaming, recovery) — in progress.
2. Expert Residency Manager.
3. Distributed Expert Runtime (efficient remote execution).
4. Predictive Scheduler (batching + prefetch).
5. Compression Engine (adaptive, optional plugin, off the critical path).
6. Multi-cloud Resilience (replication, failover, fallback).
7. KV Memory Engine (independent context).

Before any experiment: memory contracts, distribution model, bandwidth
budget, and recovery policy.

## 8. How to test (without illusion)

Isolated latency/tok/s test, zero cost, off the critical path:
- Simulate network RTT (e.g.: 20/50/100 ms) and limited bandwidth over remotely
  served experts (loopback with injected delay), measuring effective tok/s
  with and without prefetch, with and without batching/speculative.
- Criterion: if tok/s at realistic RTT falls below practical use, the idea goes back
  to design (more local cache / more remote execution), without scaling.
- Quality (loss ≤5%) is only measured with a real model and PPL; latency first,
  because it is the bottleneck that kills or saves the architecture.

## 9. Recorded external consensus (27/12/2026)

GPT and Gemini, consulted with the idea described in explanatory terms, converged:
hybrid is viable, the bottleneck is network latency, local drafts/retrieves/caches and
cloud validates/processes experts in batch, moderate compression (4–8 bits) in the cloud.

## 10. Components that make sense (and how they fit together)

### 10.1 DNM Fabric — transport/addressing fabric
A single layer that hides *where* each block/expert is (L1 local, L2 remote GPU,
L3 multi-cloud storage). Minimum contract:
- Content addressing: `block_id = sha256(conteúdo)`, manifest with
  `prev_sha256` (hash-chain) and metadata (size, codec, replicas, cost).
- Operations: `resolve(block_id) -> réplicas ordenadas por latência/custo`,
  `fetch(block_id, deadline)`, `pin/unpin`, `prefetch(block_ids, confiança)`.
- Fail-closed: mismatched hash = block refused, try the next replica;
  no valid replica = explicit error, never invented data.
- Transport-agnostic (HTTP/2, QUIC, S3-compatible object): the Fabric decides
  the route, it does not tie you to a provider.

### 10.2 Predictive scheduler
- Inputs: current MoE routing, L-2 hidden state, access history,
  remaining bandwidth/latency budget for the token.
- Outputs: prefetch list with probabilities, cross-session batching decision,
  and choice of where to execute (local, remote GPU, draft+validation).
- Rule: prefetch only if `P(uso) × latência_evitada > custo_banda + custo_cache`;
  a wrong prediction never blocks inference.
- Our own evidence: linear L-2→L predictor recall@8 73,75% (layer 8) /
  66,09% (layer 4) on OLMoE — the scheduler is born with a real signal, not a guess.

### 10.3 Three-tier cache with a learned policy
- L1 local (RAM/VRAM): hot experts + session KV; hard budget in
  bytes, LRU eviction weighted by refetch cost.
- L2 remote GPU: frequent experts resident, shared across sessions.
- L3 compressed storage: cold experts, replicas, and recovery.
- Expert Residency Manager promotes/demotes across tiers by frequency,
  co-occurrence, and measured cost — not by a fixed rule.

### 10.4 Speculative prefetch
- Anticipate layer L experts from L-2 while L-1 computes
  (I/O × compute overlap).
- Limited, cancelable window: a prefetch that misses the deadline is discarded,
  it does not become a queue that delays the critical path.
- Acceptance metric: predictor recall@k and fraction of stalls avoided;
  with no measured gain, prefetch turns off (fail-safe).

### 10.5 Explicit budget per token/session
- Separate, additive budgets: resident local bytes, bytes fetched
  per token, maximum tolerated RTT, monetary cost per token.
- Admission control: if the budget blows, degrade in a declared way
  (local draft, substitute expert, queue) — never blow memory silently.
- The budget is what turns "20–30× less local memory" into an
  auditable number: measured local resident ÷ total model.

### 10.6 Mandatory telemetry
- p50/p95/p99 latency per token and per fetch; effective tok/s.
- Bytes/token fetched, L1/L2/L3 hit-rate, prefetch recall, network stalls.
- Cost/token and privacy: what left the machine, to where, how much it cost.
- Without telemetry, no gain claim is accepted (project rule:
  green CI and a measured number before merge/claim).

### 10.7 What stays out (does not make sense now)
- Slicing each expert across providers without a criterion (latency/cost explode).
- Extreme compression in the cloud as a goal (memory there is cheap; RTT is expensive).
- Remote call per token/layer in a dense network (prohibitive latency).
- Summary replacing original weights/knowledge (a summary is an index).

## 11. Execution map P0–P4 (in order, no skipping stages)

| Phase | Deliverable | Measured exit criterion |
|---|---|---|
| **P0 — Contracts** | Fabric (hash addressing, `prev_sha256` manifest, `resolve/fetch/pin/prefetch`), per-token budget, minimum telemetry | Contract tested fail-closed; no gain claim |
| **P1 — Local residency** | Expert Residency Manager + L1 cache under a hard budget, eviction by refetch cost | Resident ≤ budget always; hit-rate and bytes/token measured |
| **P2 — Scheduler/prefetch** | L-2→L predictor, cancelable prefetch with deadline, cross-session batching | recall@k and stalls avoided measured; with no gain, it turns off |
| **P3 — Remote in batch** | Hot experts resident on remote GPU, local draft + batch validation (speculative), shared L2 | tok/s at realistic RTT ≥ practical use; cost/token measured |
| **P4 — Multi-cloud/KV** | Distributed cold L3, failover, independent KV Memory Engine, partial offline fallback | Failover without corruption (hash-chain), KV under its own budget |

Rule: a phase only advances with the previous one's criterion measured. A KILL in any phase
goes back to design, it does not scale.

## 12. Security, cost, and KV (not optional)

- **Security/privacy:** blocks addressed by hash and verified before
  use; encryption in transit and at rest; a tampered replica is refused
  (fail-closed). Declare what leaves the machine: prompts/embeddings that go to the
  cloud are user data — minimization, zero retention when possible, and
  local-only mode for sensitive content.
- **Cost:** cost/token = bandwidth + remote GPU + storage, measured per session and
  limited by budget; a wrong prefetch costs bandwidth and goes on the bill.
  Without a known cost/token, there is no product, only a demonstration.
- **KV cache:** context memory is separate from weights: its own budget,
  3–4 bit KV quantization (KIVI/TurboQuant line), and prefix caching only with
  quality measurement; summarized KV loses exact detail — declare the loss.
- **Fabric as the boundary:** all remote access goes through the Fabric (route,
  deadline, verification, telemetry); no component fetches a block outside it.
