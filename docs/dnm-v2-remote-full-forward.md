# DNM v2 — Remote Full-Forward + Exact Speculative Decoding (2026-12-27)

Narrow central HPSI hypothesis after DNM v1 (PR #208/#209) and a real transport test:
**transport token proposals to resident intelligence, not weights per token.**

## Evidence that motivated the pruning
- Remote in batches: PASS_TRIAGEM (real transport, 2 processes, loopback).
- Fetching weights per token: definitive KILL on the critical path (~4,19 MB/token vs ~8,2 KB/token running remotely).
- Speculative: promising signal, but the earlier number (99,8 tok/s, RTT 50 ms) assumed acceptance without the full E[N] mathematics; see correction below.

## Conceptually frozen architecture (3 planes + controller)
1. **Local — Thin Draft & Fallback:** tokenization, compact draft, local RAG, state/rollback, degraded offline fallback.
2. **Remote — Resident MoE Verify:** target model resident on GPU, full forward per burst, speculative verification, 1 RTT per round, no weight fetch.
3. **Cold — Cold Shards:** immutable storage, hash/manifests, provisioning, migration/recovery, asynchronous replication. Off the critical path.
- **Controller:** RTT/jitter, acceptance rate, queue, adaptive K, cost per million accepted tokens.
- Data plane ≠ control plane. WAN prefetch and multi-cloud per token: discarded on the critical path; multi-cloud remains for asynchronous distribution/redundancy. Compression: optimization of remote VRAM density and of the draft, not a prerequisite.

## Exact speculative (not approximate)
Accept proposal x~q with prob. min(1, p(x)/q(x)); on rejection sample from the residual r(x) ∝ max(0, p(x)−q(x)).
Sending only token IDs + scalar probabilities does NOT reproduce the distribution in general: sufficient information about p and q is needed (or the draft reproduced on the server). Top-k truncation without correction = biased approximation; it cannot be sold as exact.

## Mathematics
E[N] = Σ_{i=0..K} α^i = (1−α^{K+1})/(1−α), α = Σ min(p,q). R = E[N]/T_ciclo.
With RTT 50 ms and 1 token/cycle: ceiling 20 tok/s. 99,8 tok/s would require ~5 tokens/RTT without compute — it does not hold with α≈0,72 (E[N]≈3,3 at K=8).

## Isolated test 2026-12-27 (declared simulation, no real model/GPU/cloud)
Vocab 512, draft = perturbed target, declared remote compute 15 ms + 1,5 ms/token, local draft 2 ms/token. 7 controls:
1. **Latency:** cycle K=8 RTT50 p50 93 ms; jitter 40–120 ms p50 123 ms, p95 159 ms.
2. **Concurrency throughput:** GPU saturates at ~4 sessions under the assumptions (ρ=0,88); aggregate ceiling ~124 tok/s per simulated GPU, queue explodes beyond that.
3. **Acceptance:** theoretical α 0,7154, measured 0,7146 (60 thousand samples).
4. **Statistical equivalence:** TV(exact, p)=0,027 (sampling noise); TV(truncated top-10, p)=0,236 — truncation truly biases. PASS for the exact mechanism, KILL for the truncated approximation as "exact".
5. **Cost:** declared GPU US$1,50/h → US$3,37/1M tokens in the saturated aggregate; US$11,77/1M in a single session K=8 RTT50. Assumption, not a real price.
6. **Session vs aggregate:** single session K=8 RTT50 = 35,4 tok/s (not 99,8); K=4 = 36,0; K=16 = 29,1 (larger K does not pay off with α=0,72). Aggregate only rises with concurrency until saturation.
7. **Jitter/loss:** jitter 40–120 ms → 27,1 tok/s (K=8); +2% loss with retransmission → 27,0 tok/s, cycle p95 ~160 ms. Degrades, does not collapse.

## Verdict
- PASS_TRIAGEM: exact speculative preserves the distribution; 1 RTT/round architecture is coherent.
- CORRECTION: realistic tok/s per session under the assumptions is ~27–36, not ~100. Gain vs 1 token/RTT (20 tok/s ceiling) exists, but it is ~1,4–1,8×, not 5×.
- KILL: fetching weights per token; truncation sold as exact; K=16 with low α.
- Next real gate (not simulated): small real draft+target, α measured on real prompts, full remote forward, p95 under jitter, real cost. Without that, no commercial claim.

## Update 28/12/2026 — final verdicts and product

- Real measured alpha (Pythia 410m -> 1.4b): **0,722**; distilled draft
  adapter: **0,684** (KILL); Kaggle GPU: EAGLE **0,350** and Full-FT
  **0,678** against baseline **0,746** (both KILL, short training due to
  deadline). The 99 tok/s target remains dead until contrary measurement.
- Realistic operating profile: **35-49 tok/s** at RTT ~50 ms.
- Product implemented in `hpsi/memory/dnm_remote.py`: server with
  resident target model, full forward per burst, client with
  local draft and **exact** speculative via Gumbel with shared seed
  (emitted distribution = target, without truncating and without
  sending distributions over the wire; acceptance ~96% of the theoretical optimum).
  Telemetry: empirical alpha, RTT p50/p95, tok/s, bytes.
  Fail-closed: protocol/model_id handshake; a remote error never
  becomes a token.
