# Results 29/12/2026 — DNM self-verification + RTT + local context

Public aggregate manifest. Fine-grained recipe, calibration, and raw logs
stay in the private repository, per the exposure rule.

## Self-verification (Qwen3-8B Q4_K_M, 1× T4 Kaggle, no real RTT)

- Fixed K=5: empirical equivalence observed vs K0 on the
  code and repetitive prompts (identical ids, no stop emitted).
  It is not a bit-for-bit guarantee: batched KV numerical history can
  flip argmax on a close tie.
- Adaptive and adaptativo_solo: diverged at code@53
  (margins 0,0269 / 0,106), discarded as exact modes.
  Adaptive remains only as a speed ceiling labeled non-exact.

## Injected RTT 0/20/50 ms (sleep, labeled projection)

Aggregate tok/s per burst, code+repetitive ×96:

| RTT | K0 | Fixed K=5 | Adaptive (non-exact) |
|---|---:|---:|---:|
| 0 ms | 38,33 | 33,22 | 47,12 |
| 20 ms | 23,41 | 26,83 | 31,43 |
| 50 ms | 13,35 | 17,57 | 18,75 |

Verdict: `PASS_RTT50_FIXO_SE_PAGA_POR_RAJADA`. At RTT 0, fixed
loses to K0; above RTT 0, amortizing the round trip pays off.

Reproducible one-command runner: `benchmarks/dnm-runner/`.

## Local context/token layer (frozen)

- Yardstick `grep_dedup_multiturno`
  (`evidence_class=measured_local_multiturn_session`,
  `extrapolation.allowed=false`): multi-turn reduction against grep with
  its own dedup: 83,8% (HPSI repo, 165.084 → 26.737 tokens) / 86,4%
  (Aurix repo, 361.094 → 48.955), exact recall 100% vs 88,4%/75,5%.
  Do not confuse it with `arquivo_inteiro_contexto_colado_e2e` (−99,6%,
  input 21.731 → 88, modeled) nor with
  `arquivo_inteiro_pacote_fixo_ab_cli_rodada2` (−98,26% chars, CLI A/B
  round 2 PASS, recall 100%; `docs/ab-cli-contexto-rodada2-2026-12-29.md`).
  Table of the three yardsticks: `docs/resultados-e2e-2026-12-29.md`.
- Lexical discovery: HPSI 100%, Aurix 85% (92% target not reached).
- PT→EN weak (5–10%); graph/PageRank dead due to zero gain.
- Persistent effective memory with invalidation by source hash.
