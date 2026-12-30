# HPSI E2E all together (29/12/2026)

Zero local cost, no new GPU/Kaggle run. Deterministic combination
of measured numbers: multi-turn context + fixed speculative K=5 RTT
Kaggle Qwen3-8B Q4_K_M (observed empirical equivalence, never a bit-for-bit
guarantee). Declared modeled total time (declared prefill 2000 tok/s).

## Separate yardsticks (audit correction, 29/12/2026)

The percentages below **are not comparable with each other**: each one
holds only on its own yardstick, with its own `evidence_class`. No
measured number was changed in this correction.
`extrapolation.allowed=false` for all of them: mixing yardsticks or
projecting to other repos/tasks/inputs without a new measurement is
forbidden. Manifest: `benchmarks/dnm-e2e/evidence_manifest.json`
(`reguas_separadas`, `extrapolation.allowed=false`).

| Yardstick (`id`) | Baseline | Number | `evidence_class` |
|---|---|---|---|
| `grep_dedup_multiturno` | `grep -w -C3` + ±40-line window, exact dedup of an already-served range; 40-task session, accumulated tokens | HPSI 165,084 → 26,737 tokens (**−83.8%**), recall 100% vs 88.4%; Aurix 361,094 → 48,955 (**−86.4%**), recall 100% vs 75.5% | `measured_local_multiturn_session` |
| `arquivo_inteiro_contexto_colado_e2e` | whole pasted large file/context (3 aggregated prompts code+repetitive+prose) vs structured state+exact excerpt; declared modeled time | input 21,731 → 88 tokens (**−99.6%**); output 288 → 216 (−25%, code diff) | `modeled_combination_of_measured_inputs` |
| `arquivo_inteiro_pacote_fixo_ab_cli_rodada2` | fixed package (README + docs/*.md + hpsi/memory/*.py) charged in full per task vs 1 CLI query (+counted expansion); 3 paired tasks, chars | total 1,270,926 → 22,128 chars (**−98.26%**), post-expansion recall 100%, gate PASS | `measured_local_paired_ab_cli` |

Correct reading: the conservative yardstick against an agent that
already uses grep+dedup is **−83.8%** (`grep_dedup_multiturno`,
measured). The **−99.6%** only exists against whole pasted context in
the modeled E2E aggregate (`arquivo_inteiro_contexto_colado_e2e`) — it
is not a reduction vs grep.
The **−98.26%** of the CLI A/B round 2 is against the fixed package
charged in full per task (`arquivo_inteiro_pacote_fixo_ab_cli_rodada2`,
detail in `docs/ab-cli-contexto-rodada2-2026-12-29.md`).

## E2E aggregate (yardstick `arquivo_inteiro_contexto_colado_e2e`,
`evidence_class=modeled_combination_of_measured_inputs`)

Gate pre-registered in the script before running. Isolated delta next
to the combined one, same prompt/RTT (code+repetitive+prose, RTT 0/20/50).

Total-time aggregate: RTT0 baseline 18.38s, context only 5.68s,
speculative only 19.54s (+6.3%, fixed loses without RTT), combined 6.55s.
RTT20: 23.17 / 9.27 / 21.60 / 8.10s. RTT50: 32.44 / 16.22 /
27.26 / 12.34s (combined 2.63× vs baseline).
Input 21,731 → 88 tokens; output 288 → 216 (-25%, code diff).

Verdict: PASS_E2E_COMBINADO. Private commit: e9fe0fe01a1d555a88144e41869344aa719b9470
(LU9DI/hpsi-core-private). dirty:true declared (new harness).
