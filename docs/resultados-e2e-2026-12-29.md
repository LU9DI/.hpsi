# HPSI E2E tudo junto (29/12/2026)

Custo zero local, sem nova corrida GPU/Kaggle. Combinação determinística
de números medidos: contexto multi-turno + especulativo fixo K=5 RTT
Kaggle Qwen3-8B Q4_K_M (equivalência empírica observada, nunca garantia
bit a bit). Tempo total modelado declarado (prefill 2000 tok/s declarado).

## Réguas separadas (correção de auditoria, 29/12/2026)

Os percentuais abaixo **não são comparáveis entre si**: cada um vale só
na sua régua, com sua `evidence_class`. Nenhum número medido foi alterado
nesta correção. `extrapolation.allowed=false` para todas: proibido
misturar réguas ou projetar para outros repos/tarefas/entradas sem nova
medição. Manifesto: `benchmarks/dnm-e2e/evidence_manifest.json`
(`reguas_separadas`, `extrapolation.allowed=false`).

| Régua (`id`) | Baseline | Número | `evidence_class` |
|---|---|---|---|
| `grep_dedup_multiturno` | `grep -w -C3` + janela ±40 linhas, dedup exato de intervalo já servido; sessão de 40 tarefas, tokens acumulados | HPSI 165.084 → 26.737 tokens (**−83,8%**), recall 100% vs 88,4%; Aurix 361.094 → 48.955 (**−86,4%**), recall 100% vs 75,5% | `measured_local_multiturn_session` |
| `arquivo_inteiro_contexto_colado_e2e` | arquivo/contexto grande colado inteiro (3 prompts agregados código+repetitivo+prosa) vs estado estruturado+trecho exato; tempo modelado declarado | entrada 21.731 → 88 tokens (**−99,6%**); saída 288 → 216 (−25%, diff código) | `modeled_combination_of_measured_inputs` |
| `arquivo_inteiro_pacote_fixo_ab_cli_rodada2` | pacote fixo (README + docs/*.md + hpsi/memory/*.py) cobrado integral por tarefa vs 1 query da CLI (+expansão contada); 3 tarefas pareadas, chars | total 1.270.926 → 22.128 chars (**−98,26%**), recall pós-expansão 100%, gate PASS | `measured_local_paired_ab_cli` |

Leitura correta: a régua conservadora contra um agente que já usa
grep+dedup é **−83,8%** (`grep_dedup_multiturno`, medida). O **−99,6%**
só existe contra contexto colado inteiro no agregado E2E modelado
(`arquivo_inteiro_contexto_colado_e2e`) — não é redução vs grep.
O **−98,26%** do A/B CLI rodada 2 é contra o pacote fixo cobrado
integral por tarefa (`arquivo_inteiro_pacote_fixo_ab_cli_rodada2`,
detalhe em `docs/ab-cli-contexto-rodada2-2026-12-29.md`).

## Agregado E2E (régua `arquivo_inteiro_contexto_colado_e2e`,
`evidence_class=modeled_combination_of_measured_inputs`)

Gate pré-registrado no script antes de rodar. Delta isolado ao lado
do combinado, mesmo prompt/RTT (codigo+repetitivo+prosa, RTT 0/20/50).

Agregado tempo total: RTT0 baseline 18,38s, só contexto 5,68s,
só especulativo 19,54s (+6,3%, fixo perde sem RTT), combinado 6,55s.
RTT20: 23,17 / 9,27 / 21,60 / 8,10s. RTT50: 32,44 / 16,22 /
27,26 / 12,34s (combinado 2,63× vs baseline).
Entrada 21.731 → 88 tokens; saída 288 → 216 (-25%, diff código).

Veredito: PASS_E2E_COMBINADO. Commit privado: e9fe0fe01a1d555a88144e41869344aa719b9470
(LU9DI/hpsi-core-private). dirty:true declarado (harness novo).
