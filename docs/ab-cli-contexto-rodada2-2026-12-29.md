# A/B real CLI de contexto HPSI — rodada 2 (29/12/2026, custo zero local)

## Régua (não misturar)

- Régua: `arquivo_inteiro_pacote_fixo_ab_cli_rodada2`
- `evidence_class`: `measured_local_paired_ab_cli`
- `extrapolation.allowed=false`: a magnitude depende do tamanho do
  pacote baseline escolhido (n=3 tarefas, 1 repo, 1 commit); não
  projetar para outros repos/tarefas sem nova medição.
- Esta régua **não** é `grep_dedup_multiturno` (−83,8% HPSI / −86,4%
  Aurix, sessão multi-turno vs grep+dedup, recall 100% vs 88,4%/75,5%,
  `evidence_class=measured_local_multiturn_session`) nem
  `arquivo_inteiro_contexto_colado_e2e` (entrada 21.731 → 88 tokens,
  −99,6%, agregado E2E modelado,
  `evidence_class=modeled_combination_of_measured_inputs`).
  Tabela completa das três réguas: `docs/resultados-e2e-2026-12-29.md`
  e `benchmarks/dnm-e2e/evidence_manifest.json` (`reguas_separadas`).

## Desenho pareado (mesmas 3 perguntas nos dois lados)

- Alvo: clone local público `LU9DI/.hpsi`, branch `main`, commit
  `fbb676e7742abc56da12aac4c730599fca0b518b`; trabalho numa cópia sem
  `.git`, nada alterado no clone. CLI de contexto (repo privado) rodada
  sem modificação; só números/paths/assinaturas do repo público aqui.
- Baseline (régua acima): pacote fixo grande, idêntico nas 3 tarefas e
  cobrado integral por tarefa — `README.md + docs/*.md` (topo) +
  `hpsi/memory/*.py` (42 arquivos) = 423.642 chars
  (~105.910 tokens chars/4). Sensibilidades: só-docs 197.738 chars;
  pacote amortizado 1× pelas 3 tarefas.
- CLI: 1 `query --top-k 5` por tarefa; contexto entregue = query +
  stdout JSON. Expansão pré-declarada (ler trecho nomeado) só se o
  recall CLI < 100%, com chars contados.
- T1 código/wiring/linha exata; T2 conceitual (DNM remote, 6 itens);
  T3 default/assinatura de `generate_default` (6 itens).
- Recall: checklist regex mecânica sobre o contexto entregue.
  Tokens aprox: chars/4 e palavras+pontuação, iguais nos dois lados;
  chars é a métrica do gate.
- Gate pré-registrado: CLI economiza > 0 chars em T1 e T3 (expansão
  contada) sem recall pós-expansão menor que o baseline.

## Resultado — gate PASS (régua `arquivo_inteiro_pacote_fixo_ab_cli_rodada2`)

| Tarefa | Baseline chars / recall | CLI+exp. chars / recall | Economia |
|---|---|---|---|
| T1 wiring/linha | 423.642 / 100% | 7.534 / 100% (sem expansão) | 98,22% |
| T2 conceitual | 423.642 / 100% | 9.376 / 100% (CLI 6.595, recall 83,3%; expansão +2.781 chars) | 97,79% |
| T3 defaults | 423.642 / 100% | 5.218 / 100% (sem expansão) | 98,77% |

- Total 3 tarefas: baseline 1.270.926 chars vs CLI+expansão 22.128
  chars = **98,26%** de economia nesta régua; amortizando o pacote 1×
  (423.642), 94,78%.
- Tokens aprox (chars/4): baseline 105.910/tarefa; CLI+expansão
  T1 1.884, T2 2.344, T3 1.304.
- Index: 1.133 arquivos / 7.660 símbolos em 2,02 s; cache 2.111.052
  bytes. Query: 2,86–3,16 s cada (custo de tempo, não de contexto).
- T2 é o limite real: a CLI indexa só símbolos `*.py`; faltou o item
  "prompt lookup padrão zero treino" (docstring do módulo); uma
  expansão barata (header, linhas 1–55) fechou 100%.

## Limitações

- n=3 tarefas, 1 repo, 1 commit; `extrapolation.allowed=false`.
- Checklist substring mede presença da evidência no contexto, não
  qualidade da síntese final da resposta.
