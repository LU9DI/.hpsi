# HPSI — predição selada para corrida curta Kaggle (29/12/2026)

**Não disparar sem cota reconfirmada no menu do Kaggle pelo
usuário/navegador** (cota divergente: 571 min confirmados em 28/12 vs
22:46/30h exibidos em 29/12). Zero Kaggle gasto nesta preparação.
Selo: `predicao_manifesto.json` + `SELO.txt` (SHA256 do conteúdo
canônico + timestamp). Depois de selar, mudar qualquer número/gate
invalida o selo — corrida nova exige predição nova.

## Hipótese

Combinar contexto mínimo local (estado estruturado, não o arquivo
colado) com Prompt Lookup fixo K=5 verificado por argmax nosso vence
o baseline (K0 + contexto grande) em tempo total em todo RTT
injetado, e o especulativo isolado só se paga com RTT ≥20 ms — em
RTT 0 ele perde (predição negativa registrada). Equivalência de ids
fixo×K0 é empírica observada nestes prompts/backend, nunca garantia
bit a bit.

## Réguas — separadas, nunca misturar (correção do auditor)

Cada número abaixo carrega a régua nomeada; número de uma régua
nunca entra na conta de outra:

- **Régua A — arquivo inteiro colado**: baseline desta corrida =
  contexto grande colado inteiro (proxy sintético de arquivo
  inteiro). Entrada, tempo, deltas e o gate de redução de entrada
  são calculados **só** nesta régua.
- **Régua B — grep+dedup**: contexto multi-turno medido à parte em
  29/12/2026, −83,8% vs grep+dedup com recall 100%. É âncora de
  qualidade/recall apenas; **não entra em nenhuma conta de tempo**
  desta predição e não é comparável ao −98,5% da régua A.
- **Régua C — decode por rajada**: tok/s âncora (1 RTT/rajada).
- **Régua D — tempo total por rajada**: prefill declarado + decode
  da régua C, com entrada da régua A.

Âncoras (régua C, Qwen3-8B Q4_K_M, T4, agregado código+repetitivo,
29/12/2026): RTT0 K0 38,33 × fixo 33,22 tok/s; RTT20 23,41 × 26,83;
RTT50 13,35 × 17,57. Prefill (régua D): 2.000 tok/s declarado
(corrida mede). Prosa: tok/s = proxy do agregado da régua C,
rotulado.

## Desenho da corrida (36 gerações)

4 modos × RTT 0/20/50 ms × prompts código+repetitivo+prosa, greedy,
saída 96 tok/prompt (código mínimo 24 = diff cirúrgico declarado,
proxy conservador; régua: tokens de saída forçados). Entrada
aproximada agregada (régua A): grande 5.676 tok, mínimo 81 tok =
−98,5% **na régua A** — não confundir com os −83,8% da régua B
(grep+dedup), que não participam desta conta. Qualidade/recall não
medidos nesta corrida. RTT = sleep injetado por eval: projeção
rotulada, não RTT real. Duas contabilidades sempre: por eval_call
(parede, verificação no cliente) e por rajada (1 RTT/rajada,
verificação no servidor DNM); gate usa por rajada + prefill medido.

- baseline = K0 + entrada grande
- só_contexto = K0 + entrada mínima (delta isolado)
- só_especulativo = fixo K=5 + entrada grande (delta isolado)
- combinado = fixo K=5 + entrada mínima

## Números previstos — tempo total (régua D, s), agregado 3 prompts, entrada régua A

| RTT | baseline | só_contexto | só_especulativo | combinado | combinado vs base |
|---|---|---|---|---|---|
| 0 ms | 10,352 | 5,676 (−45,2%) | 11,507 (+11,2%) | 6,543 | −36,8% (1,58×) |
| 20 ms | 15,140 | 9,267 (−38,8%) | 13,572 (−10,4%) | 8,091 | −46,6% (1,87×) |
| 50 ms | 24,411 | 16,220 (−33,6%) | 19,230 (−21,2%) | 12,334 | −49,5% (1,98×) |

Ratio tok/s decode fixo/K0 previsto (régua C): RTT0 0,867 (perde),
RTT20 1,146, RTT50 1,316. Equivalência empírica de ids prevista: sim,
todos prompts/entradas/RTTs, nenhum stop emitido.

## Gate pré-registrado PASS/KILL

`PASS_PREDICAO_SELADA` exige todos; qualquer falha =
`FAIL_KILL_PREDICAO` (sem baixar gate depois de medir):

1. ids fixo == ids K0 na mesma entrada/prompt em todo RTT, nenhum
   stop emitido;
2. combinado vence baseline em RTT 0, 20 e 50;
3. tempo combinado e baseline de cada RTT dentro de ±35% do
   previsto absoluto;
4. combinado RTT50 ≤ 0,60× baseline RTT50 (previsto 0,505×);
5. só_especulativo RTT50 ratio tok/s ≥1,10 (previsto 1,316);
6. só_especulativo RTT0 ratio tok/s ≤1,05 (predição negativa:
   previsto 0,867 — se vencer folgado, a predição estava errada);
7. só_contexto: entrada real (tokenizer, régua A) −≥90% e tempo RTT50 (régua D) <
   baseline.

`ABORT_CEDO_BUDGET`/`ERRO` com checkpoint não é PASS nem KILL de
hipótese: é trava, causa gravada, não repetir sem corrigir local.

## Orçamento

Esperado ~5 min de GPU efetiva (régua: minutos de GPU Kaggle; 36
gerações ≈3.024 tok de saída forçados + sleep + prefill ≈17,7k tok
da régua A + download GGUF ~41 s + pip/load ~40 s, pelas âncoras de
29/12). **Teto duro: 20 min** (`--budget-min 20`,
abort cedo com checkpoint antes de nova geração) e timeout de
célula 1.500 s no notebook. Fila não conta cota; sessão GPU anterior
encerrada antes de Save & Run All.

## Arquivos

- `corrida_kaggle.py` — script da corrida (gate e predição
  embutidos; `--smoke` alvo falso local).
- `hpsi-predicao-selada-kaggle.ipynb` — notebook pronto (wheel
  cu130 `--only-binary`, fallback fonte verboso com
  `CMAKE_LIBRARY_PATH`, assert `gpu_offload`, probe fail-closed no
  script).
- `predicao_manifesto.json` / `SELO.txt` — selo SHA256 + timestamp,
  commit privado/público exatos, evidence_class por número,
  `extrapolation.allowed=false`.
- `preflight_resultado.txt` — preflight local rodado sobre o
  notebook (zero Kaggle).

## Não prova

Nada até a corrida rodar: isto é predição selada, não medição. Não
prova RTT real (sleep), qualidade/recall do contexto mínimo nestes
prompts, escala 30B/70B/1T, nem exatidão bit a bit em outros
prompts/backend.
