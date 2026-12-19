# HPSI — otimização de tempo de testes (protocolo test-speed)

Regra-mãe: **triagem só reprova cedo, nunca aprova**. Gate inalterado
(≥3,50×, PPL ≤+5% cada janela + agregado, hashes); aprovação só com
medição completa das 4 janelas. Limiares pré-fixados em `triage.py`;
mudar limiar após ver resultado invalida a triagem da rodada.
Números de economia = **estimativa** (`estimate.py`), não medição.

Fato que manda no desenho: encode = 2300–5500s de run 4000–8100s.
Eval é fatia menor; alavanca grande é não terminar encode de
candidato morto e não re-encodar tensor que não mudou. E a pior
janela (w1_replica; v17 +18,14% vs +8,79% agregado) é a restrição
real: sair dela p/ +5% exige razão de excesso 0,293 (agregado: 0,579).

## 1. Triagem em estágios (ordem de execução)

| Estágio | O quê | Aborta se (pré-fixado) |
|---|---|---|
| 0 | Sintético local + canary amostrado (já existe) | canary reprova mecanismo |
| 1 | Encode com checkpoints em 25/50/75% da **sensibilidade** (soma do erro canary ponderado, não contagem de camadas): aplica parcial no modelo, mede 2 seqs da pior janela, projeta excesso ÷ fração | projeção >+10% (25%), >+7,5% (50%), >+6,5% (75%); ou parcial sozinho >+5% com ≥50% |
| 1b | Canary agregado durante encode (sem eval) | razão de excesso projetada vs versão anterior >0,75 aos 50% (precisa ≤0,579 agregado / 0,293 pior janela p/ sair do v17) |
| 2 | Encode completo → **pior janela primeiro**, seq a seq | acumulado >1,15× orçamento total da janela (+ allowance −0,005 NLL/token p/ resto); janela fechou >+5% ⇒ gate reprovado, não mede as outras 3 (modo gate) |
| 3 | Pior janela ≤+5% ⇒ mede as outras 3 + agregado + hashes | — (medição completa, única que aprova) |

Notas de implementação (p/ o pai aplicar pós-v18, não tocado aqui):
- Checkpoint parcial é viável no pipeline atual: calibração já
  capturada, tensores encodados já estão em disco; aplicar parcial
  destrói original só de tensor já encodado. Se continuar, encoda o
  resto (ainda original); se abortar, run acaba. Sem restore.
- **Modo gate ≠ modo mecanismo**: abortar após pior janela perde o
  agregado, logo perde a razão de excesso pré-registrada vs versão
  anterior. Rodada de mecanismo declara antes: ou mede tudo, ou o
  estimando da rodada é só pior janela (não comparável ao pooled).
- Replay v17 nos limiares (teste local): abortaria no checkpoint
  50% e, se chegasse ao eval, na seq 3/8 da pior janela. Candidato
  verdadeiro +6% ou +4,9% **nunca** aborta nos checkpoints (teste).

## 2. Cache entre runs (invalidação por hash, fail-closed)

`cache_key`/`cache_usable`/`CACHE_REQUIRED_FIELDS` em `triage.py`:
chave = SHA-256 do JSON canônico de tipo+config completa. Blindagem
comum a **todos** os tipos de cache: `code_config_sha256`,
`inputs_sha256`, `environment` e `dtype` são obrigatórios sempre
(além dos campos específicos de cada tipo). Qualquer um ausente ou
vazio ⇒ fail-closed (`cache_usable` falso e `cache_key` levanta
`ValueError`, sem gerar chave reutilizável); mudar qualquer um deles
muda a chave. Tipo de cache desconhecido também é fail-closed.

| Cache | Reutiliza quando | Não economiza |
|---|---|---|
| Baseline PPL (por janela/seq/token pior janela) | mesmo modelo/revisão/shards/janelas/tokenizer/dtype/código PPL/GPU — **independe do codec**, vale entre v15–v18+ | download/load (modelo precisa residir p/ calibração+encode) |
| Momentos de calibração | mesmos domínios/seqs/offsets/modelo/código de captura | — |
| Tokens eval/calibração | mesmo dataset/tokenizer/janelas | pouco tempo; ganha determinismo |
| Manifesto hashes/revisão | sempre como referência | conferência do shard baixado continua (integridade) |
| **Tensor encodado + canary por tensor** | mesmo tensor/codec/bits/momentos/código encode | 1ª run; exige guardar ~8,4GB entre sessões Kaggle (dataset) ou reusar dentro da sessão |

O último é a alavanca do plano B do Lucas (subir bits só nas
sensíveis, 3,1–3,3×): encoda cada tensor 1× por variante de bits,
compõe alocações sem re-encodar o que não mudou, tria cada composição
só na pior janela, confirma a vencedora completa.

## 3. Parada cedo dentro de encode/avaliação

Encode: checkpoints §1 + canary agregado §1b (corta sem eval).
Avaliação: pior janela primeiro + orçamento acumulado seq a seq §2
do estágio 2. Honestidade: intra-janela só ajuda candidato extremo
(tipo v17: corta na seq 3/8); candidato +9% só corta ~seq 6/8 —
economia real do estágio 2 é pular as outras 3 janelas.

## 4. Encode parcial / sweep barato de sensibilidade

1. **Proxy sem PPL primeiro**: ranking camada×projeção pelo erro
   canary ponderado por momentos (já calculado no encode; cachear).
   Custo ~zero marginal. Só confirma em PPL o topo do ranking.
2. **Um-grupo-por-vez** (SWEEP_GROUPS já existe no script): só pior
   janela, 4 seqs, grupos do topo do proxy — não os 5 sempre.
3. **Sweep de alocação de bits** via tensor encodado cacheado (§2):
   cada composição = decode/apply + pior janela, sem re-encode.
4. Não usar: encodar só camadas sensíveis e extrapolar PPL como se
   fosse o modelo todo (interação some); serve p/ ranking, não veredito.

## 5. Economia estimada por alavanca (estimativa, `estimate.py`)

Pressupostos rotulados: resto do run (não-encode) dividido em
eval encodado 15%, baseline 15%, calibração 10%, fixo 60%;
checkpoint custa 60s. Cenários baixo/médio/alto = run 4000/6000/8100s.

| Alavanca | Baixo | Médio | Alto |
|---|---|---|---|
| A pior janela primeiro (reprova, pula 3 janelas) | 191s | 225s | 292s |
| A2 + parada intra-janela (candidato tipo v17) | 231s | 272s | 353s |
| B cache baseline+calibração | 425s | 500s | 650s |
| C abort checkpoint 50% (total c/ A2+B) | **1746s (44%)** | **2712s (45%)** | **3693s (46%)** |
| D reuso 70% tensores no sweep (pós-1ª run) | 1610s | 2800s | 3850s |
| Candidato perto do gate (nada aborta) | run −8% | −6% | −7% |

Leitura: candidato claramente fora (toda a trajetória 14B até aqui)
cai ~45% (≈6000→3300s no médio); candidato perto do gate não paga
pedágio — cache compensa os checkpoints. Se a divisão do resto
estiver errada, A/B mudam, C/D (encode) dominam e são robustos.

## 6. Riscos falso positivo / falso negativo

- **FP de gate: zero por desenho** — triagem nunca aprova; passar na
  triagem só compra medição completa.
- **FN (abortar quem passaria)**: (i) projeção parcial assume excesso
  ~aditivo em log ponderado por sensibilidade; interação subaditiva
  forte quebraria — margem 1,5–2× sobre o gate protege quem está
  perto (+5–7,5% projetado continua); (ii) intra-janela assume resto
  ≥ −0,005 NLL/token — excesso futuro muito negativo é implausível
  mas não impossível; (iii) canary é proxy de erro ponderado, não PPL.
- **Viés de seleção**: escolher variante pela pior janela e depois
  gatear na mesma janela otimiza p/ ela (estimativa otimista nela).
  Mitigação: triagem decide *continuar/abortar*, seleção fina entre
  variantes próximas só com 4 janelas; registrar nº de variantes
  triadas na mesma janela.
- **Cache envenenado**: campo que afeta resultado fora da chave =
  baseline/momento errado silencioso. Mitigação: lista obrigatória
  fail-closed (incl. `code_config_sha256`/`inputs_sha256`/
  `environment`/`dtype` em todos os tipos) + guardar hash do código
  (não só versão) + 1 run de conferência cache-vs-sem-cache antes
  de confiar.
- **Checkpoint muda o objeto**: aplicar parcial e seguir encodando
  exige garantir que encode do resto lê tensor original (não o
  aplicado) — teste de regressão obrigatório na integração.

## Arquivos
- `tools/test-speed/triage.py` — limiares, decisões, cache keys
  (puro, sem torch)
- `tools/test-speed/test_triage.py` — 7 testes, incl. replay v17,
  perto-do-gate e blindagem de cache em todos os tipos (passam)
- `tools/test-speed/estimate.py` — tabela de economia estimada
  reproduzível
- `docs/test-speed-protocolo.md` — este desenho

Não feito (fora do escopo/local): integrar no script Kaggle (v18
rodando), medir tempos reais de eval/calibração p/ trocar pressuposto
por medição — fazer na próxima run registrando `seconds` por estágio
(o script já registra por janela; falta por estágio do pipeline).

## 7. Funil Gemini A/B/C (19/12, aprovado por Lucas)

`tools/test-speed/funnel.py` + `test_funnel.py` (12 testes):
- **A (segundos, 1 camada)**: `dense_bytes_materialized==0`,
  bpw ≤4,50, alinhamento múltiplo de 64B, rel_RMSE ≤0,15.
  Layout/kernel quebrado morre antes de encode/eval. Separação
  kernel≠PPL: A valida layout, nunca qualidade.
- **B (triagem PPL)**: 15–20% das janelas incl. pior histórica;
  aborta agregado >+9% ou pior >+22%. Amostra sem pior janela
  ou fração fora = abort de protocolo (corrigir amostra).
  Honestidade: B sozinho NÃO mataria o v17 (+8,79/+18,14) —
  checkpoints de encode (§1, mais estritos) continuam mandando;
  B é rede de segurança p/ candidato extremo.
- **C**: avaliação completa, único estágio que aprova gate.
- Cache novos tipos fail-closed: `fp16_nll_per_window` e
  `calib_stats` com `activation_kind` raw≠propagated (Qronos
  exige X̃ propagado; X puro nunca reutiliza).
- `timing_report` (t_load/calib/quant/pack_io/eval/bench, estágio
  ausente = missing, nunca zero silencioso) + `funnel_audit`
  (rejeição por estágio, falso-negativo em auditoria periódica).
- Proxy rápido antes do 14B full e checkpoint camada-a-camada
  seguem desenho (§4), não implementados nesta fatia.
