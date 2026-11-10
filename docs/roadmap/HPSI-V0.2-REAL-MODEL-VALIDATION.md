# HPSI Toolkit v0.2 — plano de validação com modelos reais

**Data:** 2026-11-10 (America/Sao_Paulo, UTC−03)
**Repositório:** `C:\Users\lucas\HPSI`
**Baseline:** `feat/hpsi-core-container` em `80913dd72ce3f1681804266edc3cae073426f6ab`
**Branch de planejamento:** `feat/hpsi-v0.2-planning`
**Natureza:** planejamento. Nenhum modelo foi baixado, nenhum dataset foi transferido e nenhum dado foi enviado a serviços externos nesta missão.

**Legenda:** **[F]** fato verificado · **[H]** hipótese · **[D]** decisão pendente · **[R]** recomendação.

---

## 1. Objetivo e não-objetivos

**Objetivo:** definir um protocolo reproduzível para responder, com evidência, se o HPSI preserva um modelo real dentro de critérios acordados — não se "funciona em um exemplo".

**Não-objetivos desta missão:** baixar pesos, executar importação, medir latência ou publicar qualquer número. Também não é objetivo declarar qualidade a partir dos microbenchmarks sintéticos já existentes.

**Regra metodológica [R]:** nenhum resultado sintético pode ser apresentado como validação de modelo real. Os números de `docs/benchmark-vq.md` descrevem uma matriz 256×256 sintética em runner de CI; eles orientam decisões de engenharia e **não** medem qualidade de transformer.

---

## 2. O que já existe e pode ser reutilizado

| Componente | Estado verificado |
|---|---|
| Captura de ativações | `tools/capture_transformer_activations.py` com `--model` (diretório HF local), `--dataset` (JSONL), `--output-dir`, `--max-sequences` 128, `--max-length` 512, `--max-activation-rows` 65536 |
| Validação do bundle | `tools/validate_calibration_bundle.py <dir> [--dataset]` — verifica SHA-256 do dataset original |
| Importação | `hpsi safetensors-import <src> <dst> [--calibration-dir <dir>] [--reject-raw] [--architecture <manifest>]` (`apps/hpsi-cli/src/main.rs:540`) |
| Calibração | `hpsi calibrate <model.hpsi> <tensor-id>` — exige tensor rank-2 F32 RAW (`main.rs:160`) |
| Paridade funcional | `tools/eval_hpsi_parity.py --model-dir --hpsi --out --tokens` |
| Auditoria independente | `tools/audit_hpsi_container.py` |
| Protocolo documentado | `docs/real-checkpoint-evaluation.md` lista métricas e alerta explicitamente contra apresentar VQ sintético como resultado real |
| Artefatos locais de GPT-2 | `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/` e `prepare_gpt2_test.py` existem no workspace, não versionados; **não foram auditados nesta missão** |

**[F]** O pipeline já foi desenhado para execução local, CPU-first, com `local_files_only` — não há dependência de rede durante a avaliação.

---

## 3. Critérios de legalidade e procedência

Antes de qualquer download, cada modelo candidato precisa passar por esta lista, com registro em arquivo de evidência:

1. **Licença declarada no repositório de origem** e compatibilidade com uso local, cópia e criação de artefatos derivados (o `.hpsi` é um derivado do checkpoint).
2. **Termos de uso** — modelos com "gated" ou termos adicionais exigem conta e aceite; não usar sem autorização explícita.
3. **Revisão fixada** — registrar `revision` (commit do repositório de origem) e SHA-256 de cada shard baixado.
4. **Procedência no artefato** — o container deve registrar a origem segundo o contrato de proveniência já existente; nenhum campo novo é necessário.
5. **Sem redistribuição** — os pesos não entram no repositório git em nenhuma hipótese; apenas hashes e relatórios.
6. **Sem envio externo** — nenhum tensor, ativação ou métrica sai da máquina sem autorização.

**Candidatos propostos [R]** (a licença deve ser reconferida na revisão fixada; esta lista não afirma o texto vigente):

| Modelo | Licença esperada | Arquitetura | Papel na matriz |
|---|---|---|---|
| `openai-community/gpt2` (124M) | MIT | decoder, conv1d, embeddings amarrados | T0 e conv1d |
| `EleutherAI/pythia-70m` | Apache-2.0 | decoder, MHA, sem bias em atenção | T0 barato |
| `HuggingFaceTB/SmolLM2-135M` | Apache-2.0 | decoder, GQA, RMSNorm | T1 diversidade |
| `Qwen/Qwen2.5-0.5B` | Apache-2.0 | decoder, GQA, vocabulário grande | T1 diversidade |
| `google-bert/bert-base-uncased` | Apache-2.0 | encoder, LayerNorm pós, posições absolutas | T1 encoder |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | Apache-2.0 | decoder, GQA, embeddings separados | T2 escala |

**[D]** A escolha final e a autorização de download são do usuário. A lista acima é técnica, não jurídica.

---

## 4. Corpus mínimo e diversidade

### 4.1 Camadas

| Camada | Conteúdo | Objetivo |
|---|---|---|
| T0 — fumaça | 1 modelo ≤ 160M parâmetros | provar o pipeline ponta a ponta com custo baixo |
| T1 — diversidade | ≥ 4 modelos cobrindo as variações da §4.2 | provar que a importação não depende de um único layout |
| T2 — escala | 1 modelo entre 0,5B e 1,5B | expor memória, tempo e limites de bloco |

### 4.2 Eixos de diversidade obrigatórios

1. Embeddings amarrados vs. separados (`tie_word_embeddings`).
2. Atenção MHA vs. GQA (número de cabeças KV diferente do número de cabeças de query).
3. Projeções `Linear` vs. `Conv1D` (família GPT-2) — o importador tem caminho transposto dedicado.
4. Presença e ausência de bias em atenção/MLP.
5. Normalização LayerNorm vs. RMSNorm.
6. Vocabulário pequeno (~32k) vs. grande (≥150k).
7. Dimensões que não são múltiplas do tamanho de grupo do VQ (8) — caso de rejeição ou de política explícita.
8. Tensores de 1 linha, 1 coluna e linhas muito largas (≥ 8192) — limites de bloco e de tile transposto.

### 4.3 Corpus de texto

- JSONL fixo, versionado, com SHA-256 registrado no bundle.
- Mínimo: 64 sequências de 512 tokens para calibração e 32 sequências distintas para avaliação (held-out).
- Tokenização determinística, registrada com a versão do tokenizer.

---

## 5. Métricas

### 5.1 Precisão de referência

- **F32 denso** é a referência. A entrada pode ser F32, F16 ou BF16; nesse caso o baseline é a conversão para F32 feita pelo próprio importador, não o valor original de meia precisão.
- Nenhuma comparação entre precisões diferentes sem declarar qual é a referência.

### 5.2 Erro de reconstrução (por tensor)

| Métrica | Definição |
|---|---|
| Erro L2 relativo | `‖W − Ŵ‖_F / ‖W‖_F` |
| Erro absoluto máximo | `max |W − Ŵ|` |
| Similaridade de cosseno por linha | média e percentil 5 das linhas |
| Erro ponderado por ativação | `sqrt(Σ_j s_j‖W_j − Ŵ_j‖² / Σ_j s_j‖W_j‖²)`, com `s_j` = segundo momento diagonal da coluna `j` (formato de calibração existente) |

### 5.3 Erro funcional (ponta a ponta)

| Métrica | Definição |
|---|---|
| Perplexidade | no corpus fixo, referência vs. artefato |
| KL entre distribuições | `KL(p_ref ‖ p_hpsi)` média por token |
| Concordância top-1 | fração de tokens com mesmo argmax |
| Paridade por camada | saída da camada `i` referência vs. reconstruída (via `eval_hpsi_parity.py`) |

### 5.4 Integridade

| Critério | Regra |
|---|---|
| CRC | `hpsi verify` deve retornar sucesso em todo artefato publicado |
| Orientação | auditoria sem achados `invalid` quando o manifesto é fornecido |
| Preservação RAW | tensores importados sem quantização devem ser **byte a byte idênticos** ao payload de origem |
| Cobertura | soma dos `logical_length` = `logical_nbytes` para todo tensor |
| Determinismo | duas execuções com a mesma entrada produzem o mesmo SHA-256 de artefato |

### 5.5 Memória

- Pico de RSS do processo de importação (medido externamente, não estimado).
- Pico de RSS da leitura por janela de linhas.
- Memória do executor VQ = codebook + um bloco de índices (verificável por bytes lidos).
- Nenhuma alegação de "memória constante" sem medir o pico.

### 5.6 Latência e vazão

- p50/p95 por janela de linhas, em cache quente e frio (cache frio só se o método de descarte for declarado).
- Tempo de importação por tensor e total.
- Vazão em tokens/s apenas se houver um caminho de inferência completo; caso contrário, relatar latência por camada e não extrapolar.
- Registrar CPU, sistema operacional, compilador, flags e governador de frequência.

---

## 6. Protocolo de execução

1. **Preparação:** baixar (com autorização) e congelar a revisão; registrar SHA-256 de cada shard; validar o `config.json`.
2. **Captura:** `capture_transformer_activations.py` com dataset fixo; validar o bundle com `--dataset`.
3. **Importação:** `hpsi safetensors-import --calibration-dir` (e `--architecture` quando o manifesto existir); registrar tempo e RSS.
4. **Verificação:** `hpsi verify` e `hpsi inspect --architecture`; nenhum achado `invalid`.
5. **Reconstrução:** medir as métricas da §5.2 tensor a tensor.
6. **Paridade:** `eval_hpsi_parity.py` para as camadas suportadas.
7. **Determinismo:** repetir a importação e comparar SHA-256.
8. **Relatório:** um JSON por modelo, mais um resumo com todos os números e as condições de execução.

Cada etapa é um gate: se a verificação falhar, as etapas seguintes não produzem resultado válido e não devem ser publicadas.

---

## 7. Critérios de aceitação

| Critério | Natureza | Regra |
|---|---|---|
| RAW byte a byte idêntico | **necessário** | qualquer divergência é falha |
| `verify` e orientação | **necessário** | sem achados `invalid` |
| Determinismo | **necessário** | mesmo SHA-256 em duas execuções |
| Memória limitada pelo orçamento | **necessário** | pico declarado e não excedido |
| Erro de reconstrução VQ | **a definir** | **[D]** nenhum limiar é proposto agora; ver §8 |
| Perplexidade / KL | **a definir** | **[D]** depende do limiar de erro aceitável |
| Latência | informativa | não é gate até haver um alvo de produto acordado |

**[R]** Não fixar limiares de qualidade antes da primeira execução real. O valor observado com a representação VQ atual (erro L2 relativo sintético na faixa de 0,30–0,76 em `docs/benchmark-vq.md`) indica que a representação atual não é candidata a substituir pesos densos sem trabalho adicional; isso é indicação, não medição real.

---

## 8. O que ainda não pode ser afirmado

1. Que o HPSI preserva a qualidade de qualquer modelo real — nenhuma medição real foi executada nesta missão.
2. Que a representação VQ é competitiva com pesos densos em qualidade ou velocidade — os números existentes são sintéticos, de uma única matriz e de um runner sem CPU registrada.
3. Que a taxa de compressão do benchmark se mantém em modelos grandes — a razão depende de distribuição de pesos e de metadados.
4. Que a latência por janela de linhas prediz tokens/s de um modelo completo — falta o caminho de inferência ponta a ponta.
5. Que a importação é genérica para qualquer arquitetura — a matriz da §4.2 ainda não foi executada.

---

## 9. Orçamento de recursos

Estimativas para a primeira execução completa (T0 + T1 + T2), **sem** downloads autorizados nesta missão:

| Item | Estimativa | Observação |
|---|---|---|
| Download de pesos | 4–8 GB | F32 ou BF16 conforme o repositório de origem |
| Espaço em disco | 25–40 GB | pesos + artefatos + temporários + relatórios |
| Importação (CPU) | 2–6 h de máquina | depende do número de tensores e do tamanho de bloco |
| Captura de ativações | 1–3 h | depende do modelo e de `max-sequences` |
| Avaliação de paridade | 0,5–2 h | por modelo |
| Total | ~1 dia de máquina dedicada | mais o tempo de análise |

Restrições: nenhuma execução em GPU é necessária; nenhum dado sai da máquina; downloads exigem autorização explícita e revisão fixada.

---

## 10. Decisões pendentes

1. **[D] Autorizar o download** de quais modelos, em quais revisões, e onde armazená-los.
2. **[D] Escolher o corpus de texto** e sua licença.
3. **[D] Definir os limiares** de erro de reconstrução, perplexidade e KL — depois da primeira medição, com base em um caso de uso declarado.
4. **[D] Definir se T2 (escala) entra na v0.2** ou fica para a v0.3.
5. **[D] Definir o que conta como "suporte" a uma arquitetura**: importar sem erro, reconstruir com erro declarado, ou executar inferência.
