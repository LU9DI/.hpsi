# D-15AA — Registro formal das decisões do proprietário para R-2

- **Data da aprovação:** 2026-12-04 (America/Sao_Paulo)
- **Data do registro:** 2026-12-04
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch de referência:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD de referência:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `DOCUMENTARY_DECISIONS_RECORDED`
- **Natureza:** registro documental. Não implementa, não executa D6-B, não altera código, testes, fixtures, schemas, parsers ou contratos, não faz commit/push e não libera B3.6.
- **R-2:** `OPEN`
- **R-2a:** `OPEN` — alternativa A aprovada, risco residual preservado
- **R-2b:** `OPEN`
- **R-2c:** `OPEN`
- **B3.6:** `BLOCKED`
- **Implementação:** `NOT_AUTHORIZED`
- **Execução de D6-B:** `NOT_AUTHORIZED`
- **Testes de implementação:** `NOT_AUTHORIZED`

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 1. Objetivo e limite

Este registro formaliza as seis decisões aprovadas pelo proprietário em continuidade ao D-15Z. Ele registra a decisão; não a executa, não a implementa e não a transforma em autorização operacional.

**Decisão aprovada** é o que o proprietário escolheu. **Execução autorizada** é a permissão para praticar uma operação delimitada. **Implementação autorizada** é a permissão para alterar código, testes, fixtures ou contratos. Nesta etapa:

| Dimensão | Estado |
|---|---|
| Decisões do proprietário | aprovadas em 2026-12-04 |
| Execução de D6-B | `NOT_AUTHORIZED` |
| Implementação | `NOT_AUTHORIZED` |
| Testes de implementação | `NOT_AUTHORIZED` |
| Alterações de código/contrato | nenhuma |

Nenhuma decisão aprovada aqui deve ser lida como autorização para implementar. A autorização continua sendo etapa separada, nos termos de D7.

### 1.1 Numeração desta ata

As seis decisões são numeradas `D1`–`D6` nesta ata para refletir a ordem da aprovação. Essa numeração **não substitui** os identificadores originais do D-15Z:

| Sequência D-15AA | Identificador original | Conteúdo |
|---|---|---|
| D1 | `D1-A` | garantia limitada à admissão documental |
| D2 | `DEC-INTRA` / `INTRA-3` | assimetria intra-entrada documentada, sem mudança de runtime |
| D3 | `D4` — confirmação do template | template exato do diagnóstico cross literal |
| D4 | `CONV-EQUIV` | conversão equivalente somente em `T15-C1` |
| D5 | `R-2a` — alternativa A | preservar self-alias em v1, residual aberto |
| D6 | `D6-B` | segunda reconciliação local, somente leitura, não autorizada agora |

**Atenção:** o `D3` original do D-15V era `V3-TARGET`; ele permanece aprovado e **não** é reaberto. O `D3` desta ata é a confirmação do `D4` original (template). O `D4` desta ata é a política de conversão. [C]

---

## 2. Gate de entrada e integridade

### 2.1 Estado verificado antes de qualquer escrita

| Item | Valor |
|---|---|
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Índice | vazio |
| Arquivos rastreados modificados | nenhum |
| Stash | vazio |
| Entradas não rastreadas | 92 |
| Documentos D-15Z | presentes |
| Alvos D-15AA/D-15Z revisão | ausentes antes da escrita |

O gate foi cumprido. Não houve tentativa de corrigir, restaurar ou limpar divergência. O repositório aninhado `docs/.hpsi` não foi usado como worktree. [E-D15AA]

### 2.2 Documentos D-15Z preservados

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15Z dossiê | 48618 | 805 | `f70de3d5fe29ad4fb3b8e6073946aae8f07787c4821df164e00e4604ab154e8c` |
| D-15Z matriz | 28760 | 450 | `05177a4f12a1a6637ba1f3966c0988cac855e39115a73d753167293a185fd7ae` |

Os dois documentos são a base direta desta ata e permanecem intactos. A revisão da matriz é um arquivo novo; o original não é sobrescrito. [E-D15AA]

### 2.3 Predecessores normativos referenciados

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15R revision-01 | 22073 | 309 | `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` |
| D-15S | 29157 | 363 | `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c` |
| D-15T revision-02 | 38025 | 573 | `df336826b4c94baaf12939a396b5d0189dacf3c220601190db4e89fd88fb64cb` |
| D-15U | 17681 | 303 | `2d2dc5e7cc9c952830c49589fa82b0988148be1b049bcebae0dec7b74c3b6add` |
| D-15V | 10017 | 180 | `0f9232c6b48b213af9504271ef4de322045d53800925dd83749ce7b09066eefc` |
| D-15W | 52817 | 782 | `96cb41ccc4d4902782bcff699ce8c7e0797d161bde79c1f543991d95edd534a4` |
| D-15X | 41353 | 450 | `0bcb8c1f582a5aeb0cf51d7e25d3f1e283c5e2118b0aebe2f254c2230840d968` |
| D-15Y plano revision-01 | 34914 | 465 | `a7a2a68e515ba696c2e17399944f2ddc5caced2dbb3c4409f921f51e4804a745` |
| D-15Y matriz | 15351 | 216 | `5741c00a93976401eca06716dfde1fd340a4d2909b7b112b7f151cddc66ddaf0` |

Esses documentos são os predecessores diretos do D-15Z. Seus bytes, linhas e hashes são os registrados no dossiê D-15Z §2.2; **não foram reescritos nesta etapa**. [C]

### 2.4 Inventário inicial de não rastreados

O gate registrou 92 entradas não rastreadas, com digest do inventário de caminhos:

`65645a3f3f23141b14b23193c433a70ac1f598318e74a2399c3eb52b25f20bab`

| Grupo | Entradas |
|---|---:|
| `.tmp-gpt2-*` | 2 |
| `.tmp-phase4/` | 64 |
| `docs/.hpsi/` | 1 |
| `docs/audits/` | 19 |
| `docs/research/` | 1 |
| `fuzz/coverage/` | 1 |
| `prepare_gpt2_test.py` | 1 |
| `tests/` | 2 |
| `tools/` | 1 |
| **Total** | **92** |

A lista completa está no Anexo A. O inventário não foi usado para alterar, mover ou remover qualquer entrada. [E-D15AA]

---

## 3. Decisão, execução e implementação

| Categoria | O que significa nesta ata | O que não significa |
|---|---|---|
| Decisão aprovada | escolha registrada do proprietário | autorização para executar |
| Execução autorizada | permissão delimitada para uma operação, se emitida | implementação de código |
| Implementação autorizada | permissão para alterar código/testes/contratos, se emitida | fechamento de R-2 ou liberação de B3.6 |

**Nenhuma execução ou implementação foi autorizada nesta etapa.** [C]

---

## 4. As seis decisões aprovadas

### 4.1 D1 — `D1-A`: garantia limitada à admissão documental

**Decisão aprovada:** a unicidade de nomes e aliases é invariante da admissão documental pelos parsers. A decisão não afirma garantia sobre toda a superfície pública do sistema.

**Escopo coberto:** os parsers de admissão documental v1, v2 e v3; `ArchitectureFacts::from_json`; o caminho v2 que constrói fatos v1; `ArchitectureOracle.load`/`load_document`; e o parser v3.

**Fora do escopo, explicitamente:**

- construção pública direta de `ArchitectureFacts`;
- `ArchitectureOracle.__init__`;
- chamadas públicas de `apply_architecture_roles`.

**Consequência:** a garantia vale para documentos aceitos pelos parsers, não para todo valor que circula na API pública. **R-2c permanece `OPEN`.** Não se declara encerrada a garantia sistêmica.

| Campo | Valor |
|---|---|
| `OWNER_DECISION` | `APPROVED_2026-12-04` |
| `EXECUTION_AUTHORIZATION` | `NOT_AUTHORIZED` |
| `IMPLEMENTATION_AUTHORIZATION` | `NOT_AUTHORIZED` |

### 4.2 D2 — `DEC-INTRA` / `INTRA-3`: assimetria documentada

**Decisão aprovada:** adotar `INTRA-3`, documentando explicitamente a assimetria existente entre versões quanto a aliases duplicados dentro da mesma entrada, sem mudança de comportamento em runtime nesta etapa.

**Comportamento atual preservado:**

| Versão | Alias duplicado na mesma entrada |
|---|---|
| v1 | deduplica e aceita |
| v2 | deduplica e aceita |
| v3 | rejeita com `v3.schema.duplicate_alias` |

**Consequência:** a assimetria deixa de ser uma pergunta implícita e passa a ser uma política declarada. **R-2b permanece `OPEN`.** Não se declara resolvida a compatibilidade entre versões.

| Campo | Valor |
|---|---|
| `OWNER_DECISION` | `APPROVED_2026-12-04` |
| `EXECUTION_AUTHORIZATION` | `NOT_AUTHORIZED` |
| `IMPLEMENTATION_AUTHORIZATION` | `NOT_AUTHORIZED` |

### 4.3 D3 — `D4`: confirmação do template de diagnóstico

**Decisão aprovada:** confirmar o template de diagnóstico para colisão literal entre nome canônico e alias de outra identidade.

~~~text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
~~~

**Regras confirmadas:**

- reutilizar `v3.schema.duplicate_alias`;
- não criar novo código de erro;
- não alterar o diagnóstico de alias-alias já existente;
- não ampliar o diagnóstico para `role_evidence`;
- não criar conversão, normalização ou mutação de documento nesta etapa.

**Requisito de validação futura:** cobrir mensagens com aspas, barras invertidas, caracteres de controle e Unicode, com comparação exata Rust/Python. **Nenhum desses testes foi executado nesta etapa.**

| Campo | Valor |
|---|---|
| `OWNER_DECISION` | `APPROVED_2026-12-04` |
| `EXECUTION_AUTHORIZATION` | `NOT_AUTHORIZED` |
| `IMPLEMENTATION_AUTHORIZATION` | `NOT_AUTHORIZED` |

### 4.4 D4 — `CONV-EQUIV`: conversão somente no subconjunto equivalente

**Decisão aprovada:** adotar `CONV-EQUIV`; admitir equivalência de conversão somente no subconjunto `T15-C1`.

`T15-C1` exige:

1. `aliases` não vazio;
2. todo `role_evidence.alias` pertence a `aliases`;
3. nenhuma evidência é self-alias;
4. nenhum cross literal declarado ou derivado;
5. nenhuma entrada relevante é descartada pela reconstrução.

**Consequência:** casos fora de `T15-C1` devem ser recusados. Não há promessa de equivalência global entre v2 e v1. Não se implementa conversão automática, correção de documentos ou normalização nesta etapa. A aceitação operacional continua condicionada à validação futura Rust/Python.

| Campo | Valor |
|---|---|
| `OWNER_DECISION` | `APPROVED_2026-12-04` |
| `EXECUTION_AUTHORIZATION` | `NOT_AUTHORIZED` |
| `IMPLEMENTATION_AUTHORIZATION` | `NOT_AUTHORIZED` |

### 4.5 D5 — `R-2a`: alternativa A

**Decisão aprovada:** preservar a aceitação histórica de self-alias em v1, conforme a alternativa A.

**Consequência:** v1 continua aceitando e preservando self explícito/derivado; v2 continua descartando; v3 continua rejeitando. **R-2a permanece `OPEN` como risco residual.** Não se afirma compatibilidade externa, pois não existe inventário externo suficiente.

**Não alterar parsers ou fixtures nesta etapa.** A alternativa A não fecha R-2a e não fecha R-2.

| Campo | Valor |
|---|---|
| `OWNER_DECISION` | `APPROVED_2026-12-04` |
| `EXECUTION_AUTHORIZATION` | `NOT_AUTHORIZED` |
| `IMPLEMENTATION_AUTHORIZATION` | `NOT_AUTHORIZED` |

### 4.6 D6 — `D6-B`: segunda reconciliação local, somente leitura

**Decisão aprovada:** selecionar `D6-B` como decisão de escopo — uma segunda reconciliação local, somente leitura, dos 21 manifests já inventariados, com hashes e classificações.

**Limite:** esta seleção **não autoriza executar a reconciliação agora**. A execução exigirá autorização explícita separada. Nenhum acesso a rede, serviços externos, repositórios remotos ou fontes externas é permitido.

**Consequência futura:** o resultado da segunda reconciliação será evidência local, não cobertura de manifests externos. Não se pode apresentá-lo como inventário universal.

| Campo | Valor |
|---|---|
| `OWNER_DECISION` | `APPROVED_2026-12-04` |
| `EXECUTION_AUTHORIZATION` | `NOT_AUTHORIZED` |
| `IMPLEMENTATION_AUTHORIZATION` | `NOT_AUTHORIZED` |

---

## 5. Estado consolidado após as decisões

| Item | Estado |
|---|---|
| D1 (`D1-A`) | `APPROVED_2026-12-04` |
| D2 (`INTRA-3`) | `APPROVED_2026-12-04` |
| D3 (`D4` template) | `APPROVED_2026-12-04` |
| D4 (`CONV-EQUIV`) | `APPROVED_2026-12-04` |
| D5 (`R-2a` alternativa A) | `APPROVED_2026-12-04` |
| D6 (`D6-B`) | `APPROVED_2026-12-04` — execução não autorizada |
| R-2 | `OPEN` |
| R-2a | `OPEN` — A aprovada, residual preservado |
| R-2b | `OPEN` |
| R-2c | `OPEN` |
| B3.6 | `BLOCKED` |
| Implementação | `NOT_AUTHORIZED` |
| Execução de D6-B | `NOT_AUTHORIZED` |
| Testes de implementação | `NOT_AUTHORIZED` |

---

## 6. Riscos e questões abertas

| Risco ou questão | Estado | Limite |
|---|---|---|
| Inventário externo desconhecido | `[R]` | nenhuma compatibilidade externa pode ser afirmada |
| `D1-A` deixa API pública fora | `[R]` | R-2c continua `OPEN` |
| Self-alias em v1 | `[R]` | R-2a continua `OPEN` |
| Assimetria intra-entrada | `[R]` | R-2b continua `OPEN` |
| Template D3 não executado | `[U]` | aspas, barras, controles e Unicode ainda precisam de paridade |
| Conversão `CONV-EQUIV` não executada | `[U]` | `T15-C1` é condição, não resultado executado |
| D6-B não executado | `[U]` | 21 manifests ainda não foram re-reconciliados nesta etapa |
| Ausência de testes e auditoria independente | `[U]` | nenhum resultado de runtime pode ser alegado |

**Nenhum desses riscos foi encerrado pelas decisões.** A aprovação define o caminho; não executa a correção.

---

## 7. O que não foi feito

- Nenhuma alteração de código, teste, fixture, schema, parser ou contrato.
- Nenhuma execução de `cargo test`, `pytest`, fuzz, CLI, benchmark ou migração.
- Nenhuma execução de D6-B.
- Nenhum acesso a rede, serviço externo, repositório remoto ou fonte externa.
- Nenhum `git add`, commit, push, merge, rebase, tag, release, publicação ou deploy.
- Nenhuma alteração dos documentos D-15Z ou dos predecessores.
- Nenhuma remoção, movimentação ou renomeação de arquivo.

---

## 8. Obrigações futuras, sem autorização atual

As obrigações abaixo permanecem pendentes e **não estão autorizadas** por esta ata:

1. Emitir autorização específica para executar D6-B, com escopo, caminhos, baseline e limite local.
2. Emitir autorização específica de implementação, nos termos de D7.
3. Implementar ou validar o template D3 com aspas, barras invertidas, controles e Unicode em Rust/Python.
4. Implementar ou validar `CONV-EQUIV` e `T15-C1` em Rust/Python.
5. Executar testes de implementação e paridade.
6. Submeter o resultado a auditoria independente antes de qualquer fechamento de R-2.
7. Somente depois, avaliar o fechamento de R-2 e a liberação de B3.6, em etapa própria.

---

## 9. Veredito

**`DOCUMENTARY_DECISIONS_RECORDED`**

As seis decisões foram registradas sem reinterpretação e sem implementação. R-2, R-2a, R-2b e R-2c permanecem abertos; B3.6 permanece bloqueado; implementação, execução de D6-B e testes permanecem não autorizados.

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## Anexo A — Inventário inicial de não rastreados (92 entradas)

O inventário abaixo é o registro do gate, em ordem de caminho. Ele não implica autorização para alterar nenhuma entrada.

~~~text
.tmp-gpt2-conv1d-test/
.tmp-gpt2-final/
.tmp-phase4/RELATORIO-AUDITORIA-HPSI.md
.tmp-phase4/RELATORIO-ETAPA-B-REVISAO-TECNICA.md
.tmp-phase4/RELATORIO-FASE-4.2.md
.tmp-phase4/RELATORIO-FASE-4.8.md
.tmp-phase4/RELATORIO-RECONCILIACAO-PRE-RELEASE.md
.tmp-phase4/audit-evidence/
.tmp-phase4/baseline/
.tmp-phase4/deny-full-check.log
.tmp-phase4/deny.toml.pre-full-graph.bak
.tmp-phase4/metadata-full-graph.json
.tmp-phase4/originais/
.tmp-phase4/phase45-e2e/
.tmp-phase4/phase48/
.tmp-phase4/phaseArch/
.tmp-phase4/phaseAuth/
.tmp-phase4/phaseB/
.tmp-phase4/phaseB23-build.log
.tmp-phase4/phaseB23-exp/
.tmp-phase4/phaseB23-pytest.log
.tmp-phase4/phaseB23-real-filebacked.json
.tmp-phase4/phaseB23/
.tmp-phase4/phaseB24/
.tmp-phase4/phaseB25/
.tmp-phase4/phaseB26/
.tmp-phase4/phaseB31/
.tmp-phase4/phaseB32/
.tmp-phase4/phaseB33/
.tmp-phase4/phaseB34/
.tmp-phase4/phaseB35h/
.tmp-phase4/phaseB35i/
.tmp-phase4/phaseB35r/
.tmp-phase4/phaseC1/
.tmp-phase4/phaseC2a/
.tmp-phase4/phaseC2b/
.tmp-phase4/phaseC2c/
.tmp-phase4/phaseC2d/
.tmp-phase4/phaseC2e/
.tmp-phase4/phaseC2f/
.tmp-phase4/phaseC2fC1/
.tmp-phase4/phaseC2g/
.tmp-phase4/phaseD15/
.tmp-phase4/phaseFuzz/
.tmp-phase4/phaseGate/
.tmp-phase4/phaseGen/
.tmp-phase4/phaseLic/
.tmp-phase4/phaseMeta/
.tmp-phase4/phaseNeoX/
.tmp-phase4/phaseNeoXDesign/
.tmp-phase4/phasePub/
.tmp-phase4/phasePubFinal/
.tmp-phase4/phaseRole/
.tmp-phase4/phaseRules/
.tmp-phase4/phaseS/
.tmp-phase4/phaseV3/
.tmp-phase4/phaseV3N/
.tmp-phase4/phaseV3O/
.tmp-phase4/phaseV3P/
.tmp-phase4/phaseV3Q/
.tmp-phase4/phaseV3R/
.tmp-phase4/phaseV3R1/
.tmp-phase4/probe-graph-allfeatures.toml
.tmp-phase4/probe-graph-exclude.toml
.tmp-phase4/probes/
.tmp-phase4/reconciliation-evidence/
docs/.hpsi/
docs/audits/2026-12-01-hpsi-d15m-baseline-reconciliation.md
docs/audits/2026-12-01-hpsi-d15nr-integrity.md
docs/audits/2026-12-01-hpsi-d15o-evidence-consolidation.md
docs/audits/2026-12-01-hpsi-d15p-r2-owner-decision-docket.md
docs/audits/2026-12-01-hpsi-d15q-v1-local-manifest-inventory.md
docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation-revision-01.md
docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation.md
docs/audits/2026-12-03-hpsi-d15s-independent-d15r-audit.md
docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-01.md
docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-02.md
docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package.md
docs/audits/2026-12-03-hpsi-d15u-d15r-d15s-documentary-errata.md
docs/audits/2026-12-03-hpsi-d15v-owner-approval-record.md
docs/audits/2026-12-03-hpsi-d15w-r2-implementation-migration-plan.md
docs/audits/2026-12-03-hpsi-d15x-adversarial-review.md
docs/audits/2026-12-03-hpsi-d15y-r2-implementation-migration-plan-revision-01.md
docs/audits/2026-12-03-hpsi-d15y-reconciliation-matrix.md
docs/audits/2026-12-03-hpsi-d15z-owner-decision-dossier.md
docs/audits/2026-12-03-hpsi-d15z-owner-decision-matrix.md
docs/research/
fuzz/coverage/
prepare_gpt2_test.py
tests/test_capture_transformer_activations.py.20261104-143035.bak
tests/test_validate_calibration_bundle.py.bak
tools/capture_transformer_activations.py.20261104-143035.bak
~~~

---

## 10. Integridade documental

| Campo | Valor |
|---|---|
| Bytes do corpo (seções 1–9 e Anexo A, sem esta ficha) | 18185 |
| Linhas do corpo (sem esta ficha) | 424 |
| SHA-256 do corpo (sem esta ficha) | `9256b46ca202899cfeecd46f9b95443c383c405a17ae217118b527ac28d8483b` |
| Bytes do arquivo final | 19082 |
| Linhas do arquivo final | 438 |
| SHA-256 integral do arquivo final | medido no relatório de entrega D-15AA e na revisão da matriz D-15Z; ver nota de auto-referência |

**Nota de auto-referência:** um arquivo não pode conter o SHA-256 integral de si mesmo, porque a linha que recebesse o valor alteraria o próprio hash. Para não registrar um valor falso, esta ficha grava o hash do corpo documental e encaminha o hash integral ao relatório de entrega e à revisão da matriz, medidos após o fechamento. O tamanho e o número de linhas acima são os do arquivo final.

---
