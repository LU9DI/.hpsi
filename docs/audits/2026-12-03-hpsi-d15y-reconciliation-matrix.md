# D-15Y — Matriz de reconciliação (compacta e rastreável)

- **Data:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `RECONCILIATION_ONLY_IMPLEMENTATION_NOT_AUTHORIZED`
- **Veredito:** `RECONCILIATION_COMPLETE_WITH_RESTRICTIONS`
- **Documento principal:** `docs/audits/2026-12-03-hpsi-d15y-r2-implementation-migration-plan-revision-01.md`
- **R-2:** `OPEN`
- **R-2a:** `PENDING_OWNER_DECISION`
- **R-2b:** `OPEN`
- **R-2c:** `OPEN`
- **B3.6:** `BLOCKED`
- **Implementação:** `NOT_AUTHORIZED`

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 1. Como ler esta matriz

- `[E-D15S]` e `[E-D15R]` são resultados históricos já registrados; `[E-D15Y]` é medição direta de arquivo/contagem nesta etapa; `[C]` é leitura estática; `[X]` é divergência documental; `[R]` é risco residual; `[P]` é planejamento.
- Nenhum `[E]` desta etapa é execução de parser, teste, fuzz, benchmark, migração ou CLI.
- Um item `DOCUMENTAL_OK` significa que o texto foi corrigido e tem referência concreta; não significa implementação, execução ou fechamento de R-2.
- Um item `PENDENTE_OWNER` é decisão do proprietário, não lacuna que esta revisão possa preencher.

---

## 2. Achados A-01–A-09

| Achado | Severidade D-15X | Correção aplicada | Onde | Status em D-15Y | Evidência |
|---|---|---|---|---|---|
| A-01 | ALTO | D1 rebaixada de “todo o sistema” para invariante de admissão documental; D1-A/D1-S explicitadas; R-2c aberto. | Plano §4 e §14.1; matriz §7. | `PENDENTE_OWNER` | Campos públicos em `orientation.rs:541` e `:689`; `apply_architecture_roles` em `model_import.rs:342`; construtor Python em `audit_hpsi_container.py:486`. [C] |
| A-02 | ALTO | `INTRA_ALIAS` nomeado; residual R-2b; T11 criado; D1 não absorve intra silenciosamente. | Plano §5 e §10; matriz §3 e §4. | `PENDENTE_OWNER`; R-2b `OPEN` | v1 `parsed.dedup()` e Python `sorted(set(...))`; v3 `schema.rs:823–830`. [C] |
| A-03 | ALTO | T15 passa de “mesmo veredito” para equivalência condicional T15-C1, com contraexemplos. | Plano §6 e §10; matriz §3. | `RECONCILIADO_CONDICIONAL` | Conversão Rust `manifest_v2.rs:921–988`, chamada em `:987`; v1 evidência em `orientation.rs:1062–1067`. [C] |
| A-04 | MÉDIO | v3 valida apenas array/limite de `role_evidence`; sem interpretação de alias de evidência. | Plano §7; matriz §3. | `DOCUMENTAL_OK` | `schema.rs:1154–1172` e `tools/manifest_v3.py:983–990`. [C] |
| A-05 | MÉDIO | `shared` é o sexto self derivado; contagem corrigida para 15 sem self / 6 com self; diagnóstico por versão. | Plano §9 e §10; matriz §3 e §5. | `DOCUMENTAL_OK` | Rejeição v1/v2 já reproduzida em D-15S [E-D15S]; classificação exata por leitura de código [C]. |
| A-06 | MÉDIO | Matriz T01–T20 completa; T11; T17/T18/T19 com contagens; T07-P/T08a/T08b. | Plano §10; matriz §3–§5. | `DOCUMENTAL_OK_NAO_EXECUTADO` | Contagens T16–T19 em §5; nenhuma execução em D-15Y. |
| A-07 | BAIXO | D4 exato: template cross, JSON string, papéis fora, igualdade exata; alias-alias preservado. | Plano §8 e §14.2; matriz §6. | `PENDENTE_CONFIRMACAO_OWNER` | `orientation.rs:1183` e `manifest_v2.rs:523–526`; template proposto; confirmação do proprietário pendente. [P] |
| A-08 | BAIXO | “B fecha R-2 totalmente” retirado; B fecha apenas R-2a e quebra 5 aceitos. | Plano §11; matriz §7. | `DOCUMENTAL_OK` | Alternativas A–E; nenhuma escolhida. [C] |
| A-09 | BAIXO | Nomenclatura de O1/O2, `DECLARED`/`EFFECTIVE`, “dedup implícito” e rótulo do relatório corrigidos. | Plano §5, §8, §11, §12; matriz §5–§6. | `DOCUMENTAL_OK` | Correções C-12/C-14/C-15. [X] |

**Nenhum achado ALTO está fechado por execução.** A-01/A-02/A-03 exigem decisão do proprietário ou validação futura; A-02 e A-03 também podem exigir mudança de escopo/implementação. [P]

---

## 3. Correções C-01–C-15

| ID | Origem | Correção | Evidência exigida | Status |
|---|---|---|---|---|
| C-01 | D-15X §10 | Remover a suposta validação de alias de evidência no v3; registrar só formato/limite. | Plano §7; `schema.rs:1154–1172`. | `DOCUMENTAL_OK` |
| C-02 | D-15X §10 | Declarar 5 aceitos + `shared` rejeitado; total 6 com self. | Plano §9; D-15S §4.2. | `DOCUMENTAL_OK` |
| C-03 | D-15X §10 | Erro de `shared` por versão: v1 alias-alias; v2 O1; v3 O2. | Plano §9; código v1/v2/v3. | `DOCUMENTAL_OK` |
| C-04 | D-15X §10 | Substituir “fecha R-2 totalmente” por “fecha R-2a”; B não fecha R-2. | Plano §11. | `DOCUMENTAL_OK` |
| C-05 | D-15X §10 | Criar T11 com definição explícita; declarar `INTRA_ALIAS` como R-2b se fora de D1. | Plano §5 e §10; matriz §4. | `DOCUMENTAL_OK` |
| C-06 | D-15X §10 | Contagens objetivas para T17/T18/T19 e allowlist T19. | Plano §10.2; matriz §5. | `DOCUMENTAL_OK` |
| C-07 | D-15X §10 | Adicionar T07-P (identidade válida + payload inválido/duplicado) para provar precedência. | Plano §10.1; matriz §3. | `DOCUMENTAL_OK` |
| C-08 | D-15X §10 | Cross derivado dos dois lados (T08a/T08b) e composição T12 sem colapsos. | Plano §10.1; matriz §3. | `DOCUMENTAL_OK` |
| C-09 | D-15X §10 | Template D4, papéis, JSON string, comparação exata; T14/T15 por versão. | Plano §6 e §8; matriz §6. | `DOCUMENTAL_OK_CONDICIONAL` |
| C-10 | D-15X §10 | Substituir “nada muda” por resultado por caminho; cobrir v2→v1. | Plano §6; matriz §6. | `DOCUMENTAL_OK_CONDICIONAL` |
| C-11 | D-15X §10 | Definir D1 “plena”: cross-entry ou incluir intra; R-2b. | Plano §4 e §5; matriz §7. | `PENDENTE_OWNER` |
| C-12 | D-15X §10 | Corrigir “dedup implícito” e direção O1/O2. | Plano §5 e §11. | `DOCUMENTAL_OK` |
| C-13 | D-15X §10 | Declarar fronteira de D1 para API pública; R-2c. | Plano §4; matriz §7. | `PENDENTE_OWNER` |
| C-14 | D-15X §10 | Renomear relatório D6 de `d15x` para rótulo próprio; usar `d15y`. | Plano §12. | `DOCUMENTAL_OK_PENDENTE_CONFIRMACAO` |
| C-15 | D-15X §10 | Substituir “em shared, erro alias-alias” pela classificação por versão. | Plano §9; matriz §3. | `DOCUMENTAL_OK` |

**C-09/C-10 são condicionais:** o template exato e a conversão condicional estão documentados, mas a confirmação do proprietário e a execução futura permanecem pendentes. [P]

---

## 4. Matriz T01–T20 — visão compacta

20 IDs exatos. T11 é novo; T07-P/T08a/T08b são subcasos. A definição completa está no plano §10.1. [C]

**Baseline vs alvo:** os vereditos v1 de T01/T02/T07/T08a/T08b/T20 são pós-D1/D2; o v1 atual aceita cross literal. T03/T04/T05/T06/T09/T11/T12 descrevem o comportamento atual por versão. T13/T14 são paridade futura. Nada foi executado. [C]

| ID | Versões | Esperado | Categoria | Tipo |
|---|---|---|---|---|
| T01 | v1,v2,v3 | Rejeita O1 puro. | 0/0/1 | negativo novo |
| T02 | v1,v2,v3 | Rejeita O2 puro; mesmo texto cross de T01. | 0/0/1 | negativo novo |
| T03 | v1,v2,v3 | Rejeita; v1 alias-alias, v2 O1, v3 O2; self derivado em e2. | v1 0/1/1; v2/v3 0/0/1 | regressão |
| T04 | v1 | Rejeita alias-alias efetivo derivado; v2/v3 aceitam (sem derivação). | v1 0/1/0; v2/v3 0/0/0 | negativo novo |
| T05 | v1,v2,v3 | v1 aceita/preserva; v2 descarta; v3 rejeita N31. | 0/0/0; SELF-E | regressão |
| T06 | v1 | v1 aceita/preserva self derivado; v2/v3 n/a. | 0/0/0; SELF-D | regressão |
| T07 | v1,v2,v3 | Aceita aliases disjuntos válidos. | 0/0/0 | positivo novo |
| T07-P | v2,v3 | Rejeita por payload, não por alias; identidade antes de payload. | 0/0/0 | precedência |
| T08a | v1,v2,v3 | v1 rejeita cross O1 derivado; v2/v3 aceitam. | v1 0/0/1; v2/v3 0/0/0 | negativo novo |
| T08b | v1,v2,v3 | v1 rejeita cross O2 derivado; v2/v3 aceitam. | v1 0/0/1; v2/v3 0/0/0 | negativo novo |
| T09 | v1,v2,v3 | Rejeita nome canônico duplicado. | 0/0/0; DUPLICATE_NAME | regressão |
| T10 | v3 | Aceita alias cobrindo slot de profile. | 0/0/0 | positivo novo |
| T11 | v1,v2,v3 | v1/v2 aceitam dedup intra; v3 rejeita. | 0/0/0; INTRA_ALIAS | residual R-2b |
| T12 | v1,v2,v3 | v1/v2 rejeitam cross; v3 rejeita self primeiro. | 0/0/1; SELF-E | negativo novo |
| T13 | v1,v2,v3 | Inversão de ordem preserva veredito e texto/código. | conforme par | paridade |
| T14 | v1,v2,v3 | Paridade Rust/Python para T01–T13 e T20, T11 incluído. | conforme caso | paridade |
| T15 | v1,v2,v3 | Equivalência condicional v2→v1; contraexemplos explícitos. | conforme caso | paridade condicional |
| T16 | v1 | 19: 6 aceitos, 13 rejeitados. | medido | histórico |
| T17 | v2 | 15: 6 aceitos, 9 rejeitados; 15/15 paridade. | medido | histórico |
| T18 | v3 | 74: 0 aceitos, 74 rejeitados; 74 golden-lines. | medido | histórico |
| T19 | v1 | 21: 8 aceitos, 13 rejeitados; 21/21 AGREE. | medido | histórico |
| T20 | v1,v2,v3 | Rejeita alias-alias declarado puro. | 1/1/0 | regressão |

**Nota:** `0/0/1` = DECLARED/EFFECTIVE/CROSS; `SELF-E`/`SELF-D`/`INTRA_ALIAS`/`DUPLICATE_NAME` são rótulos auxiliares fora das três categorias aprovadas. Não somar as colunas. [P]

---

## 5. Contagens e `shared`

| Item | Valor | Evidência |
|---|---|---|
| T16 — fixture v1 | 19 total; 6 aceitos; 13 rejeitados | D-15S §4.2 [E-D15S] |
| T17 — seeds v2 | 15 total; 6 aceitos; 9 rejeitados; 15/15 paridade | `golden/manifest-seeds.json` [E-D15Y] |
| T18 — suite v3 | 74 total; 0 aceitos; 74 rejeitados; 74 golden-lines; 63 fixtures de inventário | D-15S/D-15X [C] |
| T19 — local v1 | 21 total; 8 aceitos; 13 rejeitados; 21/21 AGREE | D-15S §4 [E-D15S] |
| `shared` — v1 | REJECTED alias-alias; DECL 0; EFF 1; CROSS 1; self derivado e2 | D-15S rejeição [E-D15S]; diagnóstico [C] |
| `shared` — v2 | REJECTED O1; DECL 0; EFF 0; CROSS 1; sem derivação | D-15S rejeição [E-D15S]; diagnóstico [C] |
| `shared` — v3 | REJECTED O2; DECL 0; EFF 0; CROSS 1; evidência ignorada | D-15X/D-15Y leitura [C] |

**Correção A-05:** 5 aceitos com self + 1 rejeitado (`shared`) = 6 com self; 15 sem self; não 16. [C]

**Allowlist T19:** `tests/fixtures/identity_alias_cases.json` (19) + `fuzz/regressions/manifests/seed_v1_legacy.json` + `fuzz/regressions/manifests/seed_manifest_valid.json` (2 standalone). Nada fora dessa lista é inventário local. [C]

---

## 6. D4 e T15 — condições verificáveis

### 6.1 D4

Template cross literal em v1/v2:

~~~text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
~~~

- literais decodificados e renderizados por JSON string (`serde_json::to_string` em Rust; `json.dumps(value, ensure_ascii=False)` em Python);
- papéis não entram na mensagem; ordem de `roles` não altera texto;
- comparação exata em UTF-8, sem trim, case folding ou normalização Unicode;
- aspas duplas JSON; sem normalização de glifo; alias-alias existente é preservado, não usa esse template;
- v3 continua com `v3.schema.duplicate_alias`; [P]
- confirmação do proprietário pendente para o template exato. [P]

### 6.2 T15

A conversão v2→v1 só promete mesmo veredito sob T15-C1: `aliases` não vazio; todo `role_evidence.alias` em `aliases`; nenhum self de evidência; nenhum cross declarado/derivado. Fora disso, os contraexemplos são:

| Caso | v2 | v1 | Motivo |
|---|---|---|---|
| Evidência fora de `aliases`. | aceita | rejeita | `role_evidence alias ... is not among aliases`. |
| Evidência self com `aliases` não vazio. | aceita (descarta self) | rejeita | alias de evidência fora de `aliases` após descarte. |
| `aliases` vazio + evidência = nome de outra entrada. | aceita | rejeita cross | v1 deriva alias e encontra O1/O2. |
| `aliases` vazio + evidência = alias de outra entrada. | aceita | rejeita alias-alias | v1 deriva alias efetivo. |
| `aliases` vazio + evidência = próprio nome. | aceita | aceita | veredito igual, dados efetivos diferentes. |

**T15 não promete equivalência semântica global.** [C]

---

## 7. Critérios C1–C9 e decisões

| ID | Critério | Status | Evidência / restrição |
|---|---|---|---|
| C1 | Escopo de D1 definido (cross-entry ou incluir intra). | `PENDENTE_OWNER` | D1-A vs D1-S; `DEC-INTRA`; R-2b. |
| C2 | Fronteira da API pública definida. | `PENDENTE_OWNER` | R-2c; `DEC-API`; campos públicos e construtor Python. |
| C3 | Matriz T01–T20 completa, T11, contagens exatas. | `DOCUMENTAL_OK_NAO_EXECUTADO` | Plano §10; T16–T19 em §5. |
| C4 | Conversão v2→v1 com resultado por versão. | `DOCUMENTAL_OK_CONDICIONAL` | T15-C1 e contraexemplos; não executado. |
| C5 | Texto D4 exato e normalizado. | `PENDENTE_CONFIRMACAO_OWNER` | Template §6.1; confirmação pendente. |
| C6 | D6 executado ou risco aceito. | `PENDENTE_AUTORIZACAO` | Nenhuma execução; allowlist e contagens registradas. |
| C7 | R-2a decidido (A–E) ou adiado. | `PENDENTE_OWNER` | Nenhuma alternativa escolhida. |
| C8 | D7 e B3.6 separados. | `MANTIDO` | B3.6 `BLOCKED`; nenhuma autorização emitida. |
| C9 | Nenhuma cobertura externa afirmada. | `DOCUMENTADO` | Universo externo desconhecido; 21 locais não são universais. |

### 7.1 D1–D7 após a reconciliação

| Decisão | Status | Observação |
|---|---|---|
| D1 | `APPROVED_SCOPE_PENDING` | Aprovada como cross-entry; D1-A/D1-S pendentes; R-2c. |
| D2 | `APPROVED_NOT_IMPLEMENTED` | V1-IN; implementação não autorizada. |
| D3 | `APPROVED_R2A_PENDING` | V3-TARGET; self é R-2a, sem escolha. |
| D4 | `APPROVED_TEXT_PENDING` | E-REUSE; template exato aguarda confirmação. |
| D5 | `DOCUMENTAL_COMPLETE_NOT_EXECUTED` | T-FULL; matriz 20 IDs; nenhuma execução. |
| D6 | `PENDING_AUTHORIZATION` | INV-LOCAL; não executado. |
| D7 | `MAINTAINED` | AUTH-LATER; B3.6 bloqueado. |

### 7.2 Decisões adicionais

| ID | Decisão | Status |
|---|---|---|
| `DEC-INTRA` | D1 inclui intra-entrada? | `PENDING_OWNER` |
| `DEC-API` | D1 é admissão ou system-wide? | `PENDING_OWNER` |
| `DEC-CONV` | Aceita equivalência condicional v2→v1? | `PENDING_OWNER` |
| `DEC-D4` | Confirma template exato/JSON string? | `PENDING_OWNER` |
| `DEC-R2A` | Alternativa A–E para self? | `PENDING_OWNER` |
| `DEC-D6` | Executar ou aceitar risco local? | `PENDING_AUTORIZACAO` |
| `DEC-B3.6` | Liberar B3.6? | `BLOCKED` |

---

## 8. Verificação final e veredito

| Item | Esperado |
|---|---|
| Documentos novos | plano revisão-01 + esta matriz, somente |
| Untracked antes / depois | 88 / 90 |
| Tracked modificados | nenhum |
| Índice / staged | vazio / 0 |
| Stash | vazio |
| Branch / HEAD | `feat/hpsi-v0.2-p0-4-smollm2-t0` / `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Predecessores | hashes, bytes e linhas inalterados |
| Código/testes/fixtures/contratos/workflows | nenhuma alteração |
| Migração / B3.6 / commit / push | nenhum |

**`RECONCILIATION_COMPLETE_WITH_RESTRICTIONS`**

A reconciliação documental está completa; R-2 permanece `OPEN`, R-2a `PENDING_OWNER_DECISION`, R-2b/R-2c `OPEN`, B3.6 `BLOCKED` e implementação `NOT_AUTHORIZED`. Nenhuma decisão do proprietário foi presumida. [P]

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."
