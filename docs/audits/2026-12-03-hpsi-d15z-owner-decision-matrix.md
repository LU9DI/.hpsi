# D-15Z — Matriz consolidada de decisões do proprietário para R-2

- **Data:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `OWNER_DECISION_MATRIX_ONLY_IMPLEMENTATION_NOT_AUTHORIZED`
- **Natureza:** matriz documental e somente leitura analítica. Não implementa, não altera código, testes, fixtures, contratos, workflows ou parsers, não executa migração, não faz commit/push e não libera B3.6.
- **Veredito:** `DOSSIER_READY_WITH_RESTRICTIONS`
- **R-2:** `OPEN`
- **R-2a:** `PENDING_OWNER_DECISION`
- **R-2b:** `OPEN`
- **R-2c:** `OPEN`
- **B3.6:** `BLOCKED`
- **Implementação:** `NOT_AUTHORIZED`

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 1. Como usar esta matriz

Esta matriz é o anexo operacional do dossiê `docs/audits/2026-12-03-hpsi-d15z-owner-decision-dossier.md`. Ela responde a quatro perguntas por decisão:

1. Qual é a decisão e quais alternativas existem?
2. Qual é a recomendação técnica e qual é a consequência de cada caminho?
3. Que evidência existe e que evidência falta?
4. Quem decide e o que continua bloqueado?

**A matriz não decide.** Ela não preenche `OWNER_DECISION`, não autoriza implementação e não transforma recomendação em aprovação. A leitura correta de cada card é:

| Campo | Significado |
|---|---|
| `OWNER_DECISION` | sempre `PENDING_OWNER_DECISION` nesta etapa |
| `IMPLEMENTATION_AUTHORIZATION` | sempre `NOT_AUTHORIZED` nesta etapa |
| `Recomendação técnica` | sugestão do planejamento, não escolha |
| `Evidência disponível` | o que foi lido, medido ou registrado |
| `Evidência faltante` | o que não existe ou não foi executado |
| `Dependências` | o que precisa estar decidido antes de implementar |

**Nenhum teste, parser, CLI, fuzz, benchmark ou migração foi executado.** [E-D15Z]

---

## 2. Base aprovada e integridade

### 2.1 Estado aprovado

| ID | Status registrado | Conteúdo vinculante | Ainda aberto |
|---|---|---|---|
| D1 | `APPROVED_SCOPE_PENDING` | `A — unicidade cross-entry`; nenhum alias coincide com `name` ou alias de outra entrada, nas duas ordens | `D1-A` versus `D1-S`; R-2c |
| D2 | `APPROVED_NOT_IMPLEMENTED` | `V1-IN`; v1 entra na correção; quebra documentada | implementação |
| D3 | `APPROVED_R2A_PENDING` | `V3-TARGET`; v1 segue D2; v2 descarta; v3 recusa N31 | R-2a A–E |
| D4 | `APPROVED_TEXT_PENDING` | `E-REUSE`; v3 mantém `v3.schema.duplicate_alias`; v1/v2 usam texto estável cross | confirmação do template |
| D5 | `DOCUMENTAL_COMPLETE_NOT_EXECUTED` | `T-FULL`; matriz T01–T20 | execução futura |
| D6 | `PENDING_AUTHORIZATION` | `INV-LOCAL`; inventário local, somente leitura, sem rede | executar ou aceitar o risco |
| D7 | `MAINTAINED` | `AUTH-LATER`; implementação exige autorização separada | autorização não emitida |

D2/D3/D5/D7 estão aprovadas e não são reabertas por esta matriz. D1 e D4 têm escopo/texto pendentes. [C]

### 2.2 Fontes e hashes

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

Os nove predecessores conferem em bytes, linhas e SHA-256 com o registro da D-15Y. Nenhum foi reescrito. [E-D15Z]

### 2.3 Classes de evidência

`[E-D15Z]` medido nesta etapa; `[E-D15S]`/`[E-D15R]` histórico preservado; `[C]` inspeção estática; `[I]` inferência; `[U]` não verificado; `[X]` divergência documental; `[R]` risco residual; `[P]` planejamento/recomendação. **Não houve execução em runtime.** [E-D15Z]

---

## 3. Decisões obrigatórias — cards completos

### 3.1 D1 — `D1-A` versus `D1-S`

| Campo | Conteúdo |
|---|---|
| **ID** | `D1` |
| **Alternativas** | `D1-A` — garantia apenas na admissão documental; `D1-S` — garantia sistêmica, incluindo construção pública e aplicação |
| **Recomendação técnica** | `[P]` `D1-A`; menor mudança compatível; R-2c continua aberto |
| **Consequência** | `D1-A`: sem quebra de API, mas `ArchitectureFacts` construído à mão, `apply_architecture_roles` e `ArchitectureOracle.__init__` ficam fora da garantia; `D1-S`: cobre todos os caminhos, mas exige encapsulamento/construtor/validação no consumo e pode quebrar API |
| **Evidência disponível** | `ArchitectureFacts` campos públicos (`orientation.rs:541`, `:689`); `from_json` (`:881`); despacho v2 (`:896–898`); aliases/evidência (`:998–1102`); duplicata/cross (`:1169–1187`); `apply_architecture_roles` (`model_import.rs:342`); Python `__init__` (`:486–501`), `load` (`:528`), `load_document` (`:537`); v2 `build_v1_facts` (`manifest_v2.rs:921–988`); v3 (`schema.rs:823–848`) |
| **Evidência faltante** | Inventário externo; uso real de construção direta; política de API; autorização; nenhum teste executado para D1 |
| **Dependências** | D2 e D3 já aprovadas; se `D1-S`, depende de `DEC-API`; R-2c continua aberto |
| **OWNER_DECISION** | `PENDING_OWNER_DECISION` |
| **IMPLEMENTATION_AUTHORIZATION** | `NOT_AUTHORIZED` |

**Cobertura de `D1-A`:** parsers v1/v2/v3 e `load`/`load_document` Python. **Fora:** construção direta de `ArchitectureFacts`, `apply_architecture_roles`, `ArchitectureOracle.__init__` e factory pública. `D1-A` não é “todo o sistema”. [C]

**Mecanismos possíveis de `D1-S`:** validação no consumo; campos privados/construtor falível; tipo validado separado; híbrido. A escolha é `DEC-API`, condicional a `D1-S`, e não é feita aqui. [P]

### 3.2 `DEC-INTRA` — alias duplicado dentro da mesma entrada

| Campo | Conteúdo |
|---|---|
| **ID** | `DEC-INTRA` |
| **Alternativas** | `INTRA-1` — manter dedup implícita em v1/v2; `INTRA-2` — rejeitar em todas as versões; `INTRA-3` — formalizar o comportamento específico por versão |
| **Recomendação técnica** | `[P]` `INTRA-1`; menor risco e nenhum fixture local muda; R-2b permanece `OPEN` |
| **Consequência** | `INTRA-1`: v1/v2 deduplicam e aceitam, v3 rejeita, assimetria permanece; `INTRA-2`: uniformiza, mas quebra documentos hoje aceitos e exige texto/código novo em v1/v2; `INTRA-3`: runtime não muda e a assimetria vira política declarada, mas R-2b não fecha |
| **Evidência disponível** | v1 Rust `parsed.sort(); parsed.dedup()`; Python `sorted(set(...))`; v2 dedup; v3 `v3.schema.duplicate_alias` (`schema.rs:823–830`, `:1154–1172`; `manifest_v3.py:786–803`, `:983–990`); T11 na matriz D-15Y |
| **Evidência faltante** | Inventário externo com intra-alias; decisão de política; texto/código para `INTRA-2`; nenhuma execução |
| **Dependências** | D1 (escopo); não é self-alias nem alias-alias; não substitui R-2a |
| **OWNER_DECISION** | `PENDING_OWNER_DECISION` |
| **IMPLEMENTATION_AUTHORIZATION** | `NOT_AUTHORIZED` |

`INTRA_ALIAS` é o mesmo literal repetido na lista `aliases` da mesma entrada. Pode ser diferente do `name`; portanto, não é self-alias. Também não é colisão entre entradas; portanto, não é alias-alias. [C]

Se `INTRA-2` for escolhida, v1/v2 precisam de diagnóstico próprio; não se pode reutilizar o template cross, que nomeia duas entradas e um nome canônico. v3 não muda. [P]

### 3.3 D4 — template exato do diagnóstico cross literal

| Campo | Conteúdo |
|---|---|
| **ID** | `D4` |
| **Alternativas** | confirmar o template; rejeitar o template; extensão opcional `DEC-D4-ALIAS-ALIAS` (não é D4) |
| **Recomendação técnica** | `[P]` confirmar o template exato, sob `E-REUSE`, sem código novo e com alias-alias preservado |
| **Consequência** | confirmar: texto fica normativo para v1/v2 e T13/T14 ganham critério objetivo, ainda não executado; rejeitar: texto cross permanece indefinido e T13/T14/migração ficam bloqueados |
| **Evidência disponível** | Template definido abaixo; `serde_json`/`json.dumps` em `orientation.rs:1183` e `manifest_v2.rs:523–526`; v1 `:1062–1067`; v3 texto atual |
| **Evidência faltante** | Confirmação do proprietário; paridade executada para aspas, barra invertida, controles e Unicode; nenhum teste executado |
| **Dependências** | D1, D2, D5; `DEC-D4-ALIAS-ALIAS` é separada e opcional |
| **OWNER_DECISION** | `PENDING_OWNER_DECISION` |
| **IMPLEMENTATION_AUTHORIZATION** | `NOT_AUTHORIZED` |

Template exato para v1/v2:

~~~text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
~~~

Regras:

- `<alias>` é o literal em disputa; `<alias_entry>` é quem o declarou; `<canonical_entry>` é a entrada cujo `name` coincide.
- Papéis não entram na mensagem; a ordem dos `roles` não altera veredito nem texto.
- Os três valores são JSON string: Rust `serde_json::to_string`; Python `json.dumps(value, ensure_ascii=False)`.
- Comparação exata em UTF-8, sem `trim`, sem case folding e sem normalização Unicode; não se converte aspas simples em duplas.
- Esse template é somente cross literal. Alias-alias permanece inalterado: v1 `alias "<alias>" is declared twice, by "<e1>" and "<e2>"; one name belongs to one parameter`; v2 `alias "<alias>" is declared more than once`; v3 `v3.schema.duplicate_alias`.

Exemplos são requisitos de teste, não resultado executado. Nomes não-ASCII e de controle exigem paridade futura explícita; não se presume igualdade. [P]

### 3.4 Conversão `v2→v1`

| Campo | Conteúdo |
|---|---|
| **ID** | `CONV` (política de conversão v2→v1) |
| **Alternativas** | `CONV-STRICT` — recusar conversão com perda; `CONV-REPORT` — permitir e relatar perdas; `CONV-EQUIV` — só admitir `T15-C1` |
| **Recomendação técnica** | `[P]` `CONV-EQUIV`, com `T15-C1` como condição suficiente e recusa explícita fora dela |
| **Consequência** | strict: bloqueia documentos v2 hoje aceitos; report: permite tentar, mas o v1 pode rejeitar e o relatório não autoriza mutação; equiv: recusa o que não for comprovadamente equivalente, com preflight comum e testável |
| **Evidência disponível** | `build_v1_facts` (`manifest_v2.rs:921–988`) chama o v1 (`:987`); v2 Python `_load_v2` (`:714`); v1 evidência (`orientation.rs:1062–1067`); contraexemplos da D-15Y |
| **Evidência faltante** | Política de perda; decisão do proprietário; fixture v2→v1; execução futura; inventário externo |
| **Dependências** | D1, D4, D2; D5 fornece T15; não promete equivalência global |
| **OWNER_DECISION** | `PENDING_OWNER_DECISION` |
| **IMPLEMENTATION_AUTHORIZATION** | `NOT_AUTHORIZED` |

`T15-C1`: `aliases` não vazio; todo `role_evidence.alias` em `aliases`; nenhuma evidência self; nenhum cross declarado/derivado; nenhuma entrada relevante descartada pela reconstrução. Fora de `T15-C1`, não há promessa de mesmo veredito. [C]

**Contraexemplos:** evidência fora de `aliases` (v2 aceita, v1 rejeita); self com `aliases` não vazio (v2 aceita/descarta, v1 rejeita); `aliases` vazio + evidência = nome de outra entrada (v2 aceita, v1 rejeita cross); `aliases` vazio + evidência = alias de outra entrada (v2 aceita, v1 rejeita alias-alias); `aliases` vazio + evidência = próprio nome (ambos aceitam, mas dados efetivos diferem). [C]

### 3.5 R-2a — alternativas A–E para self-alias

| Campo | Conteúdo |
|---|---|
| **ID** | `R-2a` |
| **Alternativas** | A manter v1 aceitando; B v1 rejeitar como v3; C v2/v3 aceitarem; D normalizar no gerador/importador; E adiar e declarar residual |
| **Recomendação técnica** | `[P]` sem recomendação única: A preserva compatibilidade e mantém R-2a aberto; B é a única que fecha R-2a, mas quebra 5 aceitos; C conflita com D3; D não corrige leitura; E é adiamento explícito |
| **Consequência** | A: sem mudança, assimetria v1/v2/v3 permanece; B: uniformiza v1/v3, quebra 5 fixtures aceitos e só fecha R-2a; C: relaxa v3 e conflita com V3-TARGET; D: reduz novos casos, não corrige documentos já emitidos; E: sem mudança, residual declarado |
| **Evidência disponível** | v1 aceita self explícito/derivado; v2 descarta; v3 rejeita N31; fixture v1 19 casos, 6 aceitos/13 rejeitados; 5 aceitos com self + `shared` rejeitado; `shared` é sexto self derivado, não sexto aceito; 15 sem self/6 com self |
| **Evidência faltante** | Universo externo; preferência entre compatibilidade e uniformidade; texto/código de B; avaliação de C; nenhuma execução |
| **Dependências** | D2 (v1) e D3 (v3); não fecha R-2 |
| **OWNER_DECISION** | `PENDING_OWNER_DECISION` |
| **IMPLEMENTATION_AUTHORIZATION** | `NOT_AUTHORIZED` |

**Alternativas:**

| Alternativa | Descrição | Fecha R-2a? | Não significa |
|---|---|---|---|
| A | v1 mantém aceitação/preservação; v2 descarta; v3 rejeita | não | que R-2 fechou |
| B | v1 rejeita self como v3; v2 descarta; v3 rejeita | sim, apenas R-2a | fechar R-2 totalmente |
| C | v1 aceita; v2/v3 passam a aceitar | sim, por relaxamento | compatível com D3 |
| D | gerador/importador remove self; parsers não mudam | não | corrigir documentos existentes |
| E | adiar e declarar residual | não | autorização para implementar |

**Contagem correta:** 15 casos sem self; 6 com self = 5 aceitos + 1 rejeitado (`shared`). O valor 16 estaria errado. `shared_alias_across_identities` é rejeitado em todas as versões; não é um sexto aceito. [E-D15S]

**Não foi criada uma alternativa F.** [C]

### 3.6 D6 — inventário local

| Campo | Conteúdo |
|---|---|
| **ID** | `D6` |
| **Alternativas** | `D6-A` aceitar inventário local com limitações; `D6-B` segunda reconciliação local dos 21; `D6-C` critérios adicionais antes da migração |
| **Recomendação técnica** | `[P]` `D6-B`, segunda reconciliação local somente leitura, com hashes e classificação por arquivo, sem rede |
| **Consequência** | A: nenhuma execução nova, risco histórico aceito; B: valida drift local, não cobre externo; C: mais rigor, pode bloquear indefinidamente |
| **Evidência disponível** | 21 manifestos locais: 19 fixture + 2 standalone; 8 aceitos/13 rejeitados; 21/21 AGREE (histórico); allowlist com `identity_alias_cases.json`, `seed_v1_legacy.json`, `seed_manifest_valid.json` |
| **Evidência faltante** | Inventário externo completo; segunda reconciliação executada; hashes/parse atuais; autorização; nenhuma rede |
| **Dependências** | independente das escolhas de contrato, mas condiciona a migração; D2 já aprovada |
| **OWNER_DECISION** | `PENDING_OWNER_DECISION` |
| **IMPLEMENTATION_AUTHORIZATION** | `NOT_AUTHORIZED` |

`D6` já está aprovada como `INV-LOCAL`; a execução continua sem autorização. Os 21 manifestos locais não são inventário universal. Nenhum serviço externo foi acessado. [C]

---

## 4. Mapa C1–C9

| ID | Critério | Status | Evidência | Não pode ser afirmado |
|---|---|---|---|---|
| C1 | Escopo de D1 definido (cross-entry ou incluir intra) | `PENDENTE_OWNER` | `D1-A`/`D1-S`; `DEC-INTRA`; R-2b | que D1 cobre intra |
| C2 | Fronteira da API pública definida | `PENDENTE_OWNER` | R-2c; `DEC-API`; campos públicos; `__init__` | que D1-A cobre construção/aplicação |
| C3 | Matriz T01–T20 completa, T11, contagens exatas | `DOCUMENTAL_COMPLETE_NOT_EXECUTED` | D-15Y §10; T01–T20; 20 IDs | que algum teste foi executado |
| C4 | Conversão v2→v1 com resultado por versão | `DOCUMENTAL_OK_CONDICIONAL` | `T15-C1`; contraexemplos; `build_v1_facts` | equivalência semântica global executada |
| C5 | Texto D4 exato e normalizado | `PENDENTE_CONFIRMACAO_OWNER` | template §3.3; confirmação do proprietário | paridade Rust/Python executada |
| C6 | D6 executado ou risco aceito | `PENDENTE_AUTORIZACAO` | 21 locais; allowlist; nenhuma execução | cobertura externa |
| C7 | R-2a decidido (A–E) ou adiado | `PENDENTE_OWNER` | cinco alternativas; nenhuma escolhida | que R-2a fechou |
| C8 | D7 e B3.6 separados | `MANTIDO` | B3.6 `BLOCKED`; nenhuma autorização | que B3.6 pode iniciar |
| C9 | Nenhuma cobertura externa afirmada | `DOCUMENTADO` | universo externo desconhecido; 21 locais não universais | cobertura de consumidores externos |

**Nenhum critério é declarado satisfeito sem evidência concreta.** C3 é documental e não executado; C4 é condicional; C1/C2/C5/C7 são decisões do proprietário; C6 é autorização; C8/C9 são limites documentados. [C]

---

## 5. Mapa C-01–C-15

| ID | Origem | Correção | Evidência | Status |
|---|---|---|---|---|
| C-01 | D-15X A-01 | D1 é invariante de admissão, não “todo o sistema” | `orientation.rs:541,689,881`; `apply_architecture_roles` `model_import.rs:342`; Python `:486` | documentado; `D1-A`/`D1-S` pendente |
| C-02 | D-15X A-01 | API pública explicitada como fora de `D1-A` | campos públicos; `apply_architecture_roles`; `ArchitectureOracle.__init__` | documentado; R-2c aberto |
| C-03 | D-15X A-02 | `INTRA_ALIAS` nomeado; R-2b | v1 dedup; v3 schema; fixture | documentado; decisão pendente |
| C-04 | D-15X A-02 | T11 criado, sem renumerar T12–T20 | matriz D-15Y §4 | documental |
| C-05 | D-15X A-03 | T15 deixa de prometer veredito global | `T15-C1`; contraexemplos | condicional; não executado |
| C-06 | D-15X A-03 | conversão v2→v1 pode rejeitar | `manifest_v2.rs:921–988`; v1 `orientation.rs:1062–1067` | documentado; não executado |
| C-07 | D-15X A-04 | v3 só valida array/limite de `role_evidence` | `schema.rs:1154–1172`; `manifest_v3.py:983–990` | documentado |
| C-08 | D-15X A-05 | `shared` é sexto self derivado, não sexto aceito | D-15S; fixture | documentado |
| C-09 | D-15X A-05 | contagem 15 sem self / 6 com self | D-15S | documentado |
| C-10 | D-15X A-06 | T01–T20 completos; T07-P/T08a/T08b | D-15Y §10 | documental; não executado |
| C-11 | D-15X A-06 | T16–T19 com contagens e allowlist | D-15Y §10; D-15S | documental |
| C-12 | D-15X A-07 | D4 template exato e JSON string | D-15Y §8; `orientation.rs:1183`; `manifest_v2.rs:523–526` | pendente confirmação |
| C-13 | D-15X A-07 | papéis fora da mensagem; igualdade exata | D-15Y §8; template | documentado |
| C-14 | D-15X A-08 | “B fecha R-2 totalmente” retirado | D-15Y §9 | documentado |
| C-15 | D-15X A-09 | nomenclatura e rótulos corrigidos | D-15Y §4–§8 | documentado |

---

## 6. Matriz T01–T20

20 IDs. T11 é novo; T07-P/T08a/T08b são subcasos. Nada foi executado. [C]

| ID | Versões | Esperado | Categoria | Tipo |
|---|---|---|---|---|
| T01 | v1,v2,v3 | Rejeita O1 puro. | 0/0/1 | negativo novo |
| T02 | v1,v2,v3 | Rejeita O2 puro; mesmo texto cross de T01. | 0/0/1 | negativo novo |
| T03 | v1,v2,v3 | Rejeita; v1 alias-alias, v2 O1, v3 O2; self derivado em e2. | v1 0/1/1; v2/v3 0/0/1 | regressão |
| T04 | v1 | Rejeita alias-alias efetivo derivado; v2/v3 aceitam sem derivação. | v1 0/1/0; v2/v3 0/0/0 | negativo novo |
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

## 7. Contagens e allowlist

| Conjunto | Total | Aceitos | Rejeitados | Evidência |
|---|---:|---:|---:|---|
| Fixture v1 `identity_alias_cases.json` | 19 | 6 | 13 | `[E-D15S]`; 520 linhas; SHA-256 `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` |
| Seeds v2 `fuzz/regressions/manifests` | 15 | 6 | 9 | 15/15 paridade; `[E-D15S]/[E-D15Y]` |
| Suite v3 `cases.json` | 74 | 0 | 74 | 74 golden-lines; `[E-D15S]` |
| Manifestos locais v1 | 21 | 8 | 13 | 21/21 AGREE; `[E-D15S]` |

**Self-alias:** 15 sem self; 6 com self (5 aceitos + 1 rejeitado, `shared`). **Cross:** 1 caso (`shared`), com diagnóstico variável por versão. [E-D15S]

**Allowlist T19:** `tests/fixtures/identity_alias_cases.json` (19) + `fuzz/regressions/manifests/seed_v1_legacy.json` + `fuzz/regressions/manifests/seed_manifest_valid.json` (2 standalone). [C]

---

## 8. Dependências e sequência

### 8.1 Grafo

~~~text
[baseline congelado: branch/HEAD/90 untracked]
                |
    +-----------+---------------------------+
    |           |                           |
[D1-A/D1-S]  [DEC-INTRA]                  [D6-A/B/C]
    |           |                           |
[DEC-API]   [R-2a A-E]                  [inventário local]
    |           |                           |
    +-----------+-----------+---------------+
                            |
                  [consolidação do contrato]
                            |
                [atualização do plano R-2]
                            |
                  [inventário de impacto]
                            |
              [pedido de autorização de implementação]
                            |
                  [D7: autorização específica]
                            |
                     [implementação]
                            |
                 [testes e paridade futura]
                            |
                [auditoria independente]
                            |
              [fechamento de R-2 + liberação de B3.6]
~~~

`D4` e a política de conversão entram na consolidação do contrato; D2/D3/D5/D7 já aprovadas alimentam o grafo, mas não substituem as escolhas abertas.

### 8.2 Dependências por decisão

| Decisão | Depende de | Por quê |
|---|---|---|
| D1 | D2, D3 | A plena pressupõe v1 no escopo e self definido; a fronteira D1-A/D1-S ainda não foi escolhida |
| `DEC-API` | D1 | Só existe se D1-S; define o mecanismo de garantia |
| `DEC-INTRA` | D1 | A categoria é separada, mas o escopo de D1 influencia a política |
| D4 | D1, D2, D5 | O texto depende do escopo, da versão e dos testes |
| Conversão | D1, D4, D2 | O texto e o escopo decidem o que é perda representável |
| R-2a | D2, D3 | D2 decide a evolução do v1; D3 fixa o alvo do v3 |
| D6 | independente, mas condiciona a migração | O inventário local informa a quebra, sem cobrir o externo |
| D7 | D1–D6 e plano atualizado | A autorização precisa nomear escopo, arquivos, testes e baseline |

### 8.3 Sequência

1. Proprietário decide D1, `DEC-INTRA`, D4, conversão, R-2a e D6.
2. Se D1-S, decide `DEC-API`.
3. Consolida o contrato com as decisões registradas; nenhuma decisão é presumida.
4. Atualiza o plano R-2 e o inventário de impacto; nenhuma implementação.
5. Se D6-B, executa a segunda reconciliação local somente leitura, com autorização específica.
6. Solicita autorização de implementação nomeando arquivos, comportamentos, testes, baseline e escopo.
7. Implementa somente após D7.
8. Executa testes e paridade.
9. Auditoria independente.
10. Só então, se todos os critérios fecharem, R-2 pode ser declarado fechado e B3.6 pode ser considerada; nenhuma dessas etapas é automática.

**R-2a não é suficiente para fechar R-2.** B fecha apenas R-2a. D1, `DEC-INTRA`, D4, conversão e D6 continuam independentes.

---

## 9. Status final e gates

### 9.1 Status

| Item | Status |
|---|---|
| R-2 | `OPEN` |
| R-2a | `PENDING_OWNER_DECISION` |
| R-2b | `OPEN` |
| R-2c | `OPEN` |
| B3.6 | `BLOCKED` |
| D1 | `APPROVED_SCOPE_PENDING` |
| D2 | `APPROVED_NOT_IMPLEMENTED` |
| D3 | `APPROVED_R2A_PENDING` |
| D4 | `APPROVED_TEXT_PENDING` |
| D5 | `DOCUMENTAL_COMPLETE_NOT_EXECUTED` |
| D6 | `PENDING_AUTHORIZATION` |
| D7 | `MAINTAINED` |
| Implementação | `NOT_AUTHORIZED` |

### 9.2 Gates de entrega

| Gate | Esperado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Novos documentos | 2: dossiê e esta matriz |
| Untracked antes | 90 |
| Untracked depois | 92 |
| Tracked modificados | nenhum |
| Índice | vazio |
| Stash | vazio |
| Código/testes/fixtures/contratos/workflows | inalterados |
| Execução de testes/fuzz/CLI | nenhuma |
| Commit/push/migração/rede | nenhuma |
| `OWNER_DECISION` | `PENDING_OWNER_DECISION` em todos os cards |
| `IMPLEMENTATION_AUTHORIZATION` | `NOT_AUTHORIZED` em todos os cards |

**Nenhum gate autoriza implementação.** A entrega documental prova apenas que o dossiê e a matriz foram escritos e que os predecessores permaneceram intactos.

### 9.3 Critérios para considerar a matriz completa

1. Seis decisões obrigatórias presentes, com os nove campos exigidos.
2. Todos os `OWNER_DECISION` em `PENDING_OWNER_DECISION`; todos os `IMPLEMENTATION_AUTHORIZATION` em `NOT_AUTHORIZED`.
3. C1–C9 e C-01–C-15 mapeados, sem declarar satisfeito o que não tem evidência.
4. T01–T20 e contagens preservados exatamente.
5. R-2 `OPEN`; R-2a `PENDING_OWNER_DECISION`; R-2b/R-2c `OPEN`; B3.6 `BLOCKED`.
6. Apenas dois documentos novos; 90 untracked anteriores e nove predecessores preservados.
7. Nenhuma implementação, teste, execução, migração, commit, push ou operação remota.

---

## 10. Riscos e limitações

| Risco | Estado | O que não pode ser afirmado |
|---|---|---|
| Universo externo desconhecido | `[R]` | que a quebra v1 é nula ou quantificada |
| Self-alias em v1 | `[R]` | que R-2 está fechado |
| Intra-alias em v1/v2 | `[R]` | que a deduplicação é inofensiva em todo consumidor |
| API pública | `[R]` | que D1-A cobre construção direta ou aplicação |
| Conversão v2→v1 | `[R]` | equivalência semântica global |
| Texto D4 não executado | `[U]` | paridade Rust/Python para todos os nomes |
| D6 não executado | `[U]` | cobertura local atual ou externa |
| T01–T20 não executados | `[U]` | qualquer resultado de teste, fuzz, CLI, benchmark ou migração |

---

## 11. Veredito

**`DOSSIER_READY_WITH_RESTRICTIONS`**

A matriz está pronta para decisão do proprietário, com restrições:

1. Consolida D1-A/D1-S, `DEC-INTRA`, D4, conversão, R-2a A–E e D6.
2. Preserva D2/D3/D5/D7 como aprovadas e não as reabre.
3. Não escolhe alternativa, não preenche `OWNER_DECISION` e não autoriza implementação.
4. R-2 permanece `OPEN`; R-2a `PENDING_OWNER_DECISION`; R-2b/R-2c `OPEN`; B3.6 `BLOCKED`.
5. As restrições são reais: sem inventário externo, sem runtime, sem texto D4 executado, sem conversão executada, sem D6 executado e sem auditoria independente.

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

*Fim da matriz D-15Z.*
