# D-15Z — Dossiê consolidado de decisões do proprietário para R-2

- **Data:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `OWNER_DECISION_DOSSIER_ONLY_IMPLEMENTATION_NOT_AUTHORIZED`
- **Natureza:** dossiê documental e somente leitura analítica. Este documento **não** implementa, **não** altera código, testes, fixtures, contratos, workflows ou parsers, **não** executa migração, **não** faz commit/push e **não** libera B3.6.
- **Veredito:** `DOSSIER_READY_WITH_RESTRICTIONS`
- **R-2:** `OPEN`
- **R-2a:** `PENDING_OWNER_DECISION`
- **R-2b:** `OPEN`
- **R-2c:** `OPEN`
- **B3.6:** `BLOCKED`
- **Implementação:** `NOT_AUTHORIZED`

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 1. Resumo executivo

Este dossiê consolida, em uma única leitura, o que já foi aprovado, o que continua pendente e o que não pode ser decidido por inferência técnica. Ele não substitui a decisão do proprietário e não transforma recomendação em aprovação.

A base aprovada permanece:

- D2 = `V1-IN`; D3 = `V3-TARGET`; D5 = `T-FULL`; D6 = `INV-LOCAL`; D7 = `AUTH-LATER`.
- D1 = `A — unicidade cross-entry`, mas com **escopo de fronteira ainda pendente** (`D1-A` versus `D1-S`).
- D4 = `E-REUSE`, mas com **template exato ainda pendente de confirmação**.

As seis decisões obrigatórias deste dossiê são:

1. `D1-A` versus `D1-S` — a garantia de unicidade é só de admissão documental ou sistêmica?
2. `DEC-INTRA` — o que fazer com alias duplicado dentro da mesma entrada?
3. `D4` — confirmar o template exato de diagnóstico cross literal?
4. Conversão `v2→v1` — rejeitar perdas, permitir com relatório ou só admitir o subconjunto equivalente?
5. `R-2a` — qual das cinco alternativas A–E para self-alias?
6. `D6` — aceitar o inventário local, refazê-lo ou exigir critérios adicionais?

Nenhuma alternativa foi escolhida nesta etapa. Todos os campos `OWNER_DECISION` permanecem `PENDING_OWNER_DECISION`; todos os campos `IMPLEMENTATION_AUTHORIZATION` permanecem `NOT_AUTHORIZED`.

**Restrição central:** a decisão sobre R-2a não fecha R-2. B fecha apenas R-2a, não R-2. O universo externo de consumidores continua desconhecido e os 21 manifestos locais não são inventário universal.

---

## 2. Baseline, integridade e fontes

### 2.1 Gate de abertura

| Verificação | Valor observado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Índice (`git diff --cached`) | vazio |
| Tracked modificados | nenhum |
| `git status --porcelain` | 90 entradas, todas `??` |
| Untracked antes da escrita | 90 |
| Stash | vazio |
| Novos untracked esperados após a entrega | 92 |

O baseline coincide com a expectativa de D-15Z. Nenhum arquivo foi descartado, corrigido ou revertido. [E-D15Z]

### 2.2 Fontes normativas e hashes medidos

| Documento | Bytes | Linhas | SHA-256 | Situação |
|---|---:|---:|---|---|
| D-15R revision-01 (`2026-12-02-hpsi-d15r-self-alias-reconciliation-revision-01.md`) | 22073 | 309 | `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` | confere |
| D-15S (`2026-12-03-hpsi-d15s-independent-d15r-audit.md`) | 29157 | 363 | `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c` | confere |
| D-15T revision-02 (`2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-02.md`) | 38025 | 573 | `df336826b4c94baaf12939a396b5d0189dacf3c220601190db4e89fd88fb64cb` | confere |
| D-15U (`2026-12-03-hpsi-d15u-d15r-d15s-documentary-errata.md`) | 17681 | 303 | `2d2dc5e7cc9c952830c49589fa82b0988148be1b049bcebae0dec7b74c3b6add` | confere |
| D-15V (`2026-12-03-hpsi-d15v-owner-approval-record.md`) | 10017 | 180 | `0f9232c6b48b213af9504271ef4de322045d53800925dd83749ce7b09066eefc` | confere |
| D-15W (`2026-12-03-hpsi-d15w-r2-implementation-migration-plan.md`) | 52817 | 782 | `96cb41ccc4d4902782bcff699ce8c7e0797d161bde79c1f543991d95edd534a4` | confere |
| D-15X (`2026-12-03-hpsi-d15x-adversarial-review.md`) | 41353 | 450 | `0bcb8c1f582a5aeb0cf51d7e25d3f1e283c5e2118b0aebe2f254c2230840d968` | confere |
| D-15Y plano revision-01 (`2026-12-03-hpsi-d15y-r2-implementation-migration-plan-revision-01.md`) | 34914 | 465 | `a7a2a68e515ba696c2e17399944f2ddc5caced2dbb3c4409f921f51e4804a745` | confere |
| D-15Y matriz (`2026-12-03-hpsi-d15y-reconciliation-matrix.md`) | 15351 | 216 | `5741c00a93976401eca06716dfde1fd340a4d2909b7b112b7f151cddc66ddaf0` | confere |

Todos os hashes, bytes e linhas dos predecessores conferem com o que a D-15Y registrou. Nenhum predecessor foi reescrito. [E-D15Z]

### 2.3 Classes de evidência

| Classe | Significado |
|---|---|
| `[E-D15Z]` | medido diretamente nesta etapa (Git, hash, bytes, linhas, contagem de arquivos) |
| `[E-D15S]`, `[E-D15R]` | resultado histórico já registrado e preservado; não reexecutado aqui |
| `[C]` | inspeção estática de código, fixture ou documento |
| `[I]` | inferência não executada |
| `[U]` | não verificado |
| `[X]` | divergência documental confirmada |
| `[R]` | risco residual ou limitação declarada |
| `[P]` | planejamento ou recomendação, não comportamento executado |

**Nenhum item deste dossiê foi executado em runtime.** Não houve `cargo test`, `pytest`, fuzz, CLI, migração, benchmark ou acesso de rede. As contagens de fixtures e manifestos são leitura e medição de arquivos, não execução de parser. [E-D15Z]

### 2.4 Limite de independência

Este é um dossiê técnico interno, baseado nas evidências D-15R–D-15Y. Não é auditoria externa independente, não cobre consumidores externos, não mede produção e não substitui revisão independente. A decisão continua sendo do proprietário.

---

## 3. O que já está aprovado — e o que não está

### 3.1 Decisões aprovadas

| Decisão | Status registrado | O que vincula | O que continua em aberto |
|---|---|---|---|
| D1 | `APPROVED_SCOPE_PENDING` | `A — unicidade cross-entry`; nenhum alias coincide com `name` ou alias de outra entrada, nas duas ordens | `D1-A` versus `D1-S`; R-2c |
| D2 | `APPROVED_NOT_IMPLEMENTED` | `V1-IN` — o v1 entra na correção; quebra documentada | implementação e autorização |
| D3 | `APPROVED_R2A_PENDING` | `V3-TARGET` — v1 segue D2; v2 descarta; v3 recusa (N31); self é residual R-2a | alternativa A–E |
| D4 | `APPROVED_TEXT_PENDING` | `E-REUSE` — v3 mantém `v3.schema.duplicate_alias`; v1/v2 usam texto estável cross | confirmação do template exato |
| D5 | `DOCUMENTAL_COMPLETE_NOT_EXECUTED` | `T-FULL` — matriz T01–T20, com categorias separadas | execução futura; nenhum teste criado |
| D6 | `PENDING_AUTHORIZATION` | `INV-LOCAL` — inventário local, somente leitura, sem rede, sem cobertura externa | aceitar, refazer ou exigir critérios adicionais |
| D7 | `MAINTAINED` | `AUTH-LATER` — implementação exige autorização futura, separada e específica | autorização ainda não emitida |

A aprovação de D1–D7 é decisão do proprietário, não conclusão de auditoria. **Nenhuma linha desta tabela autoriza implementação.** [C]

### 3.2 D2, D3, D5 e D7 não são reabertas

- D2 = `V1-IN` já está aprovada; a pergunta de conversão v2→v1 é operacional e não muda D2.
- D3 = `V3-TARGET` já está aprovada; a pergunta `R-2a` é qual das cinco alternativas usar, não se o v3 deve ser relaxado por inferência.
- D5 = `T-FULL` já está aprovada; a matriz documental existe, mas nenhum teste foi executado.
- D7 = `AUTH-LATER` continua; nada neste dossiê antecipa autorização.

### 3.3 Distinção que o dossiê preserva

| Conceito | Não é |
|---|---|
| Aprovar o dossiê | Aprovar uma alternativa |
| Aprovar uma alternativa | Autorizar implementação |
| Fechar R-2a | Fechar R-2 |
| Inventário local | Cobertura externa |
| Texto de erro documentado | Texto de erro executado e verificado |

---

## 4. Taxonomia e base factual

### 4.1 Três categorias que não podem ser somadas

| Categoria | Definição | Não confundir com |
|---|---|---|
| `DECLARED_ALIAS_ALIAS` | interseção dos arrays `aliases` declarados entre entradas distintas | alias efetivo após derivação; repetição dentro da mesma entrada |
| `EFFECTIVE_ALIAS_ALIAS` | interseção depois de derivar aliases de `role_evidence` quando `aliases` falta ou está vazio (v1) | apenas o que foi declarado |
| `CROSS_LITERAL` | nome canônico de uma entrada presente nos aliases efetivos de outra, em qualquer ordem | colisão alias×alias; self-alias isolado |

Rótulos auxiliares, sem redefinir as categorias aprovadas:

| Rótulo | Uso |
|---|---|
| `SELF_ALIAS_EXPLICIT` | `aliases` declarado contém o próprio `name` |
| `SELF_ALIAS_DERIVED` | `aliases` ausente/vazio e `role_evidence.alias == name` |
| `INTRA_ALIAS` | o mesmo alias aparece duas vezes na lista da mesma entrada |
| `DUPLICATE_NAME` | duas entradas declaram o mesmo `name` canônico |

### 4.2 Comportamento atual por versão

| Versão | O1/O2 cross literal | Self explícito | Self derivado | Alias-alias | Nome duplicado | Intra-alias |
|---|---|---|---|---|---|---|
| v1 Rust/Python | **aceita** | aceita e preserva | aceita e preserva | rejeita | rejeita | deduplica e aceita |
| v2 Rust/Python | rejeita (Rust: duas mensagens; Python: uma) | descarta | n/a (sem derivação) | rejeita | rejeita | deduplica e aceita |
| v3 Rust/Python | rejeita (`v3.schema.duplicate_alias`) | rejeita (N31) | n/a (sem derivação) | rejeita (`v3.schema.duplicate_alias`) | rejeita | rejeita (`v3.schema.duplicate_alias`) |

**Leitura correta:** a linha v3 não interpreta o alias de `role_evidence`; ela apenas exige que `role_evidence` seja um array e respeite `MAX_EVIDENCE`. A rejeição de self explícito e de cross acontece no schema de nomes/aliases, não por análise da evidência. [C]

### 4.3 Contagens medidas

| Conjunto | Total | Aceitos | Rejeitados | Observação |
|---|---:|---:|---:|---|
| Fixture v1 (`identity_alias_cases.json`) | 19 | 6 | 13 | 2 explícitos + 3 derivados aceitos, mais `shared` rejeitado com self derivado |
| Seeds v2 (`fuzz/regressions/manifests`) | 15 | 6 | 9 | 15/15 paridade Rust×Python |
| Suite v3 (`cases.json`) | 74 | 0 | 74 | 74 golden-lines; 63 fixtures de inventário |
| Manifestos locais v1 | 21 | 8 | 13 | 19 embutidos + 2 standalone; 21/21 AGREE |

**Self-alias:** 15 casos sem self; 6 com self (5 aceitos + 1 rejeitado, `shared`). O valor 16 estaria errado. **Cross literal:** 1 caso (`shared`), mas o diagnóstico de execução varia por versão.

`shared_alias_across_identities` é o sexto caso com self derivado, não um sexto aceito: em v1 é rejeitado por alias-alias; em v2 por O1; em v3 por O2. `DECLARED=0`, `EFFECTIVE=1`, `CROSS=1` no v1; em v2/v3, `DECLARED=0`, `EFFECTIVE=0`, `CROSS=1`. [C]

### 4.4 Caminhos de entrada reais

| Implementação | Admissão principal |
|---|---|
| Rust v1 | `ArchitectureFacts::from_json` (`crates/hpsi-ops/src/orientation.rs:881`) |
| Rust v2 | validação em `orientation/manifest_v2.rs`; conversão `build_v1_facts` (`:921–988`) chama o v1 (`:987`) |
| Rust v3 | parser de `orientation/manifest_v3/schema.rs` (`:823–848`); evidência só array/limite (`:1154–1172`) |
| Python v1/v2 | `ArchitectureOracle.load` (`:528`) e `load_document` (`:537`), com dispatch de versão; v1 `_load_v1`, v2 `_load_v2` (`:714`) |
| Python v3 | `tools/manifest_v3.py` (`:786–803`, `:983–990`) |

---

## 5. Decisão D1 — `D1-A` versus `D1-S`

`[OWNER_DECISION_REQUIRED]` Definir se a garantia de unicidade vale apenas na admissão documental (`D1-A`) ou também na fronteira pública de aplicação dos fatos (`D1-S`).

### 5.1 As duas opções

| Dimensão | `D1-A` — admissão documental | `D1-S` — sistêmica |
|---|---|---|
| Definição normativa | todo manifesto aceito por um parser público satisfaz a unicidade cross-entry | todo consumidor que aplica fatos de arquitetura só o faz com fatos validados, inclusive construção direta |
| Caminhos abrangidos | `ArchitectureFacts::from_json`; parser v2; parser v3; `ArchitectureOracle.load` / `load_document` | os mesmos caminhos, mais `apply_architecture_roles`, construção pública de `ArchitectureFacts` e `ArchitectureOracle.__init__` |
| Caminhos fora da garantia | construção direta de `ArchitectureFacts`; `apply_architecture_roles`; `ArchitectureOracle(...)`; consumidores que leem campos públicos | nenhum caminho público conhecido; qualquer caminho não coberto precisa ser declarado e testado como exceção |
| Efeito em `ArchitectureFacts` | campos permanecem públicos; um valor construído à mão pode violar a unicidade | campos privados, construtor falível, newtype validado ou validação obrigatória no consumo |
| Efeito em `apply_architecture_roles` | não revalida; confia no chamador | revalida antes de aplicar, ou só aceita um tipo que só o construtor validado produz |
| Efeito em `ArchitectureOracle.__init__` | permanece público e sem validação | valida no construtor, torna-se interno ou passa a exigir documento já validado |
| Compatibilidade de API | **nenhuma quebra** | **quebra potencial** por encapsulamento, construtor falível ou recusa de entradas antes aceitas |
| Alterações necessárias | nenhuma no código atual para D1-A; apenas testes de parser e documentação de escopo | mudança de visibilidade/assinatura, validação no consumo ou tipo validado; plano de migração e testes de API |
| Testes exigidos | O1/O2 no v1/v2/v3, nas duas ordens; fixture e hashes; nenhum teste de API pública | todos os testes de D1-A mais construção direta inválida, `apply_architecture_roles`, Python `__init__`, ausência de bypass e paridade |
| Limitações residuais | R-2c permanece aberto; a garantia não é system-wide | quebra de API; universo externo desconhecido; pode exigir migração de consumidores |

### 5.2 `D1-A` — admissão documental

A formulação normativa de `D1-A` é restrita e verificável:

> Todo documento de arquitetura aceito por um parser público — v1, v2 ou v3 — tem um único namespace de `name` e aliases efetivos. O parser é a fronteira de admissão.

**Caminhos cobertos por inspeção:** `ArchitectureFacts::from_json` em Rust v1; o parser v2 que valida identidade e chama `build_v1_facts`; o parser v3 que valida nomes/aliases; e os métodos Python `load`/`load_document` que delegam a esses parsers. [C]

**Caminhos que permanecem fora:**

- `ArchitectureFacts` tem campos públicos (`orientation.rs:541`, `:689`), então um consumidor pode construir o valor literalmente sem passar por `from_json`.
- `apply_architecture_roles(&mut self, facts: &ArchitectureFacts)` é público (`model_import.rs:342`) e não revalida identidade.
- `ArchitectureOracle.__init__` é público (`tools/audit_hpsi_container.py:486–501`) e recebe `expectations` já montadas sem validação de unicidade.
- O factory público `tools/architecture_oracle.py` pode devolver uma instância construída fora do fluxo de parse.

**Efeito em `ArchitectureFacts`:** nenhum. Os campos continuam públicos; o tipo não carrega prova de que foi validado. Isso é aceitável sob D1-A, mas precisa ser escrito: a garantia é do parser, não do tipo.

**Efeito em `apply_architecture_roles`:** nenhum. Ele pode receber fatos inválidos construídos diretamente e aplicá-los; D1-A não promete o contrário.

**Efeito em `ArchitectureOracle.__init__`:** nenhum. Uma instância criada com `expectations` incoerentes continua possível; a garantia só vale para `load`/`load_document`.

**Compatibilidade:** não há quebra de assinatura, visibilidade ou comportamento de parser. O risco é de falso sentimento de garantia: um consumidor pode achar que D1 cobre a API pública quando cobre apenas a admissão.

**Testes exigidos:** O1/O2 puros em v1, v2 e v3, Rust e Python; inversão de ordem; fixture v1 com 6 aceitos e 13 rejeitados; seeds v2 com 6/9; suite v3 com 0/74; nenhum teste deve afirmar que `ArchitectureFacts` construído à mão é seguro.

**Limitação residual:** R-2c continua aberto. D1-A não é “D1 completo”; é D1 na fronteira documental.

### 5.3 `D1-S` — garantia sistêmica

A formulação normativa de `D1-S` é mais forte:

> Nenhum fato de arquitetura é aplicado a um consumidor sem que a unicidade cross-entry tenha sido verificada, inclusive quando o valor é construído diretamente ou passado a uma API pública.

**Caminhos adicionais cobertos:** construção de `ArchitectureFacts`; `apply_architecture_roles`; `ArchitectureOracle.__init__`; qualquer factory pública que produza o tipo.

**Efeito em `ArchitectureFacts`:** o tipo precisa carregar a garantia. Há três mecanismos possíveis, e a escolha entre eles é uma decisão de implementação separada (`DEC-API`):

| Mecanismo | Efeito | Custo |
|---|---|---|
| Validação no consumo | `apply_architecture_roles` e `__init__` revalidam antes de aplicar; campos continuam públicos | menor quebra de construção; custo em todo consumo; ainda permite construir valor inválido, mas não aplicá-lo |
| Encapsulamento e construtor falível | campos privados; construtor valida; `apply` recebe o tipo validado | maior garantia; quebra de API e de testes que montam structs |
| Tipo validado separado | novo tipo/token que só o parser ou construtor validado produz | garantia forte; nova superfície pública e migração |

**Efeito em `apply_architecture_roles`:** precisa revalidar ou só aceitar o tipo validado. A assinatura atual `&ArchitectureFacts` não prova nada; sob D1-S, ela precisa mudar ou passar a verificar.

**Efeito em `ArchitectureOracle.__init__`:** precisa validar, ficar não público ou receber apenas documento validado. Manter o construtor atual sem validação contradiz D1-S.

**Compatibilidade:** há quebra potencial. Campos privados, construtor falível ou validação no `__init__` podem recusar construções que hoje são aceitas. Sem inventário externo, o volume da quebra não pode ser afirmado.

**Testes exigidos:** todos os de D1-A, mais: construção direta inválida recusada; `apply_architecture_roles` recusa fatos inválidos; `ArchitectureOracle(...)` inválido recusado; um caminho válido continua aceito; nenhum bypass por struct pública ou factory; paridade Rust/Python.

**Limitação residual:** D1-S aumenta a garantia, mas não resolve self-alias (D3/R-2a) nem torna o inventário externo conhecido. Pode exigir uma nota de quebra própria.

### 5.4 Recomendação técnica

`[P]` **Recomendação: `D1-A`**, porque é a menor mudança compatível com o comportamento atual e com a formulação aprovada de D1 como invariante de admissão documental. A recomendação não declara que D1-A é suficiente para o proprietário; apenas registra o menor risco técnico.

Se o proprietário quiser uma garantia system-wide, `D1-S` é tecnicamente viável, mas exige decisão explícita sobre encapsulamento, construtor e compatibilidade; não pode ser inferida de D1-A.

**Nenhuma opção foi escolhida.**

**OWNER_DECISION:** `PENDING_OWNER_DECISION`

**IMPLEMENTATION_AUTHORIZATION:** `NOT_AUTHORIZED`

---

## 6. DEC-INTRA — alias duplicado dentro da mesma entrada

`[OWNER_DECISION_REQUIRED]` Definir o comportamento de `INTRA_ALIAS`, sem confundi-lo com self-alias nem com colisão cross-entry.

### 6.1 Separação de categorias

| Caso | Definição | v1 | v2 | v3 |
|---|---|---|---|---|
| `INTRA_ALIAS` | o mesmo literal aparece duas vezes na lista `aliases` da mesma entrada | deduplica e aceita | deduplica e aceita | rejeita com `v3.schema.duplicate_alias` |
| `SELF_ALIAS_EXPLICIT` | um alias é igual ao `name` da própria entrada | aceita e preserva | descarta | rejeita N31 |
| `SELF_ALIAS_DERIVED` | alias de evidência é igual ao `name` da própria entrada | aceita e preserva | n/a | n/a |
| `CROSS_LITERAL` | nome de uma entrada aparece nos aliases de outra | aceita hoje; D2 muda para rejeitar | rejeita | rejeita |
| `DECLARED_ALIAS_ALIAS` | duas entradas declaram o mesmo alias | rejeita | rejeita | rejeita |

`INTRA_ALIAS` não é self-alias: o literal duplicado pode ser diferente do `name`. Também não é alias-alias cross-entry: a repetição ocorre dentro da mesma lista. [C]

### 6.2 Alternativas

#### `INTRA-1` — manter a deduplicação implícita em v1/v2

- v1: `parsed.sort(); parsed.dedup()` — a segunda ocorrência desaparece; o manifesto é aceito.
- v2: a lista é deduplicada antes da validação; o manifesto é aceito.
- v3: continua rejeitando com `v3.schema.duplicate_alias`.
- **Compatibilidade:** máxima; nenhum fixture conhecido muda.
- **Consistência:** mantém a assimetria v1/v2 versus v3, agora nomeada.
- **Clareza normativa:** baixa se não for declarada; se declarada, vira residual R-2b explícito.
- **Mensagem/código:** nenhum novo; v1/v2 não diagnosticam a duplicata.
- **Custo de migração:** nenhum.
- **R-2b:** permanece `OPEN`.

#### `INTRA-2` — rejeitar duplicações em todas as versões

- v1/v2 passam a recusar; v3 permanece recusando.
- **Compatibilidade:** quebra manifestos que hoje são aceitos; não há inventário externo.
- **Consistência:** uniforme entre versões.
- **Clareza normativa:** alta.
- **Mensagem/código:** v3 já tem `v3.schema.duplicate_alias`; v1/v2 precisam de texto estável próprio. Não se pode reutilizar o template cross, que nomeia duas entradas e um nome canônico; aqui a duplicata é intra-entrada.
- **Custo de migração:** alto; exige nota de quebra, casos novos e possível extensão do catálogo textual de v1/v2.
- **R-2b:** fecharia a categoria, mas não R-2.

#### `INTRA-3` — formalizar o comportamento específico por versão

- v1/v2 continuam deduplicando e aceitando; v3 continua rejeitando.
- **Compatibilidade:** nenhuma mudança de runtime.
- **Consistência:** a assimetria deixa de ser omissão e passa a ser política declarada.
- **Clareza normativa:** média; é explícita, mas ainda é uma divergência.
- **Mensagem/código:** nenhum novo.
- **Custo de migração:** nenhum.
- **R-2b:** permanece como divergência documentada, não como pergunta em aberto; **não conta como R-2 fechado**.

`INTRA-1` e `INTRA-3` têm o mesmo comportamento de runtime; a diferença é normativa. `INTRA-1` deixa a pergunta aberta; `INTRA-3` a encerra por decisão explícita, sem mudar código.

### 6.3 Recomendação técnica

`[P]` **Recomendação: `INTRA-1`**, por ser o menor risco e não alterar comportamento sem evidência externa. Se o proprietário quiser encerrar a pergunta sem mudar runtime, `INTRA-3` é a formalização correspondente; se quiser uniformidade, `INTRA-2` exige nota de quebra e desenho de mensagem.

**Nenhuma alternativa foi escolhida.**

**OWNER_DECISION:** `PENDING_OWNER_DECISION`

**IMPLEMENTATION_AUTHORIZATION:** `NOT_AUTHORIZED`

---

## 7. D4 — template exato do diagnóstico cross literal

`[OWNER_DECISION_REQUIRED]` Confirmar ou rejeitar o template abaixo. D4 já está aprovada como `E-REUSE`; o que falta é a confirmação do texto exato.

### 7.1 Template proposto

Para v1 e v2, o diagnóstico de cross literal é exatamente:

~~~text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
~~~

Onde:

| Campo | Conteúdo |
|---|---|
| `<alias>` | o literal em disputa, já decodificado do JSON |
| `<alias_entry>` | a entrada que declarou o alias |
| `<canonical_entry>` | a entrada cujo `name` é o literal |

**Papéis:** não entram na mensagem. A ordem dos `roles` não pode alterar o texto nem o veredito. A identificação é por `alias_entry` / `canonical_entry`, não por “primeira/segunda”.

**Serialização:** os três valores são renderizados como JSON string: Rust `serde_json::to_string`; Python `json.dumps(value, ensure_ascii=False)`. O texto final usa aspas duplas e escapes JSON. Não se converte aspas simples em duplas; não se remove escape.

**Comparação:** os nomes são comparados exatamente, sem `trim`, sem case folding e sem normalização Unicode (NFC/NFD). A comparação é sobre os valores decodificados, em UTF-8; a mensagem é comparada exatamente após a mesma codificação JSON nos dois idiomas.

**Escopo:** esse template é **somente para cross literal**. O texto de alias-alias existente permanece inalterado:

- v1: `alias "<alias>" is declared twice, by "<e1>" and "<e2>"; one name belongs to one parameter`;
- v2: `alias "<alias>" is declared more than once`;
- v3: `v3.schema.duplicate_alias`, com as mensagens atuais.

Se o proprietário quiser que alias-alias também nomeie as duas entradas de forma estável, isso é uma decisão adicional (`DEC-D4-ALIAS-ALIAS`), não uma extensão presumida de D4.

### 7.2 Exemplos de serialização

| Nome lógico | JSON string esperada | Observação |
|---|---|---|
| `dense.weight` | `"dense.weight"` | ASCII simples |
| `a"b` | `"a\"b"` | aspas escapadas |
| `a\b` | `"a\\b"` | barra invertida escapada |
| `linha\nquebrada` | `"linha\nquebrada"` | controle escapado |
| `peso.ção` | `"peso.ção"` | não-ASCII preservado com `ensure_ascii=False` |
| `e` + U+0301 | `"e\u0301"` (ou bytes UTF-8 equivalentes, sem NFC) | sem normalização; a representação exata precisa de paridade |

Os exemplos são **requisitos de teste**, não resultados executados. A igualdade exata entre Rust e Python para nomes não-ASCII e de controle ainda precisa ser verificada na implementação futura; não se presume paridade. [P]

### 7.3 Consequências de confirmar ou rejeitar

**Confirmar:**

- O template fica normativo para v1/v2; os testes T13/T14 podem comparar texto exato após normalização de aspas apenas quando a implementação usar o mesmo encoder.
- Nenhum código de erro novo é necessário.
- A decisão sobre alias-alias permanece separada.
- A paridade Rust/Python passa a ter um critério objetivo, mas ainda precisa ser executada.

**Rejeitar:**

- O texto cross permanece indefinido; T13/T14 e a migração de consumidores que comparam mensagens ficam bloqueados.
- Uma nova proposta de template precisa ser submetida ao proprietário; não se escolhe outro template por conveniência.
- D4 continua `APPROVED_TEXT_PENDING`; R-2 não fecha.

### 7.4 Recomendação técnica

`[P]` **Recomendação: confirmar o template exato acima**, com `E-REUSE`, sem código de erro novo e com alias-alias preservado. A confirmação não autoriza implementação; apenas fixa o texto a implementar futuramente.

**OWNER_DECISION:** `PENDING_OWNER_DECISION`

**IMPLEMENTATION_AUTHORIZATION:** `NOT_AUTHORIZED`

---

## 8. Política de conversão `v2→v1`

`[OWNER_DECISION_REQUIRED]` Escolher a política de conversão, sem prometer equivalência semântica global.

### 8.1 O que a conversão faz

O caminho Rust `build_v1_facts` (`manifest_v2.rs:921–988`) reconstrói um documento v1 e o entrega a `ArchitectureFacts::from_json` (`:987`). O v2 Python valida diretamente em `_load_v2`, sem conversão. A conversão não é um transporte neutro:

- entradas sem orientação e sem papel são filtradas da reconstrução;
- aliases são serializados como estão;
- `role_evidence` é serializado;
- o parser v1 reaplica a regra de self e de cross;
- o resultado pode ser aceito ou rejeitado por motivo que não existia no v2.

### 8.2 Condição de equivalência `T15-C1`

A conversão só pode prometer o mesmo veredito sob todas as condições abaixo:

1. `aliases` não vazio;
2. todo `role_evidence.alias` pertence a `aliases`;
3. nenhuma evidência é self-alias;
4. nenhum cross literal declarado ou derivado;
5. nenhuma entrada relevante é descartada pela reconstrução.

**Fora de `T15-C1`, não há promessa de mesmo veredito.**

### 8.3 Contraexemplos que impedem a promessa global

| Caso | v2 | v1 | Motivo |
|---|---|---|---|
| Evidência com alias fora de `aliases` não vazio | aceita | rejeita | `role_evidence alias ... is not among aliases`. |
| Evidência self com `aliases` não vazio | aceita e descarta o self | rejeita | o alias de evidência fica fora de `aliases`. |
| `aliases` vazio + evidência = nome de outra entrada | aceita | rejeita cross | o v1 deriva o alias e encontra O1/O2. |
| `aliases` vazio + evidência = alias de outra entrada | aceita | rejeita alias-alias | o v1 deriva o alias efetivo. |
| `aliases` vazio + evidência = próprio nome | aceita | aceita | veredito igual, mas os dados efetivos diferem. |

Acrescente-se a filtragem de entradas sem orientação/papel: um documento v2 com entrada normativa pode não ter essa entrada representada no v1; isso é perda de representação, mesmo quando o veredito global não muda.

### 8.4 Alternativas

#### `CONV-STRICT` — rejeitar conversões com perda semântica

- Antes de converter, compara a identidade efetiva do v2 com a que o v1 produziria; qualquer alias/evidência/entrada não representado ou qualquer mudança de veredito faz a conversão falhar.
- **Compatibilidade:** bloqueia documentos v2 hoje aceitos; não altera o parser v2.
- **Rust/Python:** Rust já tem o caminho; Python precisa de um preflight equivalente se a política for aplicada também lá.
- **Migração:** alta; exige que consumidores corrijam a evidência antes de converter.
- **Clareza:** alta, mas o critério de “perda” precisa ser definido e testado.

#### `CONV-REPORT` — permitir e relatar perdas

- Converte e executa o v1; registra cada diferença (evidência fora de `aliases`, self descartado, alias derivado, entrada filtrada, cross resultante) em relatório estruturado.
- **Compatibilidade:** permite tentar a conversão, mas pode terminar em rejeição v1; não promete aceitação.
- **Rust/Python:** o relatório precisa ser igual nos dois idiomas; o status final é o do parser v1.
- **Migração:** média; o relatório orienta a correção, mas não impede perda silenciosa se for ignorado.
- **Risco:** um relatório não é autorização para mutar o documento; a conversão não pode “consertar” aliases automaticamente.

#### `CONV-EQUIV` — permitir só o subconjunto comprovadamente equivalente

- Admite apenas documentos que satisfaçam `T15-C1`; fora disso, recusa antes de reconstruir.
- **Compatibilidade:** a mais restritiva; bloqueia todo v2 fora do subconjunto, mesmo que um caso particular pudesse preservar o veredito.
- **Rust/Python:** preflight comum e testável; não depende de comparar mensagens para decidir.
- **Migração:** alta; exige que o proprietário aceite que v2 válidos podem não ser conversíveis.
- **Clareza:** alta; não promete mais do que consegue verificar.

### 8.5 Recomendação técnica

`[P]` **Recomendação: `CONV-EQUIV`**, com `T15-C1` como condição suficiente e recusa explícita fora dela. Se o proprietário preferir permitir conversões com perda, `CONV-REPORT` é a alternativa; `CONV-STRICT` é o critério mais conservador, porém mais difícil de provar sem uma definição formal de perda.

**Nenhuma alternativa foi escolhida.**

**OWNER_DECISION:** `PENDING_OWNER_DECISION`

**IMPLEMENTATION_AUTHORIZATION:** `NOT_AUTHORIZED`

---

## 9. R-2a — alternativas A–E para self-alias

`[OWNER_DECISION_REQUIRED]` Escolher, entre as cinco alternativas já registradas, o tratamento de `alias == own name`. Não há sexta alternativa.

### 9.1 Fatos que todas as alternativas herdam

- v1 aceita self explícito e derivado; v2 descarta self explícito e não deriva; v3 rejeita self explícito com `v3.schema.duplicate_alias` (N31).
- Na fixture v1: 5 aceitos com self (2 explícitos + 3 derivados) e 1 rejeitado com self derivado (`shared`).
- `shared` não é um sexto aceito; ele é rejeitado em todas as versões.
- Câmbio de comportamento em v1 atinge os 5 aceitos; câmbio em v2/v3 atinge o contrato de descarte/recusa.
- Não há inventário externo.

### 9.2 Alternativa A — manter o v1 aceitando self

| Dimensão | Efeito |
|---|---|
| v1 | aceita e preserva self explícito/derivado |
| v2 | descarta self |
| v3 | rejeita N31 |
| Fixtures locais | 5 aceitos + `shared` rejeitado permanecem |
| Consumidores externos | nenhuma quebra nova; divergência permanece |
| Migração | nenhuma |
| Paridade Rust/Python | permanece a atual |
| R-2a | **não fecha**; residual explícito |

### 9.3 Alternativa B — o v1 rejeita self como o v3

| Dimensão | Efeito |
|---|---|
| v1 | rejeita self explícito/derivado, com texto/código a definir na implementação |
| v2 | descarta self |
| v3 | rejeita N31 |
| Fixtures locais | os 5 aceitos mudam de expectativa; `shared` continua rejeitado, mas a precedência/diagnóstico pode mudar |
| Consumidores externos | quebra adicional desconhecida |
| Migração | alta; nota de quebra e orientação de correção |
| Paridade Rust/Python | exige implementação e teste nos dois v1 |
| R-2a | **fecha apenas R-2a**, não R-2; a afirmação “fecha R-2 totalmente” é rejeitada |

### 9.4 Alternativa C — v2/v3 passam a aceitar self

| Dimensão | Efeito |
|---|---|
| v1 | aceita e preserva |
| v2 | passaria a aceitar (hoje descarta) |
| v3 | passaria a aceitar (hoje rejeita N31) |
| Fixtures locais | o N31 v3 deixa de ser negativo; o descarte v2 muda |
| Consumidores externos | enfraquece o contrato v3; pode reabrir expectativas de recusa |
| Migração | média; exige revisão de contrato e golden-lines |
| Paridade Rust/Python | exige mudança nos dois v3 e no v2 |
| R-2a | fecharia por relaxamento, mas conflita com `V3-TARGET`; **não recomendada** |

### 9.5 Alternativa D — normalizar no gerador/importador

| Dimensão | Efeito |
|---|---|
| v1/v2/v3 | parsers inalterados |
| Gerador | remove self antes de emitir novos manifestos |
| Fixtures locais | existentes preservados; novos documentos gerados podem diferir |
| Consumidores externos | não corrige documentos já emitidos |
| Migração | média; só produtores controlados |
| Paridade Rust/Python | depende do gerador, não do parser |
| R-2a | **não fecha**; reduz novos casos, não a divergência de leitura |

### 9.6 Alternativa E — adiar e declarar residual

| Dimensão | Efeito |
|---|---|
| v1/v2/v3 | nenhuma mudança |
| Fixtures locais | nenhuma mudança |
| Consumidores externos | nenhuma quebra nova; divergência declarada |
| Migração | nenhuma |
| Paridade Rust/Python | permanece a atual |
| R-2a | permanece `PENDING_OWNER_DECISION` / residual; **não fecha R-2** |

### 9.7 Comparação e recomendação

| Alternativa | Compatibilidade | Consistência | Fixtures | Migração | Fecha R-2a? |
|---|---|---|---|---|---|
| A | alta | baixa (assimetria) | intactas | nenhuma | não |
| B | baixa | alta | 5 mudam | alta | sim, só R-2a |
| C | média | alta por relaxamento | N31 muda | média | sim, mas conflita com D3 |
| D | média | parcial | intactas | média | não |
| E | alta | baixa | intactas | nenhuma | não |

`[P]` **Não há recomendação única nesta etapa.** Critério técnico: A preserva compatibilidade e mantém R-2a aberto; B é a única que fecha R-2a, mas quebra 5 aceitos e exige decisão explícita de quebra; C conflita com D3; D não corrige leitura; E é adiamento explícito. O proprietário deve escolher entre compatibilidade e uniformidade.

**Nenhuma alternativa foi escolhida. Não foi criada uma alternativa F.**

**OWNER_DECISION:** `PENDING_OWNER_DECISION`

**IMPLEMENTATION_AUTHORIZATION:** `NOT_AUTHORIZED`

---

## 10. D6 — inventário local e ausência de levantamento externo

`[OWNER_DECISION_REQUIRED]` Decidir o que fazer com o inventário local de 21 manifestos. D6 já está aprovada como `INV-LOCAL`; a execução continua sem autorização.

### 10.1 O que existe e o que não existe

- Existem 21 manifestos locais classificados: 19 embutidos na fixture + 2 standalone.
- 8 aceitos e 13 rejeitados; 21/21 AGREE entre Rust e Python (medição histórica D-15S).
- Allowlist: `tests/fixtures/identity_alias_cases.json` (19) + `fuzz/regressions/manifests/seed_v1_legacy.json` + `fuzz/regressions/manifests/seed_manifest_valid.json`.
- **Não existe inventário externo completo; nenhum serviço externo foi acessado.**
- 21 manifestos locais não representam necessariamente o universo de consumidores.

### 10.2 Alternativas

#### `D6-A` — aceitar o inventário local com suas limitações

- Usa a contagem 21/8/13 como evidência documental limitada.
- **Vantagem:** nenhuma execução nova; menor custo.
- **Risco:** contagens históricas; não revalida hashes/parse; não cobre externo.
- **Migração:** segue com risco aceito por escrito.

#### `D6-B` — exigir segunda reconciliação local dos 21 manifestos

- Refaz, somente leitura, hashes, classificação e contagens dos 21; sem rede; sem publicar dados.
- **Vantagem:** valida a evidência local antes de usá-la; detecta drift de fixture.
- **Risco:** continua local; não prova cobertura externa; custo médio.
- **Migração:** informa a nota de quebra, mas não a quantifica externamente.

#### `D6-C` — exigir critérios adicionais antes de qualquer migração

- Exige, por exemplo, caminhos locais fornecidos pelo proprietário, critérios de amostragem, revisor independente e política de publicação.
- **Vantagem:** maior rigor e rastreabilidade.
- **Risco:** pode bloquear indefinidamente; não há fonte externa acessível nesta etapa.
- **Migração:** bloqueada até os critérios serem cumpridos.

### 10.3 Recomendação técnica

`[P]` **Recomendação: `D6-B`**, uma segunda reconciliação local, somente leitura, com hashes e classificação por arquivo, sem rede e sem alegação de cobertura externa. Se o custo não se justificar, `D6-A` é admissível apenas com o risco explicitamente aceito por escrito; `D6-C` é o mais rigoroso, mas não pode prometer cobertura que não existe.

**OWNER_DECISION:** `PENDING_OWNER_DECISION`

**IMPLEMENTATION_AUTHORIZATION:** `NOT_AUTHORIZED`

---

## 11. Matriz final de decisões

A matriz completa, com evidência, evidência faltante, dependências e campos de decisão, está em `docs/audits/2026-12-03-hpsi-d15z-owner-decision-matrix.md`. Resumo:

| ID | Alternativas | Recomendação técnica | OWNER_DECISION | IMPLEMENTATION_AUTHORIZATION |
|---|---|---|---|---|
| D1 | `D1-A` / `D1-S` | `D1-A` (mínimo risco; R-2c aberto) | `PENDING_OWNER_DECISION` | `NOT_AUTHORIZED` |
| `DEC-INTRA` | `INTRA-1` / `INTRA-2` / `INTRA-3` | `INTRA-1` (menor risco) | `PENDING_OWNER_DECISION` | `NOT_AUTHORIZED` |
| D4 | confirmar / rejeitar template | confirmar o template exato | `PENDING_OWNER_DECISION` | `NOT_AUTHORIZED` |
| Conversão | `CONV-STRICT` / `CONV-REPORT` / `CONV-EQUIV` | `CONV-EQUIV` (`T15-C1`) | `PENDING_OWNER_DECISION` | `NOT_AUTHORIZED` |
| R-2a | A / B / C / D / E | sem recomendação única; A preserva, B fecha só R-2a | `PENDING_OWNER_DECISION` | `NOT_AUTHORIZED` |
| D6 | `D6-A` / `D6-B` / `D6-C` | `D6-B` (segunda reconciliação local) | `PENDING_OWNER_DECISION` | `NOT_AUTHORIZED` |

Decisões condicionais que não são escolhas obrigatórias desta etapa:

| ID | Quando se aplica | Status |
|---|---|---|
| `DEC-API` | somente se D1-S for escolhida; define encapsulamento/construtor/validação no consumo | `PENDING_OWNER_DECISION` |
| `DEC-D4-ALIAS-ALIAS` | somente se o proprietário quiser texto estável também para alias-alias | `PENDING_OWNER_DECISION` |
| `DEC-B3.6` | somente depois de R-2 fechado e autorização específica | `BLOCKED` |

---

## 12. Dependências e sequência

### 12.1 Grafo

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

### 12.2 Dependências por decisão

| Decisão | Depende de | Por quê |
|---|---|---|
| D1 | D2 e D3 já aprovadas | A plena pressupõe v1 no escopo e self definido; a fronteira D1-A/D1-S ainda não foi escolhida |
| `DEC-API` | D1 | Só existe se D1-S; define o mecanismo de garantia |
| `DEC-INTRA` | D1 | A categoria é separada, mas o escopo de D1 influencia a política |
| D4 | D1, D2 e D5 | O texto depende do escopo, da versão e dos testes |
| Conversão | D1, D4 e D2 | O texto e o escopo decidem o que é perda representável |
| R-2a | D2 e D3 | D2 decide a evolução do v1; D3 fixa o alvo do v3 |
| D6 | independente, mas condiciona a migração | O inventário local informa a quebra, sem cobrir o externo |
| D7 | D1–D6 e o plano atualizado | A autorização precisa nomear escopo, arquivos, testes e baseline |

### 12.3 Sequência

1. Proprietário decide D1, `DEC-INTRA`, D4, conversão, R-2a e D6.
2. Se D1-S, decide `DEC-API`.
3. Consolida o contrato com as decisões registradas; não se presume nenhuma.
4. Atualiza o plano R-2 e o inventário de impacto; nenhuma implementação.
5. Se D6-B, executa a segunda reconciliação local somente leitura, com autorização específica.
6. Solicita autorização de implementação nomeando arquivos, comportamentos, testes, baseline e escopo.
7. Implementa somente após D7.
8. Executa testes e paridade.
9. Auditoria independente.
10. Só então, se todos os critérios fecharem, R-2 pode ser declarado fechado e B3.6 pode ser considerada; nenhuma dessas etapas é automática.

**R-2a não é suficiente para fechar R-2.** B fecha apenas R-2a; D1, `DEC-INTRA`, D4, conversão e D6 continuam independentes.

---

## 13. Critérios C1–C9 e correções C-01–C-15

### 13.1 Critérios C1–C9

| ID | Critério | Status | Evidência |
|---|---|---|---|
| C1 | Escopo de D1 definido (cross-entry ou incluir intra) | `PENDENTE_OWNER` | D1-A/D1-S; `DEC-INTRA`; R-2b |
| C2 | Fronteira da API pública definida | `PENDENTE_OWNER` | R-2c; `DEC-API`; campos públicos; `__init__` |
| C3 | Matriz T01–T20 completa, T11, contagens exatas | `DOCUMENTAL_COMPLETE_NOT_EXECUTED` | D-15Y §10; T01–T20; 20 IDs |
| C4 | Conversão v2→v1 com resultado por versão | `DOCUMENTAL_OK_CONDICIONAL` | `T15-C1`; contraexemplos; não executado |
| C5 | Texto D4 exato e normalizado | `PENDENTE_CONFIRMACAO_OWNER` | template §7; confirmação pendente |
| C6 | D6 executado ou risco aceito | `PENDENTE_AUTORIZACAO` | nenhuma execução; 21 locais; allowlist |
| C7 | R-2a decidido (A–E) ou adiado | `PENDENTE_OWNER` | nenhuma alternativa escolhida |
| C8 | D7 e B3.6 separados | `MANTIDO` | B3.6 `BLOCKED`; nenhuma autorização |
| C9 | Nenhuma cobertura externa afirmada | `DOCUMENTADO` | universo externo desconhecido; 21 locais não universais |

**Nenhum critério é declarado satisfeito sem evidência concreta.** C3 é documental e não executado; C4 é condicional; C1/C2/C5/C7 são decisões do proprietário; C6 é autorização; C8/C9 são restrições documentadas.

### 13.2 Correções C-01–C-15

| ID | Origem | Correção | Evidência | Status |
|---|---|---|---|---|
| C-01 | D-15X A-01 | D1 é invariante de admissão, não “todo o sistema” | `orientation.rs:541,689,881`; `apply...:342`; Python `:486` | documentado; D1-A/D1-S pendente |
| C-02 | D-15X A-01 | API pública explicitada como fora de D1-A | campos públicos; `apply_architecture_roles`; `__init__` | documentado; R-2c aberto |
| C-03 | D-15X A-02 | `INTRA_ALIAS` nomeado; R-2b | v1 dedup; v3 schema; fixture | documentado; decisão pendente |
| C-04 | D-15X A-02 | T11 criado, sem renumerar T12–T20 | matriz D-15Y §3 | documental |
| C-05 | D-15X A-03 | T15 deixa de prometer veredito global | `T15-C1`; contraexemplos | condicional; não executado |
| C-06 | D-15X A-03 | conversão v2→v1 pode rejeitar | `manifest_v2.rs:921–988`; v1 `:1062–1067` | documentado; não executado |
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

## 14. Riscos, limitações e critérios finais

### 14.1 Riscos residuais

| Risco | Estado | Não pode ser afirmado |
|---|---|---|
| Consumidores externos desconhecidos | `[R]` | que a quebra v1 é nula ou quantificada |
| Self-alias em v1 | `[R]` | que R-2 está fechado |
| Intra-alias em v1/v2 | `[R]` | que a deduplicação é inofensiva em todo consumidor |
| API pública | `[R]` | que D1-A cobre construção direta |
| Conversão v2→v1 | `[R]` | equivalência semântica global |
| Texto D4 não executado | `[U]` | paridade Rust/Python para todos os nomes |
| D6 não executado | `[U]` | cobertura local atual ou externa |
| CI/benchmark/fuzz | `[U]` | qualquer resultado de execução |

### 14.2 Critérios para considerar o dossiê completo

1. As seis decisões obrigatórias estão presentes, com alternativas, recomendação, consequência, evidência, evidência faltante, dependências e campos de decisão.
2. Nenhuma decisão foi preenchida em nome do proprietário.
3. Nenhuma recomendação é apresentada como aprovação.
4. R-2 permanece `OPEN`; R-2a `PENDING_OWNER_DECISION`; R-2b/R-2c `OPEN`; B3.6 `BLOCKED`; implementação `NOT_AUTHORIZED`.
5. Nenhum código, teste, fixture, contrato, workflow, migração, commit ou operação remota foi alterado.
6. Apenas dois documentos novos foram criados; os 90 untracked anteriores e os predecessores foram preservados.

### 14.3 O que não foi feito

- Nenhuma implementação de D1–D7.
- Nenhuma alteração de `ArchitectureFacts`, `apply_architecture_roles`, `ArchitectureOracle.__init__`, parsers, fixtures ou testes.
- Nenhuma execução de `cargo test`, `pytest`, fuzz, CLI, benchmark ou migração.
- Nenhum commit, push, merge, rebase, tag, release, deploy ou operação remota.
- Nenhuma abertura de B3.6.

---

## 15. Veredito

**`DOSSIER_READY_WITH_RESTRICTIONS`**

Justificativa:

1. O dossiê cobre D1-A/D1-S, `DEC-INTRA`, D4, conversão v2→v1, R-2a A–E e D6, com alternativas, recomendações, consequências, evidências e dependências.
2. As decisões aprovadas D2/D3/D5/D6/D7 não foram reabertas; D1 e D4 permanecem com escopo/texto pendentes.
3. Nenhuma alternativa foi escolhida; os campos `OWNER_DECISION` permanecem `PENDING_OWNER_DECISION` e a implementação permanece `NOT_AUTHORIZED`.
4. R-2 permanece `OPEN`, R-2a `PENDING_OWNER_DECISION`, R-2b/R-2c `OPEN` e B3.6 `BLOCKED`.
5. As restrições são reais: universo externo desconhecido, texto D4 não executado, conversão não executada, inventário D6 não executado e ausência de auditoria independente.

As restrições não são falhas de preenchimento do dossiê; são limites da evidência disponível e decisões que pertencem ao proprietário.

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

*Fim do dossiê D-15Z.*
