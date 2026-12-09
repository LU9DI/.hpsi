# D-15Y — Plano R-2, revisão 01 (reconciliado)

- **Data da reconciliação:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `RECONCILIATION_ONLY_IMPLEMENTATION_NOT_AUTHORIZED`
- **Origem:** D-15W (plano base) e D-15X (revisão adversarial, `REVIEW_CHANGES_REQUIRED`).
- **Natureza:** revisão documental. Este documento **não** implementa, **não** altera código, testes, fixtures, contratos ou workflows, **não** migra dados, **não** faz commit/push e **não** libera B3.6.
- **Decisões de origem:** D1–D7 aprovadas em D-15V; detalhamento em D-15T revision-02.
- **R-2:** `OPEN`
- **R-2a:** `PENDING_OWNER_DECISION`
- **R-2b:** `OPEN` (intra-entrada, se fora do escopo de D1)
- **R-2c:** `OPEN` (superfície pública, se D1 for system-wide)
- **B3.6:** `BLOCKED`
- **Implementação:** `NOT_AUTHORIZED`
- **Veredito:** `RECONCILIATION_COMPLETE_WITH_RESTRICTIONS`

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 1. Resumo executivo

Esta revisão substitui o plano D-15W apenas naquilo que a D-15X demonstrou ambíguo, incompleto ou incorreto. O núcleo D2/D3/D7 permanece: o v1 entra na correção cross-entry, o self-alias fica pendente em R-2a e a implementação continua bloqueada.

As correções materiais são:

1. **D1 deixa de ser descrita como propriedade de todo o sistema.** Ela é uma invariante de admissão documental, verificada pelo parser; a construção pública de `ArchitectureFacts` e o uso público de `apply_architecture_roles` não a verificam. A decisão sobre endurecer a API é separada e pertence ao proprietário. [C]
2. **A duplicação intra-entrada de aliases recebe nome próprio:** `INTRA_ALIAS` e residual **R-2b**. O v1 e o v2 deduplicam e aceitam; o v3 rejeita com `v3.schema.duplicate_alias`. D1 não absorve esse caso silenciosamente. [C]
3. **T15 deixa de prometer “mesmo veredito” para toda conversão v2→v1.** A equivalência passa a ser condicional e explícita; os contraexemplos de evidência fora de `aliases`, self descartado e cross derivado ficam nomeados. [C]
4. **O v3 não interpreta `role_evidence`:** ele apenas exige array e limite de quantidade. A descrição anterior que atribuía ao v3 uma checagem de alias de evidência é retirada. [C]
5. **`shared_alias_across_identities` entra como sexto caso com self derivado**, rejeitado, e tem diagnóstico qualificado por versão: v1 alias-alias; v2 O1; v3 O2. [C]
6. **A matriz D5 volta a ter T01–T20 completos:** T11 é definido, os históricos T16–T19 têm contagens objetivas e T07/T08/T12 recebem subcasos de precedência e direção. A matriz é documental; nada foi executado. [C]
7. **D4 ganha um template exato e uma regra de igualdade:** literais são renderizados por JSON string, os papéis não entram na mensagem e a comparação é exata sobre os valores decodificados. A confirmação final é do proprietário. [P]
8. **A alternativa B fecha apenas R-2a**, não R-2; a alternativa A mantém R-2a; nenhuma alternativa é escolhida nesta revisão. [C]

A reconciliação é completa no sentido documental, mas permanece **com restrições**: R-2 não fecha, R-2a não é decidida, R-2b/R-2c exigem decisão de escopo e B3.6 continua bloqueado.

---

## 2. Baseline, integridade e método

### 2.1 Gate na abertura

| Verificação | Valor observado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Índice (`git diff --cached`) | vazio |
| Tracked modificados | nenhum |
| `git status --porcelain` | 88 entradas, todas `??` |
| Untracked antes da escrita | 88 |
| Stash | vazio |
| Novos untracked esperados após a entrega | 90 |

O baseline coincide com a expectativa de D-15Y. Nenhum arquivo foi descartado, revertido ou corrigido fora dos dois documentos novos. [E-D15Y]

### 2.2 Predecessores preservados

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| `docs/audits/2026-12-03-hpsi-d15w-r2-implementation-migration-plan.md` | 52817 | 782 | `96cb41ccc4d4902782bcff699ce8c7e0797d161bde79c1f543991d95edd534a4` |
| `docs/audits/2026-12-03-hpsi-d15x-adversarial-review.md` | 41353 | 450 | `0bcb8c1f582a5aeb0cf51d7e25d3f1e283c5e2118b0aebe2f254c2230840d968` |
| `docs/audits/2026-12-03-hpsi-d15v-owner-approval-record.md` | 10017 | 180 | `0f9232c6b48b213af9504271ef4de322045d53800925dd83749ce7b09066eefc` |
| `docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-02.md` | 38025 | 573 | `df336826b4c94baaf12939a396b5d0189dacf3c220601190db4e89fd88fb64cb` |

Os quatro documentos são lidos como fontes normativas e permanecem byte a byte inalterados. [E-D15Y]

### 2.3 Método

- Leitura integral dos quatro predecessores e inspeção dos caminhos de código citados.
- Análise estática de Rust, Python, fixture e suíte. **Nenhum teste foi executado nesta etapa.**
- Contagens de T16–T19 são evidência histórica de D-15S/D-15R ou leitura estruturada de arquivos congelados, não reexecução de parser. [C]/[E-D15S]
- Rótulos: `[E]` medição direta de arquivo/comando; `[C]` leitura estática; `[X]` divergência documental; `[R]` risco residual; `[P]` planejamento. Nenhum `[E]` desta etapa é execução de teste.

---

## 3. Taxonomia de identidade depois da D-15X

As três categorias aprovadas em D-15U/D-15V permanecem separadas e não são renomeadas:

| Categoria | Definição |
|---|---|
| `DECLARED_ALIAS_ALIAS` | Interseção dos arrays `aliases` como escritos, deduplicados por entrada, entre entradas distintas. |
| `EFFECTIVE_ALIAS_ALIAS` | Interseção após derivar aliases de `role_evidence` quando o campo falta (v1). No v2/v3 não há derivação; o valor coincide com o declarado. |
| `CROSS_LITERAL` | Nome canônico de uma entrada presente nos aliases efetivos de outra, em qualquer direção. |

Para não colapsar diagnósticos diferentes, a análise e os relatórios usam ainda quatro rótulos auxiliares, **fora das três contagens aprovadas**:

| Rótulo auxiliar | Definição | Tratamento |
|---|---|---|
| `SELF_ALIAS_EXPLICIT` | Alias declarado igual ao próprio `name`. | v1 aceita/preserva; v2 descarta; v3 rejeita. R-2a. |
| `SELF_ALIAS_DERIVED` | Alias derivado de `role_evidence` igual ao próprio `name` (v1). | v1 aceita/preserva; v2/v3 não derivam. R-2a. |
| `INTRA_ALIAS` | Mesmo literal repetido dentro do array `aliases` de uma única entrada. | v1/v2 deduplicam e aceitam; v3 rejeita. R-2b. |
| `DUPLICATE_NAME` | Mesmo `name` canônico em duas entradas. | Rejeitado em v1/v2/v3; inalterado. |

`DECLARED_ALIAS_ALIAS`, `EFFECTIVE_ALIAS_ALIAS` e `CROSS_LITERAL` são as três categorias de colisão; `SELF_*`, `INTRA_ALIAS` e `DUPLICATE_NAME` são diagnósticos auxiliares e não podem ser somados como se fossem uma quarta coluna de colisão. [P]

---

## 4. A-01 — D1 como invariante de admissão, não de todo o sistema

### 4.1 Caminhos públicos inspecionados

| Caminho | Papel | Invariante de identidade que verifica |
|---|---|---|
| `ArchitectureFacts::from_json` (Rust) | Parser/admissão de manifesto v1/v2. | Após D1: nome duplicado, alias-alias cross e cross literal nas duas direções; self-alias conforme versão. Hoje não há cross literal no v1. [C] |
| `manifest_v3` reexportado por `hpsi_ops` | Parser/admissão v3. | Alias único por entrada, alias-alias cross, nome-vs-alias e self-alias via `v3.schema.duplicate_alias`. Não interpreta `role_evidence`. [C] |
| `ArchitectureFacts` e `ArchitectureExpectation` | Structs públicos com campos públicos. | Nenhuma: construção literal não passa pelo parser. |
| `ArchitectureFacts::expectation` | Acessor público de leitura. | Nenhuma; devolve o que já foi construído. |
| `ModelImportPlan::apply_architecture_roles` | Aplicação pública de fatos ao plano de importação. | Nenhuma checagem de unicidade; assume fatos já validados. |
| `ArchitectureOracle.load` / `load_document` (Python) | Parser/admissão v1/v2. | As mesmas regras do parser Rust correspondente; hoje v1 aceita cross literal. [C] |
| `ArchitectureOracle.__init__` | Construtor público de teste/inspeção. | Nenhuma; copia `expectations` e `model_type`. |
| `architecture_oracle` factory que monta `ArchitectureOracle` a partir de fatos | Consumo/resolução. | Nenhuma revalidação de unicidade; confia nos fatos recebidos. |

Conclusões:

1. Os **parsers** (`from_json`, `load`, `load_document`, `manifest_v3`) são as fronteiras de admissão documental. É nelas que D1 pode ser garantida. [C]
2. Os **construtores públicos** e `apply_architecture_roles` são caminhos públicos de construção/aplicação, não de admissão. Eles não reexecutam a validação. [C]
3. Um consumidor pode montar `ArchitectureFacts` com names/aliases conflitantes e chamar `apply_architecture_roles`, sem erro de unicidade. Do mesmo modo, `ArchitectureOracle(expectations, ...)` aceita um dicionário já conflitante. [C]
4. Não foi demonstrado consumo real desses caminhos em produção; a conclusão é sobre a superfície pública, não sobre exploração observada. [R]

### 4.2 Proposta de escopo

A proposta de reconciliação, **não decidida**, é:

- **D1-A (recomendada para o R-2):** D1 é invariante de **admissão documental**, garantida nos parsers. A construção pública e a aplicação ficam fora da garantia, com aviso explícito. Não há mudança de API nesta etapa. O residual de superfície fica registrado como **R-2c**. [P]
- **D1-S (system-wide):** D1 vale também para fatos construídos fora do parser. Exigiria endurecer a API: campos privados ou construtor falível para `ArchitectureFacts`/`ArchitectureExpectation`; validação em `apply_architecture_roles` ou token de capacidade; construtor `ArchitectureOracle.__init__` não público ou validado. Isso é quebra de API e exige autorização específica. [P]

**Decisão adicional necessária:** o proprietário deve escolher D1-A ou D1-S. Se D1-S, a mudança de API precisa ser planejada e autorizada separadamente; não é implementada aqui. Se D1-A, R-2c permanece residual documentado, não uma promessa de cobertura total. [P]

### 4.3 O que não se pode afirmar

Não se afirma que “D1 é garantida em todo o sistema”. A formulação correta é: **D1 é garantida na admissão de manifestos pelo parser; fora dessa fronteira, a API pública permite construir fatos sem a verificação.** [C]

---

## 5. A-02 — cross-entry, intra-entrada, self-alias e nome/alias

### 5.1 Separação formal

| Caso | Quem participa | D1 cobre? | Estado |
|---|---|---|---|
| Colisão cross-entry alias-alias | Aliases de entradas distintas. | Sim. | Rejeitada em v1/v2/v3. |
| Colisão cross literal O1/O2 | Alias de uma entrada e nome canônico de outra. | Sim, após D2. | v1 passa a rejeitar; v2/v3 já rejeitam. |
| Self-alias explícito | Alias igual ao `name` da mesma entrada. | Não; D3. | v1 aceita; v2 descarta; v3 rejeita. R-2a. |
| Self-alias derivado | Evidência com alias igual ao `name` da mesma entrada. | Não; D3. | v1 deriva e aceita; v2/v3 não derivam. R-2a. |
| `INTRA_ALIAS` | Mesmo alias repetido na lista da mesma entrada. | Não, salvo decisão em contrário. | v1/v2 deduplicam e aceitam; v3 rejeita. R-2b. |
| Nome canônico duplicado | Dois `name` iguais. | Regra 1 de D1. | Rejeitado em todas as versões. |

### 5.2 Decisão necessária sobre R-2b

D1 aprovada é **cross-entry**. A D-15V não decidiu que a repetição intra-entrada entra na regra; a D-15W apenas a mencionou como “já tratada por versão”. O comportamento atual é:

- v1 Rust: `parsed.sort(); parsed.dedup()` — aceita; [C]
- v1 Python: `sorted(set(raw_aliases))` — aceita; [C]
- v2 Rust/Python: deduplicam a lista e aceitam; [C]
- v3 Rust/Python: rejeitam com `v3.schema.duplicate_alias`. [C]

**Proposta:** declarar `INTRA_ALIAS` fora de D1 e registrá-lo como **R-2b**, com T11 como caso de caracterização. Se o proprietário quiser D1 realmente “plena”, isso é uma decisão adicional (`DEC-INTRA`), não uma consequência automática de D2: exige rejeição no v1/v2, impacto de compatibilidade e teste negativo próprio. [P]

---

## 6. A-03 — conversão v2→v1 e equivalência condicional

### 6.1 Fatos do código

A conversão Rust v2→v1 (`crates/hpsi-ops/src/orientation/manifest_v2.rs:921–988`) reconstrói um objeto v1 e chama `ArchitectureFacts::from_json` em `:987`. O parser v1 valida:

- cada alias de `role_evidence` contra `tensor_role`; [C]
- alias de evidência dentro de `aliases`, quando `aliases` não é vazio; [C]
- e, após D2, cross literal. [C]

No v2, `role_evidence` é validado quanto a papel, eixo e orientação, mas **não** é exigido que o alias de evidência esteja em `aliases`, e o v2 **não deriva** aliases. O v2 também remove o self-alias da lista antes de validar. [C]

### 6.2 Condições de equivalência de veredito

Para um manifesto v2 aceito, o veredito v1 é o mesmo **somente** quando todas as condições abaixo valem:

1. `aliases` não é vazio;
2. todo `role_evidence.alias` está em `aliases`;
3. nenhum item de `role_evidence` tem alias igual ao próprio `name` da entrada;
4. nenhum alias declarado colide cross-entry;
5. nenhum alias declarado é nome canônico de outra entrada.

Quando `aliases` é vazio, o v1 deriva aliases da evidência; o v2 não deriva. Nesse caso, a igualdade de veredito não é afirmada: ela depende de os aliases derivados criarem ou não self/cross/alias-alias. [C]

### 6.3 Contraexemplos obrigatórios de T15

| Caso | v2 | v1 após conversão | Motivo |
|---|---|---|---|
| Evidência fora de `aliases` não vazio | aceita | rejeita | `role_evidence alias ... is not among aliases`. |
| Evidência de self com `aliases` não vazio | aceita (self descartado da lista) | rejeita | O alias de evidência não está mais em `aliases`. |
| `aliases` vazio e evidência = nome de outra entrada | aceita | rejeita cross | O v1 deriva o alias e o cross O1/O2 aparece. |
| `aliases` vazio e evidência = alias de outra entrada | aceita | rejeita alias-alias | O v1 deriva o alias efetivo. |
| `aliases` vazio e evidência = próprio nome | aceita | aceita | Veredito igual, mas o conjunto efetivo do v1 ganha o alias derivado; não há equivalência de dados. |

**Conclusão:** a conversão v2→v1 **não preserva informação suficiente** para prometer equivalência semântica global. T15 deve afirmar equivalência condicional, não “mesmo veredito” sem qualificação. [C]

---

## 7. A-04 — responsabilidade real do parser v3

No v3, `role_evidence` é apenas checado como array e contra `MAX_EVIDENCE` (`crates/hpsi-ops/src/orientation/manifest_v3/schema.rs:1154–1172`). Não há:

- validação de item de evidência;
- checagem de `alias` de evidência contra `aliases`;
- derivação de alias;
- validação semântica de papel, eixo ou orientação a partir de `role_evidence`.

A validação de alias do v3 ocorre sobre `name`/`aliases` (`schema.rs:823–848`) e usa `v3.schema.duplicate_alias`. O código equivalente em Python é `tools/manifest_v3.py:786–803`; `role_evidence` também só é aceito como lista/limite (`:983–990`). [C]

**Correção documental:** o v3 valida **formato e limite** de `role_evidence`, não o conteúdo semântico. Nenhum teste deve esperar rejeição v3 por alias de evidência fora de `aliases`. [C]

---

## 8. A-07 — D4 exato e normalização

### 8.1 Template canônico para cross literal

Para o v1 e o v2, o diagnóstico de cross literal é exatamente:

~~~text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
~~~

Onde:

- `alias` é o literal em disputa, depois de decodificado do JSON;
- `alias_entry` é a entrada que declarou o alias;
- `canonical_entry` é a entrada cujo `name` é o literal;
- os três valores são renderizados por um JSON string encoder canônico: Rust `serde_json::to_string`; Python `json.dumps(value, ensure_ascii=False)`. [P]

**Papéis:** não entram na mensagem. A ordem dos `roles` não pode alterar o texto nem o veredito. A identificação das entradas é feita por `alias_entry`/`canonical_entry`, não por “primeira/segunda”. [P]

**Nomes e aspas:** a colisão compara os valores decodificados, byte a byte em UTF-8, sem trim, sem case folding e sem normalização Unicode (NFC/NFD). O texto usa aspas duplas e escapes JSON; não se normaliza `'` para `"` nem se remove escape. [P]

**Comparação:** o texto é comparado exatamente, após a mesma codificação JSON nos dois idiomas. Se um nome não-ASCII ou de controle produzir encoding diferente entre Rust e Python, a implementação deve falhar a paridade e ser corrigida; não se normaliza a diferença. [P]

### 8.2 Escopo do template

O template acima é para **cross literal**. O texto existente de alias-alias permanece:

- v1: `... alias "<alias>" is declared twice, by "<e1>" and "<e2>"; one name belongs to one parameter`; [C]
- v2: `... alias "<alias>" is declared more than once`; [C]
- v3: `v3.schema.duplicate_alias` com as mensagens atuais. [C]

Se o proprietário quiser que alias-alias também nomeie as duas entradas de forma estável, isso é uma decisão adicional (`DEC-D4-ALIAS-ALIAS`), não uma extensão presumida de D4. [P]

### 8.3 Códigos

| Versão | Cross literal | Alias-alias | Nome duplicado |
|---|---|---|---|
| v1 Rust/Python | texto estável; sem código novo | texto existente; sem código novo | texto existente |
| v2 Rust/Python | texto estável; sem código novo | texto existente; sem código novo | texto existente |
| v3 Rust/Python | `v3.schema.duplicate_alias` | `v3.schema.duplicate_alias` | código existente; inalterado |

---

## 9. A-05 — `shared` como sexto self derivado

A D-15W contabilizou 5 casos aceitos com self-alias (2 explícitos e 3 derivados) e concluiu “16 sem self” no universo local de 21. A conclusão de 16 está errada: `shared_alias_across_identities` é um sexto caso com self derivado em e2, rejeitado por outro motivo. O universo correto é **15 sem self e 6 com self (5 aceitos + 1 rejeitado)**. [C]

| Versão | Veredito | Diagnóstico de execução | DECL/EFF/CROSS | Self |
|---|---|---|---|---|
| v1 Rust/Python | REJECTED | alias-alias existente: `alias "lm_head.weight" is declared twice ...` | 0/1/1 | derivado em e2 |
| v2 Rust/Python | REJECTED | O1: alias de e1 contra nome canônico de e2; texto cross estável após D4 | 0/0/1 | sem derivação |
| v3 Rust/Python | REJECTED | O2: nome de e2 colide com alias de e1; `v3.schema.duplicate_alias` | 0/0/1 | evidência ignorada |

**Evidência:** D-15S confirmou, por execução histórica, que as duas implementações rejeitam `shared` e concordam no veredito (`[E-D15S]`). A classificação do diagnóstico exato por versão é leitura estática do código (`[C]`); a D-15Y não reexecutou o caso. Não se deve colapsar “alias-alias” e “cross O1/O2” em uma única expectativa. [X]

---

## 10. A-06 — matriz D5 T01–T20

### 10.1 Matriz documental

A matriz abaixo tem exatamente 20 IDs, T01–T20. `T11` foi criado para a duplicação intra-entrada; não se renumera T12–T20. `T07-P`, `T08a` e `T08b` são subcasos do ID correspondente, não IDs novos. A matriz é **documental e não executada**.

**Baseline vs alvo:** T01/T02/T07/T08a/T08b/T20 em v1 são expectativa **pós-D1/D2**; hoje o v1 aceita cross literal. T03/T04/T05/T06/T09/T11/T12 refletem o comportamento atual por versão; T13/T14 são de paridade futura. Nenhuma linha foi executada. [C]

| ID | Cenário | Versões | Resultado esperado | Diagnóstico esperado | Categorias | Tipo |
|---|---|---|---|---|---|---|
| T01 | O1 puro: A=`dense.weight` sem aliases; B=`other.weight` com alias `dense.weight`. | v1,v2,v3 | Rejeita. | v1/v2 texto cross estável; v3 `v3.schema.duplicate_alias`. | 0/0/1 | negativo novo |
| T02 | O2 puro: B com alias `dense.weight` primeiro; A canônico depois. | v1,v2,v3 | Rejeita. | v1/v2 mesmo texto cross de T01; v3 mesmo código de T01. | 0/0/1 | negativo novo |
| T03 | `shared_alias_across_identities`: alias-alias efetivo + cross literal; self derivado em e2. | v1,v2,v3 | Rejeita em todas. | v1 alias-alias; v2 O1; v3 O2 `duplicate_alias`. | v1 0/1/1; v2/v3 0/0/1 | regressão |
| T04 | Alias-alias efetivo derivado: A omite aliases; evidência de A = alias de B. | v1,v2,v3 | v1 rejeita alias-alias; v2/v3 aceitam (sem derivação). | v1 alias-alias existente; v2/v3 sem erro. | v1 0/1/0; v2/v3 0/0/0 | negativo novo |
| T05 | Self-alias explícito: uma entrada, alias igual ao `name`. | v1,v2,v3 | v1 aceita/preserva; v2 aceita e descarta; v3 rejeita. | v1 sem erro; v2 sem erro; v3 `v3.schema.duplicate_alias` (N31). | 0/0/0; `SELF_ALIAS_EXPLICIT=1` | regressão |
| T06 | Self-alias derivado: A omite aliases; evidência alias = A.name. | v1 | v1 aceita/preserva; v2/v3 não se aplicam (sem derivação). | v1 sem erro. | 0/0/0; `SELF_ALIAS_DERIVED=1` | regressão |
| T07 | Aliases disjuntos válidos. | v1,v2,v3 | Aceita; nenhum alias vira chave. | — | 0/0/0 | positivo novo |
| T07-P | Identidade válida + payload duplicado/inválido, mesmo slot. | v2,v3 | Precedência: identidade primeiro; rejeita por payload, não por alias/identidade. | Diagnóstico de payload existente; nenhum diagnóstico de alias. | 0/0/0 | precedência |
| T08a | Cross derivado com canônico primeiro: A nome; B omite aliases, evidência = A.name. | v1,v2,v3 | v1 rejeita cross O1; v2/v3 aceitam. | v1 texto cross estável; v2/v3 sem erro de identidade. | v1 0/0/1; v2/v3 0/0/0 | negativo novo |
| T08b | Cross derivado com alias primeiro: B omite aliases, evidência = A.name; A nome depois. | v1,v2,v3 | v1 rejeita cross O2; v2/v3 aceitam. | v1 mesmo texto cross de T08a; v2/v3 sem erro. | v1 0/0/1; v2/v3 0/0/0 | negativo novo |
| T09 | Nome canônico duplicado. | v1,v2,v3 | Rejeita. | Mensagem/código atuais de nome duplicado. | 0/0/0; `DUPLICATE_NAME=1` | regressão |
| T10 | v3: alias cobre slot de profile. | v3 | Aceita; slot coberto; nenhum falso positivo. | — | 0/0/0 | positivo novo |
| T11 | `INTRA_ALIAS`: uma entrada declara o mesmo alias duas vezes na própria lista. | v1,v2,v3 | v1/v2 aceitam após dedup; v3 rejeita. | v1/v2 sem erro; v3 `v3.schema.duplicate_alias`. | 0/0/0; `INTRA_ALIAS=1` | residual R-2b / caracterização |
| T12 | Self explícito + cross literal no mesmo manifesto: e1 `name=a`, aliases `[a,b]`; e2 `name=b`. | v1,v2,v3 | v1/v2 rejeitam cross; v3 rejeita self antes do cross. | v1 cross O1; v2 O1; v3 `duplicate_alias`. | 0/0/1; `SELF_ALIAS_EXPLICIT=1` | negativo novo |
| T13 | Inversão de ordem de todo par negativo cross literal. | v1,v2,v3 | Mesmo veredito na ordem inversa. | v1/v2 texto cross estável; v3 mesmo código/classe. | conforme par | paridade |
| T14 | Paridade Rust/Python para T01–T13 e T20, incluindo T11. | v1,v2,v3 | Mesmo aceite/recusa, mesmo código/fragmento e mesmo texto cross. | Exato; JSON string; sem normalização de aspas. | conforme caso | paridade |
| T15 | Caminhos alternativos: v2→v1, generator e suite. | v1,v2,v3 | Equivalência condicional de T15-C1; contraexemplos explícitos. | Por caso; não há “mesmo veredito” global. | conforme caso | paridade/condicional |
| T16 | Corpus histórico v1. | v1 | 19 total: 6 aceitos, 13 rejeitados. | Conforme fixture; inalterado. | medido | histórico |
| T17 | Seeds históricos v2. | v2 | 15 total: 6 aceitos, 9 rejeitados; 15/15 paridade. | Conforme golden; inalterado. | medido | histórico |
| T18 | Suite histórica v3. | v3 | 74 total: 0 aceitos, 74 rejeitados; 74 golden-lines. | Conforme suite; inalterado. | medido | histórico |
| T19 | Manifestos locais v1. | v1 | 21 total: 8 aceitos, 13 rejeitados; 21/21 AGREE. | Relatório local, somente leitura. | medido | histórico |
| T20 | Alias-alias declarado puro: duas entradas, mesmo alias, sem colisão de nome. | v1,v2,v3 | Rejeita em todas. | v1 `is declared twice`; v2 `is declared more than once`; v3 `duplicate_alias`. | 1/1/0 | regressão |

**T11 e o delta de casos:** T11 é candidato a caso novo, mas não pertence a T16 (histórico congelado). Se for materializado no fixture v1, o delta v1 passa de +7 (T01/T02/T04/T07/T08/T12/T20) para **+8**. A suíte v3 também pode receber um caso T11 adicional se a caracterização for autorizada; os 74 históricos não mudam. [P]

### 10.2 Contagens objetivas de T16–T19

| ID | Universo | Total | Aceitos | Rejeitados | Paridade / golden | Evidência |
|---|---|---:|---:|---:|---|---|
| T16 | Fixture v1 `tests/fixtures/identity_alias_cases.json` | 19 | 6 | 13 | 19/19 expectativas | D-15S [E-D15S] |
| T17 | `fuzz/regressions/manifests/*.json` | 15 | 6 | 9 | 15/15 Rust/Python | `golden/manifest-seeds.json` [E-D15Y] |
| T18 | `tests/fixtures/manifest_v3/suite/cases.json` | 74 | 0 | 74 | 74 golden-lines; 63 fixtures de inventário | D-15S/D-15X [C] |
| T19 | 19 casos v1 + 2 standalone locais | 21 | 8 | 13 | 21/21 AGREE | D-15S [E-D15S] |

Allowlist local de T19: `tests/fixtures/identity_alias_cases.json` (19 manifestos) + `fuzz/regressions/manifests/seed_v1_legacy.json` + `fuzz/regressions/manifests/seed_manifest_valid.json` (2 standalone). Nenhum arquivo fora dessa lista é inventário local. [C]

T17 e T18 não afirmam cobertura externa; são corpus congelados do repositório. T19 não é inventário universal. Nenhum relatório local pode ser descrito como “todos os consumidores”. [X]

### 10.3 Critérios de aceitação D5

1. A matriz T01–T20 é executada em ambas as linguagens, por versão aplicável; T11 incluído. (futuro)
2. O1 e O2 têm casos separados; alias-alias declarado (T20) e derivado (T04) também.
3. Negativos verificam o código/fragmento exato e nomeiam `alias_entry` e `canonical_entry` quando o diagnóstico é cross.
4. T07 e T07-P provam que payload não é consultado antes da identidade.
5. T16–T19 mantêm os números acima; qualquer divergência bloqueia a implementação.
6. Categorias aprovadas e rótulos auxiliares permanecem separados nos dados e nos relatórios.
7. Nenhuma fixture histórica é removida ou renomeada; novo delta é auditado por hash. [P]

---

## 11. A-08 / A-09 — alternativas, conversão e nomenclatura

### 11.1 Alternativas R-2a

| Alternativa | O que faz | O que não faz |
|---|---|---|
| A — manter v1 aceitando self | Preserva 5 aceitos e a compatibilidade do v1. | Não fecha R-2a; R-2 continua aberto. |
| B — v1 rejeitar self como v3 | Alinha v1 ao alvo de self. | Quebra 5 fixtures aceitos; fecha apenas R-2a; não resolve R-2b/R-2c nem fecha R-2. |
| C — v2/v3 aceitarem self | Unifica por baixo. | Reverte N31/v3 e descarta/aceita de forma diferente; não é alvo aprovado. |
| D — normalizar no gerador/importador | Evita novos manifestos self. | Não corrige manifestos existentes nem a API pública. |
| E — adiar e declarar residual | Não força decisão prematura. | R-2a permanece aberto; R-2 não fecha. |

**Nenhuma alternativa é escolhida por esta revisão.** A frase “B fecha R-2 totalmente” fica retirada: B fecha somente R-2a, e ainda com quebra de 5 casos aceitos. [X]

### 11.2 Nomenclatura

- “plena” sem qualificador é ambígua; usar **“unicidade cross-entry”** para D1 e nomear `INTRA_ALIAS`/self/API em separado.
- “dedup implícito” não é regra de colisão: v1/v2 deduplicam a lista intra-entrada; isso não é alias-alias cross-entry.
- O1 é alias da entrada atual contra **nome** já visto; O2 é nome da entrada atual contra **alias** de entrada anterior. Não inverter os rótulos.
- `shared` não é alias-alias declarado; é alias-alias **efetivo** após derivação v1, com cross literal. [X]

---

## 12. D6 — inventário local e relatório de impacto

- D6 continua **INV-LOCAL**: somente leitura, sem rede, sem alegar cobertura externa.
- O relatório de impacto deve usar o rótulo provisório `docs/audits/2026-12-03-hpsi-d15y-r2-local-impact-report.md`; o rótulo `d15x` proposto na D-15W pertence à revisão adversarial e não deve ser reutilizado. [X]
- O relatório deve registrar: 21 manifestos locais, 8 aceitos, 13 rejeitados, 21/21 AGREE; 15 seeds v2 (6/9); 74 casos v3 (0/74); e os hashes dos inputs.
- Nenhum arquivo é alterado por D6; qualquer escrita exige autorização específica. [P]

---

## 13. Migração e ordem segura

1. Congelar baseline e hashes de D-15W/D-15X/D-15V/D-15T-02.
2. Executar D6 local ou aceitar o risco por escrito.
3. Corrigir D1 no v1 Rust e Python: nome duplicado, alias-alias, cross O1, cross O2; self continua aceito; intra continua deduplicado (R-2b).
4. Normalizar o texto cross v1/v2; não alterar códigos; preservar alias-alias existente.
5. Manter v2/v3 sem mudança de aceitação; v3 sem código novo.
6. Criar a matriz T01–T20 e os casos históricos apenas sob autorização; T11 é caracterização R-2b.
7. Atualizar documentação e nota de quebra; não presumir migração automática.
8. Decidir R-2a e os escopos R-2b/R-2c em etapa do proprietário; depois, autorização específica para B3.6.

**Rollback:** por commit, sem alterar dados em disco; fixtures originais preservadas por hash; novos casos removíveis. Nenhuma migração é executada nesta etapa.

---

## 14. Critérios objetivos C1–C9

| ID | Critério | Evidência necessária | Status em D-15Y |
|---|---|---|---|
| C1 | Escopo de D1: cross-entry admission, ou incluir intra-entrada | Texto normativo; decisão D1-A/D1-S e `DEC-INTRA` | `PENDENTE_OWNER`; R-2b/R-2c abertos |
| C2 | Fronteira da API pública definida | Declaração de admissão vs construção; decisão de endurecimento | `PENDENTE_OWNER` |
| C3 | Matriz T01–T20 completa, T11 e contagens exatas | Tabela acima; T16–T19 com números | `DOCUMENTAL_OK_NAO_EXECUTADO` |
| C4 | Conversão v2→v1 com resultado por versão | Condições T15-C1 e contraexemplos | `DOCUMENTAL_OK_CONDICIONAL` |
| C5 | Texto D4 exato e normalizado | Template, JSON string, papéis fora, comparação exata | `PENDENTE_CONFIRMACAO_OWNER` |
| C6 | D6 executado ou risco aceito | Allowlist, hashes, contagens e relatório local | `PENDENTE_AUTORIZACAO` |
| C7 | R-2a decidido (A–E) ou adiado explicitamente | Registro do proprietário; sem fechamento automático | `PENDENTE_OWNER` |
| C8 | D7 e B3.6 mantidos separados | Nenhuma autorização emitida; B3.6 bloqueado | `MANTIDO` |
| C9 | Nenhuma afirmação de cobertura externa | Nota de limitação e comunicação revisadas | `DOCUMENTADO` |

**Leitura correta:** C3/C4 são completos apenas como documentação; não são execução. C1/C2/C5/C6/C7 dependem do proprietário ou de autorização. Nenhum critério autoriza implementação. [P]

### 14.1 Estado das decisões D1–D7

| Decisão | Status em D-15Y | Observação |
|---|---|---|
| D1 | `APPROVED_SCOPE_PENDING` | Cross-entry aprovada; D1-A/D1-S e `DEC-INTRA` pendentes; R-2c aberto. |
| D2 | `APPROVED_NOT_IMPLEMENTED` | V1-IN; nenhuma implementação autorizada. |
| D3 | `APPROVED_R2A_PENDING` | V3-TARGET; self-alias permanece R-2a, sem escolha. |
| D4 | `APPROVED_TEXT_PENDING` | E-REUSE; template exato aguarda confirmação do proprietário. |
| D5 | `DOCUMENTAL_COMPLETE_NOT_EXECUTED` | T-FULL; matriz 20 IDs, nenhuma execução. |
| D6 | `PENDING_AUTHORIZATION` | INV-LOCAL; não executado. |
| D7 | `MAINTAINED` | AUTH-LATER; B3.6 bloqueado. |

Nenhuma decisão D1–D7 foi reaberta ou alterada por D-15Y; os status acima registram apenas o que a reconciliação pode demonstrar documentalmente. [P]

### 14.2 Decisões adicionais necessárias

| ID | Pergunta | Consequência |
|---|---|---|
| `DEC-INTRA` | Intra-entrada pertence a D1? | Se sim, v1/v2 passam a rejeitar; R-2b vira implementação; se não, T11 é caracterização e R-2b permanece residual. |
| `DEC-API` | D1 é admissão documental ou system-wide? | Se system-wide, exige mudança de API e autorização específica (R-2c). |
| `DEC-CONV` | Aceita equivalência condicional v2→v1? | Se não, é necessário um conversor que preserve evidência ou uma política de rejeição explícita. |
| `DEC-D4` | Confirma o template exato/JSON string? | Se não, o texto permanece não implementável e C5 continua aberto. |
| `DEC-R2A` | A–E para self-alias. | Nenhuma escolha nesta etapa; R-2a permanece pendente. |

---

## 15. Limitações e verificação

1. Nenhum teste, `cargo test`, `pytest`, fuzz, benchmark, migração ou CLI foi executado. [C]
2. As contagens T16–T19 são históricas/medidas de arquivos, não reexecução; T17 foi conferido no golden e T19 em D-15S. [E-D15S]/[E-D15Y]
3. Não há inventário externo; a cobertura local de 21 manifestos não é universal. [R]
4. Não foi demonstrado consumo real de `ArchitectureFacts`/`ArchitectureOracle.__init__` em produção; A-01 é lacuna de superfície, não exploração observada. [R]
5. O template D4 exato ainda depende de confirmação do proprietário; paridade de JSON string para casos não-ASCII deve ser verificada na implementação. [P]
6. T11 e R-2b não são absorvidos por D1 sem decisão; T07-P/T08a/T08b são subcasos documentais, não fixtures criadas. [P]
7. A D-15W/D-15X/D-15V/D-15T-02 permanecem preservadas; esta revisão não as reescreve.

### 15.1 Verificações finais exigidas

| Item | Esperado |
|---|---|
| Documentos novos | este plano + `docs/audits/2026-12-03-hpsi-d15y-reconciliation-matrix.md`, somente |
| Untracked antes / depois | 88 / 90 |
| Tracked modificados | nenhum |
| Índice / staged | vazio / 0 |
| Stash | vazio |
| Branch / HEAD | `feat/hpsi-v0.2-p0-4-smollm2-t0` / `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Predecessores | bytes/linhas/SHA-256 inalterados |
| Código/testes/fixtures/contratos/workflows | nenhuma alteração |
| Migração / B3.6 / commit / push | nenhum |

---

## 16. Veredito

**`RECONCILIATION_COMPLETE_WITH_RESTRICTIONS`**

A reconciliação documental cobre os nove achados A-01–A-09 e as correções C-01–C-15: a matriz volta a T01–T20, `shared` é classificado por versão, a conversão v2→v1 deixa de prometer equivalência global, o v3 é descrito corretamente e D4 tem template verificável.

As restrições não são falhas de reconciliação; são decisões ainda abertas:

- **R-2 permanece OPEN.** Nenhuma implementação foi feita e nenhuma decisão de fechamento foi emitida.
- **R-2a permanece PENDING_OWNER_DECISION.** Nenhuma alternativa A–E foi escolhida.
- **R-2b permanece OPEN** enquanto intra-entrada não for decidida.
- **R-2c permanece OPEN** enquanto a fronteira da API pública não for decidida.
- **B3.6 permanece BLOCKED.**
- **Implementação permanece NOT_AUTHORIZED.**

Este veredito não é autorização de implementação, não declara R-2 fechado e não presume qualquer autorização futura.
