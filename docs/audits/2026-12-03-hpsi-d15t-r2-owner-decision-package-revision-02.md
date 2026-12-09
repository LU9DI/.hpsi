# D-15T — Pacote de decisão R-2 para o proprietário

- **Data:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Baseline da decisão:** mesmo HEAD; nenhuma alteração rastreada foi produzida por esta etapa.
- **Entrada habilitante:** `docs/audits/2026-12-03-hpsi-d15s-independent-d15r-audit.md` (29157 bytes, 363 linhas, SHA-256 `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c`), veredito `PASS_WITH_RESTRICTIONS`.
- **Status deste documento:** `OWNER_DECISIONS_APPROVED_IMPLEMENTATION_NOT_AUTHORIZED`
- **Escopo:** registro formal das decisões aprovadas. **Nenhuma** opção é implementada ou iniciada. **B3.6 não é liberado.** Não há código, fixture, teste, contrato ou workflow novo nesta etapa.
- **Revisão:** revision-02 (2026-12-03), criada pelo registro de aprovação `docs/audits/2026-12-03-hpsi-d15v-owner-approval-record.md`. O original e a revision-01 permanecem preservados byte a byte; esta revisão registra as sete decisões aprovadas e não altera a análise técnica das opções.
- **Aprovação do proprietário:** D1–D7 aprovadas explicitamente em 2026-12-03. É decisão do proprietário, **não** resultado de auditoria independente. **A implementação não está autorizada** (D7 = AUTH-LATER); B3.6 permanece bloqueado.

### Como ler este pacote

Cada decisão D1–D7 mantém opções, recomendação técnica, consequências de compatibilidade, evidência, riscos e critérios de aceitação, agora fechando com `OWNER_DECISION: APPROVED` e a determinação registrada em 2026-12-03. A aprovação registra a política escolhida; **não autoriza implementação**: D7 = AUTH-LATER, e a autorização de implementação será decisão futura e separada.

Classes de evidência usadas:

| Classe | Significado |
|---|---|
| `[E]` | executado nesta linha de evidência (D-15R + reprodução D-15S) |
| `[C]` | inspeção estática de código, fixture ou contrato |
| `[I]` | inferência não executada |
| `[X]` | divergência documental confirmada |
| `[U]` | não verificado |

---

## 1. Base factual comum

Esta seção é a base que todas as decisões compartilham; as seções seguintes não a repetem.

### 1.1 Comportamento executado

| Cenário | v1 Rust `from_json` | v1 Python `load_document` | v1 Python `load` | Origem |
|---|---|---|---|---|
| O1 puro (`dense.weight` primeiro; `other.weight` com alias `dense.weight`) | ACCEPTED, rc 0 | ACCEPTED, rc 0 | ACCEPTED, rc 0 | `[E]` D-15R, reproduzido na D-15S |
| O2 puro (`other.weight` com alias `dense.weight` primeiro; `dense.weight` depois) | ACCEPTED, rc 0 | ACCEPTED, rc 0 | ACCEPTED, rc 0 | `[E]` D-15R, reproduzido na D-15S |
| Alias-alias (`shared` em duas entradas) | REJECTED, rc 3 | REJECTED, rc 3 | REJECTED, rc 3 | `[E]` D-15R, reproduzido na D-15S |
| 21 manifestos da matriz | 21/21 acordo | 21/21 acordo | 21/21 acordo | `[E]` D-15S |

Mensagem alias-alias reproduzida (idêntica à D-15R, variação apenas de aspas): `b.weight: alias "shared.weight" is declared twice, by "b.weight" and "a.weight"; one name belongs to one parameter`. [E]

### 1.2 Comportamento por inspeção

| Ponto | v1 | v2 | v3 |
|---|---|---|---|
| Nome duplicado | recusa `[C]` | recusa `[C]` | recusa `[C]` |
| Alias duplicado entre entradas | recusa `[C]` | recusa `[C]` | recusa `[C]` |
| Alias = nome canônico de outra entrada (O1/O2) | **aceita** `[C]`; O1 e O2 executados `[E]` | **recusa** nas duas ordens `[C]` | **recusa** nas duas ordens `[C]` |
| Self-alias (`alias == own name`) | aceita e preserva `[C]` | descarta `[C]` | recusa `[C]` |
| Código estruturado de erro | não | não | sim, catálogo fechado |

Localização exata, verificada na D-15S:

- Rust v1: `crates/hpsi-ops/src/orientation.rs:1169-1173` (nome repetido) e `:1174-1187` (alias só contra aliases de outras entradas).
- Python v1: `tools/audit_hpsi_container.py:575-576` (nome repetido) e `:689-698` (alias só contra aliases de outras entradas).
- Python v1 `load()`: `tools/audit_hpsi_container.py:528-534` lê o arquivo, decodifica e delega a `load_document(root, path)` em `:537`. Não é um segundo parser. [C]
- Rust v3: `crates/hpsi-ops/src/orientation/manifest_v3/schema.rs:823-848`; `alias_owner` recebe cada alias e cada nome, e o cheque `alias_owner.get(&name)` em `:842-848` cobre a ordem inversa. Código `v3.schema.duplicate_alias` em `manifest_v3/codes.rs:87`.
- Python v3: `tools/manifest_v3.py:786-803`, mesma estrutura de `alias_owner`, incluindo `:798-803` para o nome que colide com alias de outra entrada.
- Contrato v3: `docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md:207` (namespace único entre `name`/`aliases`), `:456` e `:659` (`v3.schema.duplicate_alias` cobre “alias colide com nome ou alias”, caso N31).
- Política: `docs/orientation-policy.md:294-296` (manifesto que nomeia alias de outra identidade é recusado por ambos os auditores). [C]

### 1.3 Fixture v1 — estado medido

| Grandeza | Valor | Base |
|---|---:|---|
| Manifestos embutidos em `tests/fixtures/identity_alias_cases.json` | 19 | `[E]` parse direto |
| Manifestos standalone (`seed_v1_legacy.json`, `seed_manifest_valid.json`) | 2 | `[E]` byte hash |
| Total | 21 | — |
| Casos aceitos (`expect == null`) | 6 (casos 1-6) | `[E]` |
| Casos recusados (`expect` = fragmento de mensagem) | 13 (casos 7-19) | `[E]` |
| Com alias explícito contendo o próprio `name` (S-E) | 4 (`tied`, `untied`, `evidence_alias_not_declared`, `shared`) | `[E]` |
| Com `role_evidence` derivando self-alias (S-D) | 12 | `[E]` |
| Sobreposição S-E ∩ S-D | 1 (`shared_alias_across_identities`) | `[E]` |
| Self-alias distintos | 15 (4 + 12 − 1) | `[E]` |
| Aceitos self-alias-like | 5 (2 explícitos + 3 derivados: `positional`, `conv1d`, `pairing`) | `[E]` |
| Casos O1 puros / O2 puros na fixture | 0 / 0 | `[E]` |
| Manifestos aceitos standalone | 2/2 | `[E]` |

Ressalvas de precisão herdadas da D-15S (não bloqueantes, afetam rastreabilidade):

- A-1: `expect` é fragmento de mensagem esperada na recusa, não booleano de aceitação.
- A-2: no caso `shared`, a tabela da D-15R registra `Alias-alias = 1` e o `reconciliation.json` registra `0` porque as duas fontes usam definições distintas — a tabela conta aliases **efetivos** após a derivação de `role_evidence` (a entrada 2 deriva o alias `lm_head.weight` e colide com o alias declarado `lm_head.weight` da entrada 1); o JSON conta apenas o campo `aliases` **declarado**. Ambos os números são reproduzíveis; o defeito é a ausência do rótulo da definição, corrigido na errata D-15U. O resultado (REJECTED nas duas linguagens; O2 puro não exercitado) não muda.
- A-3/A-4: uma verificação textual foi classificada `[E]` quando é inspeção; a frase sobre “paridade O1 nos 19 casos” superestima o escopo do gate de pytest.

### 1.4 O que **não** existe

- Não há inventário de manifestos v1 externos. O universo do repositório não usa colisão cross-entry; o universo externo é desconhecido. [X/U]
- Não há evidência de execução de CI nesta linha de evidência. [U]
- Não há fixture v3 de O2 puro (a cobertura existente é N31, na ordem alias→nome). [C]
- D15J-01 a D15J-04 permanecem `D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED`; a certificação documental do D-15N continua não emitida. B3.6 permanece bloqueado. [E]

---

## 2. D1 — Unicidade cross-entry

`[OWNER_DECISION_REQUIRED]` Definir se todo `name` e todo `alias` pertencem a um único namespace por manifesto, de modo que nenhum alias possa coincidir com `name` ou alias de outra entrada.

### 2.1 Opções

| Opção | Definição | Quem recusa | Efeito em O1/O2 no v1 |
|---|---|---|---|
| **A — namespace único, escopo cross-entry** | nenhum alias coincide com `name` nem com alias de outra entrada | v1, v2 e v3 | O1 e O2 passam a ser recusados |
| **A-parcial — só alias×alias** | alias não coincide com alias de outra entrada; colisão com `name` fica permitida | v1 mantém aceitação | O1/O2 continuam aceitos no v1 |
| **B — aliases consultivos** | aliases podem coincidir com `name`; resolução normativa usa só o `name` | nenhum dialeto muda | O1/O2 continuam aceitos em todos |
| **C — precedência canônica** | colisão aceita; `name` tem precedência normativa sobre alias | idem | O1/O2 continuam aceitos, com regra de precedência documentada |
| **D1-FREEZE** | nenhuma mudança de contrato em v1/v2; v3 permanece como está | v3 já recusa | v1/v2 mantêm a aceitação |

### 2.2 Recomendação técnica

`[PROPOSAL]` **A, com escopo cross-entry, condicionada a D3 e D2.**

Justificativa: o v3 já impõe namespace único no contrato (`p04l:207`) e já recusa as duas ordens (`schema.rs:823-848`, `manifest_v3.py:786-803`); o v2 já recusa ambas por inspeção. A opção A elimina a ambiguidade de identidade nominal que R-2 descreve, sem tocar payload, VQ ou bytes. A opção B mantém uma ambiguidade documentada que a política de orientação já proíbe no v3 e que o v2 já recusa — em desacordo com o comportamento observado. A opção C preserva a ambiguidade e transfere a resolução para o consumidor, o que é justamente o que R-2 questiona.

Sem D3 resolvida, A não fica completa: a plena inclui self-alias; sem D2, A atinge o v1 sem que a compatibilidade externa esteja quantificada.

### 2.3 Consequências de compatibilidade

- v3: **nenhuma** — o comportamento e o código `v3.schema.duplicate_alias` já são os recomendados. [C]
- v2: **nenhuma** — já recusa as duas ordens. [C]
- v1: **quebra explícita**, se D2 escolher V1-IN: manifestos v1 com colisão cross-entry passam de aceitos a recusados. Nenhum manifesto v1 do repositório é afetado. O universo externo é desconhecido.
- Sem D6, o volume da quebra v1 não pode ser quantificado.

### 2.4 Evidência

- `[E]` O1 e O2 aceitos no v1, Rust e Python, exit 0 (D-15R, reproduzido na D-15S).
- `[C]` v2 e v3 recusam nas duas ordens (código e fixture).
- `[C]` `p04l:207` e `policy:294-296` já exigem a unicidade.
- `[E]` Controles alias-alias e O1 no v1 continuam com o resultado anterior — nenhum teste atual muda sob A além dos novos negativos.

### 2.5 Riscos

- Quebra de manifestos v1 externos não inventariados (risco principal).
- Se a implementação tratar apenas O1, o resultado é parcial; a D-15Q §6 alerta que um patch que só trate a ordem canônico-primeiro deixa O2 aberto. [C]
- Descrição “todos os dialetos iguais” seria falsa com self-alias ainda divergente (D3).

### 2.6 Critérios de aceitação

1. O1 e O2 recusados em cada dialeto incluído por D2, em Rust e Python, com **o mesmo resultado semântico e o mesmo código/fragmento textual**.
2. Manifesto válido com aliases disjuntos continua aceito; nenhum falso positivo.
3. Alias-alias continua recusado; `name`-`name` continua recusado.
4. Self-alias tem o resultado definido por D3, não inferido da cláusula cross-entry.
5. Nenhum consumidor lê payload antes da recusa.
6. A decisão registra se o v1 está no escopo (D2) e se a quebra é aceita.

**OWNER_DECISION: APPROVED** — determinação **A — unicidade cross-entry** (namespace único de `name` e `alias` por manifesto, nas duas ordens). Aprovação explícita do proprietário em 2026-12-03; não é resultado de auditoria independente. O escopo inclui self-alias conforme D3 e v1 conforme D2. **A implementação não está autorizada** (D7).

---

## 3. D2 — Escopo legado do v1: `V1-IN` ou `V1-FREEZE`

`[OWNER_DECISION_REQUIRED]` Decidir se o v1 entra na correção de R-2.

### 3.1 Opções

| Opção | v1 | v2 | v3 | Resultado |
|---|---|---|---|---|
| **V1-IN** | passa a recusar O1/O2; quebra declarada | inalterado (já recusa) | inalterado (já recusa) | R-2 fechado para v1/v2/v3, com nota de quebra |
| **V1-FREEZE** | inalterado; aceita O1/O2; divergência registrada como residual | inalterado | inalterado | R-2 fechado só em v2/v3; v1 declarado divergente |
| **V1-IN-parcial** | recusa só uma ordem (não recomendado) | inalterado | inalterado | R-2 permanece parcial, com risco de falso senso de fechamento |

### 3.2 Recomendação técnica

`[PROPOSAL]` **V1-IN com quebra explícita**, condicionado a D6 (inventário) e a decisão explícita de D3; **V1-FREEZE** é a alternativa aceitável se a compatibilidade for prioritária e o inventário não for autorizado.

Razão: o v2 e o v3 já recusam; manter o v1 aceitando cria a divergência que a própria D-15Q documenta como R-2. V1-IN é o único caminho que fecha a divergência sem prometer compatibilidade que o contrato não garante. Ao mesmo tempo, V1-IN **não pode** ser autorizado antes do inventário: sem D6, a quebra é real mas não quantificada, e a D-15R registra que não há inventário v1 externo.

### 3.3 Consequências de compatibilidade

- V1-IN: quebra explícita em manifestos v1 externos com colisão cross-entry; precisará de nota de quebra e versão/entrada documentada. Nenhum manifesto v1 do repositório é afetado.
- V1-FREEZE: nenhuma quebra; R-2 fica oficialmente cross-entry-only no v1, e a divergência precisa ser contada como residual, não como fechada.
- Em ambos: v2 e v3 não mudam.

### 3.4 Evidência

- `[E]` v1 aceita O1/O2 nas duas linguagens e no fluxo `load()`; o v1 do repositório não usa colisão cross-entry.
- `[X]` Não há levantamento externo; a ausência de inventário está registrada na D-15Q §7 e na D-15R §7.
- `[C]` v2 e v3 já recusam; não precisam de mudança sob nenhuma opção.

### 3.5 Riscos

- V1-IN sem inventário: quebra não quantificada.
- V1-FREEZE: R-2 permanece aberto no v1 por decisão, não por omissão; precisa ser registrado assim.
- V1-IN parcial: deixa O2 aberto e não pode ser descrito como fechamento.
- **Risco obrigatório de compatibilidade (D2 = V1-IN):** manifests v1 externos podem depender da aceitação anterior de colisões cross-entry; não existe inventário externo completo; a mudança pode rejeitar documentos antes aceitos; a quebra deve ser documentada com orientação de migração. **Não há promessa de compatibilidade retroativa.**

### 3.6 Critérios de aceitação

1. A opção é registrada por dialeto, com o v1 explicitamente nomeado.
2. Se V1-IN: nota de quebra, inventário concluído (ou risco aceito por escrito) e testes O1/O2 no v1 em Rust e Python.
3. Se V1-FREEZE: a documentação declara que R-2 é cross-entry-only no v1 e que self-alias, se mantido, é divergência separada (D3).
4. Nenhuma promessa de compatibilidade externa é feita sem o inventário.

**OWNER_DECISION: APPROVED** — determinação **V1-IN — o v1 entra na correção de R-2**, rejeitando colisões cross-entry, com quebra de compatibilidade explicitamente documentada. A execução do inventário local (D6) precede a implementação; a nota de quebra e a orientação de migração são obrigatórias. **Não há promessa de compatibilidade retroativa.** A implementação não está autorizada (D7).

---

## 4. D3 — Self-alias

`[OWNER_DECISION_REQUIRED]` Definir o resultado de `alias == own name` por dialeto.

### 4.1 Opções

| Opção | v1 | v2 | v3 | Fixtures |
|---|---|---|---|---|
| **KEEP** | aceita e preserva | descarta | recusa | os dois fixtures v1 positivos com self explícito permanecem |
| **V3-TARGET** | aceita até D2; alvo futuro é recusar | descarta | recusa | v1 permanece até D2; N31 permanece |
| **ALL-REJECT** | recusa | recusa | recusa | dois fixtures v1 precisam mudar; N31 permanece |
| **ALL-DISCARD** | descarta | descarta | descarta | dois fixtures v1 mudam; v3 teria de relaxar |

### 4.2 Recomendação técnica

`[PROPOSAL]` **V3-TARGET**: preservar a semântica restritiva do v3; manter o v1 aceitando até D2 decidir; v2 permanece descartando. Se D2 escolher V1-IN, a evolução natural é ALL-REJECT, com atualização explícita dos dois fixtures v1 e paridade Rust/Python. Se D2 escolher V1-FREEZE, o resultado prático é KEEP e self-alias fica registrado como R-2a residual.

Justificativa: o v3 é o dialeto com a regra mais estrita e o único com N31; relaxá-lo não tem base contratual. O v1 não deve ser alterado por inferência, porque dois fixtures positivos dependem do comportamento atual e a compatibilidade v1 ainda não foi decidida.

### 4.3 Consequências de compatibilidade

- V3-TARGET/KEEP: self-alias continua aceito no v1 e descartado no v2 — divergência documentada, não fechada.
- ALL-REJECT: dois fixtures v1 positivos mudam de expectativa; o v2 muda de descarte para recusa; a paridade textual precisa ser revalidada.
- ALL-DISCARD: reabre o v3 e não é recomendado.

### 4.4 Evidência

- `[E]` 5 casos aceitos self-alias-like na fixture (2 explícitos: `tied`, `untied`; 3 derivados: `positional`, `conv1d`, `pairing`).
- `[C]` v1 preserva, v2 descarta, v3 recusa (N31).
- `[C]` O conceito de self-alias não está definido no contrato v1; a classificação vem da fixture e do código.

### 4.5 Riscos

- Mudar o v1 sem decisão expressa de D2 é o risco principal.
- Se ALL-REJECT, a mudança do v2 de descarte para recusa é uma mudança de semântica que precisa de teste próprio.
- Se self-alias permanecer no v1, não pode ser contado como R-2 fechado.

### 4.6 Critérios de aceitação

1. A decisão é explícita por dialeto (v1, v2, v3) e por linguagem.
2. Nenhum self-alias é descartado silenciosamente sem que isso seja a política escolhida.
3. Se ALL-REJECT: os dois fixtures v1 são atualizados e a paridade Rust/Python é revalidada.
4. Se KEEP ou V3-TARGET: a divergência é documentada e não é contada como R-2 fechado.
5. N31 continua negativo e os positivos v1 continuam com expectativa explícita.

**OWNER_DECISION: APPROVED** — determinação **V3-TARGET — manter o v1 conforme D2 e preservar a política restritiva do v3.** Com D2 = V1-IN, o v1 continua aceitando self-alias (alvo futuro é recusar), o v2 continua descartando e o v3 continua recusando (N31). Self-alias permanece residual (R-2a) e **não** conta como R-2 fechado. A implementação não está autorizada (D7).

---

## 5. D4 — Forma de erro

`[OWNER_DECISION_REQUIRED]` Definir código/texto do erro para colisão cross-entry, por versão.

### 5.1 Fatos sobre os erros atuais

| Versão | Mecanismo | Código estruturado? | Situação cross-entry hoje |
|---|---|---|---|
| v1 | `OrientationError(String)` | não | aceita; alias-alias usa texto estável |
| v2 | `OrientationError(String)` | não | recusa; mensagens diferem entre O1 e O2 por ordem de checagem |
| v3 | código estável + mensagem | sim, catálogo fechado | recusa com `v3.schema.duplicate_alias` |

### 5.2 Opções

| Opção | v1/v2 | v3 | Novo código? | Contrato |
|---|---|---|---|---|
| **E-REUSE** | texto determinístico nomeando as duas entradas e o nome disputado | reutiliza `v3.schema.duplicate_alias` | não | nenhum para v3 |
| **E-NEW-V3** | texto como acima | novo código, p.ex. `v3.schema.alias_canonical_collision` | sim | emenda + nova versão |
| **E-STRUCT** | sistema de códigos onde hoje há string | mantém código atual | novo sistema em v1/v2 | mudança de API |

### 5.3 Recomendação técnica

`[PROPOSAL]` **E-REUSE.** O catálogo v3 é fechado e `v3.schema.duplicate_alias` já cobre “alias colide com nome ou alias” (`p04l:456`, `:659`). Criar código novo exigiria emenda de contrato e nova versão, sem ganho de validação. No v1/v2, a forma compatível é texto estável com as duas entradas e o nome disputado; não um código inventado.

Forma textual sugerida `[PROPOSAL]`, apenas se D2 incluir o v1 e D1 escolher A:

- O1: `alias "dense.weight" of "other.weight" collides with the canonical name of "dense.weight"; one name belongs to one parameter`
- O2: `name "dense.weight" collides with an alias of "other.weight"; one name belongs to one parameter`

### 5.4 Consequências de compatibilidade

- v3: nenhuma mudança de código; nenhuma emenda; mensagem pode ser a atual.
- v2: normalizar mensagens é decisão de diagnóstico, não de validação; consumidores que comparam texto podem ser afetados.
- v1: texto novo só aparece onde hoje há aceitação, portanto não há consumidor legítimo dependendo dele.

### 5.5 Evidência

- `[C]` `p04l:456` e `:659` ligam a condição ao código existente; o catálogo v3 é fechado (`p04l §10`).
- `[C]` v1/v2 não têm códigos estruturados; a forma compatível é string.
- `[E]` As mensagens reproduzidas da D-15R são determinísticas e nomeiam as duas entradas.

### 5.6 Riscos

- E-NEW-V3 reabre o catálogo fechado — não recomendado.
- Mensagens de v2 diferirem entre O1 e O2 continua um defeito de diagnóstico até D4 ser aplicado.
- Paridade textual Rust/Python imperfeita se as mensagens não forem especificadas literalmente.

### 5.7 Critérios de aceitação

1. Mesmo dialeto/língua emite o mesmo código (v3) ou o mesmo fragmento estável (v1/v2), independentemente da ordem.
2. A mensagem nomeia as duas entradas e o nome disputado; não há “primeiro vencedor”.
3. O v3 usa somente código do catálogo fechado; nenhum código novo sem emenda.
4. Rust e Python produzem o mesmo resultado semântico e o mesmo código/fragmento.
5. Testes verificam código v3 e fragmento textual v1/v2; não dependem de ordem interna.

**OWNER_DECISION: APPROVED** — determinação **E-REUSE — reutilizar `v3.schema.duplicate_alias`.** v3 mantém o catálogo fechado, sem código novo; v1/v2 usam texto estável nomeando as duas entradas e o nome disputado. A implementação não está autorizada (D7).

---

## 6. D5 — Matriz de testes

`[OWNER_DECISION_REQUIRED]` Autorizar a cobertura de testes abaixo em etapa futura. **Nenhum teste é criado nesta etapa.**

### 6.1 Matriz proposta

| Caso | v1 | v2 | v3 | Rust | Python | Resultado esperado | Cobertura atual |
|---|---|---|---|---|---|---|---|
| O1: C primeiro; X com alias `dense.weight` | novo negativo | regressão | novo negativo | sim | sim | recusa nomeando as duas entradas | v1 não cobre; v3 não cobre cross-entry puro |
| O2: X primeiro; C com `name` `dense.weight` | novo negativo | regressão | novo negativo | sim | sim | recusa nomeando as duas entradas | v1 não cobre; v3 não cobre cross-entry puro |
| Alias-alias (`shared`) | regressão | regressão | regressão | sim | sim | recusa | já coberto no harness v1; manter |
| Self-alias | conforme D3 | conforme D3 | N31 | sim | sim | aceita, descarta ou recusa conforme D3 | v1/v2/v3 têm expectativas; N31 só v3 |
| Manifesto válido, aliases disjuntos | positivo | positivo | positivo | sim | sim | aceita | cobertura parcial; ampliar |
| Alias cobre slot v3 | n/a | n/a | positivo | sim | sim | slot coberto; nenhum falso positivo | comportamento existe, fixture positivo ausente |
| `name` canônico duplicado | regressão | regressão | regressão | sim | sim | recusa | já coberto |
| Paridade Rust/Python nas duas ordens | sim | sim | sim | sim | sim | mesmo resultado e mesma classe de erro | v1 só O1/O2 executados fora da fixture |

### 6.2 Recomendação técnica

`[PROPOSAL]` **T-FULL**: casos novos nas duas ordens, duas linguagens e ambos os dialetos aplicáveis, com as duas mensagens literais especificadas em D4.

Justificativa: o alerta central da D-15Q §6 é que um patch que trate apenas O1 deixa O2 aberto — e nenhuma fixture atual cobre O1 ou O2 puros (0/0 medidos). Cobrir só uma ordem ou só uma linguagem não fecha a lacuna. A cobertura deve reutilizar locais já existentes: `tests/fixtures/identity_alias_cases.json` com `crates/hpsi-ops/tests/identity_alias_parity.rs` e `tests/test_identity_alias_parity.py`; v3 em `tests/fixtures/manifest_v3/suite/cases.json`; v2 no teste de `manifest_v2`.

### 6.3 Consequências de compatibilidade

- Fixtures existentes não são removidas; self-alias só muda se D3 autorizar.
- O caso `shared` continua coberto como alias-alias; o novo caso cross-entry não o substitui.
- Aumento de custo de teste médio; nenhuma mudança de contrato.

### 6.4 Evidência

- `[E]` 0 casos O1/O2 puros na fixture; o único caso cross-entry literal é rejeitado como alias-alias.
- `[C]` O gate atual (Python 8 passed; Rust 5 passed) não cobre O2.
- `[C]` Os dois runners leem a mesma fixture; a cobertura O2 precisa de casos explícitos.

### 6.5 Riscos

- Falso positivo se o teste de aceitação não verificar aliases disjuntos.
- Teste que cobre só uma ordem ou só uma linguagem gera falso fechamento.
- Custo de execução cresce com a matriz; não é razão para reduzir cobertura.

### 6.6 Critérios de aceitação

1. Cada caso aplicável tem execução Rust **e** Python.
2. O1 e O2 têm testes separados; um teste que só cobre O1 não satisfaz D5.
3. O negativo verifica o código/fragmento exato e a nomeação das duas entradas.
4. O positivo verifica que aliases disjuntos continuam aceitos e que nenhum payload é consultado antes da validação.
5. Fixtures existentes não são removidas; self-alias só muda se D3 autorizar.
6. A matriz inclui um positivo v3 de alias cobrindo slot.

### 6.7 Categorias e cobertura obrigatória

A matriz T-FULL cobre, no mínimo:

- O1 e O2 puros;
- colisões alias-alias;
- colisões nome-canônico/alias nas duas ordens;
- self-alias explícito e derivado;
- o caso `shared`;
- Rust e Python;
- manifests v1, v2 e v3;
- mensagens e códigos de erro;
- paridade entre as implementações.

As categorias **`DECLARED_ALIAS_ALIAS`**, **`EFFECTIVE_ALIAS_ALIAS`** e **`CROSS_LITERAL`** permanecem separadas nos dados de teste e nos relatórios: a primeira conta apenas `aliases` declarado; a segunda conta aliases efetivos após derivação de `role_evidence`; a terceira conta nome de uma entrada presente nos aliases de outra. Nenhuma pode ser somada ou renomeada como se as outras não existissem.

**OWNER_DECISION: APPROVED** — determinação **T-FULL — matriz completa de testes.** Cobre O1/O2 puros, alias-alias, nome-canônico/alias, self-alias explícito e derivado, `shared`, Rust e Python, v1/v2/v3, mensagens/códigos e paridade, mantendo separadas `DECLARED_ALIAS_ALIAS`, `EFFECTIVE_ALIAS_ALIAS` e `CROSS_LITERAL` (§6.7). Nenhum teste é criado nesta etapa; a implementação não está autorizada (D7).

---

## 7. D6 — Limites do inventário e ausência de levantamento externo

`[OWNER_DECISION_REQUIRED]` Autorizar ou não o inventário local e definir seu escopo. **Nenhum inventário externo foi executado; nenhum serviço externo foi acessado nesta etapa.**

### 7.1 Opções

| Opção | Escopo | Risco aceito |
|---|---|---|
| **INV-LOCAL** | caminhos locais fornecidos pelo proprietário + manifests do repositório; somente leitura; hashes e classificação | universo externo continua desconhecido |
| **INV-NONE** | nenhum inventário; V1-IN prossegue com risco de quebra aceito por escrito | quebra não quantificada |
| **INV-DEFER** | inventário adiado; nenhuma decisão de v1 tomada antes dele | R-2 e B3.6 permanecem bloqueados |

### 7.2 Recomendação técnica

`[PROPOSAL]` **INV-LOCAL**, executado só com autorização específica do proprietário.

Plano mínimo (nenhuma parte executada):

| Etapa | Ação | Limite |
|---|---|---|
| Escopo | coletar apenas caminhos locais fornecidos e manifests do repositório; declarar o que ficou fora | sem rede, sem upload, sem telemetria |
| Coleta | registrar caminho lógico, origem, tamanho, SHA-256 e versão declarada | leitura somente |
| Classificação | parsear em modo somente leitura e registrar O1, O2, alias-alias, self-alias e válidos | sem modificar o arquivo |
| Resultado | relatório local com contagens, hashes e lista de não classificáveis | não publicar nomes ou bytes sem autorização |
| Aceitação | universo declarado, lacunas explícitas, nenhuma mutação, nenhum falso positivo nos válidos | revisão do proprietário |

### 7.3 Consequências de compatibilidade

- INV-LOCAL: informa D2 e D1; pode revelar que a quebra v1 externa é maior ou menor do que o estimado.
- INV-NONE: V1-IN continua possível, mas com risco aceito explicitamente; V1-FREEZE continua possível sem inventário.
- INV-DEFER: mantém o bloqueio atual; nenhum passo de implementação pode começar.

### 7.4 Evidência

- `[X]` Não existe inventário v1 externo; o repositório tem 21 manifestos classificados (19 embutidos + 2 standalone), nenhum com colisão cross-entry pura.
- `[X]` D-15O e D-15NR têm hashes divergentes entre o que os relatórios citam e os arquivos reais (confirmado na D-15S). Isso não invalida as conclusões, mas mostra que citações documentais da linha precisam ser revalidadas contra arquivos, não contra o texto.
- `[U]` Não há evidência de execução de CI nesta linha.

### 7.5 Riscos

- Universo externo desconhecido; amostra local pode não representar produção.
- Nomes de módulos/caminhos sensíveis: o inventário deve minimizar a coleta e não publicar dados.
- A versão declarada do manifesto pode não refletir o parser usado pelo consumidor.
- Sem inventário, V1-IN tem risco de quebra não quantificado.

### 7.6 Critérios de aceitação

1. O escopo e a origem de cada manifest são declarados.
2. Cada arquivo tem SHA-256 e classificação; não classificáveis são listados, não omitidos.
3. Nenhum arquivo é alterado, movido ou apagado; nenhum dado é publicado.
4. O resultado separa válido, colisão O1, colisão O2, self-alias e alias-alias.
5. O proprietário aprova o escopo antes da coleta e revisa o relatório depois.

**OWNER_DECISION: APPROVED** — determinação **INV-LOCAL — inventário limitado ao escopo local, sem alegações de cobertura externa.** Somente leitura, sem rede, sem publicação de dados; a execução exige autorização específica e precederá a implementação de D2. O universo externo permanece desconhecido e não pode ser descrito como coberto. A implementação não está autorizada (D7).

---

## 8. D7 — Autorização de implementação futura

`[OWNER_DECISION_REQUIRED]` Autorizar ou negar a implementação futura. **Esta etapa não autoriza nem inicia B3.6** e não autoriza nenhuma alteração de código.

### 8.1 Opções

| Opção | Efeito |
|---|---|
| **AUTH-ESPECÍFICA** | autoriza um conjunto nomeado de arquivos, comportamentos e testes, depois de D1–D6 registradas |
| **AUTH-NEGADA** | nenhuma implementação; R-2 permanece aberto e documentado |
| **AUTH-PARCIAL** | autoriza somente v2/v3, mantendo v1 congelado (equivalente a D2-V1-FREEZE) |

### 8.2 Recomendação técnica

`[PROPOSAL]` **AUTH-ESPECÍFICA somente depois de D1–D6 registradas**, com escopo nomeado por arquivo e comportamento. Uma autorização genérica (“sim”) não atende aos critérios.

Pré-condições (todas obrigatórias):

1. D1 registrada com a alternativa escolhida.
2. D2 registrada com escopo v1 e política de compatibilidade.
3. D3 registrada por dialeto, incluindo self-alias.
4. D4 registrada com código/texto e catálogo.
5. D5 aprovada com a matriz Rust/Python e os casos O1/O2.
6. D6 concluído ou explicitamente dispensado, com o risco aceito.
7. Plano de implementação, migração e rollback aprovados.

### 8.3 Consequências de compatibilidade

- AUTH-ESPECÍFICA: a implementação pode quebrar o v1 conforme D2; a quebra precisa estar declarada na autorização.
- AUTH-NEGADA: nenhum efeito; o bloqueio atual continua.
- AUTH-PARCIAL: v2/v3 fechados, v1 residual; R-2 declarado parcial.

### 8.4 Evidência

- `[E]` Estado atual: D15J-01 a D15J-04 tecnicamente fechados sob correção documental pendente; certificação documental do D-15N não emitida; B3.6 bloqueado.
- `[X]` A D-15R passou por auditoria independente (D-15S) com `PASS_WITH_RESTRICTIONS`, o que habilita o docket, **não** a implementação.

### 8.5 Riscos

- Pressão para iniciar B3.6 antes das decisões D1–D6.
- Autorização genérica que não nomeia arquivos/comportamentos.
- Implementação sem inventário e sem nota de quebra.

### 8.6 Critérios de aceitação da autorização

1. A autorização nomeia arquivos e comportamentos; não é um “sim” genérico.
2. A implementação não começa B3.6 nem altera D15J.
3. Inclui testes e documentação de quebra, se houver.
4. O proprietário aceita explicitamente a quebra v1 ou escolhe V1-FREEZE.
5. O resultado de R-2 é declarado parcial se self-alias ou v1 ficarem fora.

**OWNER_DECISION: APPROVED** — determinação **AUTH-LATER — a implementação exige autorização separada.** Esta aprovação autoriza apenas: registrar D1–D7, consolidar requisitos normativos, elaborar plano de implementação e migração, identificar impactos e definir critérios de aceitação/testes. **Não autoriza** código, fixtures persistentes, contratos, parsers, implementação de D1–D7, B3.6, commits ou operações remotas. A autorização futura deverá ser específica e nomear arquivos e comportamentos.

---

## 9. Dependências e sequência

| Decisão | Depende de | Por quê |
|---|---|---|
| D1 | D3 e D2 | A plena inclui self-alias e o escopo v1; sem eles, A é cross-entry parcial |
| D2 | D6 | O impacto externo do v1 é desconhecido sem inventário |
| D3 | D2 | Se o v1 não muda, self-alias no v1 permanece aceito; se muda, dois fixtures mudam |
| D4 | D1 e D3 | A forma de erro só faz sentido depois de saber o que é recusado e em qual dialeto |
| D5 | D1, D3 e D4 | A matriz depende da política, do self-alias e do código/texto |
| D6 | nenhuma decisão anterior | É um levantamento; informa D2 e D1 |
| D7 | D1–D6 | A autorização é o último portão, não o primeiro |

Sequência prática sugerida:

1. D6 (autorizar e executar o inventário local) e D2 (escopo v1).
2. D3 (self-alias) com o escopo v1 definido.
3. D1 (A/B/C) com D3 e D2 registradas.
4. D4 (erros) e D5 (cobertura).
5. D7 (autorização separada).

Com as sete decisões registradas, a sequência deixa de ser de decisão e passa a ser de **planejamento**: executar o inventário local autorizado (D6), produzir o plano de implementação, migração e rollback, e só então submeter a autorização específica de implementação (D7). A aprovação de D2 é de política; a execução de V1-IN continua condicionada ao inventário e à nota de quebra.

---

## 10. Resumo executivo

| ID | Decisão aprovada em 2026-12-03 | Consequência principal | Risco principal |
|---|---|---|---|
| D1 | **A** — unicidade cross-entry | v1 passa a recusar manifestos hoje aceitos | quebra de manifestos v1 externos |
| D2 | **V1-IN** — v1 na correção, quebra documentada | correção completa, com nota de migração | mudança não quantificada sem inventário |
| D3 | **V3-TARGET** — v1 conforme D2; v3 restritivo | self-alias continua divergente no v1 (R-2a residual) | inconsistência entre dialetos |
| D4 | **E-REUSE** — `v3.schema.duplicate_alias` | v2 pode precisar normalizar mensagem | paridade textual imperfeita |
| D5 | **T-FULL** — matriz completa | custo de teste médio | teste cobrindo só uma ordem |
| D6 | **INV-LOCAL** — escopo local, sem rede | reduz o desconhecido externo, sem cobri-lo | universo externo incompleto |
| D7 | **AUTH-LATER** — autorização separada | implementação bloqueada até decisão futura | pressão para iniciar B3.6 |

Todas as sete linhas correspondem a `OWNER_DECISION: APPROVED` registrado neste pacote e na D-15V.

---

## 11. Declaração final

- **As sete decisões D1–D7 foram aprovadas explicitamente pelo proprietário em 2026-12-03.** O registro formal está em `docs/audits/2026-12-03-hpsi-d15v-owner-approval-record.md`. A aprovação é decisão do proprietário, **não** resultado de auditoria independente.
- **Nenhuma opção foi implementada ou iniciada.** `OWNER_DECISION: APPROVED` registra política, não execução.
- **A implementação não está autorizada (D7 = AUTH-LATER).** Nenhum código, fixture, teste, contrato ou workflow foi alterado.
- **R-2 permanece aberto na implementação.** B3.6 permanece bloqueado.
- **Nenhum commit, push, merge, rebase, tag, release, publicação ou deploy.**
- A preparação deste docket foi habilitada pela D-15S (`PASS_WITH_RESTRICTIONS`), que por sua vez confirmou a D-15R dentro do escopo documental.

---

## 12. Escopo autorizado e limites da aprovação

### 12.1 Autorizado

- Registrar formalmente as sete decisões D1–D7.
- Consolidar os requisitos normativos delas derivados.
- Elaborar o plano de implementação e de migração.
- Identificar impactos em Rust, Python, manifests e documentação.
- Definir critérios de aceitação e a matriz de testes.

### 12.2 Não autorizado

- Modificar código, parsers ou contratos.
- Alterar fixtures persistentes.
- Iniciar a implementação de D1–D7.
- Iniciar B3.6.
- Criar commits ou realizar operações remotas (push, merge, rebase, tag, release, publicação ou deploy).

D7 é explícita: **AUTH-LATER**. A autorização de implementação será uma decisão futura e separada, específica quanto a arquivos e comportamentos.

---

## 13. Documentos predecessores

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15T original (`2026-12-03-hpsi-d15t-r2-owner-decision-package.md`) | 30779 | 515 | `21137684acd3aa231e72c7cb48adb50ff3f38f1cf2c9c37e8fe16fba8e72ae2c` |
| D-15T revision-01 (`2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-01.md`) | 31495 | 516 | `8e044d99c6f3701a244ec8896e0f6757c199c2ec077989d4dc70c8f1f4d7a44c` |
| D-15U (`2026-12-03-hpsi-d15u-d15r-d15s-documentary-errata.md`) | 17681 | 303 | `2d2dc5e7cc9c952830c49589fa82b0988148be1b049bcebae0dec7b74c3b6add` |
| D-15R revision-01 (`2026-12-02-hpsi-d15r-self-alias-reconciliation-revision-01.md`) | 22073 | 309 | `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` |
| D-15S (`2026-12-03-hpsi-d15s-independent-d15r-audit.md`) | 29157 | 363 | `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c` |

*Fim do pacote de decisão D-15T (revision-02).*