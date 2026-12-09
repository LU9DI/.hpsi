# D-15W — Plano técnico de implementação e migração do R-2

- **Data de elaboração:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `PLAN_ONLY_IMPLEMENTATION_NOT_AUTHORIZED`
- **Natureza:** plano documental. Este documento **não** implementa, **não** fecha R-2, **não** autoriza B3.6, **não** altera código, testes, fixtures, contratos, parsers, workflows, commits ou operações remotas.
- **Decisões cobertas:** D1–D7, aprovadas em D-15V (2026-12-03) e detalhadas em D-15T revision-02.
- **Veredito ao final:** `PLAN_READY_WITH_RESTRICTIONS`.

---

## 1. Resumo executivo

Este plano transforma as decisões D1–D7 em uma sequência técnica auditável, sem executar nada. A conclusão técnica principal é:

1. **D1/D2/D3 exigem mudança real apenas no v1** (Rust e Python): hoje o v1 **aceita** colisão cross-entry e, com D2 = V1-IN, passará a **rejeitar**. O v2 e o v3 já rejeitam cross-entry; o v3 já rejeita self-alias (N31) e o v2 já descarta self-alias.
2. **D4 = E-REUSE:** o v3 mantém `v3.schema.duplicate_alias` sem código novo; o v1 e o v2 passam a usar um **texto estável** que nomeia as duas entradas em disputa e o literal compartilhado, independentemente da ordem de checagem. Não há alteração de catálogo de erro.
3. **D5 = T-FULL:** a matriz de teste exigida separa `DECLARED_ALIAS_ALIAS`, `EFFECTIVE_ALIAS_ALIAS` e `CROSS_LITERAL` em dados e relatórios, e adiciona casos positivos, negativos, de regressão, de paridade e históricos. Nenhum teste é criado nesta etapa.
4. **D6 = INV-LOCAL:** o inventário é local, somente leitura, sem rede e sem afirmação de cobertura externa. A medida local de 21 manifestos v1 **não** é inventário universal.
5. **D7 = AUTH-LATER:** a aprovação de D1–D7 autoriza **apenas** este planejamento, análise de impacto e documentação. A implementação exige autorização futura específica, com escopo e baseline nomeados.
6. **R-2 não pode ser declarado fechado:** D3 = V3-TARGET mantém o self-alias como residual R-2a. A decisão sobre R-2a é **posterior e separada**.
7. **B3.6 permanece bloqueado.**

Impacto estimado (planejamento, não medição de produção):

| Componente | Mudança de comportamento | Mudança de texto/código | Risco principal |
|---|---|---|---|
| v1 Rust (`from_json`) | aceita → rejeita cross-entry | novo ramo de validação + texto estável | quebrar manifestos externos anteriormente aceitos |
| v1 Python (`_load_v1`) | idem | idem | paridade Rust/Python |
| v2 Rust (`validate_identity`) | já rejeita; texto unificado | normalização de mensagem | regressão de fragmento esperado |
| v2 Python (`_load_v2`) | idem | idem | idem |
| v3 Rust/Python | nenhuma | nenhuma | falsos positivos em testes novos |
| Fixtures v1 (19 casos) | +7 casos propostos | hash muda apenas no futuro | perda de baseline |
| v3 suite (74 casos) | +2 a 3 casos propostos | golden-lines muda | deriva de inventário |

---

## 2. Baseline e gate de abertura

| Item | Valor |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Índice | vazio (clean) |
| Tracked | sem modificações |
| Untracked antes da entrega | 86 |
| Stash | vazio |
| Novos untracked esperados após esta entrega | 87 |

Documentos normativos usados (hashes medidos antes da escrita):

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| `docs/audits/2026-12-03-hpsi-d15v-owner-approval-record.md` | 10017 | 180 | `0f9232c6b48b213af9504271ef4de322045d53800925dd83749ce7b09066eefc` |
| `docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-02.md` | 38025 | 573 | `df336826b4c94baaf12939a396b5d0189dacf3c220601190db4e89fd88fb64cb` |
| `docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package.md` | 30779 | 515 | `21137684acd3aa231e72c7cb48adb50ff3f38f1cf2c9c37e8fe16fba8e72ae2c` |
| `docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-01.md` | 31495 | 516 | `8e044d99c6f3701a244ec8896e0f6757c199c2ec077989d4dc70c8f1f4d7a44c` |
| `docs/audits/2026-12-03-hpsi-d15u-d15r-d15s-documentary-errata.md` | 17681 | 303 | `2d2dc5e7cc9c952830c49589fa82b0988148be1b049bcebae0dec7b74c3b6add` |
| `docs/audits/2026-12-03-hpsi-d15s-independent-d15r-audit.md` | 29157 | 363 | `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c` |
| `docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation-revision-01.md` | 22073 | 309 | `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` |

Limitação de método: este plano é [P] (planejamento). Comportamentos executados são herdados de D-15R/D-15S [E]; trechos de código são inspeção [C]. Nenhum comportamento novo foi executado.

---

## 3. Fontes normativas e leitura das decisões

### 3.1 Hierarquia

1. D-15V — registro formal de aprovação (D1–D7).
2. D-15T revision-02 — pacote de decisão.
3. D-15U — nota de divergência definicional (A-2).
4. D-15S — auditoria independente do D-15R.
5. D-15R revision-01 — relatório base.
6. `docs/orientation-policy.md` §8 — política de orientação.
7. `docs/transformer-activation-capture.md` — contrato de captura de ativações.

### 3.2 Decisões aprovadas (D-15V)

| Decisão | Determinação aprovada | Implicação técnica imediata |
|---|---|---|
| D1 | A — unicidade plena | aliases (efetivos e derivados) participam da unicidade cross-entry |
| D2 | V1-IN — v1 passa a rejeitar cross-entry | única mudança de aceitação do plano |
| D3 | V3-TARGET — v1 mantém self-alias; v3 rejeita (N31); v2 descarta | R-2 não fecha; residual R-2a |
| D4 | E-REUSE — v3 reutiliza `v3.schema.duplicate_alias`; v1/v2 texto estável | sem código novo no catálogo v3 |
| D5 | T-FULL — matriz completa | categorias separadas; sem renomear/somar |
| D6 | INV-LOCAL — inventário local | sem rede; sem cobertura externa |
| D7 | AUTH-LATER — autorização adiada | este plano não implementa |

### 3.3 Verbatim obrigatório (D-15V / D-15T §8)

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

Esta frase deve ser reproduzida, sem alteração, no pacote de implementação futuro.

### 3.4 Risco obrigatório de D2

Manifestos v1 externos podem depender da aceitação anterior de colisões cross-entry. Não existe inventário externo completo. A mudança pode rejeitar documentos anteriormente aceitos. É obrigatório fornecer **guia de migração** e **comunicação**, sem presumir que todos os consumidores externos possam ser identificados. Nenhuma reivindicação de compatibilidade retroativa pode ser feita.

### 3.5 D6 — risco obrigatório

O inventário local de 21 manifestos **não** é inventário universal. Nenhum levantamento externo foi executado. Nenhum serviço externo foi acessado. A implementação não está autorizada.

### 3.6 Resíduo documental conhecido [X]

A D-15T revision-02 contém linhas `[OWNER_DECISION_REQUIRED]` residuais nas linhas 99, 154, 202, 251, 310, 380 e 437, embora as resoluções estejam aprovadas. Este plano **não** revisiona a D-15T (§10 deste documento), por isso o resíduo permanece e é tratado como limitação documental, não como bloqueio técnico.

---

## 4. Inventário dos pontos de código, testes e caminhos alternativos

### 4.1 v1 — Rust (`crates/hpsi-ops/src/orientation.rs`)

| Linha | Bloco / função | Comportamento atual |
|---:|---|---|
| 881 | `from_json` | ponto único de parse v1 [C] |
| 898 | dispatch de versão | v2 desviado para `manifest_v2`; v1 segue o caminho abaixo [C] |
| 998–1021 | parse de `aliases` | `sorted(set(...))` por entrada [C] |
| 1023–1047 | parse de `role_evidence` | alias de evidência deve estar em `aliases` quando `aliases` não vazio [C] |
| 1062–1067 | validação de evidência | `evidence alias must be declared` [C] |
| 1096–1102 | derivação de aliases | se `aliases` vazio/ausente, deriva de `role_evidence` (sorted, unique) [E] |
| 1169–1173 | nome canônico duplicado | rejeita [E] |
| 1174–1187 | alias-alias cross-entry | rejeita com texto `... is declared twice, by ... and ...; one name belongs to one parameter` [E] |

Observação: no v1 **não** existe função `validate_identity` separada; as checagens são inline no loop de `from_json`. O v1 **não** rejeita cross literal hoje. A derivação ocorre antes da checagem alias-alias, portanto aliases derivados já participam dela. Ordem atual difere entre idiomas: no Rust, o parse de aliases/evidence e a derivação (998–1102) precedem o check de nome duplicado (1169–1173); no Python, o check de nome (575–576) precede o parse de aliases (627–637).

### 4.2 v1 — Python (`tools/audit_hpsi_container.py`)

| Linha | Bloco / função | Comportamento atual |
|---:|---|---|
| 527–534 | `load` / dispatch | versão 1 segue `_load_v1` [C] |
| 556–557 | dispatch de versão | `version == 2` → `_load_v2`; senão v1 [C] |
| 562 | `_load_v1` | ponto único de parse v1 [C] |
| 575–576 | nome canônico duplicado | rejeita [C] |
| 627–637 | parse de `aliases` | `sorted(set(raw_aliases))` [C] |
| 638–650 | parse de `role_evidence` | valida alias em `aliases` quando não vazio [C] |
| 659–662 | validação de evidência | `evidence alias ... must be among aliases` [C] |
| 685–688 | derivação de aliases | se `aliases` vazio, deriva de evidência [C] |
| 689–698 | alias-alias cross-entry | rejeita com `f"{name}: alias {alias!r} is declared twice, by {name!r} and {other_name!r}; one name belongs to one parameter"` [C] |

### 4.3 v2 — Rust (`crates/hpsi-ops/src/orientation/manifest_v2.rs`)

| Linha | Bloco / função | Comportamento atual |
|---:|---|---|
| 443–468 | parse de `aliases` | strings validadas; dedup implícito [C] |
| 470 | auto-descarte | `aliases.retain(|alias| alias != &name)` (self-alias) [E] |
| 471–488 | parse de `role_evidence` | alias de evidência parsed; sem derivação [C] |
| 505 | `validate_identity` | ponto de validação v2 [C] |
| 509–513 | nome canônico duplicado | rejeita [C] |
| 521–529 | alias-alias e alias-vs-nome (primeira passagem) | rejeita com `{}: alias {:?} is declared more than once` [C] |
| 531–540 | nome-vs-alias (segunda passagem) | rejeita com `{}: alias {:?} names another manifest entry` [C] |
| 959–977 | conversão v2→JSON v1 | aliases serializados; evidência serializada [C] |

Observação: o v2 **já** rejeita cross literal nos dois sentidos. No Rust há duas mensagens diferentes e dependentes da ordem de passagem; no Python há uma única mensagem (`... is declared more than once`) emitida na checagem final. D4 exige texto estável em ambos.

### 4.4 v2 — Python (`tools/audit_hpsi_container.py`, `_load_v2`)

| Linha | Bloco / função | Comportamento atual |
|---:|---|---|
| 714 | `_load_v2` | ponto único de parse v2 [C] |
| 1073–1086 | parse de `aliases` | `sorted(set(raw_aliases))`, depois auto-descarte do self [C] |
| 1087 | auto-descarte | `[alias for alias in aliases if alias != name]` [C] |
| 1088–1105 | parse de `role_evidence` | alias de evidência parsed; sem derivação; valida role [C] |
| 1121–1128 | unicidade (checagem final única) | `alias in names or alias in alias_owner` → `alias ... is declared more than once` [C] |

Correção de premissa anterior: **existe** implementação Python v2 completa e auditável. A paridade Rust/Python v2 é verificável e deve ser mantida.

### 4.5 v3 — Rust e Python

| Componente | Linha / função | Comportamento atual |
|---|---|---|
| Rust `schema.rs` | 780–785 | alias deve ser string e nome válido [C] |
| Rust `schema.rs` | 823–830 | self-alias e alias-alias declarado → `v3.schema.duplicate_alias` [C/E] |
| Rust `schema.rs` | 831–837 | alias já pertencente a outra entrada → `v3.schema.duplicate_alias` [C/E] |
| Rust `schema.rs` | 842–847 | nome colidindo com alias → `v3.schema.duplicate_alias` [C/E] |
| Rust `schema.rs` | 848 | `alias_owner[name] = name` (nome canônico também é dono) [C] |
| Rust `codes.rs` | 87 | `code("v3.schema.duplicate_alias", S, true, false)` [C] |
| Rust `mod.rs` | `verify(...)` | API única de verificação v3 [C] |
| Python `manifest_v3.py` | 73–100 | tabela de erros [C] |
| Python `manifest_v3.py` | 752–803 | validação de schema de aliases [C] |
| Python `manifest_v3.py` | 786–795 | self/alias-alias declarado → `v3.schema.duplicate_alias` [C/E] |
| Python `manifest_v3.py` | 798–803 | nome colidindo com alias → `v3.schema.duplicate_alias` [C/E] |
| Python `manifest_v3.py` | 3049 | `verify` [C] |
| Python `manifest_v3.py` | 3198 / 3217 | `exit_code` [C] |

Conclusão: o v3 **já** implementa D1/D2/D3 para self e cross. Nenhuma mudança de código é necessária; apenas testes novos.

### 4.6 Inventário de testes e fixtures

| Artefato | Contagem medida | Observação |
|---|---:|---|
| `tests/fixtures/identity_alias_cases.json` | 19 casos (6 aceitos, 13 rejeitados) | 15571 bytes, 520 linhas, SHA-256 `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` |
| `crates/hpsi-ops/tests/identity_alias_parity.rs` | 5 funções de teste | paridade Rust |
| `crates/hpsi-ops/tests/identity_alias_contract.rs` | 14 funções de teste | contrato Rust |
| `crates/hpsi-ops/tests/manifest_v2.rs` | 11 testes | v2 Rust |
| `tests/test_identity_alias_parity.py` | 8 definições de teste | paridade Python |
| `tests/test_manifest_v3.py` | 11 testes | v3 Python |
| `tests/fixtures/manifest_v3/suite/cases.json` | 74 casos | `golden-lines.json` com 74 ids |
| `tests/fixtures/manifest_v3/inventory.json` | 63 fixtures | fase P0-4M |
| `fuzz/regressions/manifests` | 15 seeds | corpus de paridade v1/v2 |
| `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | 1 seed v1 standalone | 147 bytes |
| `tests/test_manifest_corpus_parity.py` | parametrizado sobre 15 seeds | CLI Rust vs oracle Python |

### 4.7 Caminhos alternativos de parse e consumo (riscos de validação tardia)

| Caminho | Onde | Risco se a validação for feita só no ponto principal |
|---|---|---|
| `ArchitectureFacts::from_json` | Rust v1 | único ponto de entrada de manifesto; se contornável por structs públicas, o check pode ser burlado |
| `ArchitectureOracle.load` / `load_document` | Python v1/v2 | mesmo risco; generator e suite chamam estes |
| conversão v2→v1 (Rust 959–977; o Python v2 valida diretamente em `_load_v2`, sem conversão) | v2 | aliases/evidência copiados no Rust; se o check for feito antes da conversão, o v2 já está limpo; se depois, não muda aceitação |
| suite v3 (`manifest_v3_suite.py`) | CLI | valida via `verify`; sem bypass |
| `expectation(name)` e checagens de payload | v1/v2 | ocorrem **depois** da identidade; se a identidade não for validada antes, payload duplicado pode ser reportado antes da colisão de nome |
| construtores de teste (structs públicas) | testes | não são caminho de produção; não devem ser usados como bypass em produção |

Princípio de projeto (futuro): a identidade (nome + aliases efetivos) deve ser validada **antes** de qualquer checagem de payload, slot ou grupo. A unicidade deve ser uma **propriedade do documento**, não do caminho de chamada.

### 4.8 Comportamento atual por versão — resumo

| Versão | cross literal O1/O2 | self-alias explícito | self-alias derivado | alias-alias | nome duplicado |
|---|---|---|---|---|---|
| v1 Rust/Python | **aceita** | aceita e preserva | aceita e preserva | rejeita | rejeita |
| v2 Rust/Python | rejeita (Rust: duas mensagens; Python: uma) | descarta | n/a (sem derivação) | rejeita | rejeita |
| v3 Rust/Python | rejeita (`v3.schema.duplicate_alias`) | rejeita (N31) | n/a (sem derivação) | rejeita | rejeita |

---

## 5. Plano D1 + D2 + D3 — regra normativa de unicidade

### 5.1 Regra normativa (texto canônico)

Para um manifesto de uma única versão, seja `N(e)` o nome canônico da entrada `e` e `A(e)` o conjunto de **aliases efetivos** de `e` (declarados, normalizados pela versão, mais derivados de `role_evidence` quando o campo `aliases` está ausente ou vazio, conforme a versão):

1. **Nome canônico duplicado:** se `N(e_i) = N(e_j)` com `i ≠ j`, o manifesto é inválido. (Inalterado em todas as versões.)
2. **Alias-alias (cross-entry):** se `A(e_i) ∩ A(e_j) ≠ ∅` com `i ≠ j`, o manifesto é inválido. (Inalterado em todas as versões.)
3. **Cross literal:** se existe `a ∈ A(e_i)` tal que `a = N(e_j)` com `i ≠ j`, o manifesto é inválido. (Novo no v1 por D2; já existente no v2/v3.)
4. **Self-alias:** se `a ∈ A(e)` e `a = N(e)`:
   - v1: **aceito e preservado** (D3 = V3-TARGET).
   - v2: **descartado** antes da validação (D3).
   - v3: **rejeitado** com `v3.schema.duplicate_alias` (N31) (D3).

**Escopo de comparação:** todas as entradas do mesmo manifesto, todos os nomes canônicos e todos os aliases efetivos, **independentemente da ordem de declaração** e independentemente de cobertura de slot/payload. Alias não se torna chave de resolução (D1: cross-entry, não alias como chave).

**Não está no escopo:** intra-entrada (alias duplicado dentro da própria lista) já é tratado por versão e não muda; alias igual ao próprio nome em v1 não é cross (excluído pela regra 4).

### 5.2 Momento e ordem de validação (v1)

O v1 deve validar a identidade em **um único ponto**, durante a construção do registro de entrada, com este ordenamento determinístico (mínima alteração do código existente):

1. **Nome canônico duplicado** — checa `name` contra `names_seen` (conjunto de nomes já processados). Se colidir, erro existente.
2. **Alias-alias** — para cada alias efetivo `a` da entrada atual, se `a ∈ alias_owner` (mapa `alias → nome da entrada dona`), erro alias-alias existente. Aliases de self participam desta checagem (necessário para preservar `shared_alias_across_identities` como alias-alias).
3. **Cross literal O1** — para cada alias efetivo `a` da entrada atual, se `a ≠ name` e `a ∈ names_seen`, erro cross com texto estável (D4).
4. **Cross literal O2** — se `name ∈ alias_owner` (nome canônico da entrada atual colide com alias de entrada anterior), erro cross com texto estável (D4).
5. Inserção: `names_seen.insert(name)`; para cada alias efetivo `a`, `alias_owner.insert(a, name)`. **Não** adicionar `name` como chave extra em `alias_owner` quando ele não está em `A(e)`; caso contrário, um alias de entrada posterior colidiria como alias-alias em vez de cross O1. Aliases de self, quando presentes em `A(e)`, entram normalmente.

**Por que esta ordem:**
- `shared_alias_across_identities` tem alias-alias verdadeiro e cross literal verdadeiro. Processando alias-alias antes de cross O2, o caso permanece classificado como alias-alias, conforme D-15T §6.3 e D-15U A-2 (categorias separadas, mas o erro de execução é único e determinístico).
- O2 puro (entrada canônica declarada depois do alias) só chega ao passo 4 se nenhum alias da entrada atual disparou alias-alias/cross O1, garantindo detecção em ambas as ordens.
- Nomes duplicados são detectados antes de qualquer checagem **cross**, preservando o código de erro existente. Em manifestos com múltiplos defeitos, a precedência relativa entre nome duplicado e erro de alias/evidence pode mudar em relação ao Rust atual (ver nota abaixo); o veredito continua rejeição.

Pseudo-código (v1, ambos os idiomas):

```text
names_seen = {}  # canonical names of previous entries
alias_owner = {}  # effective alias -> name of the entry that declared it
for entry in entries:
    name = parse_name(entry)
    if name in names_seen:
        raise duplicate_name(name)
    aliases = parse_aliases(entry)  # declared, dedup, sorted
    if not aliases:
        aliases = derive_from_role_evidence(entry)  # sorted, unique
    # (1) alias-alias: self alias participates
    for a in aliases:
        if a in alias_owner:
            raise alias_alias(a, owner=alias_owner[a], claimant=name)
    # (2) cross O1: alias claims a previous canonical name
    for a in aliases:
        if a != name and a in names_seen:
            raise cross_literal(alias=a, alias_entry=name, canonical_entry=a)
    # (3) cross O2: this canonical name was claimed as a previous alias
    if name in alias_owner:
        raise cross_literal(alias=name, alias_entry=alias_owner[name], canonical_entry=name)
    names_seen.add(name)
    for a in aliases:
        alias_owner[a] = name
```

**Nota sobre papéis em O2:** `alias_entry` é a entrada que **declarou** o alias (`alias_owner[name]`), e `canonical_entry` é a entrada atual, cujo nome canônico é `name`. Em O1, `alias_entry` é a entrada atual e `canonical_entry` é o literal `a`, que já é nome de uma entrada anterior. O template D4 usa papéis semânticos, não ordem de checagem, portanto é idêntico nos dois casos (ver §6.2).

**Nota de precedência multi-defeito:** a ordem proposta é a mesma nos dois idiomas, mas não reproduz exatamente a precedência atual de manifestos inválidos por mais de um motivo. No Rust v1, o parse/derivação vem antes do nome duplicado; no Python v1, o nome duplicado vem antes do parse de aliases. Os testes D5 usam um defeito por caso. Se a preservação exata da precedência multi-defeito for exigida, a implementação deve tratar isso como decisão adicional (não coberta por D4/D5); não há promessa byte a byte para esses casos.

**Por que não usar dois passes no v1:** o passe único com os dois mapas detecta O1 e O2 sem introduzir um segundo passe global. Um passe global de aliases só depois de todos os nomes exigiria reestruturar o loop e poderia mudar a precedência de diagnóstico de manifestos com múltiplos defeitos. A ordem acima mantém o código de erro de nome duplicado e alias-alias; a precedência relativa em manifestos multi-defeito é a limitação declarada na nota acima.

### 5.3 Escopo de comparação — canônico vs alias

| Situação | v1 | v2 | v3 |
|---|---|---|---|
| nome canônico duplicado | rejeita (inalterado) | rejeita | rejeita |
| alias-alias declarado | rejeita (inalterado) | rejeita | rejeita |
| alias-alias efetivo (derivado) | rejeita (inalterado) | n/a (sem derivação) | n/a (sem derivação) |
| cross literal O1 (alias → nome de outra) | **novo: rejeita** | já rejeita | já rejeita |
| cross literal O2 (nome → alias de outra) | **novo: rejeita** | já rejeita | já rejeita |
| self-alias explícito | aceita (D3) | descarta (D3) | rejeita N31 (D3) |
| self-alias derivado | aceita (D3) | n/a (sem derivação) | n/a (sem derivação) |
| aliases disjuntos válidos | aceita | aceita | aceita |

### 5.4 Aliases derivados de `role_evidence`

- v1: a derivação ocorre **apenas** quando `aliases` está ausente ou vazio. Quando `aliases` não vazio, a evidência é validada (alias ∈ aliases) e **não** há derivação. O novo check cross deve operar sobre o conjunto **efetivo** resultante, não sobre a entrada bruta.
- Caso sintético obrigatório (T08): entrada A omite `aliases`, sua evidência declara alias `B.name` → aliases efetivos de A = `{B.name}` → deve ser rejeitado como cross literal. Hoje o v1 aceita (lacuna).
- v2: não deriva; alias de evidência que coincida com nome de outra entrada só é cross se estiver em `aliases` declarados e sobreviver ao auto-descarte. Caso sintético para v2: A declara `aliases: [B.name]` (não self) → rejeitado por cross; já hoje.
- v3: não deriva; exige alias de evidência ∈ `aliases`; cross tratado por `duplicate_alias`. Sem mudança.

### 5.5 Comportamento esperado por versão (resumo operacional)

| Versão | Cross-entry | Self-alias | Mensagem/código | Mudança de aceitação |
|---|---|---|---|---|
| v1 Rust/Python | rejeita (novo) | preservado | texto estável (novo) | **sim** (aceita → rejeita) |
| v2 Rust/Python | rejeita (já) | descartado | texto estável (normalizado) | não (veredito igual) |
| v3 Rust/Python | rejeita (já) | rejeitado N31 | `v3.schema.duplicate_alias` (inalterado) | não |

### 5.6 Riscos de caminhos alternativos e validação tardia

1. **O2 não detectado** se a checagem ocorrer apenas dentro do loop de aliases da entrada atual (entrada canônica declarada depois). Mitigação: mapa `alias_owner` + checagem do `name` no passo 4.
2. **Aliases derivados ignorados** se o check usar `entry.aliases` bruto. Mitigação: calcular efetivos antes.
3. **Self-alias mascarando cross**: se `a == name` for excluído de `alias_owner`, o v1 deixa de detectar colisão com outra entrada. Mitigação: self participa de alias-alias, mas é excluído apenas do cross O1 (`a != name`).
4. **Validação tardia após payload/slot**: pode reportar erro de payload antes da colisão de nome. Mitigação: identidade primeiro.
5. **Divergência Rust/Python**: dois códigos independentes. Mitigação: matriz de paridade e texto estável idêntico.
6. **Conversão v2→v1**: se a conversão ocorrer antes do check, nada muda (v2 já limpo); se depois, nada muda (aliases já filtrados). Risco baixo.
7. **Testes usando construtores diretos**: podem burlar; não são caminho de produção.

---

## 6. D4 — Forma de erro (reutilização e texto estável)

### 6.1 Catálogo

- **v3 (Rust e Python):** mantém `v3.schema.duplicate_alias`. **Nenhum código novo.** Nenhuma mudança de catálogo. As três formas de mensagem atuais permanecem:
  - alias igual ao próprio nome ou repetido na mesma entrada: "alias `{alias}` collides with the name or another alias of this entry";
  - alias já pertencente a outra entrada: "alias `{alias}` already belongs to `{owner}`" (Rust) / equivalente Python;
  - nome colidindo com alias: "name `{name}` collides with an alias of `{owner}`".
  Essas três mensagens nomeiam a entrada atual (`name`) e, quando aplicável, `owner`; as duas formas cross-entry nomeiam as duas entradas em disputa.
- **v1 e v2:** passam a usar **um texto estável** para cross literal, idêntico em ambos os idiomas (normalizando apenas o glifo de aspas), independente da ordem de checagem e independente de qual entrada foi processada primeiro. **Nenhum código de erro novo** é introduzido em v1, v2 ou v3; no v1/v2 o diagnóstico é textual e o veredito é rejeição, portanto o catálogo de erros não muda.

### 6.2 Template proposto (cross literal, v1/v2)

```text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
```

**Papéis:**
- `alias`: literal em disputa.
- `alias_entry`: entrada que **declarou** o alias (a que possui o alias na lista efetiva).
- `canonical_entry`: entrada cujo **nome canônico** é o literal.

**Por que este template:**
- Nomeia as duas entradas e o literal (D4).
- É independente da ordem de checagem (papéis semânticos, não primeiro/segundo).
- Unifica O1 e O2 em um único texto.
- Não colide com o texto alias-alias existente (`... is declared twice ...`), preservando `shared` e a classificação D-15U.

### 6.3 Condições de emissão

| Versão | Condição | Código/fragmento |
|---|---|---|
| v3 | alias == nome da mesma entrada (self) | `v3.schema.duplicate_alias` |
| v3 | alias declarado duas vezes na mesma entrada | `v3.schema.duplicate_alias` |
| v3 | alias pertencente a outra entrada | `v3.schema.duplicate_alias` |
| v3 | nome colidindo com alias de outra | `v3.schema.duplicate_alias` |
| v2 | `alias ∈ alias_owner` (mesmo que também esteja em `names`) | texto alias-alias existente (`... is declared more than once`) |
| v2 | `alias ∈ names` e `alias ∉ alias_owner` (qualquer ponto de checagem; Rust tem duas passagens, Python uma final) | texto estável §6.2 |
| v1 | passo 2 da §5.2: `alias ∈ alias_owner` (inclui self) | alias-alias existente (`... is declared twice ...`) |
| v1 | passo 3 da §5.2: `alias ≠ name` e `alias ∈ names_seen` | texto estável §6.2 |
| v1 | passo 4 da §5.2: `name ∈ alias_owner` | texto estável §6.2 |

### 6.4 Identificação das duas entradas em disputa

- v1/v2: o texto estável nomeia `alias_entry` e `canonical_entry` explicitamente. Nenhum vencedor é implicado.
- v3: as mensagens existentes nomeiam a entrada atual (no prefixo `at(...)`/label) e `owner`. Testes devem assertar que **ambos** os nomes aparecem na linha renderizada, não apenas `owner`.
- Para O2 em v1/v2, `alias_entry` é obtido de `alias_owner[name]` (a entrada que declarou o alias), não da entrada atual.

### 6.5 Consistência Rust/Python

- Mesmo template, mesmos campos, mesma ordem de palavras.
- Renderização de aspas: Rust usa `{:?}` (aspas duplas com escape) e Python historicamente usa `{!r}` (aspas simples). Para o texto estável, recomenda-se formatar manualmente com aspas duplas em **ambos**, para máxima paridade. Limitação conhecida: caracteres não-ASCII e escapes podem divergir entre `Debug` e `repr`; por isso a paridade é **lexical/semântica**, com normalização do glifo de aspas nos testes. Se for exigida paridade byte a byte, a implementação deve usar um serializador comum (ex.: `json.dumps(..., ensure_ascii=False)` em Python e `serde_json::to_string` em Rust) — decisão a confirmar na etapa de implementação.
- Testes de paridade devem normalizar aspas (`'` ↔ `"`) antes de comparar e comparar o texto resultante.

### 6.6 Testes de regressão obrigatórios (D4)

1. `shared_alias_across_identities` continua sendo rejeitado com fragmento `is declared twice` (alias-alias), não com o texto cross.
2. `alias` duplicado intra-entrada continua sendo `duplicate_alias` no v3.
3. Nome canônico duplicado continua com sua mensagem/código atual.
4. Self-alias no v1 continua aceito (nenhuma mudança).
5. v2 continua descartando self-alias (nenhuma mudança de aceitação).
6. v3 continua rejeitando self-alias com `v3.schema.duplicate_alias` (N31).
7. Catálogo de erro v3 inalterado (nenhum código novo).
8. Mensagens v2 normalizadas não quebram `seed_v2_duplicate_alias` (alias-alias, não cross).

### 6.7 O que não muda agora

- Nenhum código, fixture ou teste é alterado nesta etapa.
- O catálogo de erro v3 não ganha código.
- A D-15T não é revisionada (§10).

---

## 7. D5 — Matriz de testes rastreável

### 7.1 Princípio

- Categorias **separadas** nos dados e relatórios: `DECLARED_ALIAS_ALIAS`, `EFFECTIVE_ALIAS_ALIAS`, `CROSS_LITERAL`. Proibido somar, renomear ou colapsar (D-15U A-2).
- Um mesmo manifesto pode ativar mais de uma categoria; o relatório lista cada uma independentemente. O erro de execução é único e determinístico (§5.2).
- Definições (D-15U):
  - `DECLARED_ALIAS_ALIAS`: interseção dos arrays `aliases` como escritos, deduplicados por entrada e comparados entre entradas distintas (um alias repetido dentro da mesma lista não é alias-alias cross-entry).
  - `EFFECTIVE_ALIAS_ALIAS`: interseção após derivar aliases de `role_evidence` quando o campo falta (v1).
  - `CROSS_LITERAL`: nome canônico de uma entrada presente nos aliases efetivos de outra (pares não ordenados).

### 7.2 Matriz de comportamento (proposta, não executada)

| ID | Caso | Versões | Resultado esperado | DECL/EFF/CROSS | Tipo |
|---|---|---|---|---|---|
| T01 | O1 puro: A=`dense.weight` (sem aliases), B=`other.weight` com alias `dense.weight` | v1,v2,v3 | rejeita; v1/v2 texto estável §6.2; v3 `v3.schema.duplicate_alias` | 0/0/1 | negativo novo |
| T02 | O2 puro: inverso de T01 (B com alias primeiro, A canônico depois) | v1,v2,v3 | v1/v2 rejeita com o mesmo texto estável de T01; v3 rejeita com o mesmo código de T01 (texto pode diferir) | 0/0/1 | negativo novo |
| T03 | `shared` (D-15U A-2): alias-alias efetivo + cross literal | v1 | rejeita alias-alias; mantém `is declared twice` | 0/1/1 | regressão |
| T04 | alias-alias efetivo derivado (A omite aliases; evidência alias = B alias) | v1 | rejeita alias-alias existente | 0/1/0 | negativo novo |
| T05 | self-alias explícito (`alias == name`) | v1,v2,v3 | v1 aceita; v2 descarta; v3 rejeita N31 | 0/0/0 | regressão |
| T06 | self-alias derivado (A omite aliases; evidência alias = A.name) | v1 | v1 aceita; v2/v3 n/a (sem derivação) | 0/0/0 | regressão |
| T07 | aliases disjuntos válidos | v1,v2,v3 | aceita; nenhum alias promovido a chave | 0/0/0 | positivo novo |
| T08 | cross literal derivado (A omite aliases; evidência alias = B.name) | v1 | rejeita cross (lacuna atual) | 0/0/1 | negativo novo |
| T09 | nome canônico duplicado | v1,v2,v3 | rejeita nome duplicado (mensagem/código atuais) | 0/0/0 | regressão |
| T10 | v3 alias cobre slot de profile | v3 | aceita; slot coberto; nenhum falso positivo | 0/0/0 | positivo novo |
| T12 | self-alias + cross literal no mesmo manifesto | v1 | rejeita cross; self não mascara o cross | 0/0/1 | negativo novo |
| T13 | inversão de ordem para todo par negativo | v1,v2,v3 | v1/v2 mesmo texto estável; v3 mesmo código (texto pode diferir entre ordens) | conforme par | negativo/paridade |
| T14 | paridade Rust/Python para T01–T13 e T20 | v1,v2,v3 | v1/v2 mesmo veredito e texto estável (aspas normalizadas); v3 mesmo código e classe na mesma ordem | conforme caso | paridade |
| T15 | caminhos alternativos (v2→v1, generator, suite) | v1,v2,v3 | mesmo veredito do caminho principal | conforme caso | paridade |
| T16 | corpus histórico v1 (19 casos) | v1 | inalterado: 6 aceitos, 13 rejeitados | medido | histórico |
| T17 | seeds históricos v2 (15) | v2 | inalterado | medido | histórico |
| T18 | suite histórica v3 (74 casos) | v3 | inalterado, exceto casos novos | medido | histórico |
| T19 | manifestos locais v1 (21 medidos) | v1 | relatório de impacto, sem alteração de arquivo | medido | histórico |
| T20 | alias-alias declarado puro (ambos declaram o mesmo alias; sem colisão de nome) | v1 | rejeita alias-alias; DECLARED>0 | 1/1/0 | regressão novo |

### 7.3 Mapeamento para arquivos (propostas, não criadas)

| ID | Arquivo proposto | Observação |
|---|---|---|
| T01/T02/T04/T07/T08/T12/T20 | `tests/fixtures/identity_alias_cases.json` (+7 casos: 5 negativos novos + 1 positivo + 1 alias-alias declarado) | modifica hash do fixture; baseline deve ser registrado antes |
| T01/T02/T04/T08/T12/T20 | `crates/hpsi-ops/tests/identity_alias_contract.rs` (+7 testes) | Rust v1 |
| T01/T02/T04/T08/T12/T20 | `tests/test_identity_alias_parity.py` (+7 testes) | Python v1 |
| T01/T02/T07 | `fuzz/regressions/manifests/seed_v2_cross_literal_o1.json`, `_o2.json`, `seed_v2_disjoint_aliases.json` | v2; nomes propostos |
| T01/T02/T07 | `crates/hpsi-ops/tests/manifest_v2.rs` (+3 testes) | Rust v2 |
| T01/T02/T07 | `tests/test_audit_hpsi_container.py` (+3 testes em `_load_v2`) | Python v2 |
| T01/T02/T10 | `tests/fixtures/manifest_v3/suite/cases.json` (`N43`, `N44`, `N45` propostos) | v3; atualiza `golden-lines.json` e `inventory.json` |
| T01/T02/T10 | `crates/hpsi-ops/tests/manifest_v3.rs` e `tests/test_manifest_v3.py` | mesmos casos; sem mudança de código v3 |
| T14/T15 | `tests/test_manifest_corpus_parity.py` e harness da suite | paridade de veredito; novos seeds entram no glob |
| T16–T19 | fixtures e relatório locais existentes | nenhuma remoção; hash original preservado |

**Regra de IDs:** antes de criar casos v3, verificar o próximo ID livre em `cases.json`; não reutilizar IDs existentes. Os IDs acima são sugestões, não casos criados.

### 7.4 Categorias separadas — regra de relatório

| Categoria | Conta | Não pode ser confundida com |
|---|---|---|
| `DECLARED_ALIAS_ALIAS` | interseção dos `aliases` declarados entre entradas distintas | alias derivado; repetição intra-entrada |
| `EFFECTIVE_ALIAS_ALIAS` | interseção após derivação de `role_evidence` (quando o campo falta) | apenas declarado |
| `CROSS_LITERAL` | nome de uma entrada presente nos aliases efetivos de outra | colisão alias×alias; self-alias isolado |

Regras de relatório:

1. Cada caso lista as três categorias separadamente, inclusive quando o erro de execução é único.
2. No v1, `shared` deve reportar `DECLARED_ALIAS_ALIAS=0`, `EFFECTIVE_ALIAS_ALIAS=1`, `CROSS_LITERAL=1` conforme D-15U A-2, sem colapsar em apenas uma.
3. Nenhuma soma das três colunas é publicada como total de colisões.
4. A categoria não depende da ordem de declaração.
5. O caso `shared` é uma divergência **`DEFINITIONAL_DIVERGENCE`**: o valor está correto; o rótulo é que falta. Não é erro de contagem nem de veredito.

### 7.5 Cobertura obrigatória e tipos de fixture

**Negativos novos:** T01, T02, T04, T08, T12, T13.
**Positivos novos:** T07, T10.
**Regressões:** T03, T05, T06, T09, T20.
**Paridade:** T13, T14, T15.
**Históricos:** T16, T17, T18, T19.

Cada caso aplicável deve ter execução Rust **e** Python; um caso que só cobre O1 não satisfaz D5. As fixtures existentes não são removidas nem renomeadas. Casos novos são incrementais e seu delta de hash deve ser auditado.

### 7.6 Critérios de aceitação D5

1. Matriz T01–T20 executada e verde em ambas as linguagens (futuro).
2. O1 e O2 têm testes separados; um teste que só cobre O1 não satisfaz D5.
3. O negativo verifica o código/fragmento exato e a nomeação das duas entradas.
4. O positivo verifica que aliases disjuntos continuam aceitos e que nenhum payload é consultado antes da validação.
5. Fixtures existentes não são removidas; self-alias só muda se D3 autorizar.
6. A matriz inclui um positivo v3 de alias cobrindo slot.
7. Categorias `DECLARED_ALIAS_ALIAS`, `EFFECTIVE_ALIAS_ALIAS` e `CROSS_LITERAL` permanecem separadas nos dados e nos relatórios.

### 7.7 O que não se faz nesta etapa

- Nenhum teste, fixture ou caso é criado/alterado.
- Nenhuma execução de suíte é realizada.
- Nenhum golden-lines é regenerado.

---

## 8. D6 — Inventário local (somente leitura)

### 8.1 Escopo e limites

- **Local apenas.** Nenhuma rede, nenhum serviço externo, nenhum upload, nenhuma telemetria.
- **Somente leitura.** Nenhum manifesto é modificado. Originais preservados por hash.
- **Sem afirmação de cobertura externa.** Os 21 manifestos v1 medidos localmente **não** são inventário universal (D-15T §7 / D-15V D6).
- **Sem retrocompatibilidade reivindicada.** A ausência de evidência de uso externo não autoriza afirmar ausência de uso.

### 8.2 Universo local conhecido (medido, não exaustivo)

| Conjunto | Quantidade medida | Observação |
|---|---:|---|
| Manifestos v1 avaliados na D-15R | 21 | 19 embutidos na fixture + 2 standalone; nenhum com colisão cross literal pura |
| `fuzz/regressions/manifests/seed_v1_legacy.json` | 1 | 432 bytes; v1 standalone |
| `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | 1 | 147 bytes; v1 standalone |
| `fuzz/regressions/manifests` (todos) | 15 seeds | maioria v2; usado pela paridade de corpus |
| `tests/fixtures/manifest_v3/suite/cases.json` | 74 casos | v3; não são manifestos de produção |
| `tests/fixtures/manifest_v3/inventory.json` | 63 fixtures | fase P0-4M |

**Aviso:** esta tabela descreve o que foi medido em D-15R/D-15S. Não é exaustiva nem universal.

### 8.3 Procedimento proposto (futuro, requer autorização)

1. **Congelamento:** registrar SHA-256 de todos os arquivos do universo local antes de qualquer leitura classificatória.
2. **Allowlist explícita:** listar caminhos a classificar; nada fora da lista é acessado.
3. **Classificação somente leitura:** para cada arquivo, registrar versão, bytes, SHA-256, veredito Rust, veredito Python, se é O1, O2, alias-alias, self-alias, válido, e motivo quando não classificável.
4. **Minimização:** registrar apenas o necessário para o relatório; não copiar conteúdo integral para fora do repositório.
5. **Relatório de impacto local** (proposto: `docs/audits/<data>-hpsi-d15x-r2-local-impact-report.md`) com:
   - escopo e allowlist;
   - universo e cobertura declarada como **local**;
   - tabela por arquivo com hashes;
   - contagens por versão e por categoria;
   - lista de não classificáveis, com motivo;
   - declaração explícita de não cobertura externa.
6. **Aprovação do proprietário** antes de qualquer migração ou comunicação.

### 8.4 Critérios de aceitação D6

1. Inventário executado **ou** risco aceito explicitamente pelo proprietário, por escrito.
2. Relatório de impacto local aprovado antes da implementação.
3. Nenhuma afirmação de cobertura externa em nenhum artefato.
4. Originais preservados e seus hashes registrados.
5. Não classificáveis listados, nunca omitidos.

### 8.5 Estratégia de comunicação e migração para consumidores externos

Como não se presume que todos os consumidores possam ser identificados, a estratégia é **fail-closed com diagnóstico acionável**:

| Item | Conteúdo |
|---|---|
| Nota de quebra | declara que manifestos v1 com colisão cross literal, hoje aceitos, passarão a ser rejeitados; indica a data/versão de entrada e não promete compatibilidade retroativa |
| Mensagem acionável | o texto estável §6.2 nomeia o alias, a entrada que declarou e a entrada cujo nome canônico colide, permitindo correção local sem consultar documentação |
| Guia de correção | remover o alias colidente, renomear a entrada ou consolidar as duas entradas, com exemplos O1 e O2 |
| Canais | changelog/release notes, documentação do formato e, quando conhecidos, contato direto com consumidores registrados |
| Acompanhamento | janela de observação posterior à liberação, com registro de relatos de quebra [U] |

Limitação explícita: **não existe inventário externo completo**; pode haver consumidores não identificáveis. Nenhuma promessa de compatibilidade retroativa é feita e nenhuma afirmação de cobertura externa pode ser emitida.

### 8.6 O que não se faz nesta etapa

- Nenhum arquivo é classificado nesta etapa além do necessário para o plano.
- Nenhum manifesto é alterado.
- Nenhuma comunicação é emitida agora.

---

## 9. R-2a — Self-alias (residual, decisão posterior)

### 9.1 Comportamento observado hoje

| Versão | Self-alias explícito (`alias == name`) | Self-alias derivado (evidência alias == name, aliases ausente) |
|---|---|---|
| v1 Rust | aceito; alias preservado; evidência aceita se alias ∈ aliases | aceito; alias derivado = name preservado |
| v1 Python | idem | idem |
| v2 Rust | descartado antes da validação; evidência parsed sem derivação | n/a (sem derivação); evidência permanece metadado |
| v2 Python | idem | idem |
| v3 Rust | rejeitado (N31, `v3.schema.duplicate_alias`) | rejeitado (N31) |
| v3 Python | idem | idem |

### 9.2 Fixtures afetados (medidos)

| Caso | Versão | Tipo de self-alias |
|---|---|---|
| `tied_both_roles_with_pairing` | v1 | explícito (`aliases` contém o próprio nome) |
| `untied_equal_values_stay_two_entries` | v1 | explícito (`aliases` contém o próprio nome) |
| `positional_table_without_orientation` | v1 | derivado (`aliases` ausente; evidência alias == name) |
| `conv1d_pairing` | v1 | derivado (`aliases` ausente; evidência alias == name) |
| `pairing_fills_in_missing_aliases` | v1 | derivado (`aliases` ausente; evidência alias == name) |
| `N31` | v3 | explícito; patch em `gpt_neox.layers.0.attention.bias` |
| `seed_v2_valid_tied` | v2 | **sem** self-alias; `aliases` ausente; não exercita o auto-descarte |
| `seed_v1_legacy` / `seed_manifest_valid` | v1 standalone | sem aliases; não afetados |

**Nota:** a lista exata de casos v1 com self-alias derivado foi reconfirmada por leitura da fixture (não por execução). D-15R mediu 5 aceitos, nem todos necessariamente self-alias; a leitura confirma 5 casos com self-alias, sendo 2 explícitos e 3 derivados. O total local medido é 21, dos quais 16 não apresentam self-alias. A lista não é inventário universal.

### 9.3 Riscos

1. Divergência entre dialetos (v1 aceita, v2 descarta, v3 rejeita).
2. Consumidores podem interpretar self-alias como nome adicional, mesmo quando semanticamente redundante.
3. Interação com D1: self-alias é excluído do cross O1 (§5.1 regra 4), mas continua participando de alias-alias; em `shared`, o erro de execução é alias-alias, embora `CROSS_LITERAL` permaneça verdadeiro na contagem. Isso complica a classificação de categorias.
4. Qualquer mudança afeta 5+ fixtures aceitos e seus hashes; v3 N31 já é rejeitado.
5. Uma mudança só no v1 (rejeitar self) pode quebrar consumidores que hoje dependem do alias preservado.
6. Uma mudança só no v2/v3 (aceitar self) enfraquece o contrato v3 e reabre N31.
7. Não há inventário externo; não se pode afirmar ausência de uso.

### 9.4 Alternativas técnicas (não decididas)

| Alt. | Descrição | Prós | Contras | Impacto |
|---|---|---|---|---|
| A | Manter v1 aceitando (status quo / D3) | nenhuma quebra adicional; alinhado a D3 | R-2 não fecha; divergência permanece | baixo |
| B | v1 rejeita self-alias (alinhar ao v3) | fecha R-2 totalmente; política uniforme | quebra 5 fixtures v1; exige migração; muda aceitação | alto |
| C | v2/v3 passam a aceitar self-alias (relaxar) | alinha ao v1 | enfraquece v3 (N31); reabre contrato; não recomendado | médio |
| D | Normalização no produtor (gerador remove self-alias) | sem mudança de leitor | não fecha divergência de parser; manifestos externos não afetados | baixo |
| E | Adiar / declarar residual (R-2a) | nenhuma decisão prematura | R-2 permanece aberto | nenhum |

**Decisão:** nenhuma alternativa é selecionada neste plano. O proprietário deve decidir em etapa própria. R-2 permanece aberto. B3.6 não é liberado.

### 9.5 Declaração obrigatória

Este plano **não** declara R-2 fechado. Self-alias permanece R-2a. A frase verbatim de §3.3 deve ser reproduzida na etapa de decisão de R-2a.

---

## 10. D7 — Barreira de autorização (AUTH-LATER)

### 10.1 Autorizado por este plano (documental)

A aprovação de D1–D7 autoriza **exclusivamente** planejamento, análise de impacto e documentação, nos limites desta etapa.

- Planejamento técnico.
- Análise de impacto.
- Documentação (este arquivo).
- Proposta de matriz de testes e de inventário.

### 10.2 Não autorizado (D7 = AUTH-LATER)

- Implementação de D1–D7.
- Alteração de código, parsers, contratos, workflows/CI, fixtures, testes.
- Execução de B3.6.
- Execução de migração, inclusive aplicação de normalização em manifestos.
- Commits, push, merge, rebase, tag, release, deploy.
- Operações remotas de qualquer natureza.
- Revisionamento de D-15T.
- Qualquer ação que altere o estado do repositório além deste documento.

### 10.3 Verbatim obrigatório

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

### 10.4 Barreira futura

A implementação futura exige autorização **específica** que nomeie: arquivos, comportamentos, testes, baseline e escopo. A aprovação genérica de D1–D7 **não** constitui essa autorização. Nenhuma implementação foi autorizada nesta etapa; nenhuma autorização é emitida por este documento.

---

## 11. Dependências e ordem recomendada

### 11.1 Dependências (D-15T §9)

| Decisão | Depende de | Por quê |
|---|---|---|
| D1 | D3 e D2 | A plena inclui self-alias e o escopo v1 |
| D2 | D6 | impacto externo do v1 é desconhecido |
| D3 | — | independente |
| D4 | D1 | forma do erro depende da regra |
| D5 | D1, D4 | testes dependem da regra e do erro |
| D6 | — | independente |
| D7 | D1–D6 | autorização final |

### 11.2 Sequência técnica proposta (futuro)

1. **Congelamento de baseline** (hashes, branch, HEAD, índice, untracked).
2. **D6 — inventário local** + relatório de impacto (requer autorização).
3. **Nota de quebra + guia de migração** para consumidores v1 (comunicação; sem presumir identificação completa).
4. **Implementação v1 Rust** — validação de identidade conforme §5.2, com texto estável §6.2.
5. **Implementação v1 Python** — mesma semântica e texto.
6. **Normalização v2 Rust/Python** — texto estável para cross; sem mudança de aceitação.
7. **Testes** — matriz D5 (T01–T20), incluindo casos v3 (sem mudança de código v3).
8. **Atualização documental** — `orientation-policy.md`, contrato de captura, notas de migração.
9. **R-2a** — decisão separada (§9).
10. **Autorização específica para B3.6** — etapa própria, fora deste plano.

### 11.3 Plano de rollback (futuro)

- Reversão por commit (quando implementado), sem alteração de dados em disco.
- Fixtures originais preservados por hash; novos casos removíveis.
- Comunicação de quebra deve ser publicada antes da liberação, não depois.

---

## 12. Critérios de entrada e saída

### 12.1 Critérios de entrada para implementação (ainda não atendidos)

1. Autorização explícita do proprietário nomeando arquivos, comportamentos, testes e baseline.
2. D6 executado ou risco aceito explicitamente.
3. Nota de quebra e guia de migração aprovados.
4. Texto estável D4 confirmado (ou ajustado) pelo proprietário.
5. Matriz D5 aprovada.
6. Nenhuma decisão D1–D6 em aberto. R-2a pode permanecer aberto, desde que explicitamente fora do escopo da implementação autorizada.
7. Gate limpo (índice vazio, tracked sem modificações).

### 12.2 Critérios de saída (futuro)

1. Comportamento conforme D1/D2/D3 por versão e por idioma.
2. Matriz T01–T20 verde.
3. Mensagens/códigos conforme D4, com nomeação das duas entradas.
4. v2/v3: veredito inalterado (apenas texto normalizado no v2).
5. v1: quebra documentada e migrada.
6. Nenhuma afirmação de cobertura externa.
7. R-2a documentado (aberto ou decidido).
8. B3.6 não iniciado sem autorização.
9. Gate limpo e hashes registrados.

### 12.3 Declaração de não atendimento

Esta entrega **não** atende aos critérios de entrada. Portanto, nenhuma implementação é autorizada por este documento.

---

## 13. Limitações e itens não verificados

1. Nenhuma implementação foi feita; nenhuma suíte foi executada nesta etapa.
2. Comportamentos [E] são herdados de D-15R/D-15S; trechos [C] são inspeção estática. Linhas podem deslocar-se em versões futuras.
3. Universo externo desconhecido; nenhuma cobertura externa é afirmada.
4. Paridade byte a byte de aspas não é garantida (§6.5).
5. Os 21 manifestos v1 não são inventário universal.
6. A lista de casos v1 com self-alias derivado (§9.2) deve ser reconfirmada na etapa de implementação.
7. Resíduo `[OWNER_DECISION_REQUIRED]` na D-15T revision-02 não foi corrigido (§3.6).
8. Pode haver caminhos de consumo de aliases não inspecionados (structs públicas, gerador, suite).
9. Nenhum CI foi executado.
10. A nomenclatura proposta para fixtures/casos (§7.3) pode colidir com IDs futuros; deve ser verificada no momento da criação.
11. O self-alias do v1 não é validado por D1; a decisão R-2a é posterior.
12. O relatório de impacto local não foi produzido nesta etapa.
13. A precedência de diagnóstico em manifestos inválidos por múltiplos motivos não é preservada byte a byte; ver §5.2.

---

## 14. Verificação da entrega

Após a escrita, a resposta de entrega deve registrar:

| Verificação | Esperado |
|---|---|
| Arquivo criado | `docs/audits/2026-12-03-hpsi-d15w-r2-implementation-migration-plan.md` |
| Arquivos tracked alterados | nenhum |
| Índice | vazio |
| Untracked antes | 86 |
| Untracked depois | 87 |
| Preservação dos 86 untracked anteriores | byte a byte; o único untracked novo é este documento |
| Stash | vazio |
| Branch/HEAD | `feat/hpsi-v0.2-p0-4-smollm2-t0` / `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Hashes dos predecessores | inalterados (§2) |
| Bytes / linhas / SHA-256 deste arquivo | registrados na resposta final |
| Commit | não |

**Regra de parada:** se a contagem de untracked antes da escrita divergir de 86, parar e reportar sem reverter.

---

## 15. Veredito

**`PLAN_READY_WITH_RESTRICTIONS`**

Justificativa:

- O plano cobre D1–D7, D4, D5, D6, R-2a, dependências, critérios de entrada/saída e barreira de autorização.
- A matriz de testes é rastreável e as categorias são preservadas separadas.
- A implementação **não** está autorizada (D7).
- O universo externo é desconhecido; nenhuma cobertura externa é afirmada.
- R-2a permanece aberto; R-2 não é declarado fechado.
- B3.6 permanece bloqueado.

Para elevar para `PLAN_READY_FOR_OWNER_IMPLEMENTATION_AUTHORIZATION`, seria necessário: D6 executado ou risco explicitamente aceito, nota de quebra aprovada, texto D4 confirmado, matriz D5 aprovada e autorização específica emitida.

---

*Fim do plano D-15W.*
