# D-15U — Errata documental pós-auditoria independente

- **Data:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `DOCUMENTARY_ERRATA_ONLY`
- **Escopo:** correção documental de A-1, A-2, A-3 e A-4. Nenhum relatório histórico foi alterado; D-15R e D-15S permanecem preservados byte a byte. Nenhum código, teste, fixture, contrato ou workflow foi tocado. Nenhuma decisão D1–D7 foi preenchida. B3.6 não é liberado.

### Documentos de referência

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15R revision-01 (`2026-12-02-hpsi-d15r-self-alias-reconciliation-revision-01.md`) | 22073 | 309 | `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` |
| D-15S (`2026-12-03-hpsi-d15s-independent-d15r-audit.md`) | 29157 | 363 | `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c` |
| D-15T original (`2026-12-03-hpsi-d15t-r2-owner-decision-package.md`) | 30779 | 515 | `21137684acd3aa231e72c7cb48adb50ff3f38f1cf2c9c37e8fe16fba8e72ae2c` |
| D-15T revision-01 (`2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-01.md`) | 31495 | 516 | `8e044d99c6f3701a244ec8896e0f6757c199c2ec077989d4dc70c8f1f4d7a44c` |

---

## 1. Gate inicial

| Verificação | Resultado |
|---|---|
| `git rev-parse --abbrev-ref HEAD` | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| `git rev-parse HEAD` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| `git diff --cached --name-only` | vazio |
| `git diff --name-only` | vazio (nenhuma modificação rastreada) |
| `git status --porcelain` | 82 entradas, todas `??` |
| D-15R revision-01 | 22073 / 309 / `3f58af1d...d127` — inalterado |
| D-15S | 29157 / 363 / `5beb04be...a74c` — inalterado |
| D-15T original | 30779 / 515 / `21137684...ae2c` — inalterado |

Após esta etapa, o esperado é 84 untracked: os 82 anteriores preservados mais a errata e a D-15T revision-01. [E]

---

## 2. A-2 — o caso `shared` e a coluna `Alias-alias`

### 2.1 Alegações em conflito

**D-15R, seção 6, linha 211:**

```text
| 11 | `shared_alias_across_identities` | 2 | rejeita | REJECTED | REJECTED | AGREE | S-E+S-D | 1 | 1 |
```

A última coluna é `Alias-alias = 1`. **D-15R, seção 7, linha 267:**

```text
| Cross-entry literal | **1** (`shared_alias_across_identities`), mascarado como alias-alias | flag por par de entradas [E] |
```

**`reconciliation.log`, linha 11 (UTF-16LE, 4176 bytes, SHA-256 `a8d0fe8b...4f9f`):**

```text
ROW|11|shared_alias_across_identities|embedded|2|rejected|REJECTED|REJECTED|AGREE|S-E+S-D|1|0
```

As duas últimas colunas do log são `cross_literal = 1` e `alias_alias = 0`.

### 2.2 Arquivo original do caso 11

`case_11_shared_alias_across_identities.json` — 675 bytes, SHA-256 `7ef0a75a5f3e2b0cebe2bf03340c4ed35d11e7b86972e73d1c755431a818d895` (calculado nesta etapa). Excerto relevante:

```text
{"name":"transformer.wte.weight","tensor_role":["embedding_table"],"index_axis":0,"aliases":["transformer.wte.weight","lm_head.weight"],"role_evidence":[{"alias":"transformer.wte.weight",...}]},
{"name":"lm_head.weight","tensor_role":["linear_projection"],"weight_orientation":"linear_out_in","role_evidence":[{"alias":"lm_head.weight",...}]}
```

Fatos medidos por parse direto (script `%TEMP%\hpsi-d15s-audit\classify_case11.py`, saída preservada em `%TEMP%\hpsi-d15s-audit`):

| Grandeza | Valor | Definição |
|---|---:|---|
| `DECLARED_ALIAS_ALIAS` | **0** | interseção das listas `aliases` **como escritas**; a entrada 2 não tem `aliases` |
| `EFFECTIVE_ALIAS_ALIAS` | **1** | interseção após derivar `aliases` de `role_evidence` quando o campo falta; a entrada 2 deriva `lm_head.weight` |
| `CROSS_LITERAL` | **1** | `lm_head.weight` (nome da entrada 2) aparece nos `aliases` da entrada 1 |
| Par colidente efetivo | `transformer.wte.weight` × `lm_head.weight`, alias `lm_head.weight` | — |
| Par cross-entry literal | nome `lm_head.weight` em `aliases` de `transformer.wte.weight` | — |

### 2.3 Reprodução executada nos dois parsers

Execução nesta etapa, em `%TEMP%\hpsi-d15s-audit`, sem tocar no arquivo original:

```text
python probe_case11.py
STATUS=REJECTED
ERR=lm_head.weight: alias 'lm_head.weight' is declared twice, by 'lm_head.weight' and 'transformer.wte.weight'; one name belongs to one parameter

d15r-o2-probe.exe case_11_shared_alias_across_identities.json
O2_STATUS=REJECTED
O2_ERROR=lm_head.weight: alias "lm_head.weight" is declared twice, by "lm_head.weight" and "transformer.wte.weight"; one name belongs to one parameter
RUST_EXIT=3
```

A mensagem só pode ser produzida pela regra alias-alias, e ela nomeia o alias `lm_head.weight` como se a entrada 2 o tivesse declarado. A derivação é a única fonte desse alias: a entrada 2 não tem `aliases`. [E]

### 2.4 Critérios de classificação dos dois produtores

A divergência é de **definição**, não de valor:

| Produtor | Definição de “alias de uma entrada” | Local | Resultado para o caso 11 |
|---|---|---|---|
| `reconcile21.py` (`alias_alias()`, `cross_literal()`) | apenas o campo `aliases` declarado; `role_evidence` não é consultado | `reconcile21.py:36-67` | 0 alias-alias; 1 cross-entry literal |
| Rust v1 `ArchitectureFacts::from_json` | se `aliases` está vazio/ausente, derivar de `role_evidence[].alias` antes das checagens | `crates/hpsi-ops/src/orientation.rs:1096-1101` | 1 alias-alias efetivo; recusa |
| Python v1 `ArchitectureOracle.load_document` | mesma derivação | `tools/audit_hpsi_container.py:1073-1101` (derivação e ordem equivalentes) | 1 alias-alias efetivo; recusa |

Trecho determinante do Rust (`orientation.rs:1096-1101`):

```rust
if aliases.is_empty() {
    // When the entry omits `aliases`, the pairing is authoritative:
    aliases.extend(role_evidence.iter().map(|item| item.alias.clone()));
    aliases.sort();
    aliases.dedup();

```

### 2.5 Determinação

Das três hipóteses apresentadas na missão:

1. **O caso `shared` deve ser classificado como alias-alias?** Sim, sob a definição efetiva usada pelos parsers: a entrada 2 deriva `lm_head.weight` e colide com o alias declarado `lm_head.weight` da entrada 1. Não, sob a definição declarada usada pelo `reconciliation.json`. A colisão é consequência da derivação, não do campo `aliases` escrito.
2. **A coluna da tabela está incorreta?** O **valor 1 está correto** para alias-alias efetivo. O defeito da coluna é **não rotular a definição**, o que a torna incomparável com a coluna homônima do `reconciliation.json`. Não há número errado.
3. **As duas fontes usam definições diferentes?** **Sim — esta é a determinação demonstrada**: a tabela conta aliases efetivos (pós-derivação), o JSON conta aliases declarados. Ambos são reproduzíveis a partir do mesmo arquivo.

Consequência para a frase “mascarado como alias-alias” (D-15R §7): ela é **correta no efeito**. A recusa do caso 11 é produzida pela regra alias-alias sobre o alias derivado; a condição cross-entry nome×alias não é exercitada como razão de recusa. Portanto o caso não é prova de O2, e a conclusão “0 casos O1/O2 puros na fixture” permanece.

Classificação da errata: **`DEFINITIONAL_DIVERGENCE`** entre tabela e JSON; nenhum dos dois valores muda. O defeito documental real é a **ausência de rótulo de definição** na coluna `Alias-alias`.

### 2.6 Supersessão parcial do achado A-2 da D-15S

A D-15S permanece preservada, mas três de suas formulações sobre A-2 ficam **superadas** por esta errata:

| Formulação D-15S | Situação após a errata |
|---|---|
| “a célula `Alias-alias` da linha 11 deveria ser `0`” (§7) | **retirada**: `1` está correto sob a definição efetiva; o que falta é o rótulo |
| “internamente inconsistente” (§11, item 1) | **superada**: são definições distintas, ambas corretas; a falha é de rotulagem, não de contradição numérica |
| “quem citar a seção 6 deve usar `alias-alias = 0`” (§8, risco 5) | **superada**: depende da definição; para a tabela, `1` (efetivo); para o JSON, `0` (declarado) |

O veredito `PASS_WITH_RESTRICTIONS` da D-15S **não é reclassificado** por esta etapa: A-1, A-3 e A-4 continuam válidos, e a rotulagem ausente continua sendo um defeito documental. A errata corrige a *natureza* de A-2 (de “inconsistência interna” para “divergência de definição”), não o desfecho operacional: o caso 11 continua REJECTED nas duas linguagens, o cross-entry puro O2 continua não exercitado, e a D-15R continua `RECONCILED_WITHIN_SCOPE`.

### 2.7 Formulação corrigida (para uso futuro; não aplicada ao histórico)

Coluna da D-15R, se reescrita em revisão futura:

```text
| 11 | `shared_alias_across_identities` | 2 | rejeita | REJECTED | REJECTED | AGREE | S-E+S-D | 1 | 1 (efetivo; 0 declarado) |
```

Nota de rodapé correspondente: “`Alias-alias` conta aliases efetivos após derivação de `role_evidence`; o `reconciliation.json` conta aliases declarados. Para o caso 11, o alias derivado `lm_head.weight` da entrada 2 colide com o alias declarado `lm_head.weight` da entrada 1; a condição cross-entry não é exercitada.”

---

## 3. A-1 — rótulo da coluna `Expectativa da fixture`

### 3.1 Afirmação original (D-15R, linhas 197-201)

```text
21 manifestos = 19 embutidos na fixture + 2 standalone. ... Todos os 21 apresentaram **AGREE** entre as duas implementações. [E]

| # | ID / fonte | Entradas | Expectativa da fixture | Rust | Python | Acordo | Self-alias | Cross | Alias-alias |
|---:|---|---:|---|---|---|---|---|---:|---:|
| 1 | `tied_both_roles_with_pairing` | 1 | aceita | ACCEPTED | ACCEPTED | AGREE | S-E+S-D | 0 | 0 |
```

### 3.2 Problema

`expect` na fixture não é booleano. Em `tests/fixtures/identity_alias_cases.json`, `expect` é `null` (aceitação) ou uma **string** que é conferida como fragmento da mensagem de recusa: `assertIn(row["expect"], reason or "")` em `tests/test_identity_alias_parity.py:100`, e o runner Rust verifica o fragmento em `crates/hpsi-ops/tests/identity_alias_parity.rs:93-100`. A coluna “Expectativa da fixture: aceita/rejeita” descreve o efeito, não o campo. Operacionalmente válida, mas ambígua para quem for reconciliar linha a linha.

### 3.3 Formulação corrigida

Coluna: “`expect` (null = aceito; string = fragmento esperado da mensagem de recusa)”. Valores: “null” / “fragmento”. [C]

### 3.4 Impacto técnico

**Nenhum.** As 19 expectativas e os 2 standalone continuam com o mesmo resultado; nenhuma célula numérica muda.

---

## 4. A-3 — classe de evidência de uma verificação textual

### 4.1 Afirmação original (D-15R, linha 51)

```text
Também não existe, nos arquivos atuais, o texto "15 documentos / 4 explícitos / 12 derivados / 5 aceitos" que o predecessor atribui a D-15O:85 e D-15P:102 (varredura linha a linha de D-15O, D-15P, D-15Q e D-15NR). A frase foi substituída nesta revisão pela reconciliação por identificador, abaixo. [E]
```

### 4.2 Problema

A operação executada foi leitura e busca de texto (varredura linha a linha), não execução de código ou teste. A classe correta é `[C]` (inspeção estática), não `[E]` (execução). A conclusão em si foi confirmada pela D-15S por varredura independente e permanece válida.

### 4.3 Formulação corrigida

Trocar o fecho `[E]` por `[C]`: “... A frase foi substituída nesta revisão pela reconciliação por identificador, abaixo. [C]”

### 4.4 Impacto técnico

**Nenhum.** A verificação é reproduzível por leitura; muda apenas a classificação de evidência.

---

## 5. A-4 — escopo do gate de paridade

### 5.1 Afirmação original (D-15R, linha 72)

```text
Esse gate **não prova O2**: a fixture não contém nenhum caso O1/O2 puro. O único caso com ocorrência cross-entry literal (`shared_alias_across_identities`) é recusado como alias-alias. O resultado é evidência de paridade O1 nos 19 casos da fixture, não de O2. [E]
```

### 5.2 Problema

A frase “paridade O1 nos 19 casos da fixture” superestima o escopo: a fixture tem **0 casos O1 puros** (nenhum caso declara, como última entrada, um alias igual ao `name` canônico de uma entrada anterior sem outra condição de recusa). Os 5 aceitos self-alias-like não são O1 em sentido estrito. O que o gate mede é a concordância Rust×Python sobre a **tabela de 19 casos**, com `load()` no lado Python e `from_json` no lado Rust.

### 5.3 Formulação corrigida

“O resultado é evidência de paridade Rust×Python sobre os 19 casos da fixture (0 casos O1 puros, 0 casos O2 puros), não de O2. [E]”

### 5.4 Impacto técnico

**Nenhum.** A ressalva seguinte — “não prova O2” — está correta e é a mais importante; o veredito não depende da frase sobre O1.

---

## 6. Consolidação das correções

| ID | Documento / local | Afirmação original | Correção | Impacto técnico |
|---|---|---|---|---|
| A-1 | D-15R:199-206 (cabeçalho e valores) | “Expectativa da fixture: aceita/rejeita” | “`expect` (null = aceito; string = fragmento da mensagem)” | nenhum |
| A-2 | D-15R:211 e :267; D-15S:226/307/319 | tabela `Alias-alias = 1` × JSON `0`; D-15S chamava de inconsistência interna e pedia `0` | `1` = efetivo (pós-derivação); `0` = declarado; falta rótulo de definição; D-15S superada nas três formulações de §2.6 | nenhum; caso 11 continua REJECTED |
| A-3 | D-15R:51 | fecho `[E]` para varredura textual | fecho `[C]` | nenhum |
| A-4 | D-15R:72 | “paridade O1 nos 19 casos da fixture” | “paridade Rust×Python sobre os 19 casos (0 O1 puros, 0 O2 puros)” | nenhum |

Nenhuma correção muda: contagem 4 + 12 − 1 = 15; 5 aceitos self-alias-like; 1 cross-entry literal; 0 O1 puros; 0 O2 puros; 21/21 AGREE; 19/19 expectativas; 2/2 standalone; hashes de input; veredito `RECONCILED_WITHIN_SCOPE` da D-15R ou veredito `PASS_WITH_RESTRICTIONS` da D-15S.

---

## 7. D-15T revision-01

O pacote D-15T foi atualizado **somente onde a D-15S estava imprecisa sobre A-2**. Original preservado:

| Arquivo | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15T original | 30779 | 515 | `21137684acd3aa231e72c7cb48adb50ff3f38f1cf2c9c37e8fe16fba8e72ae2c` |
| D-15T revision-01 | 31495 | 516 | `8e044d99c6f3701a244ec8896e0f6757c199c2ec077989d4dc70c8f1f4d7a44c` |

Diferenças entre os dois arquivos, verificadas por comparação direta:

1. Uma linha de cabeçalho `**Revisão:**` referenciando esta errata e declarando que o original permanece preservado.
2. O bullet A-2 da seção “Base factual comum” passa a descrever a divergência de definição (declarado × efetivo) em vez de inconsistência interna.

Nada mais muda. As sete decisões continuam com `OWNER_DECISION: PENDING` (10 ocorrências do texto, 7 campos de decisão; zero `APPROVED`/`ACCEPTED`). Nenhuma recomendação, opção ou critério de aceitação foi alterado.

---

## 8. Preservação

| Verificação | Resultado |
|---|---|
| D-15R revision-01 | 22073 / 309 / `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` — inalterado |
| D-15S | 29157 / 363 / `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c` — inalterado |
| D-15T original | 30779 / 515 / `21137684...ae2c` — inalterado |
| D-15O / D-15NR / D-15P / D-15Q | não lidos para escrita; nenhum byte alterado |
| Código, testes, fixtures, contratos, workflows | nenhuma alteração |
| Commits, push, merge, rebase, tag, release, deploy | nenhuma operação |
| Untracked anteriores | preservados |

---

## 9. Artefatos desta etapa

| Arquivo | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| `docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-01.md` | 31495 | 516 | `8e044d99c6f3701a244ec8896e0f6757c199c2ec077989d4dc70c8f1f4d7a44c` |
| `docs/audits/2026-12-03-hpsi-d15u-d15r-d15s-documentary-errata.md` | (este arquivo) | (este arquivo) | calculado no gate final, fora do documento para evitar auto-referência |

Arquivos temporários desta etapa, fora do repositório: `%TEMP%\hpsi-d15s-audit\probe_case11.py` e `%TEMP%\hpsi-d15s-audit\classify_case11.py`. Os artefatos originais em `%TEMP%\hpsi-d15r-o2` não foram modificados.

---

## 10. Gate final

Executado após a escrita deste documento. Branch, HEAD, índice e estado tracked devem permanecer idênticos aos da seção 1; o acréscimo untracked esperado é de exatamente dois arquivos (esta errata e a D-15T revision-01), passando de 82 para 84. O resultado medido é registrado no fechamento da etapa D-15U.

---

## 11. Veredito

**`DOCUMENTATION_CORRECTED`**

Justificativa:

1. A-2 foi investigado contra os arquivos originais e os dois parsers. A divergência `1` × `0` é **definicional** (efetivo pós-derivação × declarado), não numérica. Nenhum dos dois valores está errado; a tabela precisa de rótulo, não de correção de valor. A condição cross-entry pura continua não exercitada.
2. A-1, A-3 e A-4 foram localizados, transcritos, explicados e reformulados. Nenhum altera interpretação técnica.
3. A errata e a D-15T revision-01 foram criadas sem tocar em D-15R, D-15S ou qualquer artefato técnico; nenhuma decisão D1–D7 foi preenchida; nenhum commit ou operação remota foi feito.

Restrições que permanecem (não bloqueiam este veredito):

- A errata **não** reescreve os relatórios históricos; as correções valem como errata, não como emenda aplicada.
- A D-15S não é reclassificada; A-2 passa a ser lido com a definição desta errata.
- R-2 permanece aberto; B3.6 não é liberado; D1–D7 permanecem `OWNER_DECISION: PENDING`.

*Fim da errata D-15U.*