# RELATÓRIO — FASE 4.8

## Validação independente da extensão `tensor_roles`

- **Data:** 2026-11-06
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-core-container`
- **HEAD:** `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` (confere com o HEAD esperado)
- **Índice Git:** vazio (nada em stage)
- **Escopo:** validar a implementação da Fase 4.7 **sem alterar produto**. Nenhum arquivo de produto foi criado, modificado, apagado ou reorganizado.
- **Diretório de evidências desta fase:** `.tmp-phase4/phase48/`

---

## 0. Achado crítico (determinante para o veredito)

**A implementação que a Fase 4.8 deveria validar não existe neste repositório.**

O estado alegado pela Fase 4.7 (resumo fornecido) afirma ter alterado 3 arquivos rastreados
(`crates/hpsi-format/src/metadata.rs`, `crates/hpsi-format/src/lib.rs`, `apps/hpsi-cli/src/main.rs`)
e criado 3 artefatos (`tools/validate_tensor_roles.py`, `tests/test_tensor_roles.py`,
`.tmp-phase4/RELATORIO-FASE-4.7.md`). Verificação direta:

| Artefato alegado pela 4.7 | Verificação | Resultado |
|---|---|---|
| `.tmp-phase4/RELATORIO-FASE-4.7.md` | `test -e` | **AUSENTE** |
| `.tmp-phase4/RELATORIO-FASE-4.6.md` | `test -e` | **AUSENTE** |
| `tools/validate_tensor_roles.py` | `test -e` | **AUSENTE** |
| `tests/test_tensor_roles.py` | `test -e` | **AUSENTE** |
| `crates/hpsi-format/src/metadata.rs` com `tensor_roles()` / `TensorRole` / `TensorRoleState` | `grep` | **AUSENTE** (arquivo sem qualquer ocorrência) |
| `crates/hpsi-format/src/lib.rs` exportando os tipos | `git diff` / `grep` | **Sem diff**; nenhum export |
| `apps/hpsi-cli/src/main.rs` chamando `tensor_roles()` | `grep` | **AUSENTE** |
| Commit/branch/stash/worktree com o trabalho | `git log --all -S`, `git stash list`, `git worktree list`, `git fsck` | **Nenhuma ocorrência** |

Evidências:

```text
$ git rev-parse HEAD
68843a93b8cdb51d3d5c905d3d841bfa7d88e34b

$ test -e ...   # lista completa
ABSENT   .tmp-phase4/RELATORIO-FASE-4.7.md
ABSENT   .tmp-phase4/RELATORIO-FASE-4.6.md
ABSENT   tools/validate_tensor_roles.py
ABSENT   tests/test_tensor_roles.py

$ grep -n "tensor_roles\|TensorRole" crates/hpsi-format/src apps/hpsi-cli/src
(none)                              # exit 1

$ git diff --stat -- crates/hpsi-format
                                    # vazio: hpsi-format idêntico ao HEAD

$ git log --all --oneline -S"tensor_roles"
                                    # vazio
$ git stash list / git worktree list / git fsck --lost-found
                                    # vazios (única entrada de reflog: clone)
```

Confirmado em `phase48/00-initial-state.txt` e `phase48/90-final-state.txt`.

### Distinção importante (evitar falso positivo)

O token `TensorRole` / `tensor_roles` **existe** no repositório, mas em outra camada — a da
Fase 4.2 (papéis de arquitetura no manifesto/importador), não a extensão de metadados do
container v0.1 proposta na 4.7:

- `crates/hpsi-ops/src/orientation.rs` define `TensorRole`/`RoleAssurance` (camada de
  importação/orientação), reexportado por `crates/hpsi-ops/src/lib.rs`.
- `tools/capture_transformer_activations.py`, `tools/validate_calibration_bundle.py`,
  `tests/test_capture_transformer_activations.py` etc. usam "tensor_roles" do **manifesto de
  calibração/arquitetura**.
- **A extensão de metadata dentro de `user` no leitor do container (`hpsi-format`) não
  existe.** `crates/hpsi-format/src/metadata.rs` não interpreta `user.tensor_roles`.

Consequentemente, as seções 3 e 4 do escopo da 4.8 (compatibilidade de leitor antigo com
`tensor_roles` de metadados e paridade Rust/Python dos validadores de `tensor_roles`) não têm
objeto a validar. Ainda assim, executei o que é testável sem o artefato (prova de
forward-compatibility genérica e a paridade existente), registrado abaixo.

---

## 1. Inspeção inicial

- **HEAD:** `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` — confere.
- **Branch:** `feat/hpsi-core-container`.
- **Índice:** vazio (`git diff --cached --stat` sem saída).
- **Working tree:** 15 arquivos modificados (+3249/−161) + não rastreados; estado idêntico ao
  documentado pela 4.5. Nenhuma alteração em `crates/hpsi-format/`.
- **Fingerprints SHA-256 (início):**

| Arquivo | SHA-256 |
|---|---|
| `crates/hpsi-format/src/metadata.rs` | `43200cb2135d578ac98b4aa6c596a81ee815cf914a8171e6bd1184d25c90cd53` |
| `crates/hpsi-format/src/lib.rs` | `352dc5eef8659284fc5b876808889170dae24b8c0896b24ac967970acb3e89da` |
| `apps/hpsi-cli/src/main.rs` | `866593a73ce6799c00eff520dca5d7927e0c48f35e82d4db481acffdd3928236` |
| `crates/hpsi-ops/src/orientation.rs` | `ebd98b36749d20c418270288325d6df70fa4a47845f7311ab6c104013b122550` |
| `tools/audit_hpsi_container.py` | `b4a39580976e14c3af17b4977950e5ba3f9b2f5a91bc9a9c8b9f5e427fe3c934` |
| `tools/validate_calibration_bundle.py` | `9af19acf9c6250fe821e184cc54d196fe2d87556fb51b18d6d7269051a5aedad` |
| `crates/hpsi-ops/src/lib.rs` | `ecaa86a2ddc167b15e1f81ed1a732155de566825504e8023868746a10ee8fd67` |
| `apps/hpsi-cli/src/orientation.rs` | `fdccd32b0351ff0dfa71542d0e8e1ab6e59065ae4823e3ff55a973b4745006ba` |

- **Relatório 4.5 lido integralmente:** `e1cfd7736510897c5704dd06448a6a07595665c3fb7d1fa2af48104c145a796b`.
- **Relatório 4.6:** ausente. **Relatório 4.7:** ausente.
- **Diff de `metadata.rs` / `lib.rs` (hpsi-format):** vazio — arquivos idênticos ao HEAD.
- **Diff de `apps/hpsi-cli/src/main.rs`:** existe (+193), mas é proveniente das Fases 4.1–4.5
  (import/auditoria/orientação); **não contém `tensor_roles`**.

> Comando:
> `git rev-parse HEAD; git diff --cached --stat; git status --short; sha256sum <arquivos>`
> Evidência: `phase48/00-initial-state.txt`.

---

## 2. Gates Rust

**Disponibilidade de Cargo — encontrada (não estava no PATH).** Consulta realizada em:
PowerShell/ambiente atual, instalações existentes de rustup e WSL.

| Local | Resultado |
|---|---|
| `cargo` no PATH do shell | ausente |
| **rustup instalado** | **SIM** — `~/.cargo/bin/cargo.exe` (proxy rustup), `cargo 1.99.1`, `rustc 1.99.1` |
| Toolchains instaladas | `stable-x86_64-pc-windows-gnu` (default) e `1.85.0-x86_64-pc-windows-msvc` |
| Pinned por `rust-toolchain.toml` | `channel = "1.85.0"`, `components = ["rustfmt","clippy"]` → satisfeito por `1.85.0-x86_64-pc-windows-msvc` |
| WSL | Ubuntu **parado** (`Stopped`); não iniciado. Nada alterado no ambiente. |

Nenhuma instalação/atualização de toolchain foi feita. Cargo foi usado via
`export PATH="$HOME/.cargo/bin:$PATH"`.

| Gate | Comando | Exit | Resultado |
|---|---|---|---|
| Formatação | `cargo fmt --all -- --check` | **0** | sem divergências |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` | **0** | 0 avisos |
| Testes | `cargo test --workspace --all-targets --no-fail-fast` | **0** | **278 passed / 0 failed / 0 ignored** |

Distribuição dos testes Rust (todos verdes):

```text
hpsi (bin) 4 · cli.rs 15 · hpsi_format lib 46 · reader.rs 14 · source.rs 3 · writer.rs 9
hpsi_ops lib 78 · direct_vq 11 · embedding_contract_e2e 11 · embedding_layout_parity 3
identity_alias_contract 16 · identity_alias_parity 5 · orientation_contract 47
reconstruction_regression 13 · vq_quality 3 · exemplos (audit/vq_benchmark) 0
```

> Evidências: `phase48/20-cargo-fmt.txt`, `phase48/21-cargo-clippy.txt`, `phase48/22-cargo-test.txt`.

**Nota:** estes gates validam exatamente o código que está no working tree. Como
`crates/hpsi-format/` está idêntico ao HEAD, os gates **não** cobrem a extensão `tensor_roles`
(alegada na 4.7) porque ela não está presente.

---

## 3. Compatibilidade com leitores antigos

**Status: o requisito específico da 4.7 é BLOCKED** (não existe container com a extensão
`tensor_roles` produzida por código de produto, nem "leitor novo" a comparar). Registro aqui o
que **foi** possível comprovar empiricamente com o leitor real.

### 3.1 Metodologia

Como a 4.7 não está aplicada, o leitor do working tree **é**, comprovadamente, o leitor
anterior à 4.7 (ou seja, o leitor do HEAD: `git diff -- crates/hpsi-format` vazio). Portanto ele
é o "leitor antigo" exigido. Construí um probe descartável e isolado, em
`.tmp-phase4/phase48/probe/` (projeto Cargo próprio, **fora** da árvore de produto, usando o
**writer e o reader reais** de `hpsi-format` por path dependency). O probe não altera nenhum
arquivo de produto.

> Reprodução: `cd .tmp-phase4/phase48/probe && export PATH="$HOME/.cargo/bin:$PATH" && cargo run --quiet`
> Evidência: `phase48/30-forward-compat.txt` (exit 0).

### 3.2 Resultados (leitor do HEAD lendo containers v0.1)

| Cenário | Resultado |
|---|---|
| Container v0.1 **sem** `user` | `OPEN_OK`, `verify_all=true`, payload `[11,22,33,44]` |
| Container v0.1 **com** `user.tensor_roles` bem-formado | `OPEN_OK`, `verify_all=true`, payload idêntico; o leitor **preserva** o JSON em `user` e **não interpreta** o campo |
| `user.tensor_roles` com **tipo incorreto** (`"not-an-array"`) | `OPEN_OK`, `verify_all=true` — ignorado, sem erro |
| `user` com **campo desconhecido** (`future_extension`) | `OPEN_OK`, `verify_all=true` — ignorado |
| `user.tensor_roles` com **subcampo desconhecido** | `OPEN_OK`, `verify_all=true` — ignorado |
| Metadados **inválidos**: JSON malformado | `RAW_ERR InvalidMetadata("metadata is not valid UTF-8 JSON")` |
| Metadados **incompletos**: sem `format` | `RAW_ERR InvalidMetadata("format must be hpsi")` |
| Metadados **incompletos**: sem `tensor_names` | `RAW_ERR InvalidMetadata("tensor_names must be an array")` |
| Campo de topo **desconhecido** (`extra`) | `RAW_ERR InvalidMetadata("unknown top-level metadata property")` |
| `user` **não-objeto** | `RAW_ERR InvalidMetadata("model, producer, and user metadata must be objects")` |
| `metadata_version` errado (2) | `RAW_ERR InvalidMetadata("metadata_version must be 1")` |
| Writer com campo de topo de proveniência desconhecido | `InvalidMetadata("custom writer metadata may contain only model, producer, and user")` |

**Prova de não-interferência binária (extensão de metadata):**

```text
PAYLOAD_IDENTICAL=true baseline=[11, 22, 33, 44] roles=[11, 22, 33, 44]
```

ou seja, inserir `user.tensor_roles` **não** altera os bytes do payload do tensor.

### 3.3 Conclusão da seção

- Comportamento do leitor antigo **preservado** para os cinco casos exigidos (sem extensão,
  com extensão em `user`, metadata inválida, campos desconhecidos, metadata incompleta).
- O leitor antigo **não interpreta incorretamente** os campos novos: ele os ignora
  integralmente e o container permanece íntegro (`verify_all=true`).
- **Ressalva:** isso demonstra que a *forma proposta* de extensão é benigna e
  forward-compatible, mas **não** valida uma implementação 4.7 que não existe. A validação
  "antigo × novo" (dois leitores distintos) permanece impossível.

---

## 4. Paridade Rust/Python

**Status do requisito específico da 4.7: BLOCKED.** `tools/validate_tensor_roles.py` e o método
`Metadata::tensor_roles()` não existem; não há dois validadores de `tensor_roles` para comparar.

### 4.1 Paridade existente (infraestrutura real, verificada)

A paridade Rust/Python do projeto é exercida por **tabelas de casos compartilhadas** consumidas
por implementações independentes (sem compartilhar código):

| Fixture | Casos | Rust | Python |
|---|---|---|---|
| `tests/fixtures/identity_alias_cases.json` | 19 | `crates/hpsi-ops/tests/identity_alias_parity.rs` (5 testes) | `tests/test_identity_alias_parity.py` |
| `tests/fixtures/embedding_layout_cases.json` | 34 | `crates/hpsi-ops/tests/embedding_layout_parity.rs` (3 testes) | `tests/test_embedding_layout_parity.py` |

Os 53 casos cobrem justamente as categorias pedidas na seção 4: **papéis válidos e
duplicados** (`role_missing_from_tensor_role`, `unknown_role_token_in_evidence`,
`role_outside_the_vocabulary`), **aliases** (`evidence_alias_not_declared`,
`duplicate_evidence_alias`, `shared_alias_across_identities`), **identidade lógica**
(`tied_both_roles_with_pairing`, `untied_equal_values_stay_two_entries`), **`index_axis`**
(`embedding_without_index_axis`, `axis_one_unsupported`, `axis_value_unsupported`,
`axis_for_non_indexed_role`), **campos ausentes** (`table_without_axis`,
`role_without_orientation`), **contradições/ambiguidades**
(`logical_shape_conflicts_axis`, `role_orientation_mismatch`,
`manifest_conv1d_role_with_linear_layout`) e entradas de **legado**
(`legacy_pre_contract_entry`, `legacy_entry_without_new_keys`).

Resultado: as suítes Rust (`identity_alias_parity` 5/5 e `embedding_layout_parity` 3/3) e as
suítes Python correspondentes passam (embutidas em 205 pytest / 109 unittest), com as mesmas
entradas e mesmas classificações de erro.

### 4.2 Paridade de auditores independentes (Rust × Python)

Executados os dois auditores sobre os mesmos containers, com `--compare-rust`:

| Container | Rust `findings` | Python `findings` | `cross-check vs Rust` |
|---|---|---|---|
| `gpt2-tied.hpsi` | 0 | 0 | **0 discrepancies** |
| `gpt2-untied.hpsi` | 0 | 0 | **0 discrepancies** |

- Simetria de statuses: Rust `{"architecturally_confirmed":5,"not_a_matrix":10,"not_a_projection":1}` ×
  Python `{"architecture_confirmed":5,"not_a_matrix":10,"not_a_projection":1}` (tied);
  zero violações de layout (`layout violation codes: {}`).
- `normalized distortion` (Python) `0.642489333010584` ≡ `aggregate relative L2` (Rust)
  `0.6424893330105843`.

> Evidências: `phase48/50-rust-audit-{tied,untied}.{txt,json,md}`,
> `phase48/51-python-audit-{tied,untied}.{txt,json,md}`.

### 4.3 Conclusão da seção

A infraestrutura de paridade Rust/Python do projeto está verde e é comprovável (53 casos
compartilhados + 0 discrepâncias entre auditores). **Entretanto**, a paridade específica dos
validadores de `tensor_roles` de metadata **não pôde ser executada** por ausência do código da
Fase 4.7.

---

## 5. Integridade e E2E

Revalidado sobre os artefatos da cadeia 4.5 (mesmos fingerprints que o relatório 4.5):

```text
sha256(.tmp-phase4/phase45-e2e/gpt2-tied.hpsi)   = 56b71fe25fc6b295...d5ca37
sha256(.tmp-phase4/phase45-e2e/gpt2-untied.hpsi) = a484274d79ead831...f9c58fc
```

| Requisito | tied | untied |
|---|---|---|
| GPT-2 (fixture) | sim | sim |
| Embedding **compartilhado com projeção** (wte ↔ lm_head, mesmo tensor lógico) | **sim** (`roles_declared=6`, `indexed_tables=1`, `architecture_aliases=[lm_head.weight, transformer.wte.weight]`) | — |
| Embedding **independente** | — | **sim** (`roles_declared=7`, `indexed_tables=2`, `lm_head.weight` separado) |
| CRC32C (`verify` CLI) | `OK: verified 22 CRC32C records` (exit 0) | `OK: verified 23 CRC32C records` (exit 0) |
| CRC32C (auditor Rust) | 22 records | 23 records |
| CRC32C (auditor Python) | 22 records | 23 records |
| RAW byte-identical | `true` (Rust) / `True` (Python) | `true` / `True` |
| Reconstrução somente com o container | VQ decode via `HpsiVqExecutor` (caminho de produção), relL2 `0.642489…` | idem |
| Inspeção pelo CLI | `hpsi inspect` exit 0 (21 tensores, 21 blocos) | exit 0 (22 tensores) |
| Papéis confirmados por arquitetura | `roles_confirmed=6` | `roles_confirmed=7` |

**Prova de que a extensão não altera os dados binários dos tensores:** ver §3.2
(`PAYLOAD_IDENTICAL=true`) — inserir `user.tensor_roles` produz container válido, com payload
inalterado e CRC verificado. Como não há implementação 4.7 no produto, esta é a evidência
disponível da propriedade "a extensão de metadata não toca o payload".

> Comandos:
> ```
> hpsi verify  .tmp-phase4/phase45-e2e/gpt2-{tied,untied}.hpsi --architecture .tmp-phase4/phase45-e2e/architecture-{tied,untied}.json
> hpsi inspect .tmp-phase4/phase45-e2e/gpt2-{tied,untied}.hpsi --architecture .tmp-phase4/phase45-e2e/architecture-{tied,untied}.json
> cargo run --quiet -p hpsi-ops --example audit_reconstruction -- --source ... --hpsi ... --architecture ... --out ... --md ... --label {tied,untied}
> .venv-capture/Scripts/python.exe tools/audit_hpsi_container.py --source ... --hpsi ... --architecture ... --out ... --md ... --label {tied,untied} --compare-rust ...
> ```
> Evidências: `phase48/40-*`, `phase48/41-*`, `phase48/50-*`, `phase48/51-*`.

---

## 6. Regressão

| Suíte | Comando | Exit | Resultado |
|---|---|---|---|
| Rust (workspace) | `cargo test --workspace --all-targets --no-fail-fast` | **0** | 278 passed / 0 failed |
| Python (pytest) | `python -m pytest tests -q` | **0** | **205 passed** |
| Python (unittest) | `python -m unittest discover -s tests -p "test_*.py"` | **0** | **Ran 109 tests — OK** |
| Python (compileall) | `python -m compileall -q tools tests` | **0** | sem saída (compilou) |

**Diferenciação de falhas:**
- **Falhas novas:** nenhuma.
- **Falhas preexistentes:** nenhuma observada (as suítes batem com os totais do relatório 4.5:
  274→278 Rust por testes adicionados em fases anteriores; 205 pytest; 109 unittest).
- **Testes bloqueados:** os gates relativos à Fase 4.7 (`tools/validate_tensor_roles.py`,
  `tests/test_tensor_roles.py`) **não existem**, logo não foram coletados nem executados.

> Evidências: `phase48/22-cargo-test.txt`, `phase48/60-pytest.txt`, `phase48/61-unittest.txt`,
> `phase48/62-compileall.txt`.

---

## 7. Proteção

Cumprido integralmente:

- **Não** executei `git reset`, `git clean`, staging, `commit`, `push`, `merge` ou deploy.
- **Não** apaguei, substituí ou reorganizei arquivos existentes.
- Relatórios 4.2–4.5, fixtures, logs e alterações locais preservados (fingerprints conferidos no
  início e no fim).
- `crates/hpsi-format/` permanece **sem diff** em relação ao HEAD (o formato v0.1 não foi tocado).
- O único artefato novo de código é o probe **descartável** em `.tmp-phase4/phase48/probe/`
  (fora da árvore de produto); seu diretório `target/` foi removido ao final.

---

## 8. Estado final do Git

```text
HEAD ............... 68843a93b8cdb51d3d5c905d3d841bfa7d88e34b   (inalterado)
branch ............. feat/hpsi-core-container
índice ............. vazio
diff tracked ....... 15 arquivos (+3249 / −161)   [idêntico ao início]
hpsi-format ........ sem diff (pristino)
não rastreados ..... .tmp-phase4/, .tmp-gpt2-*, Cargo.lock, crates/apps/tools novos (inalterados)
```

Nenhum arquivo novo aparece em `git status` fora de `.tmp-phase4/phase48/` (evidência). Os
arquivos de produto continuam exatamente como estavam.

---

## 9. Veredito

| Requisito Fase 4.8 | Veredito |
|---|---|
| 1. Inspeção inicial (HEAD, índice, status, fingerprints) | **PASS** |
| 2. Gates Rust (fmt/clippy/test) | **PASS** (Cargo encontrado via rustup) |
| 3. Compatibilidade com leitores antigos para `tensor_roles` | **BLOCKED** — artefato 4.7 ausente; forward-compat genérica **PASS** (§3) |
| 4. Paridade Rust/Python dos validadores de `tensor_roles` | **BLOCKED** — validadores ausentes; paridade existente (53 casos) **PASS** (§4) |
| 5. Integridade e E2E (tied/untied, CRC32C, RAW, reconstrução, CLI) | **PASS** |
| 6. Regressão (pytest/unittest/compileall/Rust) | **PASS**, sem falhas novas |
| 7. Proteção (sem reset/clean/staging/commit/push/merge/deploy) | **PASS** |
| 8. Entregável `.tmp-phase4/RELATORIO-FASE-4.8.md` | **PASS** |

**Classificação global: NÃO HOMOLOGADO / BLOCKED.**

A base existente (Fases 1–4.5) está verde em todos os gates executáveis e a propriedade
"extensão de metadata não altera o payload" é demonstrável. Porém, **a premissa da Fase 4.8 é
falsa**: a implementação da Fase 4.7 (extensão `tensor_roles` em `crates/hpsi-format`,
`validate_tensor_roles.py`, `test_tensor_roles.py` e `RELATORIO-FASE-4.7.md`) **não está
presente neste repositório nem em nenhum commit/stash/worktree/branch**. Sem o artefato, os
itens 3 e 4 do escopo não têm objeto e permanecem explicitamente **BLOCKED**.

**Não há homologação de produção.** Não declaro a extensão `tensor_roles` validada: ela não
existe no código. Para prosseguir, é necessário primeiro (re)implementar a Fase 4.7 no working
tree e reexecutar esta 4.8. Nenhuma alteração de produto foi feita nesta fase.

---

### Anexos (evidências em `.tmp-phase4/phase48/`)

`00-initial-state.txt` · `20-cargo-fmt.txt` · `21-cargo-clippy.txt` · `22-cargo-test.txt` ·
`30-forward-compat.txt` · `40-verify-{tied,untied}.txt` · `41-inspect-{tied,untied}.txt` ·
`50-rust-audit-{tied,untied}.{txt,json,md}` · `51-python-audit-{tied,untied}.{txt,json,md}` ·
`60-pytest.txt` · `61-unittest.txt` · `62-compileall.txt` · `90-final-state.txt` ·
`probe/` (código-fonte reproduzível do teste de forward-compatibility).
