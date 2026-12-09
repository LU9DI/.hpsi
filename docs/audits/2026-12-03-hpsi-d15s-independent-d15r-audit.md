# D-15S — Auditoria independente da reconciliação D-15R

- **Data:** 2026-12-03 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Objeto auditado:** `docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation-revision-01.md`
- **SHA-256 declarado sob auditoria:** `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127`
- **SHA-256 medido nesta auditoria:** `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` — **confere**
- **Status:** `PASS_WITH_RESTRICTIONS`
- **Escopo:** auditoria somente leitura. Execuções apenas em diretório temporário exclusivo. Nenhum arquivo de código, fixture, contrato, teste ou workflow foi alterado. Nenhum commit, nenhuma operação remota. Relatórios anteriores não foram modificados.

### Classes de evidência

| Classe | Significado |
|---|---|
| `[E-D15R]` | evidência **original** registrada pela D-15R, confirmada nesta auditoria quanto a existência, tamanho e SHA-256 |
| `[E-D15S]` | evidência **reproduzida** nesta auditoria, com os artefatos e hashes desta sessão |
| `[C]` | inspeção estática de código-fonte ou documento |
| `[X]` | divergência documental confirmada contra o arquivo real |
| `[R]` | risco remanescente |

## 1. Gate inicial

| Verificação | Resultado |
|---|---|
| `git rev-parse --abbrev-ref HEAD` | `feat/hpsi-v0.2-p0-4-smollm2-t0` — igual à esperada |
| `git rev-parse HEAD` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` — igual à esperada |
| `git diff --cached --name-status` | vazio |
| `git diff --name-status` | vazio (nenhuma modificação rastreada) |
| `git status --porcelain` | 80 entradas, **todas** `??` (untracked) |
| Relatório D-15R revision-01 | existe, 22073 bytes, 309 linhas, SHA-256 `3f58af1d...d127` |
| Predecessor `2026-12-02-hpsi-d15r-self-alias-reconciliation.md` | existe, 15689 bytes, 187 linhas, SHA-256 `71d23e42...c7fe` |

Nenhum arquivo do repositório foi escrito na abertura desta auditoria. [E-D15S]

## 2. Verificação documental da D-15R

A D-15R foi lida integralmente (309 linhas, quatro leituras sequenciais encadeadas).

### 2.1 Hashes declarados versus arquivos existentes

| Artefato | D-15R declara | Medido agora | Veredito |
|---|---|---|---|
| D-15R revision-01 | (auto-hash não embutido, por desenho) | 22073 / `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` | confere com o SHA-256 sob auditoria |
| D-15O | 17461 / 322 linhas / `df8908ce...febf` | 17461 / 322 / `df8908ce6b5996e1de63bb0a88c2d06e7e390dfca8aeda671b9e6c13a12ffebf` | **confere** |
| D-15NR | 9578 / 221 linhas / `12aeab7d...38ad` | 9578 / 221 / `12aeab7d67cbfb8db476f5149eff8466e56fa593a595e6704cd907ee711938ad` | **confere** |
| D-15P | 31997 / 545 / `69af2a96...6f6df` | 31997 / 545 / `69af2a96dc9bdc4b7cf583d4b02deda774c20f2e88e3fe104fe400b98316f6df` | **confere** |
| D-15Q | 28002 / 427 / `19fe7a0b...96a2` | 28002 / 427 / `19fe7a0b96e96f7413e70aece09fb990c67064ccc5fdfffbb1d8f74917ac96a2` | **confere** |
| `tests/fixtures/identity_alias_cases.json` | 15571 / 520 / `2abe3823...e727` | 15571 / 520 / `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` | **confere** |
| `seed_v1_legacy.json` | 432 / `a9c6858d...797a` | 432 / `a9c6858d2765000b438a785ee6023412eab4c8a2b57bd247f477fb469029796a` | **confere** |
| `seed_manifest_valid.json` | 147 / `e004b338...3953` | 147 / `e004b3382597d41127e1b74aaf2ac373576f2dbaf20641e2eadfce92c6ec3953` | **confere** |

Todos os hashes e tamanhos declarados pela D-15R para arquivos do repositório conferem. [E-D15S]

### 2.2 Distinção entre execução, inspeção e inferência

A D-15R define cinco classes (`[E]`, `[C]`, `[I]`, `[U]`, `[X]`) e as aplica de forma consistente. Pontos verificados:

- A ausência de checagem cross-entry nome×alias é marcada como `[C]` (inspeção) e só é promovida a `[E]` onde houve execução real do caso O2. A separação está correta. [C]
- O item 6 da seção 8 declara explicitamente que v2/v3 permanecem `[C]` e não são promovidos. Confirmado: a D-15R não executou v2 nem v3, e nenhuma afirmação sobre esses dialetos é apresentada como executada. [C]
- A linha "Com candidato derivado = 12" está marcada `[E]+[I]`, reconhecendo que parte da classificação é inferida. Adequado. [C]

Uma imprecisão de classe foi encontrada (seção 7.3, achado A-3): a seção 2 marca como `[E]` a afirmação sobre a ausência do texto "15 documentos / 4 explícitos / 12 derivados / 5 aceitos" nos arquivos atuais — a verificação é de leitura, não de execução. Não altera conclusão.

### 2.3 Descrição de `load()`

A D-15R descreve `ArchitectureOracle.load()` como "fluxo público de carregamento (decodifica o arquivo e delega a `load_document`)", explicitamente **não** como segunda implementação independente, e usa essa formulação para limitar a força da confirmação.

Verificado no código: `tools/audit_hpsi_container.py:528-534` — `load()` faz `read_text`, `json.loads` e `return cls.load_document(root, file_path)`. A descrição é correta. [C]

### 2.4 Coerência entre tabela, contagens e veredito

A tabela da seção 6 (21 linhas), o resumo da seção 6, a tabela de contagens da seção 7 e o veredito da seção 10 são mutuamente coerentes, exceto nos pontos registrados na seção 7 deste relatório. As divergências encontradas são de **precisão e rastreabilidade**, não de resultado.

## 3. Auditoria dos resultados O2

### 3.1 Disponibilidade dos artefatos originais

Os artefatos temporários da D-15R **existem** em `C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2`. Estado: `REPRODUCIBLE`. Inventário conferido: 21 inputs de caso, 3 inputs O2/O1/alias-alias, 6 logs, 3 scripts e o crate probe. Tamanhos e SHA-256:

| Artefato | Bytes | Linhas | SHA-256 | Confere com D-15R |
|---|---:|---:|---|---|
| `o2_pure.json` | 313 | — | `8a17acc5712b5ad3496b5ad2abbad3cbb0553e06044cac68d1bcef0052e7eaae` | sim |
| `o1_pure.json` | 313 | — | `5666656c435702093ff70a7e8b94344ae7606cd0aeda9b5db1a4f07d1cba6eb8` | sim |
| `alias_alias.json` | 342 | — | `1fd82ebd64334a77056bad5a7e8bf9a9c8243f6e1d3f53f2a2f94c00eee0516d` | sim |
| `rust-o2.stdout.log` | 404 | 6 | `1cdac9289f0b7f13d87dc060e1b51f6a29984066e196969472c44ddd4eb16c47` | sim |
| `python-o2.stdout.log` | 494 | 7 | `8ebe2a1355ea0b99690a002ca2b816ed30927e4edcfe4d6e7e070862f033356d` | sim |
| `evidence.log` | 1756 | 45 | `38da21f6651fb3cd668a164858f39dcd36b45b45de4b7282836bc8d7e1a4eb4f` | sim |
| `rust-build.log` | 1766 | 17 | `4b0c1a3bdf2fab57d7e485238c055c8b75a72cccff22838931694a8df8b537b1` | sim |
| `reconciliation.json` | 16764 | 472 | `a6381578337e45a888882d8abb8fce6eb2c957cb0b00ac9b75d4af07d44ef8c8` | sim |
| `reconciliation.log` | 4176 | 25 | `a8d0fe8b482760b360127cd44a13b3d1bc0869afbb65439ac5bc2f5a6a9f4f9a` | sim |
| `run_o2_python.py` | 912 | 27 | `c3c8ddd3bd0d16a532f68873fef2a79f2f4d06b478d40ea6f4c49164734ff060` | não declarado pela D-15R |
| `run_o2_python_load.py` | 529 | 18 | `18d54c342346719f549893fc03fde97bc7aa578027880b70f206eeb42ad835df` | sim |
| `reconcile21.py` | 5444 | 132 | `d50c985c2224d12e0c219e38517b9194752b0dd24d8edf8bb86efe8cdbc9ab6b` | sim |

### 3.2 Reprodução executada

Diretório exclusivo desta auditoria: `C:\Users\lucas\AppData\Local\Temp\hpsi-d15s-audit`. Os artefatos originais não foram modificados; o probe Rust já compilado (`target\debug\d15r-o2-probe.exe`, 25177731 bytes, mtime 2026-12-03 10:41:05) foi reutilizado sem recompilar, o que mantém o binário idêntico ao da D-15R.

| Caso | Rust `from_json` | Python `load_document` | Python `load` | Exit codes | stderr |
|---|---|---|---|---|---|
| O2 puro | ACCEPTED | ACCEPTED | ACCEPTED | 0 / 0 / 0 | vazio (0 bytes) |
| O1 puro | ACCEPTED | ACCEPTED | ACCEPTED | 0 / 0 / 0 | vazio |
| Alias-alias | REJECTED | REJECTED | REJECTED | 3 / 3 / 3 | vazio |

Logs de reprodução (UTF-8, gerados nesta sessão): `repro_rust_o2_pure.json.log` (195 bytes), `repro_pyld_o2_pure.json.log` (239 bytes), além das variantes O1 e alias-alias.

Saída Rust em O2 puro: `O2_STATUS=ACCEPTED`, `O2_ENTRY_NAMES=other.weight,dense.weight`, `O2_ENTRY=other.weight=["dense.weight"]`, `O2_ENTRY=dense.weight=[]`.
Saída Python `load_document`: idêntica em conteúdo, com `O2_TENSORS_ORDER=other.weight,dense.weight` e `O2_ENTRY=other.weight=['dense.weight']`.

Mensagem alias-alias reproduzida: Rust `b.weight: alias "shared.weight" is declared twice, by "b.weight" and "a.weight"; one name belongs to one parameter`; Python `b.weight: alias 'shared.weight' is declared twice, by 'b.weight' and 'a.weight'; one name belongs to one parameter`. Idêntica à D-15R, variação apenas de aspas. [E-D15S]

### 3.3 Diferença de bytes entre original e reprodução: causa explicada

A comparação byte a byte falha, mas a causa foi determinada: os logs originais da D-15R foram gravados em **UTF-16LE com BOM** (`FF FE`, separador `\r\n`), enquanto a reprodução direta de stdout grava UTF-8/`\n`.

Teste aplicado: decodificar os originais como UTF-16 e as reproduções como UTF-8, normalizar quebras de linha e comparar. Resultado:

- `rust-o2.stdout.log` normalizado **= igual** à reprodução (`normalized_equal=True`, 13 linhas);
- `python-o2.stdout.log` normalizado **= igual** à reprodução (`normalized_equal=True`, 15 linhas).

Portanto a diferença é integralmente de codificação, não de conteúdo. Os SHA-256 originais permanecem válidos como hashes dos arquivos preservados. [E-D15S]

### 3.4 Entradas e logs originais: confirmados

`o2_pure.json` é o input idêntico usado nos três runners, como a D-15R afirma. As três execuções originais (Rust, Python `load`, Python `load_document`) e os controles O1/alias-alias foram confirmados por reprodução, por conteúdo normalizado e por exit codes.

Integridade do código exercitado (inspeção estática): `orientation.rs:1169-1173` recusa nome repetido; `orientation.rs:1174-1187` compara alias apenas com aliases de outras entradas; `audit_hpsi_container.py:575-576` recusa nome repetido; `audit_hpsi_container.py:689-698` compara alias apenas com aliases de outras entradas. A ausência de checagem cross-entry é real nos dois dialetos v1. [C]

## 4. Auditoria dos 21 manifestos

Reexecutados individualmente em `%TEMP%\hpsi-d15s-audit`, a partir da fixture versionada e dos dois arquivos standalone do repositório, com três runners por caso (Rust `from_json`, Python `load_document`, Python `load`).

`ROWS=21`, `TRIPLE_AGREE=21`, `STDERR_NONEMPTY=0`. Os SHAs dos inputs gerados nesta auditoria coincidem com os 21 SHAs da seção 6.1 da D-15R (`sha_same=True` em todas as 21 linhas). [E-D15S]

| # | ID | Entradas | Expectativa (`expect`) | Rust | Python | Acordo | Resultado da auditoria |
|---:|---|---:|---|---|---|---|---|
| 1 | `tied_both_roles_with_pairing` | 1 | `null` → aceita | ACCEPTED | ACCEPTED | AGREE | confirmado |
| 2 | `positional_table_without_orientation` | 1 | `null` → aceita | ACCEPTED | ACCEPTED | AGREE | confirmado |
| 3 | `untied_equal_values_stay_two_entries` | 2 | `null` → aceita | ACCEPTED | ACCEPTED | AGREE | confirmado |
| 4 | `conv1d_pairing` | 1 | `null` → aceita | ACCEPTED | ACCEPTED | AGREE | confirmado |
| 5 | `pairing_fills_in_missing_aliases` | 1 | `null` → aceita | ACCEPTED | ACCEPTED | AGREE | confirmado |
| 6 | `legacy_entry_without_new_keys` | 2 | `null` → aceita | ACCEPTED | ACCEPTED | AGREE | confirmado |
| 7 | `role_missing_from_tensor_role` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 8 | `declared_role_without_evidence` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 9 | `evidence_alias_not_declared` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 10 | `duplicate_evidence_alias` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 11 | `shared_alias_across_identities` | 2 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado — ver 4.4 |
| 12 | `embedding_without_index_axis` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 13 | `evidence_axis_disagrees_with_entry` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 14 | `linear_role_with_conv1d_layout` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 15 | `projection_row_claims_an_axis` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 16 | `blank_alias_in_evidence` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 17 | `evidence_row_without_a_role` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 18 | `unknown_role_token_in_evidence` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 19 | `axis_one_table_pairing` | 1 | fragmento de erro | REJECTED | REJECTED | AGREE | confirmado |
| 20 | `seed_v1_legacy` (standalone) | 2 | — | ACCEPTED | ACCEPTED | AGREE | confirmado |
| 21 | `seed_manifest_valid` (standalone) | 1 | — | ACCEPTED | ACCEPTED | AGREE | confirmado |

19/19 expectativas satisfeitas e 2/2 standalone aceitos: **confirmado por identificador**, não por soma. [E-D15S]

### 4.1 Semântica de `expect` — correção da descrição da D-15R

A fixture usa `expect: null` para aceitação e `expect: <string>` para **fragmento de mensagem** esperado na recusa. As duas suítes de paridade conferem assim: `crates/hpsi-ops/tests/identity_alias_parity.rs:40` conta `expect.is_null()` como aceitos; `tests/test_identity_alias_parity.py:96-100` trata `expect is None` como aceitação e usa `assertIn(row["expect"], reason or "")` para recusas.

Achado A-1 (menor): a D-15R rotula a coluna como "Expectativa da fixture: aceita / rejeita". A rotulagem é operacionalmente válida, mas `expect` é um fragmento textual de erro, não um booleano de aceitação. Registrado para precisão futura; sem impacto nos resultados. [X-menor]

### 4.2 Contagens por identificador

Recalculadas por entrada, independentemente da D-15R:

| Grandeza | Valor medido | Base |
|---|---:|---|
| Embutidos na fixture | 19 | parse direto |
| Standalone | 2 | bytes do repositório |
| Total | 21 | — |
| Aceitos (`expect == null`) | 6 (casos 1-6) | parse direto |
| Rejeitados (`expect` string) | 13 (casos 7-19) | parse direto |
| Com `aliases` explícito contendo o próprio `name` (S-E) | **4** | `tied`, `untied`, `evidence_alias_not_declared`, `shared` |
| Com `role_evidence` derivando self-alias (S-D) | **12** | ver 4.3 |
| Sobreposição S-E ∩ S-D | **1** | `shared_alias_across_identities` |
| Self-alias distintos (S-E ∪ S-D) | **15** | 4 + 12 − 1 |
| Aceitos self-alias-like | **5** | `tied`, `untied`, `positional`, `conv1d`, `pairing` |
| Cross-entry literal | **1** | `shared` |
| O1 puro / O2 puro na fixture | **0 / 0** | flags por par de entradas |

**4 + 12 − 1 = 15**: confirmado por identificador. [E-D15S]

### 4.3 Doze derivados — verificação linha a linha

Entradas com pelo menos uma linha `role_evidence` cujo `alias` é igual ao próprio `name` (S-D), por caso, calculadas diretamente sobre os manifestos:

| # | Caso | S-E (explícito) | S-D (derivado) |
|---:|---|---|---|
| 1 | `tied_both_roles_with_pairing` | sim | sim |
| 2 | `positional_table_without_orientation` | não | sim |
| 3 | `untied_equal_values_stay_two_entries` | sim | sim |
| 4 | `conv1d_pairing` | não | sim |
| 5 | `pairing_fills_in_missing_aliases` | não | sim |
| 6 | `legacy_entry_without_new_keys` | não | não |
| 7 | `role_missing_from_tensor_role` | não | sim |
| 8 | `declared_role_without_evidence` | não | não |
| 9 | `evidence_alias_not_declared` | sim | não |
| 10 | `duplicate_evidence_alias` | não | sim |
| 11 | `shared_alias_across_identities` | sim | sim |
| 12 | `embedding_without_index_axis` | não | sim |
| 13 | `evidence_axis_disagrees_with_entry` | não | sim |
| 14 | `linear_role_with_conv1d_layout` | não | sim |
| 15 | `projection_row_claims_an_axis` | não | sim |
| 16 | `blank_alias_in_evidence` | não | não |
| 17 | `evidence_row_without_a_role` | não | sim |
| 18 | `unknown_role_token_in_evidence` | não | não |
| 19 | `axis_one_table_pairing` | não | sim |

S-E = 4 (`tied`, `untied`, `evidence_alias_not_declared`, `shared`); S-D = 12; sobreposição apenas `shared`. A contagem 12 da D-15R está correta. [E-D15S]

### 4.4 Caso `shared` — classificação

`shared_alias_across_identities` tem duas entradas. `cross_literal = 1` (um `name` de uma entrada aparece nos `aliases` de outra, direção nome→alias-de-outra) e `alias_alias = 0` por compartilhamento literal entre listas de `aliases`.

A D-15R afirma na tabela (linha 211) `Cross = 1` e `Alias-alias = 1`; a tabela de contagens (linha 267) diz "mascarado como alias-alias"; o `reconciliation.json`/`reconciliation.log` da própria D-15R registram `1|0` (cross=1, alias-alias=0). O relatório é, portanto, **internamente inconsistente** nesse par de colunas.

Chamada correta segundo o cômputo reproduzido: o caso tem colisão **cross-entry** (nome×alias) que é **mascarada** pela checagem de rejeição existente — e essa checagem é acionada por outro par de entradas do mesmo manifesto, não por alias-alias puro. A descrição textual da D-15R ("mascarado como alias-alias") e o valor numérico `Alias-alias = 1` não se sustentam simultaneamente.

Achado A-2 (material para rastreabilidade, sem impacto no resultado): a célula `Alias-alias` da linha 11 deveria ser `0` e o rótulo "mascarado como alias-alias" deve ser lido como "mascarado pela checagem de alias, em outro par de entradas". O resultado operacional (REJECTED nas duas linguagens, 0 casos O2 puros, 1 caso cross-entry literal) permanece correto. [X]

### 4.5 Cinco aceitos self-alias-like

Os cinco casos aceitos com self-alias são `tied_both_roles_with_pairing` e `untied_equal_values_stay_two_entries` (explícitos) e `positional_table_without_orientation`, `conv1d_pairing` e `pairing_fills_in_missing_aliases` (derivados). Confirmado por identificador: 2 + 3 = 5. [E-D15S]

## 5. Divergências documentais D-15O / D-15NR

### 5.1 Hashes citados pelo predecessor

| Artefato | Predecessor cita | Arquivo real | Veredito |
|---|---|---|---|
| D-15O | `89e88cf3f05f95a8b7e6e33e1d6c11c60d65a595e6704cd907ee711938ad`, 13359 bytes | `df8908ce6b5996e1de63bb0a88c2d06e7e390dfca8aeda671b9e6c13a12ffebf`, 17461 bytes | **divergente** |
| D-15NR | `917731d06e5b00de6c3dca5d8f69baea40b2830ebf5e4f7732291aa8cf006f7d`, 9578 bytes | `12aeab7d67cbfb8db476f5149eff8466e56fa593a595e6704cd907ee711938ad`, 9578 bytes | **divergente** (tamanho igual, hash diferente) |
| D-15M | `cfcdcc59ae67ecca28090d091895d9e96c70213bcb44088815c0c60f1f3b1d88`, 24129 bytes | `cfcdcc59ae67ecca28090d091895d9e96c70213bcb44088815c0c60f1f3b1d88`, 24129 bytes | confere |
| D-15P | `69af2a96...6f6df`, 31997 | confere | confere |
| D-15Q | `19fe7a0b...96a2`, 28002 | confere | confere |

Confirmado: as duas divergências apontadas pela D-15R são reais. O caso D-15NR é o mais instrutivo — mesmo tamanho (9578), hash diferente —, indicando edição de conteúdo com preservação de comprimento, não truncamento. [E-D15S]

### 5.2 Citações textuais do predecessor que não existem nos arquivos

Varredura com regex limitada sobre o conteúdo atual:

| Expressão | D-15O | D-15P | D-15Q |
|---|---|---|---|
| `15 documentos` | ausente | ausente | ausente |
| `12 derivados` | ausente | ausente | ausente |
| `5 aceitos` | ausente | ausente | **presente** |

O predecessor cita "D-15O linha 85 (verificado)" e "D-15P linha 102 (verificado)" com frases completas sobre "15 documentos v1 locais". Essas frases **não existem** nesses arquivos. Na linha real 85 de D-15O há texto sobre contagem de entradas `git status`; na linha real 102 de D-15P há a linha da decisão D5. As citações são, portanto, `[X]`. [E-D15S]

Também confirmado que a palavra `reconciler`, central na narrativa do predecessor sobre "5 aceitos pelo reconciler v1", só aparece no próprio predecessor — não em D-15O, D-15P, D-15Q nem D-15NR. O conceito de reconciler parece introduzido pelo predecessor, não herdado dos documentos que ele cita. [X]

A D-15R revision-01 chegou à mesma conclusão por caminho independente e corretamente não reutilizou essas contagens. Nenhum documento anterior foi alterado e nenhum hash retroativo foi corrigido. [E-D15S]

### 5.3 Citações da D-15R que conferem

- `D-15Q:252-256` (matriz R-2) e `D-15Q:337-338`: presentes e compatíveis com o uso feito. [C]
- `D-15Q:254` registra O2 como `[CONFIRMED][C]` com execução `[UNVERIFIED]` — exatamente a lacuna que a D-15R fechou. [C]
- `D-15NR:98-140` (R-2 aberto, ausência de checagem cross-entry, distinção alias-alias): confere com o texto e com o código. [C]
- `D-15O:274-277` (R-2 aberto; self-alias diverge entre dialetos): confere. [C]

### 5.4 Ressalva sobre o gate de teste citado pela D-15R

A D-15R afirma `8 passed` em 17,82 s para `tests/test_identity_alias_parity.py`. Executado nesta auditoria: **8 passed em 25,33s**, exit 0. O número de testes confere; o tempo é variável de ambiente e não é evidência estável. [E-D15S]

Ressalva de precisão (A-4, menor): a D-15R diz que o gate é "evidência de paridade O1 nos 19 casos da fixture". Na verdade, os 19 casos do teste Python rodam via `load()` contra a suíte Python, e o teste Rust equivalente (`identity_alias_parity`, 5 testes, `test result: ok`) consome a mesma fixture por `from_json`. A paridade é entre as duas suítes sobre a mesma tabela, não uma execução O1 ocorrida dentro da fixture — os casos aceitos da fixture não são O1 em sentido estrito (nenhum tem nome canônico de outra entrada nos aliases). A ressalva da D-15R na mesma frase ("não prova O2") está correta e é a mais importante. [X-menor]

O teste Rust foi executado nesta auditoria e passou: `test result: ok. 5 passed; 0 failed`. [E-D15S]

## 6. Evidência original × reproduzida × não reproduzível

### 6.1 Evidência original confirmada

- Todos os 21 inputs de caso, os 3 inputs O2/O1/alias-alias, os 6 logs e os 3 scripts da D-15R existem com os tamanhos e SHA-256 declarados. [E-D15S]
- Hashes e tamanhos dos documentos do repositório citados pela D-15R conferem integralmente. [E-D15S]
- Os hashes incompatíveis apontados pela D-15R (D-15O, D-15NR, citações do predecessor) estão corretos. [E-D15S]

### 6.2 Evidência reproduzida nesta auditoria

- O2 puro em Rust (`ArchitectureFacts::from_json`): ACCEPTED, exit 0, stdout byte-a-byte igual após normalização de codificação. [E-D15S]
- O2 puro em Python (`ArchitectureOracle.load_document`): ACCEPTED, exit 0, idem. [E-D15S]
- O2 puro em Python (`ArchitectureOracle.load`): ACCEPTED, exit 0. [E-D15S]
- Controles O1 (aceito, 0/0/0) e alias-alias (recusado, 3/3/3) com mensagens equivalentes. [E-D15S]
- Os 21 manifestos: 21/21 triple-agree, 19/19 expectativas, 2/2 standalone, SHAs de input idênticos aos da D-15R. [E-D15S]
- Suítes de paridade: Python 8 passed; Rust 5 passed. [E-D15S]

### 6.3 Evidência não reproduzível

- **Nenhum item obrigatório caiu nesta classe.** Os temporários existiam, então não houve necessidade de declarar `NOT_REPRODUCIBLE`. [E-D15S]
- Itens parcialmente não reproduzíveis, declarados como tal e não fabricados:
  - O trecho de build Rust ("Finished `dev` profile ... 10m 05s") não foi reexecutado; o binário foi reutilizado sem recompilar para preservar fidelidade ao objeto auditado. Confirmado apenas que o binário existe e tem mtime coerente com a D-15R. [C]
  - O tempo `17,82 s` citado pela D-15R é irreprodutível por natureza (medição desta sessão: 25,33 s).
  - O byte-a-byte dos logs é irreprodutível sem reencodar: a diferença foi explicada (UTF-16LE com BOM) e o conteúdo normalizado é idêntico. [E-D15S]

## 7. Achados

| ID | Gravidade | Descrição | Efeito |
|---|---|---|---|
| A-1 | menor | Coluna "Expectativa da fixture" descrita como aceita/rejeita; `expect` é fragmento de mensagem. | Precisão descritiva; sem impacto numérico |
| A-2 | material para rastreabilidade | Caso 11 `shared`: tabela diz `Alias-alias = 1`, o próprio `reconciliation.json` diz `0`; rótulo "mascarado como alias-alias" é impreciso. | Resultado (REJECTED em ambas, 1 cross-entry, 0 O2 puros) permanece correto; a rastreabilidade linha-a-linha não fecha |
| A-3 | menor | Seção 2 marca `[E]` para uma verificação de leitura textual. | Classificação de evidência; sem impacto |
| A-4 | menor | "Paridade O1 nos 19 casos da fixture" superestima o escopo do gate de pytest. | A própria frase que a segue ("não prova O2") preserva a conclusão |

Achado de reforço (não é defeito): a D-15R foi conservadora ao declarar `load()` como não independente, ao não promover v2/v3 e ao manter R-2 aberto. Verificado que essas três ressalvas estão presentes no texto e corretas no código.

## 8. Riscos remanescentes

1. **Evidência O2 é temp-only.** Não existe fixture O2 pura no repositório. Se o diretório temporário for limpo, a reprodutibilidade cai para os logs preservados e o conteúdo normalizado. A criação de fixture persistente exige etapa própria com autorização. [R]
2. **A suíte de paridade persistente não cobre O2.** `8 passed` / `5 passed` continuam sendo evidência sobre a tabela existente, não sobre O2. [R]
3. **O probe Rust é um crate fora da árvore.** A D-15R declara isso corretamente; ainda assim, o O2 Rust depende de um artefato não versionado em `%TEMP%`. [R]
4. **A classificação "5 aceitos self-alias-like" depende de uma regra de derivação.** A derivação `role_evidence.alias == name` é reproduzível e foi confirmada, mas é uma leitura operacional, não uma decisão de contrato. [R]
5. **Inconsistência interna A-2.** Não impede a conclusão, mas quem citar a seção 6 da D-15R deve usar o número do `reconciliation.json` (`alias-alias = 0` para `shared`), não a célula da tabela. [R]
6. **v2/v3 não executados.** Permanecem `[C]`; a D-15R não os promove. Nenhuma conclusão desta auditoria sobre v2/v3 foi produzida. [R]
7. **O tempo de execução não é evidência.** Nenhuma conclusão depende de 3,21 s, 17,82 s ou 25,33 s. [R]

## 9. Conclusão sobre a sustentação do resultado

O resultado central da D-15R — **o parser v1 Rust e o parser v1 Python aceitam O2, em input idêntico, sem checagem cross-entry nome×alias** — está sustentado por evidência original preservada **e** por reprodução independente com exit codes, stdout e hashes desta sessão. Não é apenas evidência histórica.

Todas as contagens exigidas na auditoria fecharam por identificador: 4 explícitos, 12 derivados, 1 sobreposição, 15/19 com self-alias, 5 aceitos self-alias-like, 21/21 concordância, 19/19 expectativas, 2/2 standalone.

Os quatro achados são de precisão documental, não de resultado. O único material (A-2) afeta a rastreabilidade de uma célula de tabela, não o desfecho.

## 10. Alterações persistentes

| Ação | Caminho |
|---|---|
| CRIADO | `docs/audits/2026-12-03-hpsi-d15s-independent-d15r-audit.md` (este relatório) |

Nenhum outro arquivo do repositório foi criado, modificado ou removido. As execuções desta auditoria ficaram em `%TEMP%\hpsi-d15s-audit` e em `%TEMP%\hpsi-d15s-*.py`. Os artefatos originais em `%TEMP%\hpsi-d15r-o2` foram preservados sem alteração.

## 11. Veredito

**`PASS_WITH_RESTRICTIONS`**

Justificativa: os requisitos de evidência executada, reprodução independente, contagens por identificador e integridade Git foram **integralmente satisfeitos**. O veredito não é `INDEPENDENT_AUDIT_PASS` porque:

1. existe uma inconsistência interna confirmada (A-2) entre a tabela da seção 6 da D-15R e o `reconciliation.json` que ela mesma produziu;
2. três imprecisões menores de nomenclatura e de classificação de evidência (A-1, A-3, A-4) afetam a rastreabilidade fina.

Nenhuma dessas restrições é bloqueante (`BLOCKED_EVIDENCE` não se aplica), nenhuma exige reescrita do resultado e nenhuma altera o veredito `RECONCILED_WITHIN_SCOPE` da D-15R dentro do escopo declarado.

Correções recomendadas para a próxima revisão da D-15R (não executadas nesta etapa, por proibição de modificar relatórios):

- alinhar a célula `Alias-alias` do caso 11 ao valor `0` do `reconciliation.json` e reformular "mascarado como alias-alias";
- descrever `expect` como fragmento de mensagem esperada na recusa;
- reclassificar a verificação textual da seção 2 como inspeção, não execução;
- reescrever a frase sobre o gate de pytest para não sugerir cobertura O1.

## 12. Gate final

Executado após a escrita deste relatório e após a correção das contagens de linhas da tabela 3.1. Branch e HEAD foram reconfirmados, o índice permaneceu vazio, nenhuma modificação rastreada apareceu e os 80 untracked anteriores foram preservados; o único acréscimo persistente é este relatório.

**R-2 não é promovido e B3.6 não é autorizada por esta auditoria.** A decisão D1–D7 permanece do proprietário.

*Fim do relatório D-15S.*