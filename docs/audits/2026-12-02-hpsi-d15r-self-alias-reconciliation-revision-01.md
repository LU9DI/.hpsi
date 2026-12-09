# D-15R — Reconciliação de self-alias e validação O2 — revision-01

- **Data:** 2026-12-02 (America/Sao_Paulo)
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `RECONCILED_WITHIN_SCOPE`
- **Substitui para fins de evidência:** `docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation.md` (preservado, não modificado; SHA-256 `71d23e42d5e8bc062269e6e46a150dc2f91c1b05d4333b7f317b9481254bc7fe`, 15689 bytes)
- **Escopo:** auditoria somente leitura e execuções isoladas em diretório temporário. Nenhum arquivo de código, fixture, contrato, teste ou workflow foi alterado. Nenhum commit, nenhuma operação remota. `docs\.hpsi` não foi tocado.

### Classes de evidência

| Classe | Significado |
|---|---|
| `[E]` | executado nesta etapa, com comando, saída e exit code verificáveis |
| `[C]` | inspeção estática do código-fonte |
| `[I]` | inferência não executada |
| `[U]` | não verificado |
| `[X]` | inconsistente com o arquivo existente |

## 1. Gate de integridade — inicial × final

| Verificação | Inicial | Final |
|---|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Índice (`git diff --cached --name-status`) | vazio | vazio |
| Modificações rastreadas (`git diff --name-status`) | nenhuma | nenhuma |
| Snapshot untracked (caminhos) | 8988 caminhos, SHA-256 `5d136f9a7f13618e48fbe314a35d93f13968a5c16251af4dd3c6dcbb4f30f374` | preservado; nada removido |
| Entradas untracked (`git status --porcelain`, diretórios colapsados) | 79 | 80 (79 + este relatório) |
| Commits criados | nenhum | nenhum |
| Operações remotas | nenhuma | nenhuma |
| `docs\.hpsi` | fora de escopo, não tocado | fora de escopo, não tocado |

O gate final foi repetido após a escrita: branch, HEAD, índice e arquivos rastreados permanecem idênticos; o único caminho persistente novo é este relatório. [E]

## 2. Nota de integridade documental (por que esta revisão refaz a reconciliação)

O relatório predecessor registra para D-15O 13359 bytes e SHA-256 `89e88cf3...`, e para D-15NR SHA-256 `917731d0...`. Os arquivos existentes hoje têm:

| Artefato | Bytes | Linhas | SHA-256 atual | mtime |
|---|---:|---:|---|---|
| `docs/audits/2026-12-01-hpsi-d15o-evidence-consolidation.md` | 17461 | 322 | `df8908ce6b5996e1de63bb0a88c2d06e7e390dfca8aeda671b9e6c13a12ffebf` | 2026-12-01 20:35:35 |
| `docs/audits/2026-12-01-hpsi-d15nr-integrity.md` | 9578 | 221 | `12aeab7d67cbfb8db476f5149eff8466e56fa593a595e6704cd907ee711938ad` | 2026-12-01 14:01:25 |
| `docs/audits/2026-12-01-hpsi-d15p-r2-owner-decision-docket.md` | 31997 | 545 | `69af2a96dc9bdc4b7cf583d4b02deda774c20f2e88e3fe104fe400b98316f6df` | — |
| `docs/audits/2026-12-01-hpsi-d15q-v1-local-manifest-inventory.md` | 28002 | 427 | `19fe7a0b96e96f7413e70aece09fb990c67064ccc5fdfffbb1d8f74917ac96a2` | — |
| `tests/fixtures/identity_alias_cases.json` | 15571 | 520 | `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` | tracked, limpo |

Os mtimes de D-15O e D-15NR são anteriores à escrita do relatório predecessor (2026-12-02 21:27). Portanto as divergências de hash não são explicadas por alteração posterior: as citações/hashes do predecessor são `[X]` e não são reutilizados aqui.

Também não existe, nos arquivos atuais, o texto "15 documentos / 4 explícitos / 12 derivados / 5 aceitos" que o predecessor atribui a D-15O:85 e D-15P:102 (varredura linha a linha de D-15O, D-15P, D-15Q e D-15NR). A frase foi substituída nesta revisão pela reconciliação por identificador, abaixo. [E]

## 3. Pontos de entrada reais dos parsers

| Implementação | Ponto de entrada | Definição | Uso no teste |
|---|---|---|---|
| Rust v1 | `hpsi_ops::ArchitectureFacts::from_json(input: &str)` | `crates/hpsi-ops/src/orientation.rs:881`; exportado em `crates/hpsi-ops/src/lib.rs:41` | `crates/hpsi-ops/tests/identity_alias_parity.rs:29-33` (`outcome()`) |
| Python v1 | `hpsi.ArchitectureOracle.load(path)` | `tools/audit_hpsi_container.py:528-534` (lê o arquivo, decodifica JSON e delega) | `tests/test_identity_alias_parity.py:72-84` (`evaluate()`) |
| Python v1 (sem I/O) | `hpsi.ArchitectureOracle.load_document(root, path)` | `tools/audit_hpsi_container.py:537`; `load()` delega a ele | não usado pelo teste de paridade |

Observação: não existe `load_document` no Rust. O nome citado na tarefa corresponde ao entry point Python; o Rust equivalente é `from_json`. [C]

Regras relevantes, por inspeção estática:

- Rust: nome repetido é recusado em `orientation.rs:1169-1173`; alias é comparado apenas com aliases de outras entradas em `orientation.rs:1174-1187`. Não há comparação de alias com `name` canônico de outra entrada, em nenhuma ordem. [C]
- Python: nome repetido é recusado em `audit_hpsi_container.py:575-576`; alias é comparado apenas com aliases de outras entradas em `audit_hpsi_container.py:689-698`. Mesma ausência de checagem cross-entry nome×alias. [C]

### 3.1 Gate de teste já registrado

`python -m pytest tests/test_identity_alias_parity.py -v` => **8 passed**, exit 0 (execução registrada nesta sessão: 17,82 s; a execução anterior registrada foi 3,21 s).

Esse gate **não prova O2**: a fixture não contém nenhum caso O1/O2 puro. O único caso com ocorrência cross-entry literal (`shared_alias_across_identities`) é recusado como alias-alias. O resultado é evidência de paridade O1 nos 19 casos da fixture, não de O2. [E]

## 4. Definições operacionais de O1 e O2

Conforme D-15Q §6 (linhas 245-255) e D-15NR §4:

- **O1:** entrada C (canônica) declarada primeiro; entrada X depois, com `aliases` contendo o `name` de C.
- **O2:** entrada X declarada primeiro, com `aliases` contendo `dense.weight`; entrada C depois, com `name` `dense.weight`.

Na fixture atual: **0 fixtures O1 puros** e **0 fixtures O2 puros**. A ocorrência cross-entry literal é única (`shared_alias_across_identities`) e é mascarada pela checagem alias-alias. [E]

## 5. Execução de O2 puro isoladamente

Diretório exclusivo: `C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2` (fora do repositório). Nenhum arquivo persistente do repositório foi criado ou alterado.

### 5.1 Manifestos de entrada

`o2_pure.json` (313 bytes, SHA-256 `8a17acc5712b5ad3496b5ad2abbad3cbb0553e06044cac68d1bcef0052e7eaae`):

```json
{
  "format": "hpsi-architecture-manifest",
  "version": 1,
  "model_type": "gpt2",
  "tensors": [
    { "name": "other.weight", "weight_orientation": "linear_out_in", "aliases": ["dense.weight"] },
    { "name": "dense.weight", "weight_orientation": "linear_out_in" }
  ]
}
```

`o1_pure.json` (313 bytes, SHA-256 `5666656c435702093ff70a7e8b94344ae7606cd0aeda9b5db1a4f07d1cba6eb8`): mesmas entradas em ordem inversa (canônica primeiro).

`alias_alias.json` (342 bytes, SHA-256 `1fd82ebd64334a77056bad5a7e8bf9a9c8243f6e1d3f53f2a2f94c00eee0516d`): `a.weight` e `b.weight`, ambos com alias `shared.weight` (controle negativo alias-alias).

### 5.2 Rust

Build do probe fora da árvore (depende de `hpsi-ops` por path; usa somente API pública):

```powershell
$env:CARGO_TARGET_DIR = 'C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\target'
Set-Location C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\o2rust
& 'C:\Users\lucas\.cargo\bin\cargo.exe' build --offline
```

Resultado: exit 0; `Finished dev profile [unoptimized + debuginfo] target(s) in 10m 05s`; log `rust-build.log`, 1766 bytes, SHA-256 `4b0c1a3bdf2fab57d7e485238c055c8b75a72cccff22838931694a8df8b537b1`. [E]

Nota: a primeira tentativa usou `cargo` sem caminho absoluto e falhou com `CommandNotFoundException` (cargo não está no PATH desta sessão). O comando acima é o que produziu a evidência.

Execução:

```powershell
& C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\target\debug\d15r-o2-probe.exe C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\o2_pure.json
```

stdout (6 linhas; `rust-o2.stdout.log`, 404 bytes, SHA-256 `1cdac9289f0b7f13d87dc060e1b51f6a29984066e196969472c44ddd4eb16c47`):

```text
O2_PARSER=rust-v1
O2_ENTRYPOINT=hpsi_ops::ArchitectureFacts::from_json
O2_STATUS=ACCEPTED
O2_ENTRY_NAMES=other.weight,dense.weight
O2_ENTRY=other.weight=["dense.weight"]
O2_ENTRY=dense.weight=[]
```

**Exit code: 0** (stderr vazio). Resultado: **ACCEPTED**. [E]

### 5.3 Python

Fluxo público de carregamento (`ArchitectureOracle.load`, o mesmo do teste de paridade):

```powershell
python C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\run_o2_python_load.py C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\o2_pure.json
```

stdout:

```text
O2_PARSER=python-v1
O2_ENTRYPOINT=hpsi.ArchitectureOracle.load
O2_STATUS=ACCEPTED
O2_ENTRY_NAMES=other.weight,dense.weight
```

**Exit code: 0**. Resultado: **ACCEPTED**. Script `run_o2_python_load.py`, 529 bytes, SHA-256 `18d54c342346719f549893fc03fde97bc7aa578027880b70f206eeb42ad835df`. [E]

Entry point sem I/O (`load_document`), usado no lote dos 21 manifestos:

```powershell
python C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\run_o2_python.py C:\Users\lucas\AppData\Local\Temp\hpsi-d15r-o2\o2_pure.json
```

stdout:

```text
O2_PARSER=python-v1
O2_ENTRYPOINT=hpsi.ArchitectureOracle.load_document
O2_TENSORS_ORDER=other.weight,dense.weight
O2_STATUS=ACCEPTED
O2_ENTRY_NAMES=other.weight,dense.weight
O2_ENTRY=other.weight=['dense.weight']
O2_ENTRY=dense.weight=[]
```

**Exit code: 0**. Log `python-o2.stdout.log`, 494 bytes, SHA-256 `8ebe2a1355ea0b99690a002ca2b816ed30927e4edcfe4d6e7e070862f033356d`. [E]

`load()` é o fluxo público de carregamento (decodifica o arquivo e delega a `load_document`), **não** uma segunda implementação do parser. A confirmação por `load()` valida o caminho de carregamento, não adiciona independência de implementação. [C]

### 5.4 Controles executados

| Caso | Rust `from_json` | Python `load` | Python `load_document` | Exit codes |
|---|---|---|---|---|
| O2 puro | ACCEPTED | ACCEPTED | ACCEPTED | 0 / 0 / 0 |
| O1 puro (controle) | ACCEPTED | ACCEPTED | ACCEPTED | 0 / 0 / 0 |
| Alias-alias (`shared.weight`) | REJECTED | REJECTED | REJECTED | 3 / 3 / 3 |

Mensagem do controle alias-alias: Rust `b.weight: alias "shared.weight" is declared twice, by "b.weight" and "a.weight"; one name belongs to one parameter`; Python `b.weight: alias 'shared.weight' is declared twice, by 'b.weight' and 'a.weight'; one name belongs to one parameter`. Mesma regra e mesmas entradas; variação apenas de aspas. [E]

Log agregado `evidence.log`: 1756 bytes, 45 linhas, SHA-256 `38da21f6651fb3cd668a164858f39dcd36b45b45de4b7282836bc8d7e1a4eb4`. [E]

**Conclusão de O2:** o parser v1 Rust e o parser v1 Python aceitam O2 puro, em input idêntico, com exit 0 em ambos. Isso confirma a inspeção de código de que não existe checagem cross-entry nome×alias no v1. [E]

## 6. Reconciliação individual dos 21 manifestos

21 manifestos = 19 embutidos na fixture + 2 standalone. Cada um foi materializado individualmente em temp e avaliado pelo Rust (`from_json`) e pelo Python (`load_document`). Todos os 21 apresentaram **AGREE** entre as duas implementações. [E]

| # | ID / fonte | Entradas | Expectativa da fixture | Rust | Python | Acordo | Self-alias | Cross | Alias-alias |
|---:|---|---:|---|---|---|---|---|---:|---:|
| 1 | `tied_both_roles_with_pairing` | 1 | aceita | ACCEPTED | ACCEPTED | AGREE | S-E+S-D | 0 | 0 |
| 2 | `positional_table_without_orientation` | 1 | aceita | ACCEPTED | ACCEPTED | AGREE | S-D | 0 | 0 |
| 3 | `untied_equal_values_stay_two_entries` | 2 | aceita | ACCEPTED | ACCEPTED | AGREE | S-E+S-D | 0 | 0 |
| 4 | `conv1d_pairing` | 1 | aceita | ACCEPTED | ACCEPTED | AGREE | S-D | 0 | 0 |
| 5 | `pairing_fills_in_missing_aliases` | 1 | aceita | ACCEPTED | ACCEPTED | AGREE | S-D | 0 | 0 |
| 6 | `legacy_entry_without_new_keys` | 2 | aceita | ACCEPTED | ACCEPTED | AGREE | — | 0 | 0 |
| 7 | `role_missing_from_tensor_role` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| 8 | `declared_role_without_evidence` | 1 | rejeita | REJECTED | REJECTED | AGREE | — | 0 | 0 |
| 9 | `evidence_alias_not_declared` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-E | 0 | 0 |
| 10 | `duplicate_evidence_alias` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| 11 | `shared_alias_across_identities` | 2 | rejeita | REJECTED | REJECTED | AGREE | S-E+S-D | 1 | 1 |
| 12 | `embedding_without_index_axis` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| 13 | `evidence_axis_disagrees_with_entry` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| 14 | `linear_role_with_conv1d_layout` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| 15 | `projection_row_claims_an_axis` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| 16 | `blank_alias_in_evidence` | 1 | rejeita | REJECTED | REJECTED | AGREE | — | 0 | 0 |
| 17 | `evidence_row_without_a_role` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| 18 | `unknown_role_token_in_evidence` | 1 | rejeita | REJECTED | REJECTED | AGREE | — | 0 | 0 |
| 19 | `axis_one_table_pairing` | 1 | rejeita | REJECTED | REJECTED | AGREE | S-D | 0 | 0 |
| — | `seed_v1_legacy` (standalone) | 2 | — | ACCEPTED | ACCEPTED | AGREE | — | 0 | 0 |
| — | `seed_manifest_valid` (standalone) | 1 | — | ACCEPTED | ACCEPTED | AGREE | — | 0 | 0 |

Resumo: 19/19 expectativas da fixture satisfeitas (6 aceitos + 13 rejeitados); 2/2 standalone aceitos; 21/21 Rust×Python concordantes. [E]

Os standalone do repositório não foram modificados: `seed_v1_legacy.json` (432 bytes, SHA-256 `a9c6858d2765000b438a785ee6023412eab4c8a2b57bd247f477fb469029796a`) e `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` (147 bytes, SHA-256 `e004b3382597d41127e1b74aaf2ac373576f2dbaf20641e2eadfce92c6ec3953`), ambos tracked e limpos. As cópias avaliadas em temp foram reserializadas (`json.dumps`), com hashes próprios `5bcc89cc...` e `27f945ce...`; o conteúdo semântico é o mesmo, e os originais permanecem íntegros. [E]

### 6.1 Hashes dos 21 inputs gerados

| # | Arquivo em temp | SHA-256 |
|---:|---|---|
| 1 | `case_01_tied_both_roles_with_pairing.json` | `8c699bde5118630021c628efadaf3c08d2f5eb14c6a1f2c8328fa94f2819e519` |
| 2 | `case_02_positional_table_without_orientation.json` | `69705bd6a41ad92edfeddcc7df636ad33bcad53805ae5ea88a0b9c2184d0d844` |
| 3 | `case_03_untied_equal_values_stay_two_entries.json` | `48720a812b41d506b70a8c4fed0f283d0027ec6c88acef266ee51005e3f1ba53` |
| 4 | `case_04_conv1d_pairing.json` | `20ee4f7c29b116d9e63b3d35754ffe69e513c4f7288f72d5e771d1a9ab74ad31` |
| 5 | `case_05_pairing_fills_in_missing_aliases.json` | `a861981dd15e45491759aa48d209d3505008e300daa7d3b0a72c0144362f1d08` |
| 6 | `case_06_legacy_entry_without_new_keys.json` | `93471d566d118bb5e9e52ac79ec74ddcb1a61394af7e5ab8c97688d42839bd18` |
| 7 | `case_07_role_missing_from_tensor_role.json` | `02915ebefc27540c1950fbf2b6dd8efa765be0bdd31902309024e3a6c80d114e` |
| 8 | `case_08_declared_role_without_evidence.json` | `390b8de059b0cc814b3ba226d772c7e4cfe3a6fa2b9fb02175e48eae0c885949` |
| 9 | `case_09_evidence_alias_not_declared.json` | `ed7608b4e2d1183da652e3b5f8b9f02c598fe289bf10348fef74f7a4b945bc16` |
| 10 | `case_10_duplicate_evidence_alias.json` | `1e5805832c9ecce4af8f4bdb0a05a368a31db20f8d9b9df219ec0af7ed1ad70d` |
| 11 | `case_11_shared_alias_across_identities.json` | `7ef0a75a5f3e2b0cebe2bf03340c4ed35d11e7b86972e73d1c755431a818d895` |
| 12 | `case_12_embedding_without_index_axis.json` | `5c226399465767872ab48abe4244c2a6c9b4105d826e902d37a224a1107b52de` |
| 13 | `case_13_evidence_axis_disagrees_with_entry.json` | `5f68f04d53251ad5c62e50276bfd2f8c410b6566dabdbe0885ca582a7315dc45` |
| 14 | `case_14_linear_role_with_conv1d_layout.json` | `f9d78355e36593bd0f55bb8c7b06226749f8fcf0d0d67b25a027e3400ee5993b` |
| 15 | `case_15_projection_row_claims_an_axis.json` | `4f24579a6d632b9573117abf0fa8157eb054b5bf62fb5be903cfaa24b6245ee6` |
| 16 | `case_16_blank_alias_in_evidence.json` | `f402afe1818e56462d933d6f40a05b65d6f0391c0afa40c88bd67a6d214a1781` |
| 17 | `case_17_evidence_row_without_a_role.json` | `ad3af320b051d94411b721923c0911b1fffa6518d09bf45375c85c05c35bf2fb` |
| 18 | `case_18_unknown_role_token_in_evidence.json` | `111d745669ca1577566b9a12afa66604e9750b160208a44252e97b18ae444eca` |
| 19 | `case_19_axis_one_table_pairing.json` | `c8a230a1c0fc8f2c0093ff076c14f8e4b6e983056a025739a402b6f9b4d00bcb` |
| S1 | `standalone_seed_v1_legacy.json` | `5bcc89cc98002467d728524aaecd3a0c5e34655fd98359a8c4571b7805215cee` |
| S2 | `standalone_seed_manifest_valid.json` | `27f945ce8c64251c43e6bde7f2bc8ccdb04a833ba4a9a19dfdf3e98d059e732a` |

Logs: `reconciliation.json` 16764 bytes, SHA-256 `a6381578337e45a888882d8abb8fce6eb2c957cb0b00ac9b75d4af07d44ef8c8`; `reconciliation.log` 4176 bytes, 25 linhas, SHA-256 `a8d0fe8b482760b360127cd44a13b3d1bc0869afbb65439ac5bc2f5a6a9f4f9a`; script `reconcile21.py` 5444 bytes, SHA-256 `d50c985c2224d12e0c219e38517b9194752b0dd24d8edf8bb86efe8cdbc9ab6b`. [E]

## 7. Contagens reconciliadas por identificador

| Grandeza | Valor | Base de evidência |
|---|---:|---|
| Total de manifestos v1 persistentes/embutidos | **21** | 19 embutidos + 2 standalone [E] |
| Embutidos na fixture | **19** | parse direto da fixture [E] |
| Aceitos pela expectativa | **6** (casos 1-6) | parse direto da fixture [E] |
| Rejeitados pela expectativa | **13** (casos 7-19) | parse direto da fixture [E] |
| Com self-alias literal ou derivável | **15/19** | recontagem por entrada [E] |
| Com `aliases` explícito não vazio | **4** (`tied`, `untied`, `evidence_alias_not_declared`, `shared`) | parse direto [E] |
| Com candidato derivado | **12** | 14 entradas com linha `role_evidence` de alias igual ao próprio nome, menos `tied`/`untied` (contados como explícitos); sobreposição apenas em `shared` [E]+[I] |
| Aceitos self-alias-like | **5** = 2 explícitos (`tied`, `untied`) + 3 derivados (`positional`, `conv1d`, `pairing`) | reconciliação por id [E] |
| Cross-entry literal | **1** (`shared_alias_across_identities`), mascarado como alias-alias | flag por par de entradas [E] |
| O1 puro / O2 puro na fixture | **0 / 0** | flag por par de entradas [E] |

Fechamento da aritmética: 4 explícitos + 12 derivados − 1 sobreposição (`shared`) = **15** distintos; desses, 5 são aceitos. Os 6 aceitos totais incluem `legacy_entry_without_new_keys`, que não tem `aliases` nem `role_evidence`. O total de manifestos é 21, não 15. A afirmação "15 documentos" não existe nos arquivos atuais de D-15O/D-15P; 15 é subtotal de self-alias em 19 embutidos. [E]

## 8. Divergências, limites e não-generalizações

1. O relatório predecessor registra O2 como não executado e status `RECONCILED_WITHIN_SCOPE`; esta revisão o substitui com O2 executado em Rust e Python. O predecessor é preservado sem alteração. [E]
2. Hashes/citações do predecessor para D-15O e D-15NR não correspondem aos arquivos e são `[X]` (seção 2). [E]
3. A fixture continua **sem caso O1/O2 puro**; esta execução não alterou fixtures nem adicionou testes persistentes (proibido pelo escopo). A evidência de O2 é temp-only. [E]
4. O probe Rust é um crate fora da árvore, em `%TEMP%`, que compila `hpsi-ops` por path e chama somente `ArchitectureFacts::from_json`; não é a suíte de testes do repositório. [E]
5. O lote dos 21 manifestos usou `load_document` no Python; o caminho de teste (`load`) foi executado separadamente nos três controles. Os resultados coincidem, mas `load()` não é uma implementação independente. [E]/[C]
6. Nenhuma execução foi feita para v2/v3 nesta etapa; afirmações sobre v2/v3 permanecem `[C]` e não são promovidas por esta revisão. [C]
7. R-2 continua aberto; a decisão D1–D7 pertence ao proprietário e a B3.6 não é liberada por este relatório. [C]

## 9. Alterações persistentes

| Ação | Caminho | Observação |
|---|---|---|
| CRIADO | `docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation-revision-01.md` | este relatório |

Nenhum outro arquivo do repositório foi criado, modificado ou removido. O índice permanece vazio e não há commit. Os artefatos de execução estão em `%TEMP%\hpsi-d15r-o2\` (fora do repositório), com os hashes registrados acima.

O SHA-256 deste relatório não é embutido no próprio texto porque a inserção alteraria o hash; o valor medido após a escrita é registrado no fechamento e pode ser reconferido com `Get-FileHash -Algorithm SHA256`.

## 10. Veredito

**`RECONCILED_WITHIN_SCOPE`**

Critérios satisfeitos:

- O2 puro executado isoladamente em Rust (`ArchitectureFacts::from_json`) e Python (`ArchitectureOracle.load` e `load_document`), com input idêntico, stdout/stderr, exit code e SHA-256: **ACCEPTED** em ambos, exit 0. Controle O1 aceito; controle alias-alias recusado com exit 3 e a mesma regra nas duas linguagens. [E]
- 21 manifestos reconciliados individualmente, com identificação e hash por arquivo; 21/21 concordância Rust×Python; 19/19 expectativas da fixture satisfeitas; 2/2 standalone aceitos. [E]
- Contagens fechadas por identificador: 19 embutidos, 6 aceitos, 13 rejeitados, 4 explícitos, 12 derivados com sobreposição em `shared`, 15/19 com self-alias, 5 aceitos self-alias-like (2+3), 1 cross-entry literal, 0 O1/O2 puros. [E]
- Gate Git: branch e HEAD inalterados, índice vazio, nenhuma modificação rastreada, untracked preservados, apenas este relatório adicionado, nenhum commit e nenhuma operação remota. [E]

Pendências e limites (não bloqueiam o veredito documental, mas impedem promoção além do escopo):

- O2 existe apenas como evidência temporária; não há fixture O2 persistente (criação proibida nesta etapa).
- A suíte de paridade do repositório continua sem caso O2 puro; o gate `8 passed` não cobre O2.
- R-2 e a decisão D1–D7 permanecem abertos para o proprietário; B3.6 não é iniciada.

*Fim do relatório D-15R revision-01.*
