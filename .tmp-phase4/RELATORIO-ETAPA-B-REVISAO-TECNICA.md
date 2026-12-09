# RELATÓRIO — ETAPA B: REVISÃO TÉCNICA DO CONJUNTO PRÉ-RELEASE

**Artefato:** `.tmp-phase4/RELATORIO-ETAPA-B-REVISAO-TECNICA.md`
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-core-container` (confirmada)
**HEAD de referência:** `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` (inalterado)
**Data:** 2026-11-06
**Natureza:** revisão técnica **somente-leitura**. Nenhum arquivo foi criado além deste relatório e de `.tmp-phase4/phaseB/`; nenhum arquivo foi modificado, movido, apagado ou sobrescrito; `crates/hpsi-format/` não foi tocado; nenhum staging/commit/push/merge/tag/deploy.

---

## 1. Estado inicial e final do Git

Evidência: `.tmp-phase4/phaseB/01-state.txt`.

| Item | Início da Etapa B | Fim da Etapa B |
|---|---|---|
| Branch | `feat/hpsi-core-container` | `feat/hpsi-core-container` |
| HEAD | `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` | `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` |
| Índice (`git diff --cached`) | vazio (`e3b0c442…`) | vazio (`e3b0c442…`) |
| sha256 do diff rastreado | `96a15cc9577a0fb7b1ca4137dc99a467ee6b5bc1bc1910426d9fd4a6ec5cfc0d` | `96a15cc9577a0fb7b1ca4137dc99a467ee6b5bc1bc1910426d9fd4a6ec5cfc0d` |
| `crates/hpsi-format/` | sem diff | sem diff |
| Relatório anterior | `RELATORIO-RECONCILIACAO-PRE-RELEASE.md` presente | preservado (não sobrescrito) |

**Nenhuma alteração preexistente foi perdida.** O hash do diff rastreado e o índice são **idênticos** à linha de base.

---

## 2. Contagens exatas e reconciliação das divergências

Evidência: `.tmp-phase4/phaseB/02-untracked-all.txt`, `06-reconciliation.txt`.

### 2.1 Contagens reais do Git (estado atual)

| Nível | Linhas | ` M` | `??` | Observação |
|---|---|---|---|---|
| `git status --porcelain` (normal) | **44** | **15** | **29** | 4 dos `??` são diretórios colapsados |
| `git status --porcelain -uall` | **432** | **15** | **417** | expande o conteúdo de diretórios não rastreados |

Distribuição dos `??` em nível `-uall`: `.tmp-phase4/` 308 · `.tmp-gpt2-conv1d-test/` 66 · `.tmp-gpt2-final/` 16 · `tests/fixtures/` 2 · arquivos avulsos 25 → total 417.
(308 em `.tmp-phase4/` é dinâmico: inclui as evidências que esta etapa escreve.)

### 2.2 Divergências e suas causas

| # | Divergência | Explicação |
|---|---|---|
| C1 | Relatório anterior §2.1 exibia **16** linhas, mas o Git mostra **15** modificados | `crates/hpsi-ops/src/orientation.rs` (1968 L) foi listado em §2.1, mas é **NÃO RASTREADO** (`??`) — pertence a §2.2. Erro de classificação, sem impacto sobre o conteúdo. |
| C2 | Relatório anterior §2.2 exibia **21** arquivos de produto + `Cargo.lock` | Faltava exatamente `crates/hpsi-ops/src/orientation.rs` (por causa de C1). O conjunto correto de produto não rastreado é **22** arquivos (+ `Cargo.lock`). |
| C3 | Contagem **29** (`normal`) × tabela que enumera arquivos dentro de `tests/fixtures/` | Git colapsa diretórios; `tests/fixtures/` (2 arquivos) conta como 1 entrada `??`. Unidades diferentes, não omissão. |
| C4 | Relatório 4.5 dizia "início 15 M/31 ??, total 46" | Os snapshots do baseline mostram: `before` = 15 M + **25** ?? (40 linhas); `after` = 15 M + **31** ?? (46); `final` = 15 M + **29** ?? (44). O "31" do relatório corresponde ao snapshot `after`, não ao `before`. |
| C5 | `before` (25) → `after` (31): +6 entradas | `crates/hpsi-ops/tests/identity_alias_contract.rs`, `crates/hpsi-ops/tests/identity_alias_parity.rs`, `tests/test_capture_identity_manifest.py`, `tests/test_identity_alias_parity.py`, `cargo-clippy-phase45.log`, `cargo-test-phase45.log`. |
| C6 | `after` (31) → `final` (29): −2 entradas | Removidos `cargo-clippy-phase45.log` e `cargo-test-phase45.log` (o Relatório 4.5 §8 já registrava que "não existem no repositório"). A remoção ocorreu em sessão anterior; **nesta etapa nada foi removido**. |
| C7 | `Cargo.lock` aparece como `??` | É arquivo não rastreado (deveria entrar no commit do toolkit). Confirma-se abaixo que ele corresponde ao workspace. |

**Conclusão da reconciliação:** o conjunto de **15 rastreados modificados** está correto e estável; o conjunto de **29 entradas `??`** está correto; as divergências são de **unidade de contagem** (C3) e de **um erro de classificação** no relatório anterior (C1/C2), mais a evolução histórica dos snapshots 4.5 (C4–C6). **Nenhum arquivo foi omitido do repositório.**

---

## 3. Inventário completo dos arquivos

### 3.1 Rastreados modificados (15) — ` M`

| Caminho | Finalidade | Testes associados | Toolkit |
|---|---|---|---|
| `.github/workflows/ci.yml` | CI dos gates | — | sim |
| `.gitignore` | ignora `__pycache__/`, `*.py[cod]` (+ `/target`, fuzz) | — | sim |
| `apps/hpsi-cli/src/main.rs` | CLI; `mod orientation`; aplica arquitetura antes de escrever | `cli.rs` | sim |
| `apps/hpsi-cli/tests/cli.rs` | integração CLI | — | sim |
| `crates/hpsi-ops/src/activation.rs` | `ActivationCalibration`, `WeightOrientation` | unit | sim |
| `crates/hpsi-ops/src/lib.rs` | reexports (papéis, layout, auditoria) | — | sim |
| `crates/hpsi-ops/src/model_import.rs` | plano de import + papéis | `reconstruction_regression`, CLI | sim |
| `crates/hpsi-ops/src/model_import_writer.rs` | escrita do container + `user.source_tensors` | CLI, e2e | sim |
| `crates/hpsi-ops/src/safetensors.rs` | leitor Safetensors multi-dtype | `reconstruction_regression` | sim |
| `docs/format-v0.1.md` | §4.1 proveniência, §4.2 papel aditivo | — | sim |
| `docs/transformer-activation-capture.md` | contrato de captura / bundle v2 | — | sim |
| `tests/test_capture_transformer_activations.py` | testes da captura | — | sim |
| `tests/test_validate_calibration_bundle.py` | testes do validador | — | sim |
| `tools/capture_transformer_activations.py` | captura por identidade (bundle v2) | `test_capture_*` | sim |
| `tools/validate_calibration_bundle.py` | valida bundle v1/v2 (recomputa) | `test_validate_*` | sim |

### 3.2 Não rastreados — produto (22) + `Cargo.lock`

| Caminho | Finalidade | Testes associados | Toolkit |
|---|---|---|---|
| `Cargo.lock` | lock do workspace (14 pacotes) | — | sim (incluir) |
| `apps/hpsi-cli/src/orientation.rs` | render do audit no CLI | `cli.rs` | sim |
| `crates/hpsi-ops/src/orientation.rs` | tabela normativa de papéis/layout + `audit_container` | testes de contrato | sim |
| `crates/hpsi-ops/src/orient_tests.rs` | `#[cfg(test)] mod` de unidade | ele mesmo | sim |
| `crates/hpsi-ops/examples/audit_reconstruction.rs` | auditor Rust e2e | execução da cadeia | sim |
| `crates/hpsi-ops/tests/orientation_contract.rs` | contrato de orientação | — | sim |
| `crates/hpsi-ops/tests/reconstruction_regression.rs` | regressão de reconstrução/Conv1D/RAW | — | sim |
| `crates/hpsi-ops/tests/embedding_contract_e2e.rs` | e2e de embeddings | — | sim |
| `crates/hpsi-ops/tests/identity_alias_contract.rs` | contrato identidade/alias (tied/untied) | — | sim |
| `crates/hpsi-ops/tests/embedding_layout_parity.rs` | metade Rust da paridade | fixture embedding | sim |
| `crates/hpsi-ops/tests/identity_alias_parity.rs` | metade Rust da paridade | fixture identity | sim |
| `tests/fixtures/embedding_layout_cases.json` | 34 casos compartilhados | paridade Rust/Python | sim |
| `tests/fixtures/identity_alias_cases.json` | 19 casos compartilhados | paridade Rust/Python | sim |
| `tests/test_architecture_oracle.py` | testes do oráculo | — | sim |
| `tests/test_audit_hpsi_container.py` | testes do auditor | — | sim |
| `tests/test_capture_identity_manifest.py` | testes do derivador de manifesto | — | sim |
| `tests/test_embedding_layout_parity.py` | metade Python da paridade | fixture embedding | sim |
| `tests/test_identity_alias_parity.py` | metade Python da paridade | fixture identity | sim |
| `docs/orientation-policy.md` | política de orientação/papéis (18 códigos) | — | sim |
| `tools/audit_hpsi_container.py` | auditor independente (from scratch) | `test_audit_*` | sim |
| `tools/architecture_oracle.py` | oráculo puro (sem torch) | `test_architecture_oracle` | sim |
| `tools/architecture_manifest_from_calibration.py` | deriva manifesto (papéis/aliases) | `test_capture_identity_manifest` | sim |
| `tools/eval_hpsi_parity.py` | paridade por identidade (requer torch) | manual | recomendado |

### 3.3 Não rastreados — scratch/backup (excluir do release)

| Caminho | Classe |
|---|---|
| `prepare_gpt2_test.py` | scratch de fixture |
| `tests/test_capture_transformer_activations.py.20261104-143035.bak` | backup |
| `tests/test_validate_calibration_bundle.py.bak` | backup |
| `tools/capture_transformer_activations.py.20261104-143035.bak` | backup |
| `.tmp-phase4/` (308 arquivos) | evidência/scratch |
| `.tmp-gpt2-conv1d-test/` (66) | scratch de fixture |
| `.tmp-gpt2-final/` (16) | scratch de fixture |
| `.venv-capture/` | ambiente Python (auto-ignorado) |

---

## 4. Mapa validado de G1–G7

Evidência: `.tmp-phase4/phaseB/05-groups.txt`. Dependências confirmadas por `mod`/`use` reais.

| Grupo | Arquivos | Aresta real observada | Tipo |
|---|---|---|---|
| **G1** Núcleo de orientação/papel | `crates/hpsi-ops/src/{orientation,model_import,model_import_writer}.rs`, `lib.rs` | `lib.rs:7 mod orientation`; `model_import.rs:1 use crate::orientation::{ArchitectureFacts, TensorRole}`; `model_import_writer.rs:1 use crate::orientation::TensorRole` | compilação (obrigatório) |
| **G2** Geometria do importador | `crates/hpsi-ops/src/activation.rs`, `safetensors.rs` (+ `vq.rs` commitado) | `orientation.rs:24 use crate::vq::{CODEBOOK_SIZE,GROUP_SIZE,HpsiVqLayout}`; `orientation.rs:25 use crate::{WeightOrientation,WeightOrientationSource}` | compilação (obrigatório) |
| **G3** CLI | `apps/hpsi-cli/src/main.rs`, `apps/hpsi-cli/src/orientation.rs` | `main.rs:12 mod orientation`; `apps orientation:16 use hpsi_ops::{OrientationAssurance,OrientationAudit,RoleAssurance,TensorOrientationFacts}` | compilação (obrigatório) |
| **G4** Dados de paridade | `tests/fixtures/{embedding_layout_cases,identity_alias_cases}.json` | `embedding_layout_parity.rs:21` e `test_embedding_layout_parity.py:26` leem o JSON; `identity_alias_parity.rs:16` e `test_identity_alias_parity.py:27` leem o JSON | runtime de teste (obrigatório) |
| **G5** Cadeia Python | `tools/{capture_transformer_activations,validate_calibration_bundle,architecture_manifest_from_calibration,architecture_oracle,audit_hpsi_container,eval_hpsi_parity}.py` | `eval_hpsi_parity.py:40-41 import architecture_oracle, audit_hpsi_container`; testes importam `audit_hpsi_container`/`architecture_oracle`; capture→validate→manifest acoplados por formato de bundle | dados + import (obrigatório) |
| **G6** Documentação acoplada | `docs/{format-v0.1,orientation-policy,transformer-activation-capture}.md` | descrevem o mesmo contrato (§4.2 / 18 códigos / bundle v2) | coerência (obrigatório) |
| **G7** Testes de contrato | `crates/hpsi-ops/tests/{orientation_contract,reconstruction_regression,embedding_contract_e2e,identity_alias_contract}.rs`, `orient_tests.rs` | consomem G1–G4 + `vq.rs` | verificação (obrigatório) |

**Validação do fechamento:** `crates/hpsi-ops/src/orientation.rs` **não compila** sem `activation.rs` (G2) e `vq.rs` (commitado); `model_import`/`model_import_writer` não compilam sem `orientation.rs` (G1); o CLI não compila sem `apps/hpsi-cli/src/orientation.rs` (G3); as metades de paridade não rodam sem as duas fixtures (G4). Portanto **G1–G7 formam um conjunto atômico**: um commit parcial quebra `cargo build`/`cargo test`.

---

## 5. Lista de arquivos incluídos e excluídos da futura release

### 5.1 Incluídos — conjunto atômico (38 arquivos)

**Rastreados modificados (15):** os de §3.1.
**Não rastreados a incluir (23):** os 22 de §3.2 **+** `Cargo.lock`.

### 5.2 Excluídos

- `prepare_gpt2_test.py` (scratch).
- 3 arquivos `.bak` (backup).
- `.tmp-phase4/`, `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/` (scratch/evidência).
- `.venv-capture/` (ambiente; já ignorado pelo próprio venv).
- Nada de `crates/hpsi-format/` (formato v0.1 intocado).

### 5.3 Observação de `.gitignore`

O `.gitignore` **não** ignora `.tmp-*` nem `*.bak`; por isso eles aparecem como `??`. **Decisão pendente** (não executada): ou ignorar `.tmp-*/` e `*.bak` no `.gitignore`, ou commitar apenas o produto e deixar o scratch fora do palco com `git add` seletivo. A primeira opção reduz ruído futuro.

---

## 6. Dependências e riscos identificados

| ID | Item | Risco | Mitigação |
|---|---|---|---|
| D-1 | G1–G7 atômicos | commit parcial quebra o build | commitar os 38 juntos |
| D-2 | `Cargo.lock` não rastreado | builds não reprodutíveis | incluir `Cargo.lock` (lock v4, 14 pacotes, coerente — §7) |
| D-3 | Dependência oculta `vq.rs` | `orientation.rs` importa `vq` (commitado) | manter `vq.rs` no release |
| D-4 | `.bak`/`.tmp` como `??` | risco de commitar scratch | exclusão (§5.2) |
| D-5 | `tools/eval_hpsi_parity.py` importa `torch` | não roda no CI atual | manter como ferramenta opcional/manual |
| D-6 | `apps/hpsi-cli/tests/cli.rs` depende de fixtures de `.tmp`? | verificar antes do commit | os testes de CLI usam fixtures inline; validar na Etapa C |
| D-7 | CI job `format` **faz commit automático** de formatação em `feat/*` | pode criar commit não revisado | decisão: manter (CI atual) ou tornar `--check` |
| D-8 | Divergência documental D1/D5 | consumidor infere suporte inexistente | §8 |

---

## 7. Conferência do `Cargo.lock`

Evidência: `.tmp-phase4/phaseB/03-cargo-lock.txt`.

- `version = 4`; **14 pacotes**, consistente com edition 2024 / Rust 1.85.
- Membros do workspace e dependências declaradas:
  - `hpsi-format` → `serde_json` ✔
  - `hpsi-ops` → `hpsi-format`, `serde`, `serde_json` ✔
  - `hpsi-cli` → `hpsi-format`, `hpsi-ops`, `serde_json` ✔
- Transitivos presentes: `serde_core`, `serde_derive`, `proc-macro2`, `quote`, `syn`, `unicode-ident`, `itoa`, `memchr`, `zmij`.
- Versões: `serde 1.0.229`, `serde_json 1.0.154`, `itoa 1.0.18`, `memchr 2.8.3`, `proc-macro2 1.0.107`, `quote 1.0.47`, `syn 3.0.9`, `unicode-ident 1.0.27`, `zmij 1.0.23`.
- **Conclusão:** o lock corresponde ao workspace e às dependências atuais. **Deve ser incluído** no commit do toolkit.
- `fuzz/Cargo.lock`: **AUSENTE** (o pacote de fuzz é workspace à parte com `libfuzzer-sys`).

---

## 8. CI e gates que deverão ser executados

Evidência: `.tmp-phase4/phaseB/04-gates.txt`.

**Gates declarados na CI (`.github/workflows/ci.yml`):**
1. `python-capture-tools`: `python -m pip install pytest numpy` → `python -m py_compile tools/capture_transformer_activations.py` → `python -m unittest discover -s tests -p "test_*.py"` → `python -m pytest tests -q`.
2. `format` (só `feat/*`): `cargo fmt --all` e **auto-commit** das mudanças de formatação.
3. `rust` (ubuntu/windows/macos): `cargo fmt --all -- --check` → `cargo clippy --workspace --all-targets -- -D warnings` → `cargo test --workspace --all-targets`.
4. `vq-benchmark`: `cargo run -p hpsi-ops --example vq_benchmark --release`.
5. `fuzz-smoke` (nightly): `cargo +nightly fmt -- --check` (em `fuzz/`) → `cargo +nightly check --bins` (em `fuzz/`).

**Gates adicionais usados nas auditorias (recomendados para o portão de release):**
`cargo test --workspace --all-targets --no-fail-fast`; `cargo test --workspace --doc`; `python -m compileall -q tools tests`.

**Fuzzing manual (`.github/workflows/fuzz.yml`):** `workflow_dispatch` com `duration_seconds` (default 600); `cargo install cargo-fuzz --locked`; `cargo fuzz run <target> -- -max_total_time=<s> -print_final_stats=1`. Alvos: `fuzz_header`, `fuzz_model_reader`.

**Estado dos alvos de fuzzing (Etapa B):**
- `fuzz/fuzz_targets/fuzz_header.rs` → `Header::parse` com `ReaderLimits::default()`.
- `fuzz/fuzz_targets/fuzz_model_reader.rs` → `ModelReader::open` + `verify_all`, com corte de 8 MiB por entrada.
- `fuzz/artifacts/` e `fuzz/corpus/`: **AUSENTES** → **nenhum run sustentado registrado**. Nenhuma alteração feita.

---

## 9. Plano de correções documentais (D1 e D5) — propostas, sem editar

### D1 — Codecs declarados sem decoder (`docs/format-v0.1.md` §7)

- **O que está lá:** tabela com `2 ZSTD_FRAME` ("decoder must enforce output limits") e `3–6` "reserved experimental".
- **O que o código faz:** apenas `RAW` é emitido/decodificado; não há `zstd` nem qualquer decoder.
- **Correção proposta (documental):** (a) acrescentar à §7 uma frase explícita de que **a implementação de referência v0.1 emite e decodifica apenas `RAW` (1)**; (b) reescrever a linha do `ZSTD_FRAME` para deixar claro que o requisito "decoder must enforce output limits" se aplica a um **futuro** decoder, não ao v0.1; (c) reafirmar que `inspect`/`verify` não decodificam codecs (apenas verificam integridade). Opcional: uma nota de uma linha no README na seção de container.
- **Não bloqueia** o v0.1 se a nota for adicionada antes do release.

### D5 — "Mathematical directory"/"Shared assets" no README

- **O que está lá:** tabela "Proposed .hpsi container" lista "Mathematical directory" e "Shared assets" como seções.
- **O que o código faz:** v0.1 não tem essas seções; codebooks/seletores VQ são tensores RAW comuns referenciados por `tensor_names` (e `representation_ref` dormante).
- **Correção proposta (documental):** anotar as duas linhas como **futuro/proposto (não presente no v0.1)** e/ou repetir ali o aviso já existente em README:159 ("target layout, not a statement that all directories … already exist"). A tarefa não é renomear o formato.
- **Não bloqueia**, mas evita leitura equivocada do formato.

---

## 10. Retratação da Fase 4.7 (decisão recomendada, sem código)

- Confirmada a ausência total: `TensorRoleState`, `Metadata::tensor_roles()`, export em `hpsi-format`, render na CLI, `tools/validate_tensor_roles.py`, `tests/test_tensor_roles.py`, `RELATORIO-FASE-4.7.md`/`4.6.md`.
- A política vigente (`docs/orientation-policy.md`) fixa **um** `tensor_role` por entrada e recusa um segundo slot.
- **Decisão recomendada: Alternativa A — retratação formal.** Registrar que o resumo histórico da 4.7 não corresponde ao repositório; manter o escopo v0.1 sem `user.tensor_roles`. **Nenhum código criado ou alterado.**

---

## 11. Plano de validação e fuzzing

**Antes do commit (Etapa C), no estado exato do conjunto:**
1. `cargo fmt --all -- --check`
2. `cargo clippy --workspace --all-targets -- -D warnings`
3. `cargo test --workspace --all-targets --no-fail-fast`
4. `cargo test --workspace --doc`
5. `python -m pytest tests -q`
6. `python -m unittest discover -s tests -p "test_*.py"`
7. `python -m compileall -q tools tests`
8. `cargo run -p hpsi-ops --example vq_benchmark --release` (gate de CI)
9. Fuzzing: `cargo +nightly check --bins` em `fuzz/` e, em seguida, **run sustentado** (`cargo fuzz run fuzz_header` e `fuzz_model_reader`) com duração registrada, corpus e cobertura — hoje **AUSENTE**.

**Evidências a arquivar:** logs com exit code de 1–8, `-print_final_stats=1` do fuzzing, e (se possível) `cargo test -- --list` para contagem.

---

## 12. Pendências para a licença

- Workspace declara `license = "MIT"`; **não existe `LICENSE`**.
- Dependências verificadas: `serde`/`serde_core`/`serde_json`/`itoa` = `MIT OR Apache-2.0`; `memchr` = `Unlicense OR MIT`; `zmij` = `MIT`.
- **Não confirmadas** neste host: `serde_derive`, `proc-macro2`, `quote`, `syn`, `unicode-ident`, `libfuzzer-sys`.
- **Pendências:** decidir licença do projeto (MIT ou dual `MIT OR Apache-2.0`); gerar `LICENSE` (+ `NOTICE`/`THIRD-PARTY-NOTICES` se dual); rodar `cargo-license`/`cargo-deny` para o inventário completo e ausência de copyleft; verificar as 6 licenças não confirmadas; decidir se ferramentas Python (torch) entram no pacote. **Nada foi criado.**

---

## 13. Proposta de sequência dos futuros commits

> Proposta — **não executar**. Ordenada para manter cada commit compilável e testável.

**Commit 1 — `feat(toolkit): orientation/role core + import (G1,G2,G7)`**
`crates/hpsi-ops/src/orientation.rs`, `orient_tests.rs`, `model_import.rs`, `model_import_writer.rs`, `activation.rs`, `safetensors.rs`, `lib.rs` + testes de contrato de orientação/regressão.
*(compila com `vq.rs` já presente; obrigatório incluir `Cargo.lock` aqui ou no commit 4.)*

**Commit 2 — `feat(cli): render orientation audit (G3)`**
`apps/hpsi-cli/src/orientation.rs`, `apps/hpsi-cli/src/main.rs`, `apps/hpsi-cli/tests/cli.rs`.

**Commit 3 — `test(parity): shared Rust/Python case tables (G4,G5)`**
`tests/fixtures/*.json`, `crates/hpsi-ops/tests/{embedding_layout_parity,identity_alias_parity}.rs`, `tests/test_*parity.py`, `tools/audit_hpsi_container.py`, `tools/architecture_oracle.py`, `tools/architecture_manifest_from_calibration.py`, `tools/eval_hpsi_parity.py`, `tests/test_{architecture_oracle,audit_hpsi_container,capture_identity_manifest}.py`.

**Commit 4 — `feat(capture): identity-aware calibration bundle v2 (G5)`**
`tools/capture_transformer_activations.py`, `tools/validate_calibration_bundle.py`, `tests/test_capture_transformer_activations.py`, `tests/test_validate_calibration_bundle.py`, `Cargo.lock`.

**Commit 5 — `docs: activation capture, orientation policy, format v0.1 (G6)`**
`docs/format-v0.1.md`, `docs/orientation-policy.md`, `docs/transformer-activation-capture.md` (+ correções D1/D5 e nota de retratação 4.7).

**Commit 6 — `chore(ci): python auditor step and pycache ignores`**
`.github/workflows/ci.yml`, `.gitignore`.

> Alternativa aceitável: **um único commit** com os 38 arquivos (o conjunto é atômico). A divisão acima é preferível para revisão, porque cada etapa é coerente e compila.

---

## 14. Critério de conclusão — comprovação

| Critério | Comprovação |
|---|---|
| Nenhuma alteração preexistente perdida | 15 ` M` + 29 `??` idênticos a §1; `crates/hpsi-format` sem diff; `.bak` e `.tmp-*` intactos |
| Índice continua vazio | `git diff --cached` = `e3b0c442…` |
| HEAD e branch inalterados | `68843a9…` em `feat/hpsi-core-container` |
| Hash do diff rastreado idêntico à linha de base | `96a15cc9…` |
| Contagens reconciliadas | §2 (15/29/44; 417 em `-uall`; causas C1–C7) |
| Conjunto atômico G1–G7 identificado sem omissões | §4 + §5 (38 arquivos) |

**Criados nesta etapa:** `.tmp-phase4/RELATORIO-ETAPA-B-REVISAO-TECNICA.md` e `.tmp-phase4/phaseB/{01-state,02-untracked-all,03-cargo-lock,04-gates,05-groups,06-reconciliation}.txt`. Nenhum outro arquivo criado; nada modificado, movido, apagado ou sobrescrito.

*Etapa B concluída. Etapa C não iniciada; nenhum commit realizado. Aguardando revisão do relatório.*
