# RELATÓRIO — AUDITORIA DE PRONTIDÃO HPSI

**Artefato:** `.tmp-phase4/RELATORIO-AUDITORIA-HPSI.md`
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-core-container`
**HEAD:** `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b`
**Data da auditoria:** 2026-11-06
**Natureza:** auditoria documental e operacional **somente-leitura**. Nenhum arquivo de produto, teste, spec ou configuração foi modificado.

---

## 1. Resumo executivo

O HPSI está **implementado e testado como toolkit de container, importação, verificação e auditoria**, e **não está implementado como runtime de inferência**.

- O que existe e passa em gates: container v0.1 (leitor com acesso aleatório, writer RAW, CRC32C, rejeição de arquivos hostis), importador Safetensors, CLI (`inspect`, `verify`, `calibrate`, `safetensors-inspect`, `safetensors-import`), auditor independente em Python, auditor de reconstrução em Rust, captura/validação de calibração de ativações, e metadados de papel/orientação arquitetural (Fase 4.2).
- O que **não** existe: forward de Transformer, atenção, KV cache, tokenizer, runtime/scheduler/cache, kernels GPU, e decoders para os codecs comprimidos declarados no formato. O único compute é um `matvec` VQ experimental em CPU, sobre matrizes sintéticas, com erro relativo alto (L2 ≈ 0,30–0,76).
- **Divergência crítica de rastreabilidade:** a **Fase 4.7 não está presente** — nem código, nem `tools/validate_tensor_roles.py`, nem `tests/test_tensor_roles.py`, nem `RELATORIO-FASE-4.7.md`, nem `RELATORIO-FASE-4.6.md`. O relatório histórico da 4.7 descreve uma implementação de `Metadata::tensor_roles()` que **não foi localizada**. O que existe é o conceito de `TensorRole` da Fase 4.2, em outra camada (`hpsi-ops::orientation`), e a chave `tensor_roles` apenas em ferramentas Python de calibração/manifesto.
- **Estado de entrega:** todo o trabalho das Fases 4.1–4.5 está **não commitado** (15 arquivos modificados + arquivos novos não rastreados). Não há `LICENSE` apesar de `license = "MIT"` no workspace. Não há tag, release ou pacote.

**Veredito:** o HPSI v0.1 (toolkit) é candidato a release após reconciliação e fuzzing sustentado. O **HPSI Runtime permanece objetivo futuro, não comprovado** — não é possível declarar prontidão de inferência.

---

## 2. Método e limites da auditoria

**Método.** Auditoria somente-leitura sobre o working tree local:
- leitura integral de `README.md`, constituição (`.specify/memory/constitution.md`), specs 001 e 002 (`spec.md`/`plan.md`/`tasks.md`), e dos documentos em `docs/`;
- leitura de `crates/`, `apps/`, `tools/`, `tests/` e `.github/workflows/`;
- leitura integral do `RELATORIO-FASE-4.8.md` e das evidências em `.tmp-phase4/phase48/`, `.tmp-phase4/phase45-e2e/` e `.tmp-phase4/probes/`;
- verificação de existência, `grep` de identificadores, `git log --all -S`, `git stash list`, `git worktree list`, `git branch -a`, `git tag`;
- cálculo de SHA-256 dos artefatos recuperados.

**Limites:**
- Os resultados da FASE 4.8 (`cargo fmt/clippy/test`, `pytest`, `unittest`, `compileall`) são **históricos**: foram executados na sessão da FASE 4.8 e estão preservados em log. Nesta tarefa **não houve reexecução**. A validação aqui foi feita **lendo os logs**, não reexecutando.
- Sem acesso à rede: `git ls-remote origin` falhou (`fatal: remote helper 'https' aborted session`). O **registro publicado no GitHub não pôde ser verificado**.
- Não foram executados gates de build/teste nesta tarefa (proibido alterar/executar artefatos de produto a partir do escopo desta auditoria; a validação limita-se ao que os logs preservados comprovam).
- A afirmação sobre o conteúdo do formato baseia-se no **código**, não apenas na documentação. Onde só há documentação, isso é dito explicitamente.

---

## 3. Estado Git e preservação do workspace

Capturado em `.tmp-phase4/audit-evidence/01-repo-state.txt`.

- **Caminho absoluto:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-core-container`
- **HEAD completo:** `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b`
- **Índice:** vazio (`git diff --cached` = hash do arquivo vazio `e3b0c442…`).
- **`git status --short`:** 15 arquivos rastreados modificados (` M`) e 29 entradas não rastreadas (`??`).
- **Rastreados modificados:** `.github/workflows/ci.yml`, `.gitignore`, `apps/hpsi-cli/src/main.rs`, `apps/hpsi-cli/tests/cli.rs`, `crates/hpsi-ops/src/{activation,lib,model_import,model_import_writer,safetensors}.rs`, `docs/{format-v0.1,transformer-activation-capture}.md`, `tests/test_{capture_transformer_activations,validate_calibration_bundle}.py`, `tools/{capture_transformer_activations,validate_calibration_bundle}.py`.
- **`crates/hpsi-format/`:** **sem diff** — o formato v0.1 está intocado em relação ao HEAD.
- **Não rastreados (código):** `apps/hpsi-cli/src/orientation.rs`, `crates/hpsi-ops/src/{orientation,orient_tests}.rs`, `crates/hpsi-ops/examples/audit_reconstruction.rs`, `crates/hpsi-ops/tests/{embedding_contract_e2e,embedding_layout_parity,identity_alias_contract,identity_alias_parity,orientation_contract,reconstruction_regression}.rs`, `docs/orientation-policy.md`, `tests/fixtures/`, e ferramentas/testes `.py` das Fases 4.1–4.5. Também há backups `.bak` (`.20261104-143035.bak`, `.bak`) preservados.
- **`.tmp-phase4/` (não rastreado):** `RELATORIO-FASE-4.2/4.3/4.4/4.5/4.8.md`, `baseline/`, `phase45-e2e/`, `phase48/`, `probes/`, e o novo `audit-evidence/` desta tarefa.
- **`.tmp-phase4/RELATORIO-AUDITORIA-HPSI.md`:** **não existia** antes desta tarefa (confirmado: `NOT PRESENT`). Portanto não houve sobrescrita.

**Preservação:** nenhuma operação de `reset`, `clean`, `checkout --`, rebase, staging, commit, push, merge, tag ou deploy foi executada. O único artefato criado é este relatório e o diretório `audit-evidence/` com cópias de evidência textual (listagens e hashes), sem alterar originais.

---

## 4. Inventário das fases de auditoria conhecidas

| Fase | Relatório | Estado | Observação |
|---|---|---|---|
| 4.2 | `.tmp-phase4/RELATORIO-FASE-4.2.md` | Localizado | Papéis/orientação arquitetural (`TensorRole` em `hpsi-ops`) |
| 4.3 | `.tmp-phase4/RELATORIO-FASE-4.3.md` | Localizado | |
| 4.4 | `.tmp-phase4/RELATORIO-FASE-4.4.md` | Localizado | |
| 4.5 | `.tmp-phase4/RELATORIO-FASE-4.5.md` | Localizado | Cadeia E2E tied/untied |
| 4.6 | — | **NÃO LOCALIZADO** | Esperado por referência; ausente |
| 4.7 | — | **NÃO LOCALIZADO** | Ver §8 |
| 4.8 | `.tmp-phase4/RELATORIO-FASE-4.8.md` | Localizado | Validação; concluiu BLOCKED por ausência da 4.7 |
| Auditoria de prontidão | este arquivo | Criado agora | Consolidação |

Diretórios de evidência preservados: `.tmp-phase4/baseline/` (logs Cargo/pytest/unittest de fases anteriores), `.tmp-phase4/phase45-e2e/` (cadeia tied/untied), `.tmp-phase4/phase48/` (FASE 4.8), `.tmp-phase4/probes/` (fixtures e auditorias de papéis).

---

## 5. Resultados de validação da FASE 4.8, com proveniência

**Proveniência:** os números abaixo foram extraídos por leitura dos logs preservados em `.tmp-phase4/phase48/`. Eles são **resultados históricos da FASE 4.8**, não reexecuções desta auditoria.

### 5.1 Gates e suítes

| Gate | Log | Exit (no log) | Resultado (no log) |
|---|---|---|---|
| `cargo fmt --all -- --check` | `phase48/20-cargo-fmt.txt` | `FMT_EXIT=0` | sem divergências |
| `cargo clippy --workspace --all-targets -- -D warnings` | `phase48/21-cargo-clippy.txt` | `CLIPPY_EXIT=0` | `Finished` sem avisos |
| `cargo test --workspace --all-targets --no-fail-fast` | `phase48/22-cargo-test.txt` | `CARGO_TEST_EXIT=0` | **278 passed / 0 failed / 0 ignored** |
| `python -m pytest tests -q` | `phase48/60-pytest.txt` | `PYTEST_EXIT=0` | **205 passed** |
| `python -m unittest discover -s tests -p "test_*.py"` | `phase48/61-unittest.txt` | `UNITTEST_EXIT=0` | **Ran 109 tests — OK** |
| `python -m compileall -q tools tests` | `phase48/62-compileall.txt` | `COMPILEALL_EXIT=0` | sem saída |

Confirmação do total Rust: soma dos `test result: ok.` = **278**. Os números reportados foram **confirmados nos logs**.

### 5.2 Compatibilidade de leitor (forward-compat `user.tensor_roles`)

Log `phase48/30-forward-compat.txt`, `PROBE_EXIT=0`:

- Container com `user.tensor_roles` bem-formado, com tipo errado, e com subcampo desconhecido: `OPEN_OK`, `verify_all=true`, **payload inalterado**.
- `PAYLOAD_IDENTICAL=true baseline=[11,22,33,44] roles=[11,22,33,44]`.
- Metadados inválidos/incompletos rejeitados: `missing_format`, `missing_tensor_names`, `unknown_top_level`, `user_not_object`, `invalid_json`, `wrong_metadata_version` → `RAW_ERR`.
- Writer rejeita chave de topo desconhecida: `InvalidMetadata("custom writer metadata may contain only model, producer, and user")`.

### 5.3 Integridade e E2E (tied/untied)

| Item | tied | untied | Fonte |
|---|---|---|---|
| CRC32C (`verify`) | `OK: verified 22 CRC32C records` | `OK: verified 23 CRC32C records` | `phase48/40-verify-*.txt` |
| Auditor Rust — CRC32C | 22 | 23 | `phase48/50-rust-audit-*.txt` |
| Auditor Python — CRC32C | 22 | 23 | `phase48/51-python-audit-*.txt` |
| RAW byte-identical | `true` | `true` | idem |
| `findings` | 0 | 0 | idem |
| `cross-check vs Rust` | 0 discrepâncias | 0 discrepâncias | `phase48/51-python-audit-*.txt` |
| relL2 agregado | `0.6424893330105843` | `0.6424893330105843` | Rust/Python concordam |
| CLI `inspect` | exit 0 (21 tensores) | exit 0 (22 tensores) | `phase48/41-inspect-*.txt` |

### 5.4 Paridade Rust/Python (53 casos compartilhados)

`tests/fixtures/identity_alias_cases.json` = **19** casos; `tests/fixtures/embedding_layout_cases.json` = **34** casos; total **53**. Consumidos por suítes Rust (`identity_alias_parity.rs`, `embedding_layout_parity.rs`) e Python (`test_identity_alias_parity.py`, `test_embedding_layout_parity.py`), embutidas nos totais de 5.1.

### 5.5 Fuzzing

Alvos presentes: `fuzz/fuzz_targets/fuzz_header.rs`, `fuzz/fuzz_targets/fuzz_model_reader.rs`. CI tem job `fuzz-smoke` (apenas compilação) e workflow manual `fuzz.yml`. **Não localizados:** `fuzz/artifacts/` e `fuzz/corpus/` → **nenhum run sustentado registrado** neste working tree.

---

## 6. Capacidades efetivamente implementadas

Baseado em código localizado (não apenas documentação).

| Área | Estado | Evidência (código) |
|---|---|---|
| Container v0.1 — header 128 B, diretórios tensor 128 B / bloco 64 B / integridade 32 B | Implementado | `crates/hpsi-format/src/{header,tensor,block,integrity,region}.rs` |
| Metadata JSON bounded + validação de topo | Implementado | `crates/hpsi-format/src/metadata.rs` (sem qualquer `role`) |
| Leitor random-access sem ler payload | Implementado | `reader.rs` (`ModelReader::open`, `read_block`, `verify_all`) |
| Writer RAW + publicação verificada | Implementado | `writer.rs` (`ModelWriter`, `write_path`); **RAW-only** |
| Fontes de I/O | Implementado | `source.rs` (`FileSource`, `MemorySource`) |
| CLI | Implementado | `apps/hpsi-cli/src/main.rs` (`inspect`, `verify`, `calibrate`, `safetensors-inspect`, `safetensors-import`) |
| Importador Safetensors multi-tensor | Implementado | `crates/hpsi-ops/src/{safetensors,model_import,model_import_writer}.rs` |
| VQ codebooks + `matvec` direto (CPU) | Experimental | `crates/hpsi-ops/src/vq.rs` (`VqMatrix::matvec`, `HpsiVqExecutor::matvec_rows`) |
| Calibração de ativação (captura + validação) | Implementado (dados sintéticos) | `tools/capture_transformer_activations.py`, `tools/validate_calibration_bundle.py`, `crates/hpsi-ops/src/activation.rs` |
| Papel/orientação arquitetural (Fase 4.2) | Implementado | `crates/hpsi-ops/src/orientation.rs` (`TensorRole`, `RoleAssurance`, `audit_container`) |
| Auditores independentes | Implementado | `tools/audit_hpsi_container.py` (Python from-scratch) e `examples/audit_reconstruction.rs` (Rust) |
| Fuzzing | Parcial | alvos compilam; sem run sustentado |
| Forward de Transformer / atenção / KV cache / tokenizer | **AUSENTE** | `grep` por `forward|attention|softmax|kv.?cache|tokenizer|perplex` em `crates/`/`apps/` não retorna implementação |
| Kernels GPU | **AUSENTE** | nenhuma referência a CUDA/GPU |
| Decoders de codecs comprimidos | **AUSENTE** | ver §7 |
| Crates `hpsi-core/indexer/loader/cache/runtime` | **AUSENTE** | só existem `hpsi-format` e `hpsi-ops` + `hpsi-cli` |

Tamanho do código: `hpsi-format` 4.355 LOC · `hpsi-ops` 15.874 LOC · `hpsi-cli` 1.475 LOC · Rust total 21.704 LOC; Python (`tools/`+`tests/`) ≈ 7.291 LOC. Documentação: 9 arquivos em `docs/`, 2 specs, constituição.

---

## 7. Divergências entre especificação e código

| Documento | O que declara | Código real | Veredito |
|---|---|---|---|
| `docs/format-v0.1.md §7` | Codecs `ZSTD_FRAME`, `HPSI_CODEBOOK_V1`, `HPSI_LOW_RANK_V1`, `HPSI_LOOKUP_V1`, `HPSI_RESIDUAL_V1` | Nenhuma referência a esses identificadores nem a `zstd` em `crates/`/`apps/`; só RAW é emitido/produzido | **Divergente** (codecs reservados, sem decoder) |
| `docs/format-v0.1.md §4.2` | `tensor_role` em entradas de `user.source_tensors` | Implementado em `hpsi-ops::orientation`/`model_import_writer` (`"tensor_role"`), **não** em `hpsi-format::metadata` | Parcialmente alinhado (implementado em outra camada) |
| README §"Proposed .hpsi container" (Mathematical directory, Shared assets) | Seções lógicas previstas | v0.1 não possui "mathematical directory" nem "shared assets" como seções; VQ é exportado como tensores RAW | **Divergente** (documentado como proposta futura) |
| README §"Implementation status" | Menciona CI verde e VQ experimental | Confirmado por logs da 4.5/4.8 | Alinhado |
| README Roadmap M0–M7 | Marcos | Maioria não concluída (ver §12) | Alinhado (roadmap é aspiracional) |
| `specs/001` §7 (out of scope) | Exclui quantização, matvec, CUDA, Transformer, MoE | `hpsi-ops` implementa quantização/matvec (Feature 002), fora do escopo declarado da 001 | Consistente (features separadas) |

---

## 8. Lacunas da FASE 4.7

A FASE 4.7 (extensão `tensor_roles` em metadados do container) **não foi localizada** em nenhuma forma de implementação. Verificação:

| Procurado | Resultado |
|---|---|
| `.tmp-phase4/RELATORIO-FASE-4.7.md` | **NÃO LOCALIZADO** |
| `.tmp-phase4/RELATORIO-FASE-4.6.md` | **NÃO LOCALIZADO** |
| `tools/validate_tensor_roles.py` | **NÃO LOCALIZADO** |
| `tests/test_tensor_roles.py` | **NÃO LOCALIZADO** |
| `TensorRoleState` | **NÃO LOCALIZADO** em `crates/`/`apps/`/`tools/`/`tests/` |
| `Metadata::tensor_roles()` | **NÃO LOCALIZADO** |
| Export em `crates/hpsi-format/src/lib.rs` | **NÃO LOCALIZADO** (não há export de papel) |
| Apresentação na CLI `inspect` | **NÃO LOCALIZADO** (sem código de roles de metadata) |
| Commit/stash/worktree/branch com `tensor_roles` | **NÃO LOCALIZADO** (`git log --all -S"tensor_roles"` vazio; stash vazio; único worktree; só a branch de feature) |

**O que existe de fato (e não é a 4.7):**
1. `crates/hpsi-ops/src/orientation.rs` define `pub enum TensorRole` (linha 90) e `pub enum RoleAssurance` (linha 156) — camada de importação/orientação da **Fase 4.2**.
2. A chave `tensor_roles` aparece em ferramentas/testes **Python** de calibração e manifesto (`tools/capture_transformer_activations.py`, `tools/architecture_manifest_from_calibration.py`, `tools/validate_calibration_bundle.py`, `tools/architecture_oracle.py`, `tools/audit_hpsi_container.py` e testes correspondentes) — são papéis do **manifesto de calibração**, não metadados do container.
3. `crates/hpsi-ops/src/model_import_writer.rs` grava `"tensor_role"` (singular) por entrada de `user.source_tensors` — proveniência do importador, não a extensão `user.tensor_roles` proposta.

**Diferenciação exigida:**
1. **Código efetivamente encontrado:** `TensorRole`/`RoleAssurance` em `hpsi-ops`; `tensor_role` em `model_import_writer`.
2. **Documentação encontrada:** `docs/format-v0.1.md §4.2` (papel como metadado descritivo aditivo).
3. **Relatório histórico:** resumo da 4.7 afirma 3 arquivos alterados + 3 artefatos novos (não suportado pelo repositório).
4. **Implementação não localizada:** `TensorRoleState`, `Metadata::tensor_roles()`, `validate_tensor_roles.py`, `test_tensor_roles.py`, `RELATORIO-FASE-4.7.md`.

Conclusão: **o relatório publicado da 4.7 não é prova de implementação.** Não reimplementei a FASE 4.7 nesta tarefa.

---

## 9. Limitações do kernel VQ e ausência de runtime completo

**O que o kernel VQ faz (confirmado no código, `crates/hpsi-ops/src/vq.rs`):**
- Agrupa 8 pesos F32 adjacentes com codebooks de 16 entradas de 8 valores; 1 a 4 codebooks aditivos; 1 seletor de 4 bits por codebook/grupo.
- `VqMatrix::matvec` (linha 1065) pré-computa produtos internos entrada-grupo/centroide e faz gather por linha de saída, **sem reconstruir a matriz densa**.
- `HpsiVqExecutor::matvec_rows` (linha 1295) lê apenas blocos de índices que intersectam as linhas pedidas. `HpsiVqLayout`/`VqMatrix` exportam codebook e seletores como tensores HPSI.

**Limitações confirmadas:**
- É **matvec isolado**, não um forward de rede: não há atenção, MLP de Transformer, LayerNorm, KV cache, tokenizer nem geração de logits.
- **Não existe prova E2E de não reconstrução densa no nível de modelo** — a evidência existe no nível do kernel e nas auditorias de tensor isoladas.
- **Não há avaliação com checkpoints reais treinados.** As cadeias E2E (`phase45-e2e`) usam GPT-2 **sintético** (`n_layer=1`, `n_embd=16`, `vocab=10`, init aleatória).
- **Não há runtime, scheduler, cache, nem GPU.**

---

## 10. Análise dos benchmarks e limitações das métricas de compressão

Fonte: `docs/benchmark-vq.md` e `README.md`.

- Os experimentos usam **matriz sintética 256×256** e 16 vetores de entrada determinísticos. O próprio documento afirma: *"not representative of a production transformer layer"*.
- Erro relativo L2 held-out medido: **0,763030** (1 codebook) a **0,346410** (4 codebooks, greedy), e **0,303442** com beam search. Erro **alto** — o documento diz explicitamente que *"remains large"* e *"not a claim of acceptable neural-network quality"*.
- Compressão de artefato citada: ~13,23× (4 codebooks, 19.808 B) até ~43–49× (1 codebook), **incluindo** header/metadata/diretórios/codebook/seletores — mas sobre uma matriz pequena.
- Latências: `p50` do kernel VQ em runner compartilhado; **warm page cache**, não cold storage. O documento alerta que são *"illustrative rather than portable performance claims"*.
- Ajuste activation-aware reduziu erro *weighted* sintético (0,315561 → 0,132088) — mecanismo provado em dados **sintéticos**, não em camadas reais.
- **Conclusão:** nenhuma métrica de compressão do HPSI deve ser apresentada como resultado de modelo real ou de qualidade de produção. Comparações com FP16/INT4/INT2 e o *workload* 4096×4096 exigidos pelo PoC do README **não foram executados**.

---

## 11. Matriz de riscos

| # | Risco | Severidade | Evidência | Ação de fechamento |
|---|---|---|---|---|
| R1 | Trabalho das Fases 4.1–4.5 não commitado/publicado | **Bloqueador** | `git status`: 15 M + 29 ??; sem tag | Revisar e commitar; decidir branch alvo |
| R2 | Sem `LICENSE` apesar de `license = "MIT"` | **Bloqueador** | ausência de arquivo no topo | Adicionar licença de distribuição |
| R3 | FASE 4.7 ausente; relatório histórico descreve código inexistente | **Bloqueador** | §8 (todas as buscas NÃO LOCALIZADO) | Reimplementar ou retratar formalmente |
| R4 | Sem runtime de inferência (forward/atenção/KV cache) | **Bloqueador** | §6/§9 (grep sem implementação) | Desenvolver runtime (Etapa F) |
| R5 | Codecs comprimidos declarados sem decoder | **Alto** | `docs/format-v0.1.md §7` × ausência no código | Implementar ou marcar como reservado no doc |
| R6 | Erro VQ alto; sem avaliação em modelo real | **Alto** | §10; relL2 0,30–0,76 sintético | Etapa E (checkpoints reais + baselines) |
| R7 | Sem prova E2E de não reconstrução densa no nível de modelo | **Alto** | §9 | Instrumentar o forward futuro |
| R8 | Sem fuzzing sustentado | **Alto** | §5.5 (`fuzz/artifacts`,`fuzz/corpus` ausentes) | Etapa C (run com duração/cobertura) |
| R9 | Documentação à frente do código (`§4.2`, `§7`, "math directory") | **Alto** | §7 | Reconciliação documental |
| R10 | Sem empacotamento/release | **Médio** | sem `Dockerfile`/script/release | Empacotar o CLI no v0.1 |
| R11 | Sem safetensors shardados; escalares/zero rejeitados | **Médio** | README + código | Backlog de importador |
| R12 | Captura limitada a `Linear`; só segundos momentos diagonais | **Médio** | `docs/transformer-activation-capture.md` | Estender captura |
| R13 | Regras de schema pendentes (tabela axis-1 sem orientation) | **Médio** | `docs/orientation-policy.md §"Pending"` | Decisão de schema público |

---

## 12. Matriz de prontidão

| Marco (README) | % estimado | Situação |
|---|---|---|
| M0 — Fundação de engenharia | ~80% | constituição, specs, CI, estratégia de testes; falta evidência de release-gate |
| M1 — HPSI Core | ~85% | container/leitor/writer/CLI/CRC prontos; faltam fuzzing sustentado e release-gate |
| M2 — Motor matemático | ~35% | VQ codebook + matvec CPU; faltam low-rank, residual, lookup, outliers, decomposições |
| M3 — Benchmark PoC | ~25% | sintético; faltam FP16/INT4/INT2, 4096×4096, qualidade held-out |
| M4 — Otimização de runtime | ~5% | sem cache/scheduler/SIMD/GPU |
| M5 — Integração de modelo | ~20% | import/converter OK; inferência E2E ausente |
| M6 — Esparso/MoE | 0% | não iniciado |
| M7 — Compressão avançada | ~5% | codecs reservados, sem decoder |

Percentuais são **estimativas qualitativas** desta auditoria, não medições.

---

## 13. Caminho mínimo para release v0.1

Sequência **R → A → B → C → D → E → F** (apenas documentada; **nada executado** aqui).

- **R — Recuperação:** inventariar relatórios, logs, artefatos e estado Git (feito nesta auditoria; evidências em `.tmp-phase4/audit-evidence/`).
- **A — Reconciliação:** resolver documentação × código (§7/§9) e a divergência da FASE 4.7 (§8): reimplementar ou retratar.
- **B — Preparação:** revisar o trabalho local não commitado, decidir a licença de distribuição, e definir o escopo do pacote.
- **C — M1:** executar fuzzing sustentado com duração, corpus, cobertura e logs registrados.
- **D — v0.1:** publicar **apenas** container + importação + verificação + auditoria (toolkit). Sem inferência.
- **E — Pesquisa de qualidade:** comparar checkpoints reais contra FP16/INT4/INT2, incluindo workload 4096×4096, com held-out e métricas de tarefa.
- **F — Runtime:** desenvolver forward, atenção e a prova E2E de não reconstrução densa.

**Portão de saída do v0.1 (D):** R1, R2, R3–documentação, R5–documentação e R8 fechados.

---

## 14. Roadmap posterior (qualidade em modelos reais e runtime)

1. **Qualidade em modelo real (após E):** captura de ativações em camadas de atenção e MLP de um checkpoint local; avaliação de erro por camada e perplexidade; múltiplas seeds.
2. **Runtime (F):** forward completo de um Transformer causal pequeno; atenção; KV cache; tokenizer; instrumentação de memória e bytes lidos; prova de não reconstrução densa no nível do modelo.
3. **Otimização:** cache de blocos, scheduler, SIMD, depois GPU.
4. **Compressão avançada:** implementar decoders dos codecs reservados e comparar rate/distortion de forma reprodutível.
5. **Sparse/MoE (M6):** por último.

Critério transversal: nenhuma afirmação de qualidade/desempenho sem experimento reprodutível (constituição §1).

---

## 15. Inventário dos artefatos originais e SHA-256

Cálculo completo em `.tmp-phase4/audit-evidence/03-sha256-inventory.txt`. Hashes dos principais originais (não modificados):

**Relatórios históricos**

| Arquivo | SHA-256 |
|---|---|
| `.tmp-phase4/RELATORIO-FASE-4.2.md` | `56efe16273400a8a54c9170f3ab7dc260b6ea1e98478ee2872c030d4328eb39a` |
| `.tmp-phase4/RELATORIO-FASE-4.3.md` | `537cba5b2d48841966db45cef762dfa0353963e1a669490d6ca5dd1a520eb8b2` |
| `.tmp-phase4/RELATORIO-FASE-4.4.md` | `0e9c6f7beac4d5c0df118b9f24496e86bb40f46ac3ac45c0d291859819c3fe86` |
| `.tmp-phase4/RELATORIO-FASE-4.5.md` | `e1cfd7736510897c5704dd06448a6a07595665c3fb7d1fa2af48104c145a796b` |
| `.tmp-phase4/RELATORIO-FASE-4.8.md` | `d8fc8e78e36f33143e6a3b23c71366d8ebc9248179cb35f2d0c982e3428cda49` |

**Evidências FASE 4.8 (`.tmp-phase4/phase48/`)**

| Arquivo | SHA-256 |
|---|---|
| `20-cargo-fmt.txt` | `5afee92a0cf802fa66238c01a5c976e7bb2980ce1d5ec9ef3c40266faaae4dbc` |
| `21-cargo-clippy.txt` | `152bab6a19531099ea9ea90d6f361f6b4813affe237f42722cd50a27acf88556` |
| `22-cargo-test.txt` | `0c33c80ced67af29a85644e6d35588f7ce832db85f76fb8d70ec7d2d3e2d1e44` |
| `30-forward-compat.txt` | `6213c87346bf8f838fc52849924f5064b809aa1a0ba8026d3829cde92de34f2b` |
| `60-pytest.txt` | `9496c4dfa0f1731c52b6d387ba264717cb5fada174e984a27e098f5fe1330bde` |
| `61-unittest.txt` | `c8bd512b48754ce1c1ea299115052d84e5dce84cb0c6dad1074058b3814e1913` |
| `62-compileall.txt` | `7bb72cf45fed29e226497d7aa7fe5a63243ad45c74b50025455cda17cb1f31aa` |
| `00-initial-state.txt` | `c18d7d8a1046d0201cb86d1340da60f899587579088e8989b9f7fac8617ed39b` |
| `90-final-state.txt` | `ada4e24855c3d965ebb95c26c3998b3c6084d1a54952263d762cb0df067af1a7` |

(Los completos de verify/inspect/auditorias Rust/Python também em `03-sha256-inventory.txt`.)

**Containers e auditorias E2E**

| Arquivo | SHA-256 |
|---|---|
| `.tmp-phase4/phase45-e2e/gpt2-tied.hpsi` | `56b71fe25fc6b295677420ea0e1ef50a68002cbb9b1071783ed5de6580d5ca37` |
| `.tmp-phase4/phase45-e2e/gpt2-untied.hpsi` | `a484274d79ead83134d5be3bfeb70f6c82ad35b2ba6282df17101a115f9c58fc` |
| `.tmp-phase4/phase45-e2e/architecture-tied.json` | `5a1b5001c6965563b905ea6b3207cc3a4b1f0d91fa0b5588a5d774add71332b9` |
| `.tmp-phase4/phase45-e2e/architecture-untied.json` | `dca74b316e3a89858d297b68b489e867b98364995435f147cea08f3a5534c722` |

**Código-fonte-chave**

| Arquivo | SHA-256 |
|---|---|
| `crates/hpsi-format/src/metadata.rs` | `43200cb2135d578ac98b4aa6c596a81ee815cf914a8171e6bd1184d25c90cd53` |
| `crates/hpsi-format/src/lib.rs` | `352dc5eef8659284fc5b876808889170dae24b8c0896b24ac967970acb3e89da` |
| `apps/hpsi-cli/src/main.rs` | `866593a73ce6799c00eff520dca5d7927e0c48f35e82d4db481acffdd3928236` |
| `crates/hpsi-ops/src/orientation.rs` | `ebd98b36749d20c418270288325d6df70fa4a47845f7311ab6c104013b122550` |
| `crates/hpsi-ops/src/vq.rs` | `52297844a0ac379a1e0fc8367f6079c6743f8647ec7bea751a844b0bc2ab6899` |
| `crates/hpsi-ops/src/lib.rs` | `ecaa86a2ddc167b15e1f81ed1a732155de566825504e8023868746a10ee8fd67` |

**Fixtures de paridade**

| Arquivo | SHA-256 |
|---|---|
| `tests/fixtures/identity_alias_cases.json` | `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` |
| `tests/fixtures/embedding_layout_cases.json` | `62d5fe8cccf438b6091261d3919b36528a12a2c9515cd656425a34cbd9940d1f` |

**Ferramentas de auditoria/validação**

| Arquivo | SHA-256 |
|---|---|
| `tools/audit_hpsi_container.py` | `b4a39580976e14c3af17b4977950e5ba3f9b2f5a91bc9a9c8b9f5e427fe3c934` |
| `tools/architecture_oracle.py` | `db105574f6544aadcc30602d31c56272b1764992c196e2763a0ef48b9d49ddb6` |
| `tools/validate_calibration_bundle.py` | `9af19acf9c6250fe821e184cc54d196fe2d87556fb51b18d6d7269051a5aedad` |
| `tools/capture_transformer_activations.py` | `9ac654b9ab284788f90624c4d044395b6c6f44658dbf5e55aef89028b11f1b3a` |

**Hash do working tree (referência de preservação):** `git diff | sha256sum` = `96a15cc9577a0fb7b1ca4137dc99a467ee6b5bc1bc1910426d9fd4a6ec5cfc0d`; índice vazio = `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`.

---

## 16. Itens não localizados

| Item procurado | Status |
|---|---|
| `.tmp-phase4/RELATORIO-FASE-4.7.md` | **NÃO LOCALIZADO** |
| `.tmp-phase4/RELATORIO-FASE-4.6.md` | **NÃO LOCALIZADO** |
| `tools/validate_tensor_roles.py` | **NÃO LOCALIZADO** |
| `tests/test_tensor_roles.py` | **NÃO LOCALIZADO** |
| `TensorRoleState` | **NÃO LOCALIZADO** |
| `Metadata::tensor_roles()` | **NÃO LOCALIZADO** |
| Export de tipo de papel em `crates/hpsi-format/src/lib.rs` | **NÃO LOCALIZADO** |
| Apresentação de `tensor_roles` na CLI `inspect` | **NÃO LOCALIZADO** |
| `fuzz/artifacts/` (logs de run sustentado) | **NÃO LOCALIZADO** |
| `fuzz/corpus/` | **NÃO LOCALIZADO** |
| Arquivo `LICENSE` | **NÃO LOCALIZADO** |
| Decoders `ZSTD_FRAME` / `HPSI_CODEBOOK_V1` / `HPSI_LOW_RANK_V1` / `HPSI_LOOKUP_V1` / `HPSI_RESIDUAL_V1` | **NÃO LOCALIZADO** |
| Forward de Transformer / atenção / KV cache | **NÃO LOCALIZADO** |
| Avaliação com checkpoint real (perplexidade/tarefa) | **NÃO LOCALIZADO** |
| Registro publicado no GitHub (refs remotas) | **NÃO VERIFICADO** (sem rede: `git ls-remote` falhou) |
| `.tmp-phase4/RELATORIO-AUDITORIA-HPSI.md` (antes desta tarefa) | **NÃO LOCALIZADO** (criado agora) |

---

## 17. Veredito final

**Distinção explícita:**

- **HPSI v0.1 — toolkit de container, importação, verificação e auditoria:** **implementado e testado** (278 testes Rust, 205 pytest, 109 unittest; fmt/clippy/compileall exit 0; CRC32C e RAW byte-identical verificados; auditores Rust e Python com 0 discrepâncias). É **candidato a release** condicionado ao fechamento de R1 (commit), R2 (licença), R8 (fuzzing sustentado) e à reconciliação documental R9.
- **HPSI Runtime — inferência direta sobre representação compacta:** **objetivo futuro, não comprovado.** Não há forward completo, atenção, KV cache, prova E2E de não reconstrução densa em nível de modelo, avaliação em checkpoint real, nem decoders para os codecs comprimidos declarados.

**Não é possível declarar o HPSI pronto para inferência.** O único compute existente é um `matvec` VQ experimental em CPU sobre dados sintéticos, com erro relativo alto. Qualquer comunicação de release deve apresentar o v0.1 como **toolkit de formato/auditoria**, nunca como runtime de inferência, e não deve citar as razões de compressão sintéticas como resultado de modelo real.

**Recomendação:** seguir o caminho R→A→B→C→D para o v0.1 (toolkit) e manter E→F (qualidade real, depois runtime) como pesquisa, reavaliando o portão do v0.1 somente após R1/R2/R8/R9.

---

*Fim do relatório. Todas as evidências referenciadas existem no repositório local; números de teste são históricos (FASE 4.8), validados por leitura de logs, não por reexecução nesta tarefa.*
