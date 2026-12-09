# RELATÓRIO — RECONCILIAÇÃO PRÉ-RELEASE v0.1 (Etapa A)

**Artefato:** `.tmp-phase4/RELATORIO-RECONCILIACAO-PRE-RELEASE.md`
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-core-container`
**HEAD de referência:** `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` (confirmado, inalterado)
**Data:** 2026-11-06
**Natureza:** revisão técnica **somente-leitura**. Nenhum arquivo de produto, teste, spec, doc ou configuração foi criado, alterado, movido ou apagado.

---

## 1. Estado inicial e final do Git

Capturado em `.tmp-phase4/reconciliation-evidence/01-state.txt`.

| Item | Valor (início e fim da etapa) |
|---|---|
| Branch | `feat/hpsi-core-container` |
| HEAD | `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` |
| Índice (`git diff --cached`) | **vazio** (sha256 `e3b0c442…`, hash do arquivo vazio) |
| `git diff --stat` | 15 arquivos, `+3249 / −161` |
| sha256 do diff rastreado | `96a15cc9577a0fb7b1ca4137dc99a467ee6b5bc1bc1910426d9fd4a6ec5cfc0d` |
| Arquivos rastreados modificados (` M`) | 15 |
| Entradas não rastreadas (`??`) | 29 |
| `crates/hpsi-format/` | **sem diff** (formato v0.1 intocado) |
| Relatório de auditoria anterior | `.tmp-phase4/RELATORIO-AUDITORIA-HPSI.md`, sha256 `d2223356…` |
| `.tmp-phase4/RELATORIO-RECONCILIACAO-PRE-RELEASE.md` | **não existia** antes desta etapa (sem sobrescrita) |

**Comparação com a linha de base da auditoria de 06/11/2026:** idêntica — mesmo HEAD, mesma branch, mesmo conjunto de 15 modificados + 29 não rastreados, mesmo hash de diff `96a15cc9…`, índice vazio. **Nenhuma diferença registrada.** Nenhuma operação de `reset`, `clean`, `checkout --`, `restore`, rebase, staging, commit, push, merge, tag ou deploy foi executada. O único artefato novo é `reconciliation-evidence/` (evidência textual) e este relatório.

Os hashes `d2223356…` (auditoria) e `96a15cc9…` (diff) foram recalculados e coincidem com os registrados anteriormente.

---

## 2. Inventário dos arquivos locais

Line counts do working tree. "Fase" = origem predominante (4.1–4.5); "Toolkit" = necessário para o produto v0.1 (formato/import/verify/auditoria); "Runtime" = pertence ao objetivo futuro de inferência.

### 2.1 Arquivos rastreados modificados (15)

| Caminho | Fase | Finalidade | Deps | Testes | Impacto formato v0.1 | Toolkit | Runtime |
|---|---|---|---|---|---|---|---|
| `crates/hpsi-ops/src/orientation.rs` (1968 L) | 4.2–4.4 | Tabela normativa de papéis/layout, `validate_entry_layout`, `audit_container` | `activation`, `safetensors` | `orientation_contract`, `embedding_*`, `orient_tests` | nenhum (metadata `user`) | **sim** | não |
| `crates/hpsi-ops/src/model_import.rs` (641 L) | 4.2 | Plano de import + papéis (`apply_architecture_roles`) | `orientation`, `activation` | `reconstruction_regression`, CLI | nenhum | **sim** | não |
| `crates/hpsi-ops/src/model_import_writer.rs` (1759 L) | 4.2/4.5 | Escrita do container + `user.source_tensors` (`tensor_role`, `index_axis`) | `model_import`, `orientation`, `vq`, `hpsi-format` | CLI, e2e | nenhum (JSON em `user`) | **sim** | não |
| `crates/hpsi-ops/src/activation.rs` (451 L) | 4.2 (+base) | `ActivationCalibration`, `WeightOrientation` | `serde_json` | unit | nenhum | **sim** | não |
| `crates/hpsi-ops/src/safetensors.rs` (1170 L) | base + 4.x | Leitor Safetensors multi-dtype | `vq`, `hpsi-format` | `reconstruction_regression` | nenhum | **sim** | não |
| `crates/hpsi-ops/src/lib.rs` (38 L) | 4.2/4.4 | Reexports (papéis, layout, auditoria) | — | — | nenhum | **sim** | não |
| `apps/hpsi-cli/src/main.rs` (718 L) | 4.2 + base | Comandos; aplica papéis/arquitetura antes de escrever | hpsi-ops | `cli.rs` | nenhum | **sim** | não |
| `apps/hpsi-cli/tests/cli.rs` (571 L) | base + 4.x | Integração CLI | — | ele mesmo | nenhum | **sim** | não |
| `docs/format-v0.1.md` (309 L) | 4.2 | §4.1 proveniência, §4.2 papel aditivo | — | — | documental | **sim** | não |
| `docs/transformer-activation-capture.md` (167 L) | 4.2/4.5 | Contrato de captura; papel por classe; bundle v2 | — | — | documental | **sim** | não |
| `tools/capture_transformer_activations.py` (934 L) | 4.5 | Captura por identidade; bundle v2 | torch/transformers (externo) | `test_capture_*` | nenhum | **sim** | não |
| `tools/validate_calibration_bundle.py` (333 L) | 4.5 | Valida bundle v1/v2 (recomputa integridade) | — | `test_validate_*` | nenhum | **sim** | não |
| `tests/test_capture_transformer_activations.py` (565 L) | 4.5 | Testes da captura | — | — | — | **sim** | não |
| `tests/test_validate_calibration_bundle.py` (431 L) | 4.5 | Testes do validador | — | — | — | **sim** | não |
| `.github/workflows/ci.yml` | base | CI (jobs Python, format, rust, vq-benchmark, fuzz-smoke) | — | — | nenhum | **sim** | não |
| `.gitignore` | base | Ignora `/target`, fuzz, `__pycache__` | — | — | — | **sim** | não |

### 2.2 Arquivos não rastreados de código/teste/doc (produto)

| Caminho | Fase | Finalidade | Deps | Testes relacionados | Impacto formato | Toolkit | Runtime |
|---|---|---|---|---|---|---|---|
| `crates/hpsi-ops/src/orient_tests.rs` (603 L) | 4.2–4.4 | Testes de unidade de orientação | `orientation` | — | nenhum | sim | não |
| `crates/hpsi-ops/examples/audit_reconstruction.rs` (1180 L) | 4.2–4.5 | Auditor Rust e2e (reconstrói, compara RAW) | hpsi-ops | executado na cadeia | nenhum | **sim** | não |
| `apps/hpsi-cli/src/orientation.rs` (186 L) | 4.2 | Render do audit no CLI | hpsi-ops | `cli.rs` | nenhum | **sim** | não |
| `crates/hpsi-ops/tests/orientation_contract.rs` (1708 L) | 4.2/4.4 | Contrato de orientação | hpsi-ops | — | nenhum | sim | não |
| `crates/hpsi-ops/tests/reconstruction_regression.rs` (768 L) | 4.4 | Regressão de reconstrução/Conv1D/RAW | hpsi-ops | — | nenhum | sim | não |
| `crates/hpsi-ops/tests/embedding_contract_e2e.rs` (755 L) | 4.4 | e2e de embeddings (§6) | hpsi-ops | — | nenhum | sim | não |
| `crates/hpsi-ops/tests/identity_alias_contract.rs` (886 L) | 4.5 | Contrato identidade/alias (tied/untied) | hpsi-ops | — | nenhum | sim | não |
| `crates/hpsi-ops/tests/embedding_layout_parity.rs` (191 L) | 4.4 | Metade Rust da paridade | fixture JSON | — | nenhum | sim | não |
| `crates/hpsi-ops/tests/identity_alias_parity.rs` (163 L) | 4.5 | Metade Rust da paridade | fixture JSON | — | nenhum | sim | não |
| `tools/audit_hpsi_container.py` (1890 L) | 4.2/4.4 | Auditor independente (from scratch) | numpy | `test_audit_*` | nenhum | **sim** | não |
| `tools/architecture_oracle.py` (356 L) | 4.4 | Oráculo puro (sem torch) | — | `test_architecture_oracle` | nenhum | **sim** | não |
| `tools/architecture_manifest_from_calibration.py` (243 L) | 4.2/4.5 | Deriva manifesto (papéis/aliases/evidência) | — | `test_capture_identity_manifest` | nenhum | **sim** | não |
| `tools/eval_hpsi_parity.py` (476 L) | 4.2–4.4 | Paridade por identidade | torch (externo) | manual | nenhum | recomendado | não |
| `tests/fixtures/embedding_layout_cases.json` (367 L) | 4.4 | 34 casos compartilhados | — | paridade | nenhum | sim | não |
| `tests/fixtures/identity_alias_cases.json` (520 L) | 4.5 | 19 casos compartilhados | — | paridade | nenhum | sim | não |
| `tests/test_architecture_oracle.py` (398 L) | 4.4 | Testes do oráculo | — | — | — | sim | não |
| `tests/test_audit_hpsi_container.py` (936 L) | 4.2/4.4 | Testes do auditor | — | — | — | sim | não |
| `tests/test_capture_identity_manifest.py` (367 L) | 4.5 | Testes do derivador | — | — | — | sim | não |
| `tests/test_embedding_layout_parity.py` (187 L) | 4.4 | Metade Python da paridade | — | — | — | sim | não |
| `tests/test_identity_alias_parity.py` (175 L) | 4.5 | Metade Python da paridade | — | — | — | sim | não |
| `docs/orientation-policy.md` (271 L) | 4.2–4.4 | Política de orientação/papéis (18 códigos) | — | — | documental | **sim** | não |
| `Cargo.lock` | base | Lock do workspace | — | — | — | **sim** | não |

### 2.3 Não rastreados auxiliares / não distribuíveis

| Caminho | Classificação | Observação |
|---|---|---|
| `prepare_gpt2_test.py` (1382 B) | Scratch de fixture | Gera fixture GPT-2 sintético; **não** necessário ao release |
| `tests/test_capture_transformer_activations.py.20261104-143035.bak` | Backup | Preservar; não distribuir |
| `tests/test_validate_calibration_bundle.py.bak` | Backup | Preservar; não distribuir |
| `tools/capture_transformer_activations.py.20261104-143035.bak` | Backup | Preservar; não distribuir |
| `.tmp-phase4/`, `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/` | Scratch/evidência | Preservar; não distribuir |
| `.venv-capture/` | Ambiente Python | Auto-ignorado pelo `.gitignore` do próprio venv (`*`); **não** entra no Git nem no pacote |

> Observação: `crates/hpsi-format/` **não** aparece em nenhuma lista de modificados — o formato v0.1 está intacto.

---

## 3. Mapa de dependências das Fases 4.1–4.5

Derivado das dependências reais de código (imports) e da ordem de fechamento registrada no Relatório 4.4 §"closure". Uma seleção parcial que quebre estes grupos deixa o projeto inconsistente ou sem compilar.

**Grupo G1 — Núcleo de orientação/papel (compilação obrigatória em bloco):**
`crates/hpsi-ops/src/orientation.rs` → `crates/hpsi-ops/src/lib.rs` (reexports) → `crates/hpsi-ops/src/model_import.rs` → `crates/hpsi-ops/src/model_import_writer.rs`. `model_import` importa `orientation::{ArchitectureFacts, TensorRole}`; `model_import_writer` importa `orientation::TensorRole`. **Não separar.**

**Grupo G2 — Geometria do importador:** `crates/hpsi-ops/src/activation.rs` (`WeightOrientation`) e `crates/hpsi-ops/src/safetensors.rs` alimentam `model_import`/`model_import_writer`/`vq`. Se G1 entrar, G2 também entra.

**Grupo G3 — CLI:** `apps/hpsi-cli/src/main.rs` declara `mod orientation;` → depende de `apps/hpsi-cli/src/orientation.rs` e de `hpsi-ops::{audit_container, ...}`. `main.rs` **não compila** sem `apps/hpsi-cli/src/orientation.rs`.

**Grupo G4 — Auditores/paridade (dados):** `tests/fixtures/embedding_layout_cases.json` (34) e `tests/fixtures/identity_alias_cases.json` (19) são lidos por `embedding_layout_parity.rs` + `test_embedding_layout_parity.py` e `identity_alias_parity.rs` + `test_identity_alias_parity.py`. Remover uma fixture quebra as duas metades.

**Grupo G5 — Cadeia de captura/manifesto (Python):** `tools/capture_transformer_activations.py` (bundle v2) → `tools/validate_calibration_bundle.py` → `tools/architecture_manifest_from_calibration.py` → `crates/hpsi-ops` (leitura do manifesto). `tools/architecture_oracle.py` é consumido por `tools/audit_hpsi_container.py` e `tools/eval_hpsi_parity.py`.

**Grupo G6 — Documentação acoplada:** `docs/format-v0.1.md §4.2` ↔ `docs/orientation-policy.md` ↔ `docs/transformer-activation-capture.md` descrevem o mesmo contrato; alterar um exige revisar os outros.

**Grupo G7 — Testes de contrato:** `orientation_contract.rs`, `reconstruction_regression.rs`, `embedding_contract_e2e.rs`, `identity_alias_contract.rs`, `orient_tests.rs` dependem de G1–G4 e do `vq.rs` já commitado.

**Conclusão:** o conjunto das Fases 4.1–4.5 é **atômico** para efeito de commit: G1–G7 devem ser commitados juntos (ou o build/testes quebram). Os `.bak`, `prepare_gpt2_test.py` e `.tmp-*` são independentes e não pertencem ao commit de produto.

---

## 4. Análise completa da Fase 4.7

**Fatos verificados (ver `.tmp-phase4/audit-evidence/02-phase47-divergence.txt`):**

| Busca | Resultado |
|---|---|
| `TensorRoleState` | **NÃO LOCALIZADO** |
| `Metadata::tensor_roles()` / `fn tensor_roles` em Rust | **NÃO LOCALIZADO** |
| Export de papel em `crates/hpsi-format/src/lib.rs` | **NÃO LOCALIZADO** |
| `tensor_roles` na CLI `inspect` | **NÃO LOCALIZADO** |
| `tools/validate_tensor_roles.py` | **NÃO LOCALIZADO** |
| `tests/test_tensor_roles.py` | **NÃO LOCALIZADO** |
| `.tmp-phase4/RELATORIO-FASE-4.7.md` / `-4.6.md` | **NÃO LOCALIZADO** |
| commit/stash/worktree/branch com `tensor_roles` | **NÃO LOCALIZADO** (`git log --all -S"tensor_roles"` vazio; stash vazio; worktree único; só a branch de feature) |
| `user.tensor_roles` como array **lido pelo container** | **NÃO LOCALIZADO** |

**O que existe e se confunde com "tensor_roles":**

1. `crates/hpsi-ops/src/orientation.rs:90` — `pub enum TensorRole` e `:156` `pub enum RoleAssurance` (camada **hpsi-ops**, Fase 4.2).
2. `crates/hpsi-ops/src/model_import_writer.rs:779` — grava `"tensor_role"` (singular) por entrada de `user.source_tensors`.
3. `tools/capture_transformer_activations.py:475` e demais ferramentas Python — emitem `"tensor_roles"` (plural) no **bundle de calibração / manifesto de arquitetura** (fora do container).
4. `docs/transformer-activation-capture.md:80` — exemplo de `"tensor_roles": [...]` no **bundle v2**, não em metadata de container.
5. `docs/format-v0.1.md §4.2` — documenta `tensor_role` (singular) **por entrada de `user.source_tensors`** (aditivo), não um array `user.tensor_roles`.

### Respostas técnicas

1. **A extensão `user.tensor_roles` é necessária para o toolkit v0.1?** **Não.** Import, escrita, leitura, verificação e auditoria funcionam e estão verdes sem ela.
2. **A informação já pode ser representada suficientemente pelo manifesto de calibração + proveniência?** **Sim.** A cadeia tied/untied comprova: o container registra o papel de *codificação* em `user.source_tensors[*].tensor_role` (+`index_axis`,`weight_orientation`,`orientation_source`); a identidade completa (múltiplos papéis, aliases, `role_evidence`) vive no manifesto de arquitetura e é reportada pelos dois auditores como `architecture_roles`/`architecture_aliases`/`role_evidence`.
3. **Há perda de informação relevante ao importar/exportar/verificar/auditar?** O container sozinho **não** enumera todos os papéis/aliases de um parâmetro amarrado — mas isso é **decisão explícita e documentada**, não perda acidental (`docs/orientation-policy.md` §"What the container records for a tied parameter": *"v0.1 stores one `tensor_role` token per source entry … Giving the container a second role slot would be a public schema change and is not done here"*). Nenhuma auditoria falha por isso.
4. **O formato v0.1 atual preserva os dados necessários sem alterar a estrutura física?** **Sim.** Toda essa informação vive no namespace `user` (JSON descritivo já permitido); `git diff -- crates/hpsi-format` está vazio e nenhum campo público foi criado/renomeado.
5. **A extensão proposta é compatível com leitores antigos?** **Sim, se um dia existir.** O probe de forward-compat da FASE 4.8 (`phase48/30-forward-compat.txt`) mostra que o leitor atual aceita e **ignora** `user.tensor_roles` (bem-formado, tipo errado e subcampo desconhecido), com `verify_all=true` e payload inalterado. Mas isso prova a *segurança* da forma, não a necessidade dela.
6. **A ausência da 4.7 compromete alguma funcionalidade anunciada?** **Não.** Nenhum documento promete um array `user.tensor_roles` de container; os papéis anunciados estão cobertos por `user.source_tensors[*].tensor_role` (implementado) e pelo manifesto (implementado).

---

## 5. Decisão recomendada sobre a Fase 4.7

### Alternativa A — Retratação formal (RECOMENDADA)

Reconhecer que a implementação histórica da Fase 4.7 **não está presente** e manter o escopo v0.1 **sem** a extensão `user.tensor_roles`.
Passos documentais (não executados aqui): (a) registrar que o resumo da 4.7 não corresponde ao repositório; (b) confirmar que nenhum documento promete `user.tensor_roles` de container — **verificado: nenhum**; (c) manter `docs/format-v0.1.md §4.2` (per-entry `tensor_role`, que está implementado) e `docs/orientation-policy.md` (que já explica a decisão de papel único). Não há arquivo de relatório 4.7 a corrigir.

### Alternativa B — Reimplementação (NÃO recomendada agora)

Se um dia for necessário ter identidade arquitetural **somente no container**, especificar (sem executar):
- `crates/hpsi-format/src/metadata.rs`: `TensorRoleState` + `Metadata::tensor_roles()` lendo `user.tensor_roles`;
- `crates/hpsi-format/src/lib.rs`: export;
- `apps/hpsi-cli/src/main.rs`: render no `inspect`;
- `tools/validate_tensor_roles.py` + `tests/test_tensor_roles.py` + fixture de paridade Rust↔Python;
- `docs/format-v0.1.md`: nova subseção; e reconciliação com `weight_orientation`/`index_axis`.
- Riscos: duplicar a fonte da verdade (manifesto), introduzir contradição com `docs/orientation-policy.md` (que recusa um segundo slot), e criar schema público sem consumidor que o exija.

### Comparação e recomendação

| Critério | A (retratação) | B (reimplementação) |
|---|---|---|
| Necessidade para o toolkit v0.1 | nenhuma | não demonstrada |
| Consistência com a política documentada | **alta** (a política já recusa o 2º slot) | risco de contradição |
| Risco de schema público | nenhum | médio |
| Custo | documental | código+testes+docs |
| Compatibilidade com leitores antigos | n/a | segura (aditiva) |

**Recomendação: Alternativa A.** A informação exigida por importação/verificação/auditoria já é representada e comprovada ponta-a-ponta pela proveniência (`user.source_tensors[*].tensor_role`) + manifesto de arquitetura; a extensão `user.tensor_roles` é redundante para o v0.1 e contraria a política vigente de papel único por entrada. Reabrir como Alternativa B apenas se surgir um consumidor que precise de identidade multi-papel **sem** manifesto externo.

---

## 6. Matriz de divergências da especificação

| # | Tema | Documentação afirma | Código faz | Risco ao consumidor | Correção | Bloqueia v0.1? |
|---|---|---|---|---|---|---|
| D1 | Codecs (D1a `ZSTD_FRAME`) | `docs/format-v0.1.md §7`: codec 2 = Zstandard, "decoder must enforce output limits" | **nenhum** decoder (`grep zstd/decompress` vazio); writer emite só RAW | consumidor pode supor que ZSTD é suportado | deixar explícito "definido, sem decoder no v0.1" (o doc já diz "no production decoder in Feature 001" para o codec 3) | **Não** (documental) |
| D2 | Codecs reservados (3–6) | CODEBOOK/LOW_RANK/LOOKUP/RESIDUAL "reserved experimental" | nenhuma implementação | nenhum se lido como reservado | manter rótulo "reserved" | Não |
| D3 | Metadata e papéis | `§4.2` `tensor_role` por entrada de `user.source_tensors` | **implementado** (`model_import_writer`, `orientation`) | nenhum | nenhuma | Não |
| D4 | `user.tensor_roles` (array) | **não documentado** em nenhum lugar | **ausente** | o resumo histórico da 4.7 pode induzir a erro | retratação (§5) | Não |
| D5 | Mathematical directory / shared assets | README (design alvo) | não existem como seções; VQ é exportado como tensores RAW | leitor do README pode achar que são seções do formato | marcar como "proposta futura" (o README já diz "target layout") | Não |
| D6 | VQ / matvec | README/benchmark: experimental, erro alto | **implementado** experimentalmente (CPU) | confundir com runtime de modelo | manter aviso "experimental" | Não |
| D7 | Importação Safetensors | README: 22 dtypes, raw-preserve/reject, sem shards, escalares/zero rejeitados | **implementado** com essas limitações | expectativa de suporte a shards | manter limitações visíveis | Não |
| D8 | Leitura/escrita | "RAW-only writer" | **RAW-only** de fato | nenhum | nenhuma | Não |
| D9 | Compatibilidade/versão | header `0.1`, flags reservados, rejeição de versão desconhecida | **implementado** (`header.rs`, `region.rs`) | nenhum | nenhuma | Não |
| D10 | Multi-papel no container | `orientation-policy.md`: um `tensor_role` por entrada; 2º slot não feito | **consistente** (papel único) | nenhum | nenhuma | Não |

**Síntese:** a divergência material é D1/D5 (documentação à frente do código em pontos **não prometidos como implementados**) e D4 (resumo histórico sem lastro). Nenhuma **bloqueia** o v0.1, mas D1 e D5 devem ser ajustadas na documentação para não induzir consumidores.

---

## 7. Análise da licença

- **Configuração no Cargo:** `[workspace.package] license = "MIT"`; `hpsi-format`/`hpsi-cli` usam `license.workspace = true`; `hpsi-ops` declara `license = "MIT"` no próprio `Cargo.toml`.
- **Arquivo `LICENSE`:** **NÃO LOCALIZADO.** Declarar MIT no metadado **não** substitui o texto da licença para distribuição.
- **Dependências (de `Cargo.lock`, verificadas no registry local):**

| Pacote | Licença (verificada) |
|---|---|
| serde, serde_core, serde_json | `MIT OR Apache-2.0` |
| itoa | `MIT OR Apache-2.0` |
| memchr | `Unlicense OR MIT` |
| zmij | `MIT` |
| serde_derive, proc-macro2, quote, syn, unicode-ident | **NÃO VERIFICADO** neste host (não extraídos no registry) |
| libfuzzer-sys (fuzz) | **NÃO VERIFICADO** (fuzz não compilado neste host) |

- **Código de terceiros vendorizado:** nenhum (`find` por `vendor/`, `third_party/` = vazio).
- **Python:** `torch`/`transformers`/`numpy`/`pytest` estão apenas em `.venv-capture` (auto-ignorado, Anexo §2.3) e/ou são dependências do ambiente do usuário; **não** são redistribuídas com o HPSI. As licenças Python (BSD/Apache conforme o caso) aplicam-se ao ambiente do usuário, não ao pacote HPSI — mas não foram auditadas nesta etapa.
- **Links externos** (Spec Kit, Skill Issue) são referências, não conteúdo embarcado.
- **Atribuição:** dependências Apache-2.0 exigem, se a opção Apache for usada na redistribuição binária, o texto da licença e o tratamento de `NOTICE`.

**Recomendação de licença e passos (juridicamente responsáveis):**
1. Decidir a licença do **projeto**: manter **MIT** ou adotar dual **`MIT OR Apache-2.0`** (norma do ecossistema Rust, compatível com a cadeia atual).
2. Adicionar `LICENSE` (e `NOTICE`/`THIRD-PARTY-NOTICES` se dual) com o texto escolhido.
3. Gerar o inventário de licenças de dependências com `cargo-license`/`cargo-deny` e confirmar ausência de copyleft incompatível.
4. Verificar as licenças não confirmadas (`serde_derive`, `proc-macro2`, `quote`, `syn`, `unicode-ident`, `libfuzzer-sys`).
5. Auditar separadamente as licenças Python **apenas** se for distribuído algum artefato Python (o pacote v0.1 é Rust + scripts; os scripts não embarcam `torch`).

**Não criar o arquivo de licença nesta etapa.**

---

## 8. Portões de release — HPSI Toolkit v0.1

| # | Portão | Estado atual | Evidência | Bloqueia? |
|---|---|---|---|---|
| T1 | Formato e integridade (header, diretórios, CRC32C, rejeição de hostis) | pronto | 278 testes Rust; `verify` 22/23 CRC | Não |
| T2 | Importação Safetensors (plano determinístico, raw/reject) | pronto | `model_import*`, e2e | Não |
| T3 | CLI (`inspect`,`verify`,`calibrate`,`safetensors-inspect`,`safetensors-import`) | pronto | `cli.rs` 15 testes | Não |
| T4 | Auditoria independente (Python from-scratch + Rust) | pronto | 0 discrepâncias | Não |
| T5 | Compatibilidade (forward-compat; versão; flags) | pronto (validado) | `phase48/30-forward-compat.txt` | Não |
| T6 | Documentação (formato/orientação/import/captura) | quase pronta | revisar D1/D5 | **Sim, se não ajustada** |
| T7 | Licença (`LICENSE` + avisos de terceiros) | **ausente** | §7 | **Sim** |
| T8 | Fuzzing sustentado (duração, corpus, cobertura, logs) | **ausente** | sem `fuzz/artifacts`,`fuzz/corpus` | **Sim** |
| T9 | Testes reexecutados no estado exato da release | não nesta etapa | logs históricos | **Sim** (reexecutar antes de publicar) |
| T10 | Trabalho local revisado/commitado | **não commitado** | 15 M + 29 ?? | **Sim** |
| T11 | Empacotamento e instalação verificáveis | **ausente** | sem release/Docker/script | **Sim** |
| T12 | Escopo público inequívoco (não promete inferência) | atende | README "Early-stage"/"no inference claim" | Não |

**Portão de saída do v0.1:** T1–T5 e T12 atendidos; **T7, T8, T9, T10, T11 e o ajuste T6 são obrigatórios** antes de publicar.

---

## 9. Critérios do futuro HPSI Runtime (não bloqueiam o toolkit)

O toolkit pode ser publicado sem o runtime **desde que o escopo público não prometa inferência**. Critérios para o runtime (futuro):
- forward completo de um Transformer causal pequeno;
- atenção implementada;
- KV cache;
- tokenizer;
- execução **sem** reconstrução densa, com instrumentação de memória/bytes lidos;
- avaliação com checkpoint real treinado (erro por camada, perplexidade);
- desempenho e qualidade mensuráveis (baselines FP16/INT4/INT2; workload 4096×4096).

Estado atual: **nenhum** destes comprovado. O único compute é `matvec` VQ experimental em CPU (§D6).

---

## 10. Plano de execução ordenado

Classificação: **[OBR]** obrigatória v0.1 · **[REC]** recomendada v0.1 · **[BL]** backlog pós-release · **[RT]** exclusiva do runtime. **Nada aqui foi executado.**

| Ordem | Ação | Arquivos envolvidos | Depende de | Aceitação | Classificação |
|---|---|---|---|---|---|
| 1 | Revisar o conjunto atômico G1–G7 e preparar commit | todos de §2.1/§2.2 (exceto `.bak`/scratch) | — | `cargo fmt/clippy/test` + pytest/unittest verdes no estado commitado | **[OBR]** |
| 2 | Retratação formal da Fase 4.7 (§5) | notas internas (sem código) | 1 | nenhuma promessa de `user.tensor_roles` de container | **[OBR]** |
| 3 | Ajustar documentação D1/D5 (codecs; math-directory como proposta) | `docs/format-v0.1.md`, `README.md` | 2 | leitor não infere suporte inexistente | **[OBR]** |
| 4 | Decidir licença e adicionar `LICENSE` (+ `NOTICE` se dual) | novo `LICENSE`; `Cargo.toml` se mudar | — | `cargo license`/`cargo deny` sem copyleft | **[OBR]** |
| 5 | Adicionar `Cargo.lock` ao controle de versão | `Cargo.lock` | 1 | lock rastreado | **[OBR]** |
| 6 | Fuzzing sustentado (duração, corpus, cobertura, logs) | `fuzz/`, `.github/workflows/fuzz.yml` | 1 | run com duração registrada e sem crash | **[OBR]** |
| 7 | Reexecutar T9 no estado exato da release | — | 1 | fmt/clippy/test/pytest/unittest/compileall exit 0 | **[OBR]** |
| 8 | Empacotamento/instalação verificável (binário/instalação) | novo empacotamento | 6,7 | instalação reproduzível | **[OBR]** |
| 9 | Varrer terminologia/"early-stage" e disclaimer de não-inferência | `README.md`, `docs/*` | 3 | escopo inequívoco | **[REC]** |
| 10 | Ampliar cobertura de limites de recurso do parser | `crates/hpsi-format`, testes | 1 | casos adversariais cobertos | **[REC]** |
| 11 | Suporte a Safetensors shardados; escalares/zero | `hpsi-ops` | 1 | novas fixtures | **[BL]** |
| 12 | Decoders de codecs (ZSTD/codebook/etc.) | `hpsi-format`/`hpsi-ops` | 8 | codecs testados | **[BL]** |
| 13 | Avaliação em checkpoint real (held-out, perplexidade) | `tools/`, `hpsi-ops` | — | métricas reprodutíveis | **[RT]/[BL]** |
| 14 | Forward, atenção, KV cache, tokenizer | novo crate de runtime | 13 | e2e sem reconstrução densa | **[RT]** |
| 15 | GPU/SIMD | runtime | 14 | benchmarks | **[RT]** |

---

## 11. Riscos e decisões pendentes

| # | Risco / decisão | Severidade | Fechamento |
|---|---|---|---|
| P1 | Trabalho não commitado (15 M + 29 ??); seleção parcial quebra G1–G7 | **Alta** | Ação 1 |
| P2 | Sem `LICENSE` | **Alta** | Ação 4 |
| P3 | Sem fuzzing sustentado | **Alta** | Ação 6 |
| P4 | Divergência D1/D5 na documentação | Média | Ação 3 |
| P5 | Sem empacotamento/instalação | Média | Ação 8 |
| P6 | `Cargo.lock` não rastreado | Média | Ação 5 |
| P7 | Licenças de dependências não confirmadas | Média | Ação 4 |
| P8 | Sem reexecução de gates no estado final | Média | Ação 7 |
| P9 | Pode existir expectativa de `user.tensor_roles` (rumor da 4.7) | Média | Ação 2 |
| P10 | Sem avaliação em modelo real | Baixa p/ toolkit / Alta p/ runtime | Ações 13–15 |
| P11 | Regra de schema pendente (tabela axis-1 sem orientação) | Baixa | Backlog |
| **Decisão A** | Manter ou não a extensão `user.tensor_roles` | — | Recomendado: **retratação (A)**; reabrir só com consumidor |
| **Decisão B** | Licença final (MIT vs MIT OR Apache-2.0) | — | Responsável pelo projeto |
| **Decisão C** | Escopo público: publicar v0.1 como **toolkit** (sem inferência) | — | Responsável pelo projeto |
| **Decisão D** | Incluir `tools/eval_hpsi_parity.py` (requer torch) no pacote ou como extra | — | Responsável pelo projeto |

---

## 12. Hashes SHA-256 dos artefatos relevantes

Completos em `.tmp-phase4/reconciliation-evidence/02-sha256-fase-files.txt` (35 arquivos).

**Código Rust (working tree):**

| Arquivo | SHA-256 |
|---|---|
| `apps/hpsi-cli/src/main.rs` | `866593a73ce6799c00eff520dca5d7927e0c48f35e82d4db481acffdd3928236` |
| `apps/hpsi-cli/src/orientation.rs` | `fdccd32b0351ff0dfa71542d0e8e1ab6e59065ae4823e3ff55a973b4745006ba` |
| `crates/hpsi-ops/src/orientation.rs` | `ebd98b36749d20c418270288325d6df70fa4a47845f7311ab6c104013b122550` |
| `crates/hpsi-ops/src/model_import.rs` | `2624fe1ebcf89ad295fedff3e63f976aef0aa49a2105cf70f2ffef30df453a70` |
| `crates/hpsi-ops/src/model_import_writer.rs` | `947bca2b5b2db3bca2502136661f1b12fda3bcdc9bdccc18c329abeb8c0e6f8c` |
| `crates/hpsi-ops/src/safetensors.rs` | `3119939613b451a328c2eb76202b8f6aca78c277939ee0f771f862c346e5b892` |
| `crates/hpsi-ops/src/activation.rs` | `858140538bacbec5d13afec44e54bcd985c2ba317b6392770e2995a5f3456162` |
| `crates/hpsi-ops/src/lib.rs` | `ecaa86a2ddc167b15e1f81ed1a732155de566825504e8023868746a10ee8fd67` |
| `crates/hpsi-ops/src/orient_tests.rs` | `281637944d10b31dd1997dd67b9cbd6fcfd2358b95e6f847033810651d09c6db` |
| `crates/hpsi-ops/examples/audit_reconstruction.rs` | `db0c7be47fec4339f58468dc07d672a096db4c58024aab2e210e9adfb55f1e81` |
| `crates/hpsi-format/src/metadata.rs` | `43200cb2135d578ac98b4aa6c596a81ee815cf914a8171e6bd1184d25c90cd53` |
| `crates/hpsi-format/src/lib.rs` | `352dc5eef8659284fc5b876808889170dae24b8c0896b24ac967970acb3e89da` |

**Documentação:**

| Arquivo | SHA-256 |
|---|---|
| `docs/format-v0.1.md` | `45376d7c0fc99449fe5bf3b680b64f7bf82e7bfc02d17e086cd132bcdb6b2646` |
| `docs/orientation-policy.md` | `045e34e980db4a10493b1edc826062c498244effb8b1c831b689ac50351705f7` |
| `docs/transformer-activation-capture.md` | `ab285dc2ccf4407aa96d9cf9e643f1da207c8eb5db0e55a0506212f18ea45aa7` |

**Ferramentas:**

| Arquivo | SHA-256 |
|---|---|
| `tools/audit_hpsi_container.py` | `b4a39580976e14c3af17b4977950e5ba3f9b2f5a91bc9a9c8b9f5e427fe3c934` |
| `tools/architecture_oracle.py` | `db105574f6544aadcc30602d31c56272b1764992c196e2763a0ef48b9d49ddb6` |
| `tools/architecture_manifest_from_calibration.py` | `ef59465d1b9d4bce7407e8a456f074298d3c26be0c5043596bca1966029a6333` |
| `tools/capture_transformer_activations.py` | `9ac654b9ab284788f90624c4d044395b6c6f44658dbf5e55aef89028b11f1b3a` |
| `tools/validate_calibration_bundle.py` | `9af19acf9c6250fe821e184cc54d196fe2d87556fb51b18d6d7269051a5aedad` |
| `tools/eval_hpsi_parity.py` | `836aabc4db6085c84df9561611567f771180e464e63ced3b5c0542618d8944fb` |

**Fixtures de paridade:**

| Arquivo | SHA-256 |
|---|---|
| `tests/fixtures/embedding_layout_cases.json` | `62d5fe8cccf438b6091261d3919b36528a12a2c9515cd656425a34cbd9940d1f` |
| `tests/fixtures/identity_alias_cases.json` | `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` |

**Referências de estado:** diff rastreado `96a15cc9577a0fb7b1ca4137dc99a467ee6b5bc1bc1910426d9fd4a6ec5cfc0d`; índice `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` (vazio); HEAD `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b`.

---

## Verificação final

- **HEAD/branch inalterados:** `68843a9…` em `feat/hpsi-core-container`.
- **Índice:** vazio (`e3b0c442…`).
- **Diff rastreado:** `96a15cc9…` — **igual ao inicial**.
- **Nenhum arquivo de produto/teste/spec/configuração alterado** por esta etapa; `crates/hpsi-format` sem diff.
- **Relatórios/evidências criados:** `.tmp-phase4/RELATORIO-RECONCILIACAO-PRE-RELEASE.md` (este) e `.tmp-phase4/reconciliation-evidence/{01-state.txt,02-sha256-fase-files.txt}`.
- **Não localizados:** `.tmp-phase4/RELATORIO-FASE-4.7.md`, `.tmp-phase4/RELATORIO-FASE-4.6.md`, `tools/validate_tensor_roles.py`, `tests/test_tensor_roles.py`, `TensorRoleState`, `Metadata::tensor_roles()`, export de papel em `hpsi-format`, `LICENSE`, `fuzz/artifacts/`, `fuzz/corpus/`, decoders de codecs comprimidos, forward/atenção/KV cache. (Registro publicado no GitHub: **não verificado** — sem rede.)
- **Não executado:** nenhuma ação das Etapas 1–7 (nenhum `reset/clean/checkout/restore/rebase/staging/commit/push/merge/tag/deploy`; nada implementado).

*Fim do relatório.*
