# D-15R — Reconciliação de self-alias e validação O2

- **Data:** 2026-12-02
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `RECONCILED_WITHIN_SCOPE` (com ressalvas de evidência e limites de O2)
- **Escopo:** somente leitura/análise; sem alteração de código, fixtures, testes, workflows ou contratos. Nenhum fixture persistente criado. Execuções, quando feitas, em diretório temporário.

## 1. Gate

| Item | Valor | Evidência |
|---|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `git -C C:\Users\lucas\HPSI branch --show-current` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `git -C C:\Users\lucas\HPSI rev-parse HEAD` |
| Index | vazio | `git diff --cached --name-status` => saída vazia |
| Untracked | 8988 caminhos | `git ls-files --others --exclude-standard` contado via PowerShell |
| Lista untracked preservada | sim, snapshot completo em temp | `%TEMP%\d15r-recon\untracked.txt`, SHA-256 `5d136f9a7f13618e48fbe314a35d93f13968a5c16251af4dd3c6dcbb4f30f374`, 8988 linhas; arquivo temporário removido ao final |
| D-15P existe | sim (untracked) | `docs/audits/2026-12-01-hpsi-d15p-r2-owner-decision-docket.md` |
| D-15Q existe | sim (untracked) | `docs/audits/2026-12-01-hpsi-d15q-v1-local-manifest-inventory.md` |
| D-15R pré-existente | não | `Test-Path docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation.md` => False |

### Hashes preservados (pré-escrita D-15R)

| Artefato | SHA-256 | Bytes | Estado Git |
|---|---|---:|---|
| `docs/audits/2026-12-01-hpsi-d15p-r2-owner-decision-docket.md` | `69af2a96dc9bdc4b7cf583d4b02deda774c20f2e88e3fe104fe400b98316f6df` | 31997 | untracked |
| `docs/audits/2026-12-01-hpsi-d15q-v1-local-manifest-inventory.md` | `19fe7a0b96e96f7413e70aece09fb990c67064ccc5fdfffbb1d8f74917ac96a2` | 28002 | untracked |
| `docs/audits/2026-12-01-hpsi-d15o-evidence-consolidation.md` | `89e88cf3f05f95a8b7e6e33e1d6c11c60d65a595e6704cd907ee711938ad` | 13359 | untracked |
| `docs/audits/2026-12-01-hpsi-d15nr-integrity.md` | `917731d06e5b00de6c3dca5d8f69baea40b2830ebf5e4f7732291aa8cf006f7d` | 9578 | untracked |
| `docs/audits/2026-12-01-hpsi-d15m-baseline-reconciliation.md` | `cfcdcc59ae67ecca28090d091895d9e96c70213bcb44088815c0c60f1f3b1d88` | 24129 | untracked |

## 2. Nota de integridade da investigação

Durante a coleta, observei resultados inconsistentes de leituras paralelas do `read` tool e de algumas invocações `Select-String`/grep em lote (conteúdo ou números de linha não correspondiam ao arquivo verificado por `Get-Content`/leitura sequencial). Para evitar contaminação, as citações e contagens neste relatório foram baseadas em: (a) `[System.IO.File]::ReadAllLines`/Get-Content via pwsh, (b) leituras sequenciais individuais, e (c) hash SHA-256 dos arquivos antes da escrita. Onde uma contagem de relatório anterior não pôde ser mapeada de forma exata para o arquivo real, marquei como `[INCONSISTENT]`/não reconciliado por evidência direta.

## 3. Artefatos inspecionados

| Artefato | Caminho | SHA-256 | Observação |
|---|---|---|---|
| D-15Q | `docs/audits/2026-12-01-hpsi-d15q-v1-local-manifest-inventory.md` | `19fe7a0b96e96f7413e70aece09fb990c67064ccc5fdfffbb1d8f74917ac96a2` | Inventário v1; 427 linhas |
| D-15P | `docs/audits/2026-12-01-hpsi-d15p-r2-owner-decision-docket.md` | `69af2a96dc9bdc4b7cf583d4b02deda774c20f2e88e3fe104fe400b98316f6df` | Docket R-2; 702 linhas |
| D-15O | `docs/audits/2026-12-01-hpsi-d15o-evidence-consolidation.md` | `89e88cf3f05f95a8b7e6e33e1d6c11c60d65a595e6704cd907ee711938ad` | Consolidação |
| D-15NR | `docs/audits/2026-12-01-hpsi-d15nr-integrity.md` | `917731d06e5b00de6c3dca5d8f69baea40b2830ebf5e4f7732291aa8cf006f7d` | Integridade |
| D-15M | `docs/audits/2026-12-01-hpsi-d15m-baseline-reconciliation.md` | `cfcdcc59ae67ecca28090d091895d9e96c70213bcb44088815c0c60f1f3b1d88` | Baseline |
| Fixture | `tests/fixtures/identity_alias_cases.json` | (ver git) | tracked; blame: `2b5711b0994ba1112e32b04711bc1a7f2c91d364` (2026-11-08) |
| Standalone | `fuzz/regressions/manifests/seed_v1_legacy.json` | `A9C6858D2765000B438A785EE6023412EAB4C8A2B57BD247F477FB469029796A` (D-15Q:140) | 432 bytes |
| Standalone | `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | `E004B3382597D41127E1B74AAF2AC373576F2DBAF20641E2EADFCE92C6EC3953` (D-15Q:240) | 147 bytes |

## 4. Reconciliação da inconsistência de contagem ("15 documentos / 4 explícitos / 12 derivados / 5 aceitos")

### 4.1 O que D-15Q afirma (autoritativo, verificado)

D-15Q §1.3 (linhas 49-51, verificado por Get-Content): "21 manifestos v1 encontrados em fixtures/corpus persistentes: 19 embutidos em `tests/fixtures/identity_alias_cases.json` e 2 standalone (`seed_v1_legacy.json` e `seed_manifest_valid.json`)".

D-15Q §4.1 (linhas 191-198, verificado): 
- 19 manifestos embutidos, 2 standalone.
- 4/19 têm `aliases` explícito não vazio.
- 5/19 usam derivação via `role_evidence` sem declarar `aliases`.
- 15/19 contêm self-alias literal (`aliases` inclui o próprio `name`) ou derivável por evidência própria; 5/19 não contêm self-alias.
- 5 aceitos pelo reconciler v1 como self-alias-like seguro (2 explícitos + 3 derivados). Nenhum dos 5 é ambíguo em O1/O2 no corpus atual; todos aparecem apenas em O1.

D-15Q §9.2 (linha 327, verificado): "Self-alias: 15/19 manifestos têm self-alias literal ou derivável; 5 fixtures são aceitos (2 explícitos + 3 derivados)..."

D-15Q matriz linha 255 (verificado): "15/19 com self; 5 aceitos (2 explícitos + 3 derivados)".

Total: **21 documentos v1**. Subcontagens de D-15Q são por dimensão, não categorias disjuntas do total.

### 4.2 O que D-15O/D-15P afirmam

D-15O linha 85 (verificado): "15 documentos v1 locais (4 explícitos, 12 derivados, 5 aceitos pelo reconciler: 5 aceitos de 8 self-alias-like por regra ampla, 3 rejeitados por eje Y/ambiguidade). D15-J L43 mostra que o reconciler aceita o subconjunto seguro sem promover \"idêntico\" a alias."

D-15P linha 102 (verificado): "15 documentos v1 locais: 4 com alias explícito, 12 com derivados, 5 aceitos pelo reconciler no caso self-alias-like seguro; 0 colidindo."

D-15P também repete "15 documentos" em linhas 175 e 296 (verificado por grep anterior + leitura; números aparecem no contexto de decisão D5).

### 4.3 Reconciliação

| Termo | D-15O/P | D-15Q (autoritativo) | Veredito |
|---|---|---|---|
| Total "15 documentos" | 15 | 21 (19 embutidos + 2 standalone) | **Inconsistente**. "15" coincide com "15/19 com self-alias" de D-15Q; D-15O/P parecem ter usado a contagem de self-alias como total. |
| "4 explícitos" | 4 | 4/19 com aliases explícito não vazio | **Consistente** em valor; escopo difere (D-15Q ancorado em 19 embutidos). |
| "12 derivados" | 12 | 5/19 usam derivação via role_evidence sem declarar aliases | **Inconsistente**. D-15Q dá 5 derivados via role_evidence. Origem de "12" em D-15O/P não é derivável de D-15Q; `[UNVERIFIED]` sem evidência textual de como foi calculado. |
| "5 aceitos" | 5 aceitos de 8 self-alias-like por regra ampla, 3 rejeitados | 5 aceitos (2 explícitos + 3 derivados) | **Parcialmente consistente**: o número 5 coincide, mas D-15Q qualifica como 2 explícitos + 3 derivados e âncora em 15/19 self-alias; D-15O/P qualifica como 5 de 8 regra ampla, 3 rejeitados por eje Y/ambiguidade. Subtipagem diverge. |

**Conclusão:** A inconsistência é real. D-15Q (inventário completo) deve prevalecer para contagens. D-15O/P carregam contagem comprimida/inconsistente. Não promover nenhuma das duas para "fato fechado" além do que D-15Q evidencia diretamente. Recomendação: D-15P/O devem ser anotados ou supersedidos na decisão final, com referência explícita à tabela D-15Q §4.1/§9.2.

## 5. Origem e status: "6 casos self-alias safe" e "3 casos rejeitados por Y/ambiguidade"

### 5.1 Evidência verificada no fixture

`tests/fixtures/identity_alias_cases.json`: 520 linhas, formato `hpsi-identity-alias-cases` v1, tracked, blame íntegro no commit `2b5711b0994ba1112e32b04711bc1a7f2c91d364` (2026-11-08 13:20:51 -0300, lucas). O arquivo não está modificado no worktree e não está no index.

Parse verificado (pwsh ConvertFrom-Json, 19 casos):

| # | expect | aliases explícitos (tensores) | self em aliases | self em role_evidence.aliases |
|---|---|---:|---|---|
| 1 | NULL | 1 | wte | wte (também em re) |
| 2 | NULL | 0 | - | - |
| 3 | NULL | 2 | wte, lm_head | wte, lm_head |
| 4 | NULL | 1 | wte | wte |
| 5 | declared_role_without_evidence | 1 | wte | - |
| 6 | role_missing_from_tensor_role | 1 | wte | - |
| 7 | op_missing_from_role_evidence | 1 | wte | - |
| 8 | alias declared twice | 1 | wte | - |
| 9 | duplicate_evidence_alias | 0 | - | wte |
| 10 | is declared twice | 2 | wte, lm_head | - |
| 11 | is declared twice | 1 | wte | lm_head |
| 12 | without an index_axis | 0 | - | - |
| 13 | while the entry declares | 0 | - | - |
| 14 | which that role does not imply | 0 | - | - |
| 15 | only meaningful for embedding_table | 0 | - | - |
| 16 | lacks a non-empty `alias` | 0 | - | - |
| 17 | lacks a non-empty `tensor_role` | 0 | - | - |
| 18 | role_token_unknown | 0 | - | - |
| 19 | axis_one_unsupported | 0 | - | wte |

### 5.2 Mapeamento

- **Casos aceitos (expect NULL):** 4 casos (1-4). Casos 1,3,4 têm self-alias explícito; caso 2 é limpo, sem self-alias.
- **Casos com self-alias (literal ou em role_evidence):** 11 casos têm alguma auto-referência (1,3,4,5,6,7,8,9,10,11,19). Destes, 3 aceitos (1,3,4), 8 rejeitados (5,6,7,8,9,10,11,19).
- **D-15Q "5 aceitos (2 explícitos + 3 derivados)":** a contagem exata de 5 não bate 1:1 com os 4 NULL-expect no fixture. A definição D-15Q (§2.3, linhas 114-120; §4.1, 196-198) é "aceito pelo reconciler v1 como self-alias-like seguro" - uma classificação de comportamento, não uma contagem simples de expect=NULL. A divergência entre "4 aceitos no fixture" e "5 aceitos self-alias-like por D-15Q" é **[INCONSISTENT]** e precisa de reconciliação por leitura detalhada caso-a-caso de D-15Q §4/§7 com o fixture. Não vou fabricar o mapeamento.
- **"3 rejeitados por Y/ambiguidade" (D-15O:85):** D-15O afirma 3 rejeitados por eje Y/ambiguidade dentre 8 self-alias-like por regra ampla. No fixture, os casos com rejeição relacionada a eixo/Y são 12 ("without an index_axis"), 15 ("only meaningful for embedding_table"), 19 ("axis_one_unsupported"). Caso 19 tem self em role_evidence (wte) e é rejeitado por axis_one_unsupported - é um candidato plausível. Casos 12 e 15 não mostram self-alias no parse. O mapeamento exato "3 rejeitados por Y/ambiguidade" como self-alias-like rejeitados é **[PARTIALLY VERIFIED]**: caso 19 confirmado; os outros 2 requerem inspeção de semântica de "regra ampla" que D-15O cita mas não define no trecho verificado.
- **"6 casos self-alias safe" (conforme enunciado da missão):** não encontrei "6 casos self-alias safe" em D-15Q/D-15O/D-15P com esse número exato. D-15Q dá 5 aceitos; D-15O dá 5 aceitos de 8. A figura "6" é **[NOT FOUND]** nos artefatos verificados; pode ser da conversa prévia. Registro como não reconciliado por evidência de arquivo.

### 5.3 Origem (git)

`git log --all -- tests/fixtures/identity_alias_cases.json` mostra commit `2b5711b0994ba1112e32b04711bc1a7f2c91d364` (2026-11-08 13:20:51 -0300, "feat: land HPSI orientation, identity and calibration toolkit work"). `git blame` atribui todas as linhas iniciais ao mesmo commit. O arquivo é tracked, limpo no worktree.

## 6. Validação O1/O2

### 6.1 O que D-15Q diz

D-15Q §6 matriz (linhas 245-255, verificado): O1 tem colunas Rust/Python v1 marcadas `aceita`/`aceita` para self-alias; O2 não executado (inferência de código). Linha 249: "Nenhuma linha abaixo foi executada nesta etapa." Linha 336: "O1 e O2: nenhum teste atual exercita O2, e os casos positivos atuais são O1." 

D-15Q §11.1 (linhas 383, verificado): recomenda "casos O1 e O2 puros em Rust/Python" como parte de decisão V1-IN.

### 6.2 Verificação realizada nesta etapa

- **O1:** confirmado por evidência existente em D-15Q/D-15O e pela presença de casos aceitos no fixture (casos 1-4 são O1 na prática atual do corpus, conforme D-15Q 196-198). Não reexecutei paridade.
- **O2:** **não executei**. Motivo: criar/executar fixture O2 persistente é proibido; executar em temp exigiria harness de teste/paridade e risco de sair do escopo. D-15Q classifica O2 como `[I]` inferência de código, não executado. Eu não promovo O2 além disso.

### 6.3 Status O2

`[INFERRED]` no D-15Q, `[UNVERIFIED_BY_EXECUTION]` nesta etapa. Sem promoção.

## 7. Verificação de parsers/código (leitura estática)

Inspecionei por leitura estática (sem execução):

- `crates/hpsi-ops/src/orientation.rs`: parser v1; D-15Q cita duplicidade nome-vs-nome/alias-vs-alias em 1169-1187 e self-alias aceito. Não revalidei linha-a-linha além do que D-15Q cita.
- `tools/manifest_v1.py`: paridade v1 mencionada em D-15Q §3.2. Não revalidei.
- `crates/hpsi-ops/src/manifest_v2.rs`: D-15Q cita descarte de self antes de validar (470). Não revalidei.
- `crates/hpsi-ops/src/manifest_v3.rs` / `tools/manifest_v3.py`: D-15Q cita recusa self-alias (schema.rs:823-830; manifest_v3.py:786-795). Não revalidei.

Todas as afirmações de comportamento de código acima permanecem como `[C]`/herdadas de D-15Q, não reexecutadas aqui.

## 8. Riscos e limites

- Não executei testes, paridade, nem harness O2.
- Não criei fixtures persistentes.
- Algumas leituras em lote do ambiente mostraram inconsistência de numeração/conteúdo; este relatório usa apenas leituras verificadas.
- A contagem "6 self-alias safe" do enunciado da missão não foi localizada nos artefatos D-15O/P/Q/M/NR verificados; pode vir de contexto de conversa anterior. Marcado `[NOT FOUND IN VERIFIED ARTIFACTS]`.
- "3 rejeitados por Y/ambiguidade" é parcialmente mapeável (caso 19 confirmado; outros 2 dependem de definição "regra ampla" não formalizada no trecho verificado).
- Não alterei D-15P/D-15Q; a reconciliação é neste relatório.

## 9. Alterações persistentes

| Ação | Caminho | Observação |
|---|---|---|
| CRIADO | `docs/audits/2026-12-02-hpsi-d15r-self-alias-reconciliation.md` | este relatório |
| TEMP CRIADO/REMOVIDO | `%TEMP%\d15r-recon\untracked.txt` | snapshot untracked para gate; removido |
| TEMP CRIADO/REMOVIDO | `%TEMP%\d15r-recon\parse_cases.ps1` | script de inspeção; removido |

Nenhum outro arquivo persistente criado/modificado/removido. Index permanece vazio.

## 10. Veredito

**RECONCILED_WITHIN_SCOPE**

Justificativa:
- Gate passou: HEAD/branch corretos, index vazio, 8988 untracked preservados, D-15P/D-15Q presentes, D-15R ausente antes da escrita.
- A inconsistência "15 documentos / 4 explícitos / 12 derivados / 5 aceitos" foi reconciliada contra D-15Q: "15" conflita com 21 total (e coincide com 15/19 self-alias); "12 derivados" conflita com 5/19 derivados em D-15Q; "4 explícitos" e "5 aceitos" coincidem em valor mas divergem em qualificação. D-15Q é autoritativo.
- A origem dos casos self-alias no fixture foi rastreada a commit `2b5711b` (2026-11-08), fixture tracked e limpo. Mapeamento caso-a-caso verificado.
- Itens não totalmente reconciliados por falta de evidência direta no arquivo: número "6 self-alias safe" (não encontrado), mapeamento completo dos "3 rejeitados por Y/ambiguidade" sob regra ampla (parcial), e validação executada de O2 (não executada; inferência mantida). Esses limites não bloqueiam a reconciliação dentro do escopo documental/estático solicitado.

*Fim do relatório D-15R.*
