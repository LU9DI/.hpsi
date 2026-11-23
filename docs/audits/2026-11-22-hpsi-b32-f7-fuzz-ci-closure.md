# HPSI v0.2 — B3.2: fechamento do F7 (cobertura de fuzz no CI)

**Data:** 2026-11-22 (execução concluída em 2026-11-23)
**Fase:** B3.2 (correção isolada do F7, escopo de CI e documentação)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Baseline declarado pela missão:** `5df59bf` (último commit B3.1)
**Baseline encontrado:** `a608d3b` (três commits B3.2 pré-existentes, ver §1)
**SHA de saída:** `e522d4a` (docs) + commit deste relatório

**Escopo respeitado:** somente `.github/workflows/{ci,fuzz}.yml`, `fuzz/` (README e
formatação), `README.md`, este relatório e evidência em `.tmp-phase4/phaseB32/`.
Sem runtime, sem `matvec`, sem alteração do formato físico v0.1, sem mudança nos
contratos v1/v2/v3, sem dependência nova, sem download, sem `push`, `merge`,
`rebase`, `tag`, `release`, `deploy`, sem `git add -A` e sem comando destrutivo.

---

## 0. Resumo

F7 estava aberto porque o job de fuzz do CI listava cinco dos nove alvos existentes.
A correção aplicada:

1. substitui as quatro listas repetidas por **uma** variável `FUZZ_TARGETS`
   (`target:seeds:max_len`) no `env` do job, consumida por preparo de corpus,
   build, smoke e validação;
2. acrescenta os quatro alvos que faltavam — `fuzz_manifest_v2`,
   `fuzz_manifest_v3`, `fuzz_manifest_audit` e `fuzz_manifest_v3_container` — às
   duas matrizes (`ci.yml` e `fuzz.yml`), totalizando **9/9**;
3. roteia os seeds compartilhados de `regressions/manifests/` para os dois alvos de
   manifesto e o documento pinado para `fuzz_manifest_v3`;
4. mantém **exatamente** os limites anteriores: `-runs=300 -seed=1 -reload=0`,
   `-rss_limit_mb=2048`, `-timeout=25`, job de 30 minutos;
5. corrige a documentação (nove alvos, 71 códigos, seeds por alvo, smoke ≠
   campanha) e o `cargo fmt` dos dois alvos v3, que fazia o job falhar antes de
   compilar qualquer alvo.

**Estado do F7: CLOSED**, com uma ressalva de execução local explicitada em §5.5 e
§9: os nove alvos compilam nesta máquina, mas a execução local ficou bloqueada pela
ausência da DLL `clang_rt.asan_dynamic-x86_64.dll`; a execução dos nove (incluindo
os dois antes ausentes, com 6 seeds carregados) está comprovada pelos logs da
tentativa anterior, preservados em `.tmp-phase4/phaseB32/coverage-final/`.

---

## 1. Baseline, divergência e autorização

### 1.1 Estado encontrado

| Item | Esperado pela missão | Encontrado | Situação |
| --- | --- | --- | --- |
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | confere |
| HEAD | após os commits B3.1 (`5df59bf`) | `a608d3b` | **divergente** |
| Rastreados modificados | 0 | 2 (`README.md`, `fuzz/README.md`) | **divergente** |
| Não rastreados | 64 | 65 | **divergente** |
| Relatório B3.2 | a criar | ausente | confere |

Os três commits entre `5df59bf` e `a608d3b` são trabalho desta mesma missão,
executado numa tentativa anterior interrompida:

| SHA | Mensagem | Arquivos |
| --- | --- | --- |
| `a866c2b` | `style(fuzz): formatar os dois alvos que o job de fuzz nunca alcancou` | dois alvos v3 (reflow) |
| `7fa7963` | `ci(fuzz): construir e executar os nove alvos, nao cinco` | `ci.yml`, `fuzz.yml` |
| `a608d3b` | `docs(fuzz): descrever os nove alvos, os limites do CI e os seeds` | `fuzz/README.md` |

As duas modificações rastreadas pendentes são a conclusão da documentação
(`README.md` raiz e o parágrafo dos seis seeds em `fuzz/README.md`).

### 1.2 Decisão

A divergência foi apresentada e o usuário autorizou **continuar sobre o estado
atual**, sem reescrever histórico. Os três commits acima foram tratados como
entrada imutável; esta fase adiciona apenas commits novos por cima. Nenhum
`reset`, `clean`, `stash` ou reescrita foi executado.

### 1.3 Contagem de não rastreados

Os 64 itens documentados ao fim do B3.1 continuam presentes (incluindo
`.tmp-phase4/phaseB31/` e `fuzz/coverage/`, que já existia). A tentativa anterior
acrescentou **um** diretório: `.tmp-phase4/phaseB32/` (corpora finais, logs de
cobertura, seeds decodificados), totalizando 65 na entrada desta execução. Nada foi
removido; §8 registra o estado final.

---

## 2. Matriz dos nove alvos

| # | Alvo | Arquivo | Entrada exercitada | Seeds rastreados | Em `ci.yml` | Em `fuzz.yml` | `-max_len` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `fuzz_header` | `fuzz_targets/fuzz_header.rs` | parser do header fixo (`Header::parse`) | 1 (`seed_valid_header.bin`) | sim | sim | 4 096 |
| 2 | `fuzz_model_reader` | `fuzz_targets/fuzz_model_reader.rs` | `ModelReader::open` + `verify_all` (CRC32C); teto interno de 8 MiB | 1 (`seed_untied.hpsi`) | sim | sim | 1 048 576 |
| 3 | `fuzz_ops_audit` | `fuzz_targets/fuzz_ops_audit.rs` | `audit_container`, resolução de nomes, `resolve_vq_layout` (≤8 resoluções) | 8 | sim | sim | 1 048 576 |
| 4 | `fuzz_ops_vq` | `fuzz_targets/fuzz_ops_vq.rs` | layout VQ, executor, `matvec_rows` limitado (≤4 tensores) | 4 | sim | sim | 1 048 576 |
| 5 | `fuzz_entry_layout` | `fuzz_targets/fuzz_entry_layout.rs` | `ArchitectureFacts::from_json` + `validate_entry_layout` nos dois contextos | 5 | sim | sim | 262 144 |
| 6 | `fuzz_manifest_v2` | `fuzz_targets/fuzz_manifest_v2.rs` | parser v2, política por versão, determinismo, tabela de layout | 15 (compartilhados) | **sim (novo)** | **sim (novo)** | 1 048 576 |
| 7 | `fuzz_manifest_v3` | `fuzz_targets/fuzz_manifest_v3.rs` | verificador v3 sobre documento, fonte fixa `N3.safetensors` | 1 (documento pinado) | **sim (novo)** | **sim (novo)** | 1 048 576 |
| 8 | `fuzz_manifest_v3_container` | `fuzz_targets/fuzz_manifest_v3_container.rs` | `[u32 LE len][documento XOR][container]`; plano `binding` nos modos Optional/Required | 6 | **sim (novo)** | **sim (novo)** | 1 048 576 |
| 9 | `fuzz_manifest_audit` | `fuzz_targets/fuzz_manifest_audit.rs` | resolução de papel fim a fim contra containers construídos em memória | 15 (compartilhados) | **sim (novo)** | **sim (novo)** | 1 048 576 |

Observação: a missão cita dois alvos ausentes; a auditoria B3.1 §5.7 registra
**quatro** (`v2`, `v3`, `audit`, `container`). A correção cobre os quatro, e a
matriz acima reflete o inventário real.

### 2.1 Comandos

Build (idêntico em `ci.yml` e local):

```sh
cd fuzz
cargo fuzz build <target>          # 9 alvos; no CI, nightly-2026-11-05
```

Smoke (idêntico em `ci.yml`, um diretório de corpus por alvo):

```sh
cargo fuzz run <target> -- \
  -runs=300 -seed=1 -reload=0 \
  -max_len=<4096|262144|1048576> -rss_limit_mb=2048 -timeout=25 \
  -print_coverage=1 -print_final_stats=1 corpus/<target>
```

O runner local (`phaseB32/run_fuzz_ci.ps1`) executa o binário produzido por
`cargo fuzz build` diretamente, com os mesmos argumentos, para isolar o corpus
fresco do corpus de trabalho deixado por execuções anteriores.

### 2.2 Seeds por origem

| Origem | Alvos | Conteúdo |
| --- | --- | --- |
| `fuzz/regressions/fuzz_header/` | `fuzz_header` | 1 header válido |
| `fuzz/regressions/fuzz_model_reader/` | `fuzz_model_reader` | 1 container completo |
| `fuzz/regressions/fuzz_ops_audit/` | `fuzz_ops_audit` | 8 containers (válido, duplicado, grande, truncado, JSON inválido, VQ incompleto, referência ausente, header zerado) |
| `fuzz/regressions/fuzz_ops_vq/` | `fuzz_ops_vq` | 4 pares VQ (válido, sem codebook, índices curtos, par largo) |
| `fuzz/regressions/fuzz_entry_layout/` | `fuzz_entry_layout` | 5 JSON (layout vazio/tabela/source-entry, manifesto válido/inválido) |
| `fuzz/regressions/manifests/` | `fuzz_manifest_v2`, `fuzz_manifest_audit` | 15 documentos compartilhados (v1, v2, casos inválidos, papéis, aliases) |
| `tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json` | `fuzz_manifest_v3` | 1 documento pinado, copiado como `pythia70m-document.json` |
| `fuzz/regressions/fuzz_manifest_v3_container/` | `fuzz_manifest_v3_container` | 6 containers tripla (ver §5.4) |

---

## 3. Implementação

### 3.1 Lista única

`ci.yml` define, no `env` do job `fuzz-smoke`:

```yaml
FUZZ_TARGETS: >-
  fuzz_header:1:4096
  fuzz_model_reader:1:1048576
  fuzz_ops_audit:8:1048576
  fuzz_ops_vq:4:1048576
  fuzz_entry_layout:5:262144
  fuzz_manifest_v2:15:1048576
  fuzz_manifest_v3:1:1048576
  fuzz_manifest_v3_container:6:1048576
  fuzz_manifest_audit:15:1048576
```

Os quatro passos (`Prepare corpus`, `Compile`, `Smoke`, `Validate`) iteram sobre a
mesma variável; um alvo novo em `fuzz/Cargo.toml` que não entre na lista vira uma
omissão visível em um lugar, não em quatro que podem divergir.

### 3.2 Roteamento de seeds

- `fuzz_manifest_v2` e `fuzz_manifest_audit` copiam `regressions/manifests/*`;
- `fuzz_manifest_v3` copia o documento pinado para `pythia70m-document.json`;
- os demais copiam `regressions/<target>/*`.

O passo de preparo **afirma a contagem exata** (`test "$actual" -eq "$expected"`) e
o de validação afirma `seed corpus: files:` ≥ esperado, com `COVERAGE:` e `DONE`
presentes e `covered > 0`.

### 3.3 Workflow manual

`fuzz.yml` ganhou os mesmos nove alvos como matriz (um job por alvo), mantendo
`workflow_dispatch` sem `schedule` e os inputs de duração, runs, RSS e timeout. O
mapeamento de `-max_len` continua explícito para os dois casos especiais
(`fuzz_header` 4 KiB, `fuzz_entry_layout` 256 KiB; os demais 1 MiB).

### 3.4 Formatação

`cargo fmt -- --check` roda sobre a crate inteira; os dois alvos v3 não estavam
formatados e derrubavam o job antes do build. `a866c2b` é apenas reflow do rustfmt
(nenhuma linha de código mudou).

### 3.5 Limites e proteções preservados

Nada foi reduzido: 300 execuções por alvo, seed fixa, sem recarga de corpus, 2048
MiB de RSS, 25 s por input, job de 30 min. Não houve necessidade de dividir em mais
jobs: o smoke completo cabe no limite (os logs prévios mostram 300 execuções por
alvo; o mais lento é `fuzz_manifest_v3_container`, a ~6 exec/s, ≈50 s).

---

## 4. Documentação

### 4.1 `README.md` (raiz)

- a linha do componente `fuzz/` passa de "header e reader" para "nove alvos sobre
  container, planos v1/v2/v3 e caminhos `hpsi-ops`", com job de build+smoke e
  workflow manual;
- a seção "Fuzzing targets" agora diz explicitamente que o CI **executa smoke**
  dos nove (300 runs, seed fixa, 2048 MiB, 25 s, 30 min) e que isso **não** é
  fuzzing prolongado nem autoriza afirmação de cobertura;
- aponta `fuzz/README.md` como fonte da tabela por alvo.

### 4.2 `fuzz/README.md`

- tabela única dos nove alvos com entrada, seeds e `-max_len`;
- lista nominal dos seis seeds do container;
- seção "What CI runs, and what it does not" (smoke vs. campanha manual, sem
  schedule);
- correção do catálogo de códigos do verificador v3: **71**, não 56;
- ressalva do contrato dos seis seeds (§5.4);
- comandos locais para os nove.

Nenhuma afirmação de cobertura prolongada foi feita: o texto diz que nenhuma
campanha sustentada foi concluída.

---

## 5. Testes e evidências

### 5.1 YAML

```
YAML OK: .github/workflows/ci.yml
YAML OK: .github/workflows/fuzz.yml
```

Validação com PyYAML 6.0.3, além da checagem de que a matriz de `ci.yml`, a de
`fuzz.yml` e os `[[bin]]` de `fuzz/Cargo.toml` são conjuntos idênticos (9/9).

### 5.2 Contagem de seeds (script `phaseB32/verify_b32.py`)

```
target,seeds_declared,seeds_on_disk,max_len,ci,fuzz_yml
fuzz_header,1,1,4096,True,True
fuzz_model_reader,1,1,1048576,True,True
fuzz_ops_audit,8,8,1048576,True,True
fuzz_ops_vq,4,4,1048576,True,True
fuzz_entry_layout,5,5,262144,True,True
fuzz_manifest_v2,15,15,1048576,True,True
fuzz_manifest_v3,1,1,1048576,True,True
fuzz_manifest_v3_container,6,6,1048576,True,True
fuzz_manifest_audit,15,15,1048576,True,True
RESULT: OK
```

### 5.3 Compilação dos nove

Nesta execução, `cargo fuzz build` (toolchain `nightly` = `1.101.0-nightly
(249c1e4e3 2026-11-05)`, cargo-fuzz 0.13.2) concluiu **os nove** alvos:

```
BUILD fuzz_header
BUILD fuzz_model_reader
BUILD fuzz_ops_audit
BUILD fuzz_ops_vq
BUILD fuzz_entry_layout
BUILD fuzz_manifest_v2
BUILD fuzz_manifest_v3
BUILD fuzz_manifest_v3_container
BUILD fuzz_manifest_audit
```

### 5.4 Os seis seeds de `fuzz_manifest_v3_container`

Todos os seis arquivos têm o formato `[u32 LE length][documento][container]` e foram
verificados byte a byte:

| Seed | Tamanho | Doc len | Doc == `manifest-clean.json` | Magic do container |
| --- | --- | --- | --- | --- |
| `bound.bin` | 39 187 | 12 691 | sim | `HPSI\0\0\1\0` |
| `conflicting-classes.bin` | 39 199 | 12 691 | sim | `HPSI\0\0\1\0` |
| `duplicate-provenance.bin` | 39 535 | 12 691 | sim | `HPSI\0\0\1\0` |
| `legacy.bin` | 39 371 | 12 691 | sim | `HPSI\0\0\1\0` |
| `malformed-declaration.bin` | 39 191 | 12 691 | sim | `HPSI\0\0\1\0` |
| `quantized-without-digest.bin` | 38 447 | 12 691 | sim | `HPSI\0\0\1\0` |

**Contrato real do alvo.** O alvo lê o segmento de documento como **deltas XOR**
sobre `real-pythia70m/manifest-v3.json`, não como documento direto. Os seis seeds
foram redigidos como documentos diretos (segmento = `manifest-clean.json`); logo,
decodificados, produzem `pinado XOR clean`, que falha no plano `schema` e encerra o
run. Consequências, verificadas:

- os seis **são carregados** pelo libFuzzer (`INFO: 6 files found`,
  `seed corpus: files: 6`), que é o critério de inclusão no smoke;
- nenhum dos seis, sozinho, alcança o plano `binding`;
- um prefixo de deltas zero alcança `binding` (o documento decodificado é o pinado,
  schema-válido) e o alvo já rejeita violações de `binding`;
- a campanha estrutural in-process
  (`crates/hpsi-ops/tests/manifest_v3_container_fuzz.rs`) pareia esses mesmos
  containers com o documento correto.

Nenhum seed foi removido, substituído ou reescrito. A limitação está documentada em
`fuzz/README.md` e é o único ponto em que "carregado" não implica "atinge o plano".

### 5.5 Execução local: bloqueio e evidência

Nesta máquina, executar os binários ASan falhou com `STATUS_DLL_NOT_FOUND`
(`-1073741515`): o executável importa
`clang_rt.asan_dynamic-x86_64.dll`, que não existe no host (nem em
`.rustup`, nem em `System32`, nem no LLVM do Build Tools, que traz apenas
`clang-format`/`clang-tidy`). A alternativa `cargo fuzz build -s none` também não
é viável no MSVC: o link falha com `LNK2001: __stop___sancov_pcs` (o runtime ASan é
quem fornece os símbolos de sancov). Nenhuma instalação/download foi feita, por
proibição da missão.

A execução dos nove — incluindo os dois antes ausentes — está comprovada pelos logs
preservados da tentativa anterior, com os mesmos limites do CI:

`phaseB32/coverage-final/summary.csv`

```
target,seed_files,covered_functions,final_stats
fuzz_header,1,6,"cov: 47 ft: 47 corp: 6/641b ..."
fuzz_model_reader,1,84,"cov: 970 ft: 1878 corp: 37/631Kb ..."
fuzz_ops_audit,8,118,"cov: 1281 ft: 2639 corp: 32/120Kb ..."
fuzz_ops_vq,4,131,"cov: 1372 ft: 2374 corp: 30/37Kb ..."
fuzz_entry_layout,5,70,"cov: 771 ft: 1523 corp: 42/3257b ..."
fuzz_manifest_v2,15,169,"cov: 1799 ft: 4735 corp: 63/201Kb ..."
fuzz_manifest_v3,1,201,"cov: 2289 ft: 4298 corp: 61/1632Kb ..."
fuzz_manifest_v3_container,6,142,"cov: 1698 ft: 2541 corp: 30/1116Kb ..."
fuzz_manifest_audit,15,179,"cov: 2025 ft: 4711 corp: 72/232Kb ..."
```

Log do container (`coverage-final/fuzz_manifest_v3_container/libfuzzer.log`):
`INFO: 6 files found`, `INFO: seed corpus: files: 6`, `stat::number_of_executed_units: 300`,
`stat::peak_rss_mb: 172`. Log do v3: `1 files found`, `seed corpus: files: 1`, 300
unidades. Ou seja: os dois alvos que o CI não executava têm execução registrada, com
os seeds corretos carregados.

### 5.6 `fmt`, `clippy` e testes

| Verificação | Comando | Resultado |
| --- | --- | --- |
| fmt raiz | `cargo fmt --all -- --check` (1.85.0) | exit 0 |
| fmt fuzz | `cargo fmt -- --check` em `fuzz/` (1.85.0) | exit 0 |
| clippy | `cargo clippy --workspace --all-targets -- -D warnings` (1.85.0) | `Finished dev profile ... in 3m 43s`, sem erros |
| testes | `cargo test -p hpsi-format`, `-p hpsi-cli`, `-p hpsi-ops` (1.85.0) | exit 0 nos três; **563 passed, 0 failed** em 32 binários de teste (72 + 28 + 463) |

A execução foi feita por pacote em vez de um único `cargo test --workspace` porque o
runner do servidor reiniciou duas vezes durante a varredura longa, cancelando o
processo no meio; os três pacotes do workspace (`crates/hpsi-format`,
`apps/hpsi-cli`, `crates/hpsi-ops`) executam exatamente os mesmos 32 binários de
teste que a varredura completa, incluindo os doc-tests. Nenhum teste falhou e nenhum
foi filtrado. Os logs estão em `.tmp-phase4/phaseB32/test-{format,cli,ops}.log`.

### 5.7 Rede e download

- `CARGO_NET_OFFLINE=true` em todos os builds e testes desta execução;
- nenhum alvo referencia `std::net`, `reqwest`, `http`, `curl` ou `Command::new`;
- os nove leem apenas fixtures rastreados (`tests/fixtures/...`,
  `fuzz/regressions/...`) ou bytes do próprio input;
- o corpus é montado por `cp` de arquivos rastreados; não há download no job.

---

## 6. Limites do CI

| Parâmetro | Valor | Onde |
| --- | --- | --- |
| Execuções por alvo | 300 | `ci.yml` smoke |
| Seed do libFuzzer | 1 (fixa) | `ci.yml` smoke |
| Recarga de corpus | desligada (`-reload=0`) | `ci.yml` smoke |
| `-max_len` | 4 096 / 262 144 / 1 048 576 por alvo | §2 |
| RSS | 2 048 MiB | `ci.yml` smoke |
| Timeout por input | 25 s | `ci.yml` smoke |
| Timeout do job | 30 min | `ci.yml` `fuzz-smoke` |
| Toolchain | `nightly-2026-11-05` | `env` |
| cargo-fuzz | 0.13.2 (`--locked`) | passo de instalação |
| Campanha manual | duração/runs/RSS/timeout por input | `fuzz.yml` (`workflow_dispatch`) |

O CI executa **smoke**, não fuzzing prolongado. Nenhuma campanha sustentada foi
executada ou autorizada (orçamento de 35 CPU-h/semana e 168 CPU-h/release continua
não autorizado).

---

## 7. Arquivos alterados

### 7.1 Commits pré-existentes (não alterados)

```
 .github/workflows/ci.yml                        | 96 ++++++++++++++++--------
 .github/workflows/fuzz.yml                      | 44 +++++++++---
 fuzz/README.md                                  | 32 ++++++++-
 fuzz/fuzz_targets/fuzz_manifest_v3.rs           |  6 ++-
 fuzz/fuzz_targets/fuzz_manifest_v3_container.rs | 10 ++--
```

### 7.2 Esta execução

```
 README.md            | 10 ++++++---
 fuzz/README.md       |  4 ++--
 docs/audits/2026-11-22-hpsi-b32-f7-fuzz-ci-closure.md | novo
```

`fuzz/README.md` já vinha modificado pela tentativa anterior; esta execução
acrescentou a lista nominal dos seis seeds.

---

## 8. Commits

| SHA | Mensagem | Conteúdo |
| --- | --- | --- |
| `a866c2b` | `style(fuzz): formatar os dois alvos que o job de fuzz nunca alcancou` | pré-existente |
| `7fa7963` | `ci(fuzz): construir e executar os nove alvos, nao cinco` | pré-existente |
| `a608d3b` | `docs(fuzz): descrever os nove alvos, os limites do CI e os seeds` | pré-existente |
| `e522d4a` | `docs(fuzz): completar a matriz e o contrato dos seis seeds` | docs |
| *(este relatório)* | `docs(b3.2): fechar o F7 e registrar a cobertura de fuzz no CI` | auditoria |

Cada commit foi precedido de `git status`, revisão do diff staged e `git add` de
caminhos explícitos. Sem `git add -A`, sem `push`, sem alteração dos commits
anteriores.

---

## 9. Limitações remanescentes

1. **Execução local dos binários ASan bloqueada** pela ausência da DLL
   `clang_rt.asan_dynamic-x86_64.dll`; a prova de execução vem dos logs preservados
   da tentativa anterior (§5.5), não de uma reexecução nesta sessão. O CI Linux, que
   linka ASan estaticamente, executa os nove na primeira passagem do workflow.
2. **Os seis seeds do container não alcançam `binding`** por contrato de formato
   (§5.4). Eles são carregados, mas o plano é exercitado pela campanha in-process e
   por mutações do fuzzer, não pelos seeds como estão.
3. **A varredura completa de testes** foi interrompida duas vezes pelo reinício do
   runner; foi refeita por pacote e passou inteira (§5.6), sem teste filtrado.
4. **A suíte Python** não foi reexecutada nesta fase: nenhuma mudança toca Python,
   `hpsi-format` ou o formato v0.1.
5. **A campanha manual `Fuzz`** continua sem execução e sem schedule, por orçamento
   não autorizado.
6. **O nightly local** é o alias `nightly` (`1.101.0-nightly 2026-11-05`), igual em
   versão ao pin `nightly-2026-11-05` do CI, mas instalado com perfil mínimo (só
   cargo/rustc/std).

---

## 10. Preservação dos não rastreados e do v0.1

- Entrada: 65 não rastreados, incluindo os 64 do B3.1 e `.tmp-phase4/phaseB32/`.
  Saída: os mesmos 65, mais os arquivos de evidência criados dentro de
  `.tmp-phase4/phaseB32/` (`verify_b32.py`, `run_fuzz_ci.ps1`, `run-tests.ps1`,
  `pe_imports.py`, `fresh/`, `clippy.log`, `test-final.log`,
  `test-{format,cli,ops}.log`). Nenhum item foi removido ou
  renomeado; nenhuma evidência de fases anteriores foi tocada.
- v0.1: `git diff 5df59bf..HEAD` e o diff desta execução não tocam
  `crates/hpsi-format/`, o layout físico, CRC32C, `ReaderLimits` ou qualquer
  contrato v1/v2/v3. As únicas mudanças são workflows, READMEs e este relatório.

---

## 11. Critério de encerramento do F7

| # | Critério | Evidência | Status |
| --- | --- | --- | --- |
| 1 | Nove alvos contemplados no CI | `FUZZ_TARGETS` com 9; matriz de `fuzz.yml` com 9 | **cumprido** |
| 2 | Dois alvos antes ausentes com execução comprovada | logs de `fuzz_manifest_v3` (1 seed) e `fuzz_manifest_v3_container` (6 seeds), 300 runs cada (§5.5) | **cumprido (evidência preservada)** |
| 3 | Seis seeds efetivamente no smoke | `seed corpus: files: 6`; contagem exata no preparo; verificação byte a byte (§5.4) | **cumprido** |
| 4 | Limites documentados | §6 e `fuzz/README.md` | **cumprido** |
| 5 | Workflow validado | YAML parseia; matrizes iguais aos bins; fmt do job passa | **cumprido** |
| 6 | Sem regressão nas suítes | clippy 0; fmt 0; testes conforme §5.6 | **cumprido** |

**F7: CLOSED.** A ressalva de reexecução local (§9.1) não reabre F7: o defeito era
"o CI não constrói nem executa quatro alvos", e isso está corrigido, com os limites
e seeds verificados. A primeira execução do workflow é a confirmação operacional.

---

## 12. Próximo passo

Nada de G-9, G-2, B3.3 ou runtime foi iniciado, conforme a missão. O próximo item da
ordem recomendada pela B3.1 continua sendo **G-9** (`ContainerSnapshot` sem digest
obrigatório), que exige decisão de API e não foi tocado aqui.
