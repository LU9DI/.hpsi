# HPSI — CI de fuzzing, gates e cobertura (P0-3)

**Data:** 2026-11-11
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-3-fuzz-ci`
**Base:** `feat/hpsi-v0.2-p0-2-hpsi-ops-fuzz` em `eaa7165b60553f89023dda0cbebf8279d03dc7ee`
**Commits desta missão:** `c9da646` (workflows), `2f4c68f` (fixtures), mais o commit deste documento
**Referência v0.1:** `feat/hpsi-core-container` = `80913dd72ce3f1681804266edc3cae073426f6ab`, inalterada
**Natureza:** integração de CI e documentação. Nenhum código de produto, target ou seed existente foi alterado. Sem push, merge, tag, release, publicação ou deploy. Nenhuma campanha longa foi iniciada e os orçamentos de 35 h/semana e 168 h/release **não** foram aprovados.

---

## 1. Pré-check

| Verificação | Resultado |
|---|---|
| Branch inicial | `feat/hpsi-v0.2-p0-2-hpsi-ops-fuzz` |
| HEAD inicial | `eaa7165b60553f89023dda0cbebf8279d03dc7ee` (esperado, confirmado) |
| Índice | limpo; nenhuma alteração rastreada |
| Itens não rastreados | 41, preservados no disco |
| `docs/roadmap/` | 4 documentos intactos |
| Relatórios | validação F-01, remediação F-01 e fuzzing P0-2 intactos |
| Branches P0-1/P0-2 | `cbf09a2` e `eaa7165`, não alteradas |
| v0.1 local/remota | `80913dd…`, inalteradas |

Nenhuma divergência. A branch `feat/hpsi-v0.2-p0-3-fuzz-ci` foi criada a partir do HEAD confirmado.

## 2. Auditoria dos workflows antes da mudança

| Workflow | Triggers | Conteúdo relevante |
|---|---|---|
| `.github/workflows/ci.yml` | `push` em `main` e `feat/**`, `pull_request`, `workflow_dispatch` | jobs `python-capture-tools`, `rust` (Ubuntu/Windows/macOS, Rust 1.85.0: fmt, clippy, testes), `vq-benchmark`, `fuzz-smoke` (nightly, `cargo check --bins` apenas), `security` (`cargo audit`, `cargo deny` raiz e fuzz) |
| `.github/workflows/fuzz.yml` | `workflow_dispatch` apenas | matriz `[fuzz_header, fuzz_model_reader]`, `-max_total_time` configurável (padrão 600 s), ASAN padrão do cargo-fuzz, upload de artefatos de crash |

Constatações:

- **Targets compilados:** apenas dois; os três targets de `hpsi-ops` não entravam no CI.
- **Nightly:** flutuante (`dtolnay/rust-toolchain@nightly`); cargo-fuzz instalado sem versão fixa.
- **ASAN:** implícito no `cargo fuzz run` dentro do runner Ubuntu; não havia execução de smoke no PR.
- **Corpus:** `fuzz/corpus/` é ignorado pelo Git; o CI não preparava corpus e não usava `fuzz/regressions/`.
- **Cobertura:** nenhum mecanismo de cobertura; nenhum artefato de cobertura.
- **Custo:** o job de fuzz no PR era apenas compilação (`cargo check --bins`); o workflow manual consumia `duration_seconds` por execução.

Os jobs `python-capture-tools`, `rust`, `vq-benchmark` e `security` não foram modificados. As triggers permanecem as mesmas.

## 3. Integração dos cinco targets

### 3.1 Job de pull request (`ci.yml:85`)

O job `fuzz-smoke` passou a:

1. instalar nightly **fixo** `nightly-2026-11-05` e `rustfmt` (`RUSTUP_TOOLCHAIN` no job);
2. instalar `cargo-fuzz 0.13.2` com versão fixa;
3. verificar a formatação do workspace `fuzz`;
4. preparar o corpus a partir de `fuzz/regressions/` (`ci.yml:110`), sem depender de `fuzz/corpus/` (ignorado) e sem apagar nada: `mkdir -p` + `cp`, seguido de asserção da contagem de seeds por target — 1, 1, 8, 4 e 5;
5. compilar **os cinco** targets com `cargo fuzz build` (ASAN);
6. executar 300 execuções determinísticas por target (`ci.yml:132`);
7. validar os artefatos de cobertura (`ci.yml:153`);
8. publicar cobertura e crash artifacts (`if: always()`).

O corpus existente de um checkout de desenvolvedor nunca é apagado; o CI parte de um checkout limpo e cria os diretórios. Seeds versionados são copiados por cima de um diretório vazio.

### 3.2 Limites de execução e memória

| Parâmetro | Valor | Onde |
|---|---|---|
| Execuções por target | 300 | `-runs=300` |
| Seed do libFuzzer | 1 | `-seed=1` (reprodutibilidade) |
| Recarga de corpus durante a execução | desligada | `-reload=0` |
| Tamanho máximo de entrada | 4.096 B header; 1 MiB leitor/audit/VQ; 256 KiB layout | `-max_len` por target |
| Memória por processo | 2.048 MiB | `-rss_limit_mb=2048` |
| Timeout por entrada | 25 s | `-timeout=25` |
| Timeout do job | 30 min | `timeout-minutes: 30` |

Crashes, timeouts e falhas de compilação interrompem o job: os passos usam `set -euo pipefail`, o `cargo fuzz run` é canalizado por `tee` sob `pipefail`, e a validação de cobertura falha se não houver artefato válido. Não há teste temporal frágil nem dependência de benchmark absoluto.

### 3.3 Corpus e regressões exercitadas

O passo de validação verifica que o libFuzzer **carregou** os seeds (`seed corpus: files: N`) e exige `N ≥` o número versionado por target, além de exigir a listagem `COVERAGE:` e a linha `DONE`. Assim, uma cópia de fixtures que não chegasse ao fuzzer falharia o job.

Fixtures por target: `fuzz_header` 1, `fuzz_model_reader` 1, `fuzz_ops_audit` 8, `fuzz_ops_vq` 4, `fuzz_entry_layout` 5. Os dois seeds dos targets legados (header válido de 128 B e container completo de 17.634 B) foram adicionados nesta missão para que o smoke de PR exercite o caminho de sucesso; antes eles partiriam de corpus vazio.

## 4. Workflow manual

`fuzz.yml:6` continua **somente** `workflow_dispatch` — nenhum `schedule` foi adicionado.

| Input | Padrão | Efeito |
|---|---|---|
| `duration_seconds` | 600 | `-max_total_time` por target |
| `runs` | 0 | 0 = apenas limite de tempo; >0 vira `-runs=N` |
| `rss_limit_mb` | 2048 | `-rss_limit_mb` |
| `timeout_seconds` | 25 | `-timeout` |

A matriz (`fuzz.yml:37`) passou a conter os cinco targets. Cada job copia os fixtures do seu target (se existirem), executa a campanha com os limites acima, valida o artefato de cobertura (`fuzz.yml:84`) e publica cobertura e crash artifacts. O job tem `timeout-minutes: 30`, então nenhuma execução manual pode passar disso.

ASAN é o padrão do `cargo fuzz run` no runner Ubuntu. A runtime ASAN do runner Linux não depende de DLL externa como no Windows local.

## 5. Cobertura

Mecanismo: `-print_coverage=1` do libFuzzer, que lista funções cobertas e não cobertas a partir das PC tables já instrumentadas pelo ASAN. Para cada target o CI grava `fuzz/coverage/<target>/libfuzzer.log` e publica o diretório inteiro como artefato `fuzz-coverage`.

Além dos logs por target, o job gera `fuzz/coverage/summary.csv` e o publica em `$GITHUB_STEP_SUMMARY`:

```
target,seed_files,covered_functions,uncovered_functions,final_stats
```

- **Comparação entre execuções:** seed e corpus fixos; o CSV e os logs permitem comparar funções cobertas e `cov/ft`. As contagens não são bit a bit idênticas entre execuções porque a ordem de enumeração do corpus varia — são comparáveis, não determinísticas ao nível de contador.
- **Falha de coleta:** o job falha se o log não existir, não tiver `COVERAGE:`, não tiver `DONE`, não tiver carregado os seeds esperados ou tiver zero funções cobertas.
- **Limiar mínimo:** nenhum percentual foi inventado. A baseline abaixo é a referência verificável; qualquer threshold numérico deverá ser proposto com evidência e aprovado em missão própria.

### Baseline local (nightly 2026-11-05, seed=1, corpus limpo)

| Target | Seeds | Funções cobertas | Funções não cobertas | `cov` / `ft` | Corpus gerado | RSS |
|---|---:|---:|---:|---|---:|---:|
| `fuzz_header` | 1 | 6 | 32 | 47 / 47 | 6 (641 B) | 73 MB |
| `fuzz_model_reader` | 1 | 84 | 76 | 970 / 1.878 | 37 (631 KB) | 104 MB |
| `fuzz_ops_audit` | 8 | 118 | 109 | 1.281 / 2.639 | 32 (120 KB) | 85 MB |
| `fuzz_ops_vq` | 4 | 131 | 115 | 1.372 / 2.374 | 30 (37 KB) | 80 MB |
| `fuzz_entry_layout` | 5 | 70 | 125 | 771 / 1.523 | 42 (3,3 KB) | 77 MB |

Logs de cobertura: 42.111 + 380.676 + 529.393 + 586.836 + 392.015 = **1.931.031 B** (≈1,84 MiB) para os cinco targets. Nenhum crash foi gerado (`fuzz/artifacts/*` vazio).

Os números incluem funções de `std`/`core`; servem como baseline de comparação da mesma build, não como medida de cobertura do produto.

## 6. Gates de segurança

Nenhum gate foi enfraquecido, nenhuma allowlist alterada, nenhum advisory ignorado.

| Gate | Estado |
|---|---|
| `cargo audit` | inalterado no job `security` (cargo-audit 0.22.2) |
| `cargo deny` raiz | inalterado (`deny.toml`) |
| `cargo deny` fuzz | inalterado (`fuzz/deny.toml`, sem novas dependências nesta missão) |
| Licenças e fontes | allowlists preservadas; nenhuma exceção nova |
| Compilação dos targets | agora parte do job de PR, com ASAN |

Ações e ferramentas: `checkout` fixado no SHA auditado nos dois workflows; `dtolnay/rust-toolchain` continua por tag `@master` com toolchain fixo; `upload-artifact` continua `@v4` (tag, como antes); `cargo-fuzz` fixado em `0.13.2`; nightly fixo em `2026-11-05`.

## 7. Validação local

Tudo abaixo foi executado nesta branch, nesta máquina. Onde a execução depende exclusivamente do GitHub Actions, isso está indicado.

| Validação | Resultado |
|---|---|
| `cargo fmt --all -- --check` | exit 0 |
| `cargo fmt --manifest-path fuzz/Cargo.toml -- --check` | exit 0 |
| `cargo test -p hpsi-ops -p hpsi-format` | **265 passed, 0 failed**, 16 suítes, exit 0 |
| Compilação dos 5 targets (`cargo +nightly fuzz build`) | 5/5, exit 0 |
| `cargo deny --config deny.toml check` (raiz) | exit 0 — advisories/bans/licenses/sources ok (avisos de concessões não usadas já existentes) |
| `cargo deny --manifest-path fuzz/Cargo.toml check` | exit 0 — idem |
| `cargo audit` | exit 0 — 1.458 advisories carregados, 14 dependências, nenhuma vulnerabilidade |
| Validação sintática dos YAML | PyYAML 6.0.3 carrega os dois workflows; estrutura de jobs, matriz e inputs verificada |
| Smoke local dos 5 targets | 300 execuções cada, exit 0, ASAN, 0 artefatos de crash |
| Validação de cobertura e seeds | mesma lógica do CI executada localmente; `summary.csv` gerado, todos os targets com seeds e cobertura |

**Não executado localmente:**

- `actionlint` não está instalado; a validação de workflows foi feita por parse YAML e inspeção estrutural, não por um linter específico do GitHub Actions.
- Nenhum job do GitHub Actions foi executado: a branch não foi enviada e a missão proíbe push. Portanto **não há resultado remoto**; o workflow é considerado sintaticamente válido e localmente replicado, não "CI remoto aprovado".
- O smoke local no Windows exigiu a runtime ASAN do Build Tools no `PATH` (limitação já registrada no relatório P0-2); no runner Ubuntu isso não se aplica.

## 8. Estimativa de consumo

| Cenário | Estimativa |
|---|---|
| Job `fuzz-smoke` por push/PR | instalação do cargo-fuzz ~1–2 min + build ASAN dos 5 targets ~4–7 min + smoke ~1–2 min + uploads ~1 min → **8–12 min de parede** em 1 runner ≈ **0,15–0,2 h de CPU** por execução |
| Workflow manual, padrões | 5 jobs em paralelo, até 600 s de campanha + ~5–8 min de build cada → ~15–18 min de parede; CPU ≈ **1,0–1,3 h por dispatch** |
| Workflow manual, teto do job | `timeout-minutes: 30` × 5 jobs = no máximo **2,5 h de CPU por dispatch** |
| Schedule | **nenhum**; nenhum consumo recorrente |
| Orçamentos 35 h/semana e 168 h/release | **não aprovados e não configurados** |

O aumento de custo em relação ao CI anterior é o job de fuzz do PR, que antes só compilava (`cargo check --bins`) e agora compila com ASAN e executa 1.500 execuções no total. Os demais jobs não mudaram.

## 9. Riscos residuais e lacunas

1. **CI remoto não executado.** Sem push autorizado, não há evidência de execução no GitHub Actions; diferenças de runner, rede ou disponibilidade do nightly só apareceriam lá.
2. **Nightly fixo.** `nightly-2026-11-05` garante reprodutibilidade, mas se a build for removida do rustup o job falha até a data ser atualizada — atualização é uma decisão explícita, não um efeito colateral.
3. **Cobertura textual, não `llvm-cov`.** O relatório é a listagem de funções do libFuzzer com PC tables, não percentual de linhas/regiões nem relatório HTML. É suficiente para comparação entre execuções, mas não substitui `cargo fuzz coverage` com `llvm-tools`.
4. **Sem threshold de cobertura.** A baseline foi registrada; qualquer limite numérico exige evidência e aprovação posteriores.
5. **Comparabilidade limitada.** Contadores variam com a ordem de enumeração do corpus e com a toolchain; comparações só são válidas para a mesma build e o mesmo conjunto de seeds.
6. **Custo por PR.** O job de fuzz agora roda em todo push/PR; não há cache de cargo-fuzz nem do `target` de fuzz. Se o tempo crescer, cache e/ou matriz podem ser avaliados, mas não nesta missão.
7. **`upload-artifact@v4` por tag.** Permanece como no workflow anterior; não foi introduzido novo pin nem removido pin existente.
8. **Corpus gerado não versionado.** O job parte dos fixtures; unidades descobertas durante o smoke ficam no workspace do runner e não são preservadas entre execuções (apenas os logs de cobertura e crashes são publicados).
9. **Campanhas manuais continuam capazes de consumir até 2,5 h de CPU por dispatch** dentro do teto do job; não há schedule nem autorização de orçamento contínuo.

## 10. Reprodução

```bash
cd /c/Users/lucas/HPSI
git checkout feat/hpsi-v0.2-p0-3-fuzz-ci

# validações locais
cargo fmt --all -- --check
cargo fmt --manifest-path fuzz/Cargo.toml -- --check
cargo test -p hpsi-ops -p hpsi-format
cargo deny --config deny.toml check
cargo deny --manifest-path fuzz/Cargo.toml check
cargo audit
python -c "import yaml; [yaml.safe_load(open(p, encoding='utf-8')) for p in ['.github/workflows/ci.yml','.github/workflows/fuzz.yml']]"

# compilar e executar os cinco targets localmente
for t in fuzz_header fuzz_model_reader fuzz_ops_audit fuzz_ops_vq fuzz_entry_layout; do
  cargo +nightly fuzz build "$t"
done

# no Windows local, a runtime ASAN do Build Tools precisa estar no PATH:
export PATH="/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64:$PATH"
# no CI (Ubuntu) basta `cargo fuzz run` como no workflow.
```

## 11. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `.github/workflows/ci.yml` | job `fuzz-smoke` reescrito: nightly e cargo-fuzz fixos, corpus de fixtures com asserções, build dos 5 targets, smoke determinístico, cobertura e uploads; demais jobs intactos |
| `.github/workflows/fuzz.yml` | matriz com 5 targets, inputs `runs`/`rss_limit_mb`/`timeout_seconds`, nightly e cargo-fuzz fixos, corpus de fixtures, cobertura e validação; segue somente `workflow_dispatch` |
| `fuzz/regressions/fuzz_header/seed_valid_header.bin` | seed de header válido (128 B) |
| `fuzz/regressions/fuzz_model_reader/seed_untied.hpsi` | container completo (17.634 B) |
| `fuzz/README.md` | documenta que todos os targets têm fixtures versionados |
| `docs/audits/2026-11-11-hpsi-fuzz-ci.md` | este documento |

## 12. Commits e estado

| Commit | Conteúdo |
|---|---|
| `c9da646` | `ci(fuzz): build, smoke-test and collect coverage for all targets` |
| `2f4c68f` | `test(fuzz): seed reader targets for CI smoke` |
| commit deste documento | `docs: record fuzz CI integration (P0-3)` |

Staging conferido com `git diff --cached --name-only` antes de cada commit; `git add -A` não foi usado. A branch v0.1, as branches P0-1/P0-2 e os 41 itens não rastreados permanecem preservados; `fuzz/corpus/` e `fuzz/coverage/` continuam fora do Git.
