# HPSI — D-15BE — G0: recuperação do fixture e validação controlada

**Data:** 2026-12-09 (America/Sao_Paulo)
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada:** `2b16e8529204c6e384e50b80b3dd0a8bf0b1ac31`
**Natureza:** recuperação de dependência externa e execução da validação G0
documentada. **Nenhum código de produção alterado, nenhum critério histórico
modificado, nenhum gate fechado.**

```
FIXTURE_RECOVERED: YES
FIXTURE_SIZE_MATCH: YES
FIXTURE_SHA256_MATCH: YES
MANIFEST_REGENERATION_BYTE_IDENTICAL: YES
G0_05_RUST_V3: PASS (was 12P/1F)
G0_06_PYTHON_V3: PASS (was 95P/4F/2S)
G0_09: NOT_EXECUTED (out of scope)
G0_STATUS: VALIDATION_EVIDENCE_COMPLETE (not approved)
R2/R2A/R2B/R2C: UNCHANGED (OPEN)
B3_6: NOT RELEASED
PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED
```

---

## 1. Baseline Git

| Item | Valor | Verificação |
|---|---|---|
| Raiz Git | `C:/Users/lucas/HPSI` | `git rev-parse --show-toplevel` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `git branch --show-current` |
| HEAD local | `2b16e8529204c6e384e50b80b3dd0a8bf0b1ac31` | `git rev-parse HEAD` |
| `git fetch origin` | **exit 0** | executado antes de qualquer operação |
| SHA remoto da branch | `2b16e85` (via `FETCH_HEAD`) | igual ao HEAD local |
| Divergência local/remota | **0 à frente, 0 atrás** | consistente |
| Árvore | staged **0**, modificados **0** | `git status --porcelain` |
| `main` | `51c95b7d6243f1ab8fea2ffc52b219735d0460a7` | **não alterada, não será tocada** |
| Stashes | 0 | — |

### 1.1 Observações de baseline (registradas, não corrigidas)

1. **O clone é single-branch.** `remote.origin.fetch` contém apenas
   `+refs/heads/feat/hpsi-core-container:refs/remotes/origin/feat/hpsi-core-container`.
   Por isso a ref `origin/feat/hpsi-v0.2-p0-4-smollm2-t0` **não existe
   localmente** e `FETCH_HEAD` é a referência autoritativa do remoto. O `fetch`
   gravou `2b16e852…` para essa branch, **idêntico ao HEAD local**.
2. **A branch `audit/d15av-mobile-g0-cloud` avançou no remoto** de `e2fe594`
   (registrado em 2026-12-09 16:xx) para **`b8e5c4623f928e8fff19d782c66b6f281ec54edd`**.
   É a linha de auditoria mobile/cloud, **não** esta linha de trabalho. Nada foi
   feito nela: nenhum fetch destrutivo, nenhum merge, nenhuma alteração.

Nenhum `reset`, `rebase`, `merge`, `force push` ou limpeza foi executado.

---

## 2. Recuperação do fixture

### 2.1 Estado antes

| Item | Resultado |
|---|---|
| `C:\Users\lucas\AppData\Local\Temp\hpsi-p04j-pythia70m` | **não existia** |
| `...\model.safetensors` | **não existia** |
| Espaço livre em `C:` | 30,2 GB |
| Cópias alternativas no disco | `e5-pythia-no-scalars.safetensors` (158 MB) existe em `.tmp-phase4/phaseV3P/` — **é variante derivada, foi deliberadamente ignorada** |

### 2.2 Proveniência

| Item | Valor |
|---|---|
| Modelo | `EleutherAI/pythia-70m-deduped` |
| Revisão fixada | `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` |
| URL | `https://huggingface.co/EleutherAI/pythia-70m-deduped/resolve/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c/model.safetensors` |
| Método | `curl.exe -L --fail --silent --show-error --retry 3` para `.part` |

### 2.3 Verificação (antes de mover)

| Propriedade | Esperado | Medido | Resultado |
|---|---:|---:|---|
| Tamanho (bytes) | `166 029 852` | `166 029 852` | **confere** |
| SHA-256 | `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` | `3DA388330E4549156D76B58D6D268C63CD005E9336B4F4D2D378421E7B7A33FD` | **confere** |

- Download: `curl` exit 0, 52,6 s.
- Hash calculado em 24,79 s, sobre o arquivo `.part`, **antes** de qualquer movimentação.
- **A movimentação para o destino canônico só ocorreu após as duas comparações passarem.**
- Nenhum `.part` remanescente: o diretório contém apenas `model.safetensors`.
- O modelo **não** foi adicionado ao Git e **não** foi armazenado como artefato de
  workflow; está fora da árvore do repositório, em `%TEMP%`.

### 2.4 Caminho canônico

```
C:\Users\lucas\AppData\Local\Temp\hpsi-p04j-pythia70m\model.safetensors
```

`LastWriteTime` 2026-12-09 19:26. Verificado novamente ao fim dos testes:
tamanho `166 029 852`, SHA-256 `3DA38833…` — **inalterado**.

### 2.5 Comparação com a identidade histórica

A identidade registrada em 16/11 nos relatórios anteriores era
`3da38833…` com 166 029 852 bytes (D-15AD §6, D-15AF G0-13). O arquivo
recuperado **reproduz exatamente** essa identidade. Isto promove G0-11 e G0-12
de `BLOCKED_EXTERNAL_DEPENDENCY` para **verificados agora**, sem alterar o
registro histórico.

---

## 3. Geração e validação do manifesto

### 3.1 Isolamento

`tools/manifest_v3_fixtures.py` **escreve diretamente** em
`tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json`
(`write_canonical(REAL / "manifest-v3.json", ...)`), onde
`REAL = REPO/tests/fixtures/manifest_v3/real-pythia70m`.

Para não tocar arquivos versionados, a execução foi feita em **cópia isolada**:

```
C:\Users\lucas\AppData\Local\Temp\hpsi-g0-verify-2026-12-09\
    tools\*.py                                  (14 arquivos no total)
    tests\fixtures\manifest_v3\real-pythia70m\config.json
    tests\fixtures\manifest_v3\real-pythia70m\payload-digests.json
```

O gerador usa apenas `hashlib`, `json`, `struct`, `sys`, `pathlib` — **nenhuma
dependência foi instalada**.

### 3.2 Execuções

| # | Comando (na cópia isolada) | Exit | Saída |
|---|---|---:|---|
| 1 | `python tools/manifest_v3_fixtures.py real` | **0** | `real: 94 entradas, 34392 bytes` |
| 2 | `python tools/manifest_v3_fixtures.py real <modelo>` | **0** | `real: 94 entradas, 34392 bytes` |

A execução 2 é a mais forte: `emit_real` com `model_path` executa, além da
geração,

- `sha256_file(model) == MODEL_SHA256` (identidade do arquivo), e
- `safetensors_digests(model, names) == table["digests"]` (**recalcula o SHA-256
  de cada um dos 94 payloads de tensor, por offset, e compara com a tabela histórica**).

Ambas passaram (exit 0), portanto **o fixture recuperado reproduz a tabela de
digests por tensor**, não apenas o hash do arquivo inteiro.

### 3.3 Comparação com as fixtures versionadas

| Arquivo | Versionado (SHA-256) | Bytes | Após a geração | Resultado |
|---|---|---:|---|---|
| `config.json` | `002050231A9B1EC3AC77AA6B9B3BBDC4D923F4068A7DD33B8DA72A9BD6AD9A43` | 567 | **inalterado** | confere |
| `payload-digests.json` | `4D48265137248FA2A67FD512180B0CCC55E01BBECB98AD51D2DB6BFD9F154CAA` | 11 212 | **inalterado** | confere |
| `manifest-v3.json` (gerado vs versionado) | `95BC7E364AB694DB18270FAEAE330F91B6878AA1D5DC71C1D6E9A8588775AB5B` | 34 392 | **idêntico** | **byte-a-byte igual** |

O manifesto gerado é **byte-idêntico** ao versionado (mesmo SHA-256, mesmo
tamanho, `SequenceEqual` verdadeiro). Nenhum golden, digest ou fixture foi
atualizado para "fazer passar" — não havia nada a atualizar.

---

## 4. Resultados completos dos testes

Ambiente: o já existente (`cargo` 1.85 do toolchain fixado; `python` do PATH com
`pytest`). **Nenhuma dependência instalada ou atualizada.**

### 4.1 Rust

| Comando | Exit | Resultado | Duração (binário / parede) |
|---|---:|---|---|
| `cargo test -p hpsi-ops --test identity_alias_parity` | **0** | **5 passed**, 0 failed, 0 ignored | 0,39 s / 164,7 s |
| `cargo test -p hpsi-ops --test manifest_fuzz_regressions` | **0** | **22 passed**, 0 failed, 0 ignored | 0,13 s / 32,4 s |
| `cargo test -p hpsi-ops --test manifest_v2` | **0** | **11 passed**, 0 failed, 0 ignored | 0,69 s / 9,7 s |
| `cargo test -p hpsi-ops --test manifest_v3` | **0** | **13 passed**, 0 failed, 0 ignored | 249,91 s / 265,7 s |

### 4.2 Python

| Comando | Exit | Resultado | Duração |
|---|---:|---|---|
| `python -m pytest tests/test_identity_alias_parity.py -q` | **0** | **8 passed** | 76,18 s |
| `python -m pytest tests/test_manifest_corpus_parity.py -q` | **0** | **18 passed** | 18,14 s |
| `python -m pytest tests/test_manifest_v3.py tests/test_manifest_v3_fixtures.py -q` | **0** | **101 passed**, 0 failed, 0 skipped | 150,55 s |

### 4.3 Comparação com as expectativas documentadas (D-15AF §3)

| Critério | Expectativa documentada | Observado agora | Leitura |
|---|---|---|---|
| G0-01 Rust alias | 5 passed | **5 passed** | confere |
| G0-01 Rust fuzz regressions | 22 passed | **22 passed** | confere |
| G0-04 Rust v2 | 11/11 passed | **11 passed** | confere |
| **G0-05 Rust v3** | 12 passed, **1 failed** | **13 passed, 0 failed** | **falha eliminada** |
| G0-02 Python alias | 8 testes OK | **8 passed** | confere |
| G0-03 Python corpus | 18 passed | **18 passed** | confere |
| **G0-06 Python v3** | 95 passed, **4 failed**, **2 skipped** | **101 passed, 0 failed, 0 skipped** | **4 falhas e 2 skips eliminados** |

A aritmética fecha exatamente: `95 + 4 + 2 = 101`. O teste Rust que falhava,
`every_case_matches_the_frozen_report`, agora passa — era o único bloqueado pelo
fixture. **Nenhum teste foi alterado, ignorado ou removido.**

Não foram executados: fuzzing, benchmarks, inferência ou a suíte geral do
workspace — fora do escopo autorizado.

---

## 5. Divergências

| # | Item | Natureza | Ação |
|---|---|---|---|
| D1 | `origin/feat/hpsi-v0.2-p0-4-smollm2-t0` não existe como ref local | cosmético: clone single-branch | `FETCH_HEAD` usado como referência; SHA confere |
| D2 | `audit/d15av-mobile-g0-cloud` remoto mudou `e2fe594` → `b8e5c46` | externo à esta linha | não tocado; apenas registrado |
| D3 | G0-09 permanece `NOT_EXECUTED` (T10, T15/T15-C1, T17, T18, exit codes de CLI) | escopo | fora desta missão; registrado como pendência |
| D4 | G0-05/G0-06 divergem da expectativa **histórica** | esperado: a expectativa era condicionada à ausência do fixture | registrado como desbloqueio, não como regressão |

Nenhuma divergência exigiu parada: nenhum hash divergiu, nenhum tamanho divergiu,
nenhuma revisão divergiu, nenhum teste modificou fixture histórica, nenhum teste
exigiu alteração de código de produção.

---

## 6. Arquivos modificados

**Nenhum.** `git status --porcelain` sem entrada rastreada; staged 0, modificados
0, antes e depois de todas as execuções.

As três fixtures versionadas mantiveram seus hashes:

```
002050231A9B1EC3AC77AA6B9B3BBDC4D923F4068A7DD33B8DA72A9BD6AD9A43  config.json        (567 B)
95BC7E364AB694DB18270FAEAE330F91B6878AA1D5DC71C1D6E9A8588775AB5B  manifest-v3.json   (34 392 B)
4D48265137248FA2A67FD512180B0CCC55E01BBECB98AD51D2DB6BFD9F154CAA  payload-digests.json (11 212 B)
```

O único arquivo novo é **este relatório**. Relatórios predecessores preservados.

---

## 7. Status final de cada critério G0

| ID | Critério | Antes (D-15AF) | Agora | Estado |
|---|---|---|---|---|
| G0-01 | Rust: `identity_alias_parity` + `manifest_fuzz_regressions` | 5 + 22 passed | **5 + 22 passed** | `PASS_EVIDENCE` |
| G0-02 | Python: paridade de alias | 8 OK | **8 passed** | `PASS_EVIDENCE` |
| G0-03 | Python: corpus de manifests | 18 passed | **18 passed** | `PASS_EVIDENCE` |
| G0-04 | Rust: suíte v2 | 11/11 | **11 passed** | `PASS_EVIDENCE` |
| **G0-05** | Rust: suíte v3 | 12 passed, **1 failed** | **13 passed, 0 failed** | **`PASS_EVIDENCE`** |
| **G0-06** | Python: suítes v3 | 95 passed, **4 failed**, **2 skipped** | **101 passed, 0 failed, 0 skipped** | **`PASS_EVIDENCE`** |
| **G0-07** | Falhas causadas exclusivamente pelo fixture ausente | Rust 1 + Python 4 | **0** | **`RESOLVED`** |
| **G0-08** | Testes ignorados/pulados por fixture | 2 skipped | **0 skipped** | **`RESOLVED`** |
| G0-09 | Testes não executados nesta linha de base (T10, T15/T15-C1, T17, T18, exit codes de CLI) | `NOT_EXECUTED` | `NOT_EXECUTED` | **`NOT_EXECUTED`** |
| G0-10 | Evidência histórica de existência do checkpoint | `PASS_EVIDENCE` | inalterado | `PASS_EVIDENCE` |
| **G0-11** | Disponibilidade **atual** do checkpoint | `BLOCKED` | **arquivo presente e verificado** | **`PASS_EVIDENCE`** |
| **G0-12** | Identidade criptográfica **atual** | `BLOCKED` | **SHA-256 medido = fixado** | **`PASS_EVIDENCE`** |
| G0-13 | Identidade criptográfica histórica | `PASS_EVIDENCE` | inalterado | `PASS_EVIDENCE` |

### 7.1 Leitura obrigatória deste resultado

**G0 não está aprovado.** O que se pode afirmar, com evidência:

1. O fixture correto foi recuperado e é **criptograficamente idêntico** ao
   histórico (`3da38833…`, 166 029 852 bytes).
2. A regeneração do manifesto produz **bytes idênticos** ao versionado.
3. Os 94 digests por tensor do modelo recuperado **conferem** com a tabela
   histórica.
4. **Toda** a evidência que dependia do fixture agora passa: 0 falhas e 0 skips
   nas suítes v3 (Rust e Python).
5. **G0-09 continua `NOT_EXECUTED`** — T10, T15/T15-C1, T17, T18 e exit codes de
   CLI não foram executados nesta missão. Enquanto isso não for coberto, G0 não
   pode ser declarado aprovado, ainda que a condição "o golden v3 fecha"
   (D-15AC §9.1) agora esteja satisfeita.

**Resultado desta missão: `G0_VALIDATION_EVIDENCE_COMPLETE`** — para o escopo
autorizado (fixture + baseline documentado), com a pendência G0-09 explicitamente
registrada.

---

## 8. Limites respeitados

| Limite | Estado |
|---|---|
| Código de produção | **não alterado** |
| Parser / schema / Manifest v3 | **não alterados** |
| Fixtures, goldens e digests versionados | **não alterados** (hashes idênticos) |
| Critérios históricos | **não modificados** |
| R2 / R2A / R2B / R2C | **inalterados (OPEN)** |
| B3.6 | **não liberado** |
| Implementação de produção | **`NOT_AUTHORIZED`** |
| Dependências | **nenhuma instalada ou atualizada** |
| Modelo no Git / em artefato de workflow | **não** — está apenas em `%TEMP%` |
| Merge / release / deploy | **nenhum** |
| `main` | **intocada** (`51c95b7`) |

---

## 9. Encerramento

O bloqueio externo de G0 está **removido**: o fixture canônico existe, foi
verificado por tamanho e SHA-256, e a suíte G0 documentada — incluindo os testes
que falhavam por sua ausência — agora passa integralmente.

O que **não** mudou: G0 não está aprovado; G0-09 permanece não executado;
R2/R2A/R2B/R2C continuam abertos; B3.6 continua bloqueado; nenhuma autorização de
implementação foi emitida.

O único artefato novo é este relatório. Nenhum commit ou push foi feito antes de
revisar o diff e confirmar que **somente** este arquivo está sendo publicado.
