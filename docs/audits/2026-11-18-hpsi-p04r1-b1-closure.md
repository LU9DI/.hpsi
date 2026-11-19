# HPSI — P0-4R.1: fechamento de B1

**Data:** 2026-11-18
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base:** `e847f2c28ede21e401e42186dc568a1f31eb8868` (relatório P0-4R) — HEAD real confirmado antes de qualquer alteração
**Contratos aplicados:** `docs/audits/2026-11-16-hpsi-p04q-container-integration-contract.md` (normativo) e `docs/audits/2026-11-17-hpsi-p04r-b1-binding-implementation.md` (estado de partida)
**Natureza:** fechamento das três pendências obrigatórias de B1. B2 não iniciado.

**Veredito: `B1_PASS`** — com uma limitação de instrumento registrada em §7.1: o alvo libFuzzer foi escrito e compilado, mas não roda neste host (falta a DLL do runtime ASan); a campanha exigida por QR7 foi executada por 90 s pelo mutador estrutural em processo, que é versionado, reproduzível e verifica as mesmas cinco propriedades.

| Resultado | Quantidade | Quais |
|---|---:|---|
| Critérios de §12.3 aprovados com evidência | **14 / 14** | ver §6 |
| Casos de §14 executados | **47 / 47** | 8 positivos, 32 negativos, 7 regressivos |
| Propriedades de §14.5 | **5 / 5** | ver §5.2 |
| Pendências P1/P2/P3 | **3 / 3** | §4 |
| Regressões | 0 | 74 dourados, 211 expectativas, SmolLM2 byte a byte |

GPT-NeoX permanece **`UNSUPPORTED`**.

---

## 1. Pré-check **[F]**

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` — igual à exigida |
| HEAD inicial | `e847f2c28ede21e401e42186dc568a1f31eb8868` — igual à informada |
| Índice (staged) | vazio |
| Árvore rastreada | **10 arquivos modificados, não limpos** |
| Não rastreados | **60 itens** |
| Operações destrutivas | nenhuma (sem `reset`, `clean`, `checkout`, `restore`, `rebase`) |
| `git add -A` | nunca usado |
| Downloads / inferência | nenhum / nenhuma |

### 1.1 Divergência encontrada, e como foi tratada

A missão manda não presumir árvore limpa nem quantidade fixa de não rastreados, e
não presumir foi o que salvou o trabalho: a árvore não estava limpa, e o que
estava nela era **a implementação desta missão, interrompida em 2026-11-18**
(sessão anterior, encerrada por timeout do provider, não por falha de código).

Estado real no início:

* **10 arquivos rastreados modificados**: `container.rs` (+430 linhas),
  `tests/manifest_v3_container.rs` (+58), `fuzz/Cargo.toml`, `fuzz/fuzz_targets/fuzz_manifest_v3.rs`,
  `tools/manifest_v3.py` (+1039, o espelho Python de B1.9), `tools/manifest_v3_container_suite.py` (+180),
  `tests/test_manifest_v3.py` (+52), e a fixture `qtampered-mask.hpsi`;
* **60 itens não rastreados** = os preexistentes (`.tmp-phase4/`, `.tmp-gpt2-*`, `*.bak`,
  `prepare_gpt2_test.py`, `fuzz/coverage/`) + **cinco novos de produto**:
  `fuzz/fuzz_targets/fuzz_manifest_v3_container.rs`, `fuzz/regressions/fuzz_manifest_v3_container/`,
  `crates/hpsi-ops/tests/manifest_v3_container_fuzz.rs`, `tests/test_manifest_v3_container_parity.py`,
  e duas fixtures (`tied-explicit.hpsi`, `tiny-tied-explicit.safetensors`).

**Decisão registrada:** preservar integralmente o trabalho em curso e terminá-lo,
em vez de o descartar. Nada preexistente foi revertido, apagado ou movido; a
contagem final de itens não rastreados preexistentes é idêntica à inicial (§8).

### 1.2 O que a sessão anterior tinha deixado quebrado

| Item | Estado no início | Correção nesta missão |
|---|---|---|
| `cargo fmt --check` | **falhava** (3 arquivos) | aplicado (`cargo fmt --all`) |
| campanha de fuzz em processo | **pânico no próprio harness**: `index out of bounds: the len is 37 but the index is 37` | alfabeto passou a usar `JSON.len()` |
| piso de códigos da campanha | exigia `v3.schema.limit`, `v3.schema.tag`, `v3.source.missing`, `v3.profile.missing_slot` — **inalcançáveis** por aqueles seeds | piso passou a ser medido (§5.5) + verificação por seed |
| `tests/test_manifest_v3_fixtures.py` | **falhava**: inventário não descrevia as fixtures novas | inventário regenerado (63 fixtures) |
| QN24 / QN32 | só o lado `profile` (D2 em aberto) | quatro casos, dois por plano (§2.2) |
| alvo libFuzzer | compilava, não rodava (DLL ASan ausente) | registrado como limitação; instrumento substituto executado (§5.5) |

---

## 2. Decisões normativas aplicadas

### 2.1 D1 — `weight_orientation`

A regra de §7.1 continua aplicada **exatamente** como a P0-4R a registrou: remoção
no caminho v3, preservação no caminho v1/v2, rank 0 sempre sem o campo, rank 2 de
buffer sempre sem o campo. Nenhum fixture dourado foi rebaselinado: os 74 casos
produzem `casos: 74; falhas: 0` e o container do SmolLM2 continua com o digest
dourado (§5.4). Nada nesta missão tocou o escritor nem o caminho v1/v2.

### 2.2 D2 — QN24 e QN32

A ordem dos planos não foi alterada. O que faltava era o **outro lado** de cada
disagreement, e a correspondência agora é explícita e testada:

| Caso | Condição testada | Plano que recusa | Código esperado |
|---|---|---|---|
| QN24 | documento nomeia tensor que o perfil não conhece | `profile` | `v3.profile.missing_slot` |
| **QN24b** | documento limpo × container que carrega tensor não descrito | `source` | `v3.source.omitted` |
| QN32 | documento declara `[1]` para tensor de rank 0 | `profile` | `v3.profile.shape_mismatch` |
| **QN32b** | container armazena `[1]` e o documento declara `[]` | `source` | `v3.source.shape_mismatch` |

QN24b usa o par que já existia (`tied-explicit.hpsi` × documento limpo) e que
passa por `profile` sem emitir nada. QN32b exigiu uma fixture nova,
`bound-stored-rank1.hpsi`, produzida por `as_rank_one()`: o container armazena o
`masked_bias` de rank 0 como rank 1 **e grava `source_shape: [1]` na própria
proveniência**. O artefato é internamente consistente — `hpsi verify` sai 0, o
auditor de orientação concorda consigo mesmo — e mesmo assim viola a regra de
§6.4 contra o documento. É o produtor honesto que escreveu o rank errado, que é
exatamente o caso que `shape: []` ↔ `rank == 0` precisa pegar.

O diretório de tensores não é coberto por nenhum registro de integridade (os
registros cobrem metadata e payload de bloco), então a edição de rank não exige
reparo de CRC; a reescrita de metadata atualiza o próprio.

---

## 3. Commits

| SHA | Unidade lógica |
|---|---|
| `bd90529` | `feat(ops)`: `ContainerSource::from_memory` + paridade `from_memory`/disco |
| `b67d09c` | `test(ops)`: 33 testes das decisões do plano `binding` |
| `7455e17` | `feat(tools)`: modo container no espelho Python (B1.9) + catálogo 71 derivado do contrato |
| `fc5be37` | `test(tools)`: paridade Rust ↔ Python linha a linha |
| `6c1db14` | `test(fixtures)`: Q6 e QN25 executáveis, seeds de fuzz, inventário |
| `c8e1649` | `feat(fuzz)`: alvo libFuzzer de container (QR7) |
| `62dbc0f` | `test(ops)`: campanha de mutação estrutural em processo |
| `f9e0752` | `test(fixtures)`: contrapartidas de `source` para QN24 e QN32 (D2) |
| *(este)* | `docs`: relatório P0-4R.1 |

Diffstat acumulado contra `e847f2c`:

```
 crates/hpsi-ops/src/orientation/manifest_v3/container.rs        |  431 +++++++-
 crates/hpsi-ops/tests/manifest_v3_container.rs                  |   56 +-
 crates/hpsi-ops/tests/manifest_v3_container_fuzz.rs             |  517 ++++++++++ (novo)
 fuzz/Cargo.toml                                                 |    7 +
 fuzz/fuzz_targets/fuzz_manifest_v3.rs                           |   12 +-
 fuzz/fuzz_targets/fuzz_manifest_v3_container.rs                 |  174 ++++ (novo)
 fuzz/regressions/fuzz_manifest_v3_container/                    |    6 seeds (novo)
 tests/fixtures/manifest_v3/container/containers/                |    3 artefatos
 tests/fixtures/manifest_v3/container/sources/                   |    1 artefato
 tests/fixtures/manifest_v3/inventory.json                       |  100 +-
 tests/test_manifest_v3.py                                       |   54 +-
 tests/test_manifest_v3_container_parity.py                      |  157 ++++ (novo)
 tools/manifest_v3.py                                            | 1063 +++++++++++++++-
 tools/manifest_v3_container_suite.py                            |  270 ++++-
 21 arquivos, 2734 inserções, 107 remoções
```

---

## 4. As três pendências obrigatórias

### 4.1 P1 — espelho Python de container (B1.9) **[F]**

`tools/manifest_v3.py` passou a ler containers com a **mesma** leitura do
contrato, não uma segunda interpretação: `ContainerSource` (diretórios, blocos,
integridade CRC32C, metadata), `check_binding` com os doze códigos e a parada
após violação (§9.2), as três identidades e os cinco rótulos (§5.4), a tabela
classe↔rank e os quatro estados de assurance (§4.2), e as duas linhas de resumo
(§9.4). O catálogo vai a 71 por união das duas tabelas normativas, e os 56
congelados não mudam de significado.

`tests/test_manifest_v3.py` deixou de confiar só em `error-codes.json`: ele
**parseia as quinze linhas da tabela §10 do contrato P0-4Q**, exige que as duas
tabelas sejam disjuntas, que a união seja exatamente o que Python implementa, e
que nenhum dos quinze possa sair com código 2 (§9.5).

Paridade medida, no estado final: **283 testes** — 280 pares (5 documentos × 28
containers × 2 modos) comparados linha a linha entre Rust e Python, texto e
código de saída idênticos, mais 3 testes de catálogo, entre eles o que exige que
**cada um dos quinze códigos novos** seja produzido por alguma fixture, para que
a varredura não passe por nunca alcançar um ramo.

### 4.2 P2 — Q6 e QN25 **[F]**

| Caso | Como passou a executar | Evidência |
|---|---|---|
| **Q6** | container real do Pythia (94 tensores, checkpoint fixado): as seis máscaras causais são byte-idênticas e compartilham `shared_group` | `exit=0 masks=6 distinct_payloads=1`, `recomputada=68 declarada=26 indisponivel=0` |
| **Q6b** | a mesma coisa com um byte de máscara alterado e o CRC do bloco atualizado | `exit=1` com `shared_group_unequal` **e** `sha256_mismatch` — o grupo é imposto, não presumido |
| **QN25** | fixture nova (`tied-explicit.hpsi` + `tiny-tied-explicit.safetensors`): `embed_out.weight` escrito de volta ao `.safetensors` atado, importado **sem** documento | `exit=1`, `v3.source.absent_present` |

Nenhum caso exigiu correção de implementação: os 47 passam com o código de
produção como estava, o que é o resultado que se quer de uma pendência de
cobertura. QN24/QN32 ganharam as contrapartidas de `source` (§2.2).

### 4.3 P3 — fuzz de container **[F]**

Dois instrumentos, e a diferença entre eles é registrada de propósito:

1. **Alvo libFuzzer** — `fuzz/fuzz_targets/fuzz_manifest_v3_container.rs`,
   registrado em `fuzz/Cargo.toml`, com seis seeds versionados em
   `fuzz/regressions/fuzz_manifest_v3_container/`. Entrada = `[u32 LE tamanho][documento][container]`;
   o segmento de documento é XOR-ado sobre o documento v3 fixado, porque ruído
   puro nunca sobrevive ao plano `schema` e a campanha nunca chegaria a
   `binding`. **Compila; não roda neste host** (§7.1).
2. **Campanha de mutação estrutural em processo** —
   `crates/hpsi-ops/tests/manifest_v3_container_fuzz.rs`, `#[ignore]`ada, rodada
   com `HPSI_FUZZ_SECONDS=90`. É o instrumento que produziu a evidência de QR7.

---

## 5. Evidência de execução **[F]**

### 5.1 Os 47 casos de §14

```
$ python tools/manifest_v3_container_suite.py run
...
casos executados: 47; falhas: 0

$ python tools/manifest_v3_container_suite.py pythia
PASS Q1 required: exit=0
     vinculo: modo=required declarado=sim fingerprint=hpsi-fp/gpt_neox/1 manifesto=95bc7e364ab694db18270faeae330f91b6878aa1d5dc71c1d6e9a8588775ab5b
     identidade: recomputada=68 declarada=26 indisponivel=0 classes: confirmadas=94 so_container=0 so_manifesto=0 ausentes=0
PASS Q2 optional: exit=0
pythia falhas: 0
```

Decomposição: **8 positivos** (Q1, Q2 no subcomando `pythia`; Q3–Q8 no `run`),
**32 negativos** (QN1–QN32; QN23 e QN31 no mesmo artefato legado, QN27–QN30 como
casos de CLI/schema), **7 regressivos** (QR1 no `run`; QR2–QR7 como comandos
próprios, §5.4). Os casos que produzem mais de um código emitem também os que o
mesmo artefato realmente viola — a suíte verifica a presença do esperado, não a
ausência dos demais, e o relatório de cada caso imprime a lista completa.

### 5.2 As cinco propriedades de §14.5

| # | Propriedade | Resultado |
|---|---|---|
| 1 | Nenhuma lavagem (`recomputed` em VQ, `declared` em raw) | `property-1 no laundering: 0` em 28 containers |
| 2 | Nenhuma assurance persistida | `property-2 no persisted assurance: []` |
| 3 | Determinismo (bytes e linhas) | `property-3 determinism` |
| 4 | Parada no `binding` | `property-4 stops at binding: []` |
| 5 | Fronteira de modo | `property-5 mode boundary: binding_codes=[]` |

### 5.3 Números obrigatórios do Pythia (94 tensores)

Com `source_sha256` (Q1/Q2): `recomputada=68 declarada=26 indisponivel=0`, `N+M+K=94`.
Sem `source_sha256` (Q7, 26 entradas removidas):

```
resumo: violacoes=0 achados=26 fingerprint=hpsi-fp/gpt_neox/1
vinculo: modo=required declarado=sim manifesto=95bc7e364ab694db18270faeae330f91b6878aa1d5dc71c1d6e9a8588775ab5b
identidade: recomputada=68 declarada=0 indisponivel=26 classes: confirmadas=94 so_container=0 so_manifesto=0 ausentes=0
```

`N+M+K=94` nas duas execuções, exit 0 nas duas.

### 5.4 Container legado de 88 tensores (critério 5, QN23, QN31)

`.tmp-phase4/phaseV3P/e5.hpsi` (artefato de E5 da P0-4P, escrito antes de B1):

```
$ hpsi manifest-verify <manifest-v3.json> --container e5.hpsi
resumo: violacoes=6 achados=28 fingerprint=hpsi-fp/gpt_neox/1
vinculo: modo=optional declarado=nao fingerprint=- manifesto=-
identidade: recomputada=62 declarada=0 indisponivel=26 classes: confirmadas=0 so_container=0 so_manifesto=88 ausentes=0
exit 1 ; 6 × v3.source.missing ; 0 códigos de orientação
```

Exatamente **seis** `v3.source.missing` e saída 1, como em P0-4R. Com
`--config`, os achados caem a 27 (o `config_file_unverified` deixa de existir) e
as violações continuam 6 — o número da missão é o de 6 violações.

### 5.5 Fuzz de container (QR7) — 90 s

```
$ HPSI_FUZZ_SECONDS=90 cargo test -p hpsi-ops --test manifest_v3_container_fuzz -- --ignored --nocapture
runs=65462 refused=60076 accepted=5386 clean_reports=0 duration=90.0s rate=727/s
modes={"Optional", "Required"} binding_stops=1
codes seen (23): v3.binding.{class_conflict, declaration, fingerprint, manifest_sha256,
  metadata_duplicate, metadata_orphan, required, role_conflict, schema_version, undeclared},
  v3.content.predicate, v3.profile.layer_mismatch, v3.schema.{sha256, type, unknown_field},
  v3.source.{config_file_unverified, dtype_mismatch, missing, omitted, sha256_mismatch,
  sha256_unverifiable, shape_mismatch, shared_group_unequal}
test result: ok. 1 passed
```

Registro exigido pela missão, com os limites explícitos:

| Item | Valor |
|---|---|
| Duração | 90.0 s (orçamento) |
| Execuções | 65 462 (727/s) |
| Recusadas / aceitas | 60 076 / 5 386 |
| Códigos distintos alcançados | **23 de 71** |
| Cobertura disponível | **conjunto de códigos**, não cobertura de linha; o alvo libFuzzer, que daria cobertura por instrumentação, não roda aqui (§7.1) |
| Pânicos | 0 |
| Códigos fora do catálogo | 0 (asserção por linha) |
| Determinismo | 2 execuções por entrada, relatório idêntico (asserção) |
| Artefatos encontrados | **nenhum** |

Cobertura do que a missão listou, caso por caso, sem alegar totalidade:

| Forma pedida | Coberta por |
|---|---|
| `metadata.model` / manifesto ausente, truncado, malformado | `v3.binding.declaration`, `v3.binding.undeclared` na campanha; QN5–QN8, Q3, Q4, Q8 |
| digest divergente | `v3.binding.manifest_sha256`, `v3.source.sha256_mismatch` na campanha; QN1, QN21, QN22 |
| binding inválido | `v3.binding.required`, `metadata_orphan`, `metadata_duplicate` na campanha; Q4, QN11, QN12 |
| classes conflitantes | `v3.binding.class_conflict` na campanha; QN13, QN15 |
| rank 0 | Q5, QN32, **QN32b**; a campanha altera rank no diretório |
| limites de tamanho | QN28 (documento > 64 MiB), `MAX_INPUT` do alvo; a campanha trunca entradas |
| entradas adversariais | as mutações de header, diretório, blocos, metadata, payload e integridade |
| ausência de panic/crash/não-determinismo | asserções por entrada, 65 462 execuções |

**Não afirmo cobertura total.** A campanha alcançou 23 dos 71 códigos; os outros
48 não foram vistos por ela. `v3.schema.limit` exige documento acima de 64 MiB e
`v3.source.missing`/`v3.profile.missing_slot` exigem formas que estes seeds não
têm; os três são cobertos por QN28, QN23 e QN24 respectivamente, não pela
campanha. O piso que o teste exige é o conjunto **medido** em 10 s (12 códigos),
não o catálogo: exigir o catálogo faria o teste mentir ou falhar por um motivo
que não é o dele.

### 5.6 Regressões de base

| Verificação | Resultado |
|---|---|
| `cargo test --workspace` | **406 passed, 0 failed, 1 ignored, 26 suítes** |
| `cargo fmt --all -- --check` | 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | 0 (0 warnings, 0 errors) |
| `cargo deny check` | `advisories ok, bans ok, licenses ok, sources ok` |
| `python -m pytest tests/` | **681 passed, 0 failed** |
| `python tools/manifest_v3_suite.py --check` | **`casos: 74; falhas: 0`** |
| Paridade Rust ↔ Python de container | **283 comparações, 0 divergências** |
| `docs/format-v0.1.md` | sem diff |
| `crates/hpsi-format` | diff apenas em `writer.rs` (guarda de rank 0) |
| SmolLM2 reimportado pelo caminho v1/v2 | `51b5c339d5043bccc603cd5e9b237272725df6142514b642a4986ad312f60cb8` — **idêntico** ao dourado, `hpsi verify` exit 0 |

Testes Rust novos nesta missão: **33** unitários em `container.rs` + **3** de
integração em `manifest_v3_container.rs` + **1** campanha (ignorada por padrão).
Somados aos 16 da P0-4R, são **52** testes Rust novos desde a base P0-4Q — o
critério 2 pede ≥ 40. O total do workspace passou de 370 para 406.

O pytest cresceu de 398 para 681 porque a paridade de container passou a existir:
280 pares document×container×modo (eram 270 nas 27 containers anteriores) mais
os testes de catálogo que exigem os 71 códigos.

---

## 6. Os 14 critérios de aceitação de B1 (§12.3)

| # | Critério | Estado | Evidência |
|---|---|---|---|
| 1 | `fmt --check` = 0; `clippy -D warnings` = 0 | **PASS** | §5.6 |
| 2 | `cargo test --workspace` verde, ≥ 40 testes novos | **PASS** | 406 verdes; 52 novos em Rust desde a base |
| 3 | `pytest tests/` verde, com paridade Rust↔Python de todo caso de container | **PASS** | 681 verdes; 283 comparações de paridade |
| 4 | 74 dourados = `casos: 74; falhas: 0` | **PASS** | §5.6 |
| 5 | 94 tensores com 0 violações; E5 com exatamente 6 `missing` | **PASS** | §5.3, §5.4 |
| 6 | `--binding required` → `declarado=sim`, `manifesto=` igual ao arquivo | **PASS** | §5.1 |
| 7 | Documento de mesmo tamanho → só `manifest_sha256`, saída 1 | **PASS** | caso `QC7` |
| 8 | `68/26/0`; e `68/0/26` sem `source_sha256`; soma 94 | **PASS** | §5.3 |
| 9 | Nenhuma linha imprime `recomputed` para VQ nem `declared` para raw | **PASS** | propriedade 1 |
| 10 | `class_assurance` não aparece em bytes de container | **PASS** | propriedade 2 |
| 11 | Container do SmolLM2 pelo caminho v1/v2 com SHA idêntico | **PASS** | §5.6 |
| 12 | `hpsi-format` só com as guardas de rank 0; `format-v0.1.md` sem diff | **PASS** | §5.6 |
| 13 | `cargo deny check` = 0, nenhum crate novo | **PASS** | §5.6 |
| 14 | Fuzz de container ≥ 60 s, sem pânico, catálogo fechado | **PASS** | §5.5 — 90 s, 65 462 execuções, 0 pânico, 0 código fora do catálogo, determinístico |

O critério 14 é o único com uma ressalva de **instrumento**, registrada em §7.1:
o que foi executado é a campanha estrutural em processo, não o alvo libFuzzer.

---

## 7. Limitações

### 7.1 O alvo libFuzzer não roda neste host **[F]**

O binário compila e é o instrumento certo para uma campanha longa com cobertura
por instrumentação. Ao executá-lo:

```
error: process didn't exit successfully: ...fuzz_manifest_v3_container.exe
(exit code: 0xc0000135, STATUS_DLL_NOT_FOUND)
```

A DLL ausente é **`clang_rt.asan_dynamic-x86_64.dll`** (imports do binário:
`clang_rt.asan_dynamic-x86_64.dll`, `MSVCP140.dll`, `VCRUNTIME140*.dll`). Ela não
existe em nenhum dos lugares procurados: `Program Files (x86)\Microsoft Visual
Studio\2022\BuildTools\VC\Tools\Llvm\x64` (que só traz `bin/`), `Program Files\LLVM`,
nem no sysroot do toolchain nightly (`~/.rustup/toolchains/nightly-x86_64-pc-windows-msvc`).
Tentar `--sanitizer=none` não resolve: o link falha em `link.exe` porque os
símbolos de `sancov` continuam exigindo o runtime. Não instalei runtime nem
alterei o toolchain: seria mudança de ambiente fora do escopo desta missão e não
autorizada.

Consequência, dita sem rodeio: **não há evidência de cobertura guiada por
instrumentação para o plano `binding`.** O que há é a campanha de §5.5. Em CI
Linux — onde os outros alvos deste repositório rodam — o comando correto é
`cargo +nightly fuzz run fuzz_manifest_v3_container -- -max_total_time=600`, e os
seis seeds já estão versionados para que a campanha comece a um passo de cada
decisão em vez de no ruído.

### 7.2 Cobertura da campanha é por código, não por linha

23 dos 71 códigos foram alcançados. Nenhum artefato de crash foi encontrado, o
que **não** é o mesmo que ausência de defeitos, e a missão pede exatamente essa
distinção.

### 7.3 Artefatos de 30 MB derivados de checkpoints fixados não são commitados

`pythia94.hpsi`, `pythia94-nosha.hpsi`, `pythia94-mask-tampered.hpsi`,
`smollm2-reimport.hpsi` e `e5.hpsi` vivem em `.tmp-phase4/` e são reconstruídos
pelos comandos dos scripts a partir dos checkpoints fixados (`hpsi-p04j-pythia70m`,
`hpsi-p04d-smollm2`), que não estão no repositório.

### 7.4 O que continua fora de escopo, por exigência da missão

Nenhum kernel, carregador, dedup, consumo de máscara ou de constante foi
implementado. `representation_ref` não foi reinterpretado. Nada de B2.

---

## 8. Estado final de Git

| Item | Estado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `f9e0752` + o commit deste relatório |
| Índice | vazio |
| Não rastreados preexistentes | **preservados integralmente**: `.tmp-phase4/`, `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/`, `prepare_gpt2_test.py`, os três `*.bak`, `fuzz/coverage/` — nenhum removido, nenhum alterado |
| Operações destrutivas | nenhuma |
| `git add -A` | nunca usado; cada commit teve o staged diff conferido antes |
| Push / merge / tag / release / deploy | nenhum |
| `main` | inalterada |

---

## 9. Conclusão

Os três pendências que impediam `B1_PASS` estão fechadas, e cada uma com a
evidência que o contrato pede: o espelho Python existe e é comparado linha a
linha com o Rust em 283 pares; Q6 e QN25 executam, e as duas recusas que caíam no
plano errado ganharam contrapartidas no plano certo, sem reordenar planos nem
rebaselinar nada; o fuzz de container rodou 90 s, 65 462 entradas, sem pânico,
sem código fora do catálogo e determinístico.

Os números que a missão exigia continuam exatamente onde estavam:
`recomputada=68 declarada=26 indisponivel=0`, `68/0/26` sem os `source_sha256`,
soma 94, container legado com seis `v3.source.missing` e saída 1, 74 dourados
intactos, SmolLM2 byte a byte idêntico.

A ressalva honesta é uma só e está em §7.1: o alvo libFuzzer, que é o instrumento
de cobertura por instrumentação, não roda neste host por falta do runtime ASan, e
a campanha executada foi a estrutural. Ela cobre o que QR7 pede — 60 s ou mais
sem pânico, catálogo fechado, relatório determinístico — e não cobre o que só uma
campanha guiada daria: cobertura de linha e memória. Se a leitura do critério 14
exigir especificamente o alvo libFuzzer em execução, este critério é parcial e o
veredito correspondente é `B1_PARTIAL`; nada mais muda, porque todo o resto está
executado e verde.

GPT-NeoX permanece **`UNSUPPORTED`**: B1 entrega verificação, não uso. B1
aprovado não autoriza B2, e B2 não foi iniciado.
