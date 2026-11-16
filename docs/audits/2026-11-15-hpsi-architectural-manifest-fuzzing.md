# HPSI — Fuzzing do manifesto arquitetural e da resolução de papéis (P0-4I)

**Data:** 2026-11-15
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD na origem:** `7b31e79c43258f52390bfd71ea85fa6f208d6a9b`
**Commit de alvos, seeds e testes:** `9f213e1` (`test(fuzz): fuzz the architectural manifest and role resolution`)
**Natureza:** cobertura fuzz e testes de regressão. Nenhum peso, container ou byte do formato físico v0.1 foi alterado; nenhum modelo foi baixado; a política da P0-4G não mudou. Sem push, merge, tag, release, publicação ou deploy; P0-4J, P0-4K e P0-5 não iniciados.

---

## 1. Objetivo e resultado

A P0-4F introduziu o parser do manifesto v2 e a P0-4G a política que resolve `tensor_role=unknown` contra uma declaração externa. As duas superfícies foram cobertas por testes de exemplo, não por fuzzing: cada caso era escrito à mão, e o que ninguém pensou em escrever ficava fora.

Esta missão adiciona dois alvos libFuzzer para essa superfície, um corpus de 15 seeds legíveis — um por estado semântico —, 18 regressões em Rust e um teste de paridade Rust/Python sobre o corpus.

| Item | Resultado |
|---|---|
| Alvos novos | `fuzz_manifest_v2`, `fuzz_manifest_audit` (build com ASAN: exit 0) |
| Campanhas | 41 745 + 48 291 execuções (121 s cada), 0 crashes, 0 timeouts, 0 artefatos |
| Cobertura libFuzzer | `cov` 2 220 e 2 344; `ft` 6 785 e 6 273 |
| Corpus | 15 seeds versionados; ambos os alvos partem deles |
| Regressões | 18 testes em `crates/hpsi-ops/tests/manifest_fuzz_regressions.rs` |
| Paridade Rust/Python | 15/15 seeds com o mesmo veredito (`tests/test_manifest_corpus_parity.py`) |
| Portões | `cargo fmt` 0, `clippy -D warnings` 0, `cargo test` 331, `pytest` 291, `compileall` 0, `cargo deny` 0 (workspace e fuzz), `fuzz build` 0, smoke 0 |

**Veredito: PASS**, com duas ressalvas registradas: o smoke/campanha prova ausência de crash **nas execuções feitas**, nunca ausência de vulnerabilidades (§10.1), e uma lacuna de paridade real foi encontrada e documentada sem alterar comportamento (§9, F1).

## 2. Pré-verificação

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD completo | `7b31e79c43258f52390bfd71ea85fa6f208d6a9b` (esperado `7b31e79`, confirmado) |
| Árvore rastreada | limpa |
| Índice | nada preparado |
| Commits P0-4G / P0-4H | `8e41771` (feat, +1574/−56, 7 arquivos) e `3036af5` (feat, +1052, 3 arquivos) lidos e coerentes com os respectivos relatórios |
| Itens não rastreados | 42 na origem, preservados; `.tmp-phase4/phaseGen/` preservado |
| Infraestrutura P0-2 | `fuzz/Cargo.toml`, 5 alvos, `fuzz/regressions/` (19 fixtures) e `fuzz/deny.toml` intactos |

Nenhuma divergência. A infraestrutura da P0-2 foi reutilizada, não substituída: os 5 alvos existentes continuam compilando e não foram editados.

## 3. Alvos e superfícies

| Objetivo da missão | Superfície de código | Onde é coberto |
|---|---|---|
| A. Parser do manifesto v2 | `orientation::manifest_v2::facts_from_object`, `ArchitectureFacts::from_json` | `fuzz_manifest_v2` |
| B. `RoleResolutionPolicy` / `resolve_role` | `orientation::resolve_role` via `audit_container` | `fuzz_manifest_audit` |
| C. Identidade e validação estrutural | `validate_identity`, `validate_llama_fingerprint`, `ManifestIdentity` | `fuzz_manifest_v2` (+ regressões) |
| D. Agrupamento e classificação | `parse_entry`, `validate_groupings`, `_classify` do gerador | `fuzz_manifest_v2` (+ regressões) |
| E. Integração papel ↔ auditoria | `audit_container`, `role_conflicts`, contadores | `fuzz_manifest_audit` |

### 3.1 `fuzz_manifest_v2` (182 linhas)

Entrada: bytes arbitrários lidos como documento de manifesto. O alvo chama `ArchitectureFacts::from_json` e, se o documento for aceito, verifica duas propriedades que o parser afirma sobre si mesmo:

1. **A política é a que a versão declarada seleciona.** Lendo `version` do próprio documento, um manifesto v1 tem de produzir `RoleResolutionPolicy::V1` e nenhum sinal de identidade; um v2 tem de produzir `V2` e impressão digital estabelecida.
2. **A leitura é determinística.** O mesmo texto é parseado duas vezes e um resumo comparável (`policy`, `identity`, `model_type`, nome/papéis/orientação/eixo/forma/aliases de até 16 entradas) tem de coincidir. Um manifesto que parseasse diferente na segunda leitura tornaria qualquer auditoria irreproduzível.

Além disso, em documentos aceitos: papéis formam conjunto (sem duplicatas após ordenar), `effective_orientation` deriva `linear_out_in` de `linear_projection`, `index_axis` só aparece com o papel indexado e um embedding Llama indexa o eixo 0, e a tabela de regras (`validate_entry_layout`) é alcançada sem panic.

As rejeições **não** são verificadas por texto: o alvo afirma `Result::Err`, não a mensagem. Congelar a redação faria qualquer melhoria de diagnóstico falhar o fuzzer.

### 3.2 `fuzz_manifest_audit` (309 linhas)

Entrada: bytes arbitrários lidos como manifesto. O lado do container é construído em memória, uma vez por processo, pelo **writer de produção** (`ModelWriter::write_streaming_with_metadata`), com quatro tensores que cobrem os três estados de declaração do container:

| Tensor | Papel gravado | Estado do lado container |
|---|---|---|
| `model.layers.0.mlp.down_proj.weight` | `linear_projection` | declaração explícita |
| `model.layers.0.self_attn.q_proj.weight` | `linear_projection` | declaração explícita |
| `model.embed_tokens.weight` | `unknown` | declaração de ausência |
| `dense.weight` | (campo ausente) | nenhuma declaração |

Um segundo container, com nomes que nenhum manifesto convencional usa, cobre o caminho "nada casou". Os dois são auditados em toda execução — nenhum byte da entrada escolhe qual, então o fuzzer não enviesa a cobertura para um lado.

Invariantes verificados sobre cada auditoria:

* estado `confirmed` ⇒ papéis não vazios e origem definida; `unknown` ⇒ papéis vazios e confiança `unresolved`; `conflict` nunca chega a fato auditado (o tensor é recusado antes);
* `primary` existe exatamente quando o conjunto tem um papel — um embedding amarrado com dois papéis não é reduzido a um;
* confiança `agreement` ⇒ origem `agreement` e estado `confirmed`; `manifest_declared` ⇒ origem `manifest` e estado `confirmed`; `unresolved` ⇒ estado não confirmado;
* origem `manifest` ⇒ identidade do manifesto verificada (`structural_fingerprint` **e** `payload_sha256`) e container sem declaração — a substituição nunca sobrescreve uma declaração explícita;
* container sem declaração (ausente ou `unknown`) ⇒ confiança `agreement` é impossível: `unknown` não é curinga;
* papel resolvido nunca está fora do que a definição evidencia;
* contadores do `OrientationAudit` batem com a contagem feita no alvo (`count_role_state`, `roles_resolved_from_manifest`), e todo tensor auditado está em exatamente um estado;
* **manifesto rejeitado não muda nada**: a auditoria tem de ser idêntica, em todos os contadores, à auditoria sem manifesto, sem conflitos, sem resolução e sem política. É a forma executável de "nenhuma aceitação de manifesto inválido" e "nenhum papel confirmado por um manifesto inválido".

## 4. Corpus e seeds

Diretório versionado: `fuzz/regressions/manifests/` (15 arquivos, 99 KB). Fica **fora** dos diretórios por alvo porque os dois alvos partem dos mesmos documentos; duas cópias divergiriam. O README do fuzz explica a cópia para `fuzz/corpus/` antes de rodar.

Cada seed difere de um manifesto **aceito** em exatamente uma coisa deliberada, o que torna a detecção de regressão inequívoca:

| Seed | Bytes | O que exercita | Veredito do Rust |
|---|---:|---|---|
| `seed_v2_valid_tied.json` | 4 919 | manifesto v2 completo (11 entradas, 1 camada, tied) | aceito, `policy=v2` |
| `seed_v2_role_conflict.json` | 4 938 | `down_proj` declara `embedding_table`+`index_axis` contra `linear_projection` do container | aceito (o conflito é da auditoria) |
| `seed_v2_roles_multi.json` | 4 964 | `q_proj` com dois papéis: `primary` deve ficar `None` | aceito |
| `seed_v2_unknown_roles.json` | 4 849 | todas as matrizes com `["unknown"]` | aceito, nada resolvido |
| `seed_v2_no_hashes.json` | 4 018 | todos os `sha256` omitidos, `require_sha256: false` | aceito, `payload_sha256=false` |
| `seed_v2_missing_slot.json` | 4 530 | falta `mlp.up_proj` da camada 0 | recusado: `missing layer slot 0:mlp.up_proj` |
| `seed_v2_duplicate_name.json` | 5 312 | mesma entrada duas vezes | recusado: `declares the same tensor twice` |
| `seed_v2_bad_hash.json` | 4 918 | `sha256` com 63 caracteres | recusado: `64 hexadecimal characters` |
| `seed_v2_unknown_field.json` | 4 947 | campo inventado numa entrada | recusado: `unknown field` |
| `seed_v2_bad_grouping.json` | 5 145 | `selectors=1` para forma que exige 64 | recusado: `grouping declares 1 selectors` |
| `seed_v2_duplicate_alias.json` | 5 005 | dois tensores reivindicando o mesmo alias | recusado: `declared more than once` |
| `seed_v2_wrong_shape.json` | 4 919 | `q_proj` com `[16,17]` | recusado: `does not match the [16, 16]` |
| `seed_v1_legacy.json` | 432 | manifesto v1 com papéis | aceito, `policy=v1` |
| `seed_v2_truncated.json` | 523 | JSON cortado no meio | recusado: `not valid JSON` |
| `seed_deep_nesting.json` | 402 | 200 níveis de aninhamento | recusado: `not valid JSON` (limite de recursão do parser) |

Nenhum seed contém peso de modelo: os maiores são documentos JSON de ~5 KB e o maior artefato binário citado é um container sintético de 1,2 KB já versionado na P0-2. O corpus gerado pelas campanhas (`fuzz/corpus/`) continua ignorado pelo Git; só os seeds intencionais foram versionados.

### 4.1 Controles negativos

Os controles exigidos pela missão, cada um aplicado a partir do manifesto válido, com o veredito observado (transcrição em `.tmp-phase4/phaseFuzz/10-seed-verdicts.txt`):

| Controle | Como foi aplicado | Rejeição/diagnóstico observado |
|---|---|---|
| trocar papéis | `down_proj` passa a `embedding_table` | aceito; na auditoria: `conflict`, tensor sem status, `role_conflicts=1` |
| duplicar aliases | dois tensores com `shared.name` | recusado: `alias "shared.name" is declared more than once` |
| adulterar hashes | `sha256` com 63 hex | recusado: `must be 64 hexadecimal characters` |
| alterar dimensões | `q_proj` `[16,17]` | recusado: `shape [16, 17] does not match the [16, 16]` |
| quebrar agrupamento | `selectors` incompatível com a forma | recusado: `grouping declares 1 selectors, the shape requires 64` |
| truncar manifesto | corte em 500 B | recusado: `architecture manifest is not valid JSON` |
| introduzir campo desconhecido | `invented_field` | recusado: `unknown field "invented_field"` |
| duplicar tensor | entrada repetida | recusado: `declares the same tensor twice` |
| remover tensor | sem `mlp.up_proj` | recusado: `missing layer slot 0:mlp.up_proj` |
| identidade sem hash | hashes omitidos | aceito, mas `payload_sha256=false` e nenhum papel suprido |

Cada um desses vereditos é fixado por um teste em `crates/hpsi-ops/tests/manifest_fuzz_regressions.rs` (18 testes), que lê os seeds com `include_str!` — portanto o teste não depende de diretório de trabalho e não pode divergir do corpus que os fuzzers usam.

## 5. Execução

### 5.1 Build

| Comando | Resultado |
|---|---|
| `cargo +nightly fuzz build` (pacote inteiro) | exit 0, 17 min 24 s (recompilação de `hpsi-ops` para o perfil do fuzz) |
| `cargo +nightly fuzz build fuzz_manifest_v2` | exit 0, 8 min 23 s (primeiro build) |
| `cargo +nightly fuzz build fuzz_manifest_audit` | exit 0, 26 s / 20 s (religação) |
| Alvos pré-existentes | continuam compilando; nenhum foi editado |

Nightly `nightly-x86_64-pc-windows-msvc`; `cargo-fuzz 0.13.2`; ASAN ativo por padrão no `cargo fuzz build`.

**Condição de ambiente (já registrada na P0-2):** no Windows, `cargo fuzz run` falha com `STATUS_DLL_NOT_FOUND` porque `clang_rt.asan_dynamic-x86_64.dll` não está no `PATH`. Os binários foram executados diretamente com `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64` no `PATH`. Isso é condição da máquina, não dos alvos.

### 5.2 Smoke

300 execuções por alvo, ASAN, corpus semeado com os 15 seeds:

| Alvo | Execuções | Parede | `cov` | `ft` | Corpus | exec/s | RSS | Crashes |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| `fuzz_manifest_v2` | 300 | 6 s | 1 748 | 4 423 | 65 / 221 KB | 50 | 88 MB | 0 |
| `fuzz_manifest_audit` | 300 | 14 s | 1 845 | 4 154 | 63 / 203 KB | 21 | 88 MB | 0 |

### 5.3 Campanhas com duração e limites explícitos

```sh
fuzz_manifest_v2.exe   -max_total_time=120 -max_len=262144 -rss_limit_mb=2048 -timeout=25 -print_final_stats=1 <corpus>
fuzz_manifest_audit.exe -max_total_time=120 -max_len=262144 -rss_limit_mb=2048 -timeout=25 -print_final_stats=1 <corpus>
```

| Alvo | Execuções | Parede | exec/s | `cov` final | `ft` final | Corpus final | Unidades novas | RSS de pico | Timeouts | Crashes |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `fuzz_manifest_v2` | 41 745 | 121 s | 345 | 2 220 | 6 785 | 441 / 809 KB | 971 | 479 MB | 0 | 0 |
| `fuzz_manifest_audit` | 48 291 | 121 s | 399 | 2 344 | 6 273 | 447 / 854 KB | 1 041 | 506 MB | 0 | 0 |

Nenhum artefato foi criado em `fuzz/artifacts/fuzz_manifest_v2` nem em `fuzz/artifacts/fuzz_manifest_audit` (os diretórios não existem). Nenhum relatório do AddressSanitizer, nenhum `slowest_unit_time` acima de 0 s.

### 5.4 Alcance semântico do corpus gerado

Cobertura de código não diz se o fuzzer chegou à *política*. Como o corpus crescido é local, a medição abaixo é feita com o espelho Python do parser, que `tests/test_manifest_corpus_parity.py` mostra concordar com o Rust em todos os seeds:

| Corpus | Unidades | Aceitos | Recusados | v1 / v2 | Nomes que casam com o container | Com papéis |
|---|---:|---:|---:|---|---:|---:|
| `fuzz_manifest_v2` | 555 | 32 (5,8 %) | 523 | 11 / 21 | 30 | 31 |
| `fuzz_manifest_audit` | 608 | 24 (3,9 %) | 584 | 12 / 12 | 23 | 24 |

Ou seja: a mutação produz manifestos **aceitos** que nomeiam tensores do container e declaram papéis — a política de resolução foi exercitada por entradas mutadas, não só por rejeições. A atribuição por estado (quantos `confirmed`/`conflict`/`unknown`) **não** foi instrumentada durante a campanha; os estados são provados pelos seeds e pela suíte de regressão (§10.4).

## 6. Invariantes verificados

| Invariante exigido | Como é verificado | Onde |
|---|---|---|
| nenhum panic ou abort inesperado | libFuzzer trata panic/abort como crash; 0 em 90 036 execuções | ambos os alvos |
| nenhum overflow ou acesso fora dos limites | ASAN nas campanhas; o parser já usa `checked_mul` para `selectors` (revisado em §9) | ambos |
| nenhuma aceitação de manifesto inválido | `Result::Err` para todo seed inválido; manifesto rejeitado não altera nenhuma auditoria | `fuzz_manifest_audit` + 12 regressões |
| nenhum conflito resolvido silenciosamente | `conflict` ⇒ papéis vazios, sem `primary`, sem status, presente em `role_conflicts` | `fuzz_manifest_audit` + regressão |
| `unknown` nunca é curinga | container sem declaração ⇒ confiança `agreement` impossível; 1 seed dedicado | `fuzz_manifest_audit` |
| identidade não inferida só pelo nome | origem `manifest` ⇒ `identity.verified()` (impressão digital **e** hash por tensor) | `fuzz_manifest_audit` |
| política v1 preservada | v1 ⇒ modelo `V1`, identidade nula, e o diagnóstico de contradição antigo continua | `fuzz_manifest_v2` + regressão |
| classificação determinística | duas leituras do mesmo documento produzem o mesmo resumo | `fuzz_manifest_v2` + regressão |
| Rust e Python consistentes | mesmo veredito em 15/15 seeds | `tests/test_manifest_corpus_parity.py` |

## 7. Cobertura

`cov` e `ft` são os contadores do próprio libFuzzer (blocos/arestas e features), não percentual de linhas. Não houve geração de relatório de cobertura (`llvm-cov`) nesta missão — por isso não se afirma percentual algum. O que os números sustentam: os dois alvos exercitam caminhos distintos (`cov` 2 220 vs 2 344) e a campanha acrescentou ~1 000 unidades novas em cada corpus, sinal de que a exploração não estagnou nos seeds.

## 8. Testes adicionados

| Arquivo | Linhas | Conteúdo |
|---|---:|---|
| `fuzz/fuzz_targets/fuzz_manifest_v2.rs` | 182 | alvo A/C/D |
| `fuzz/fuzz_targets/fuzz_manifest_audit.rs` | 309 | alvo B/E |
| `crates/hpsi-ops/tests/manifest_fuzz_regressions.rs` | 454 | 18 testes: aceitação, conflito, multi-papel, `unknown`, sem hash, v1, 9 rejeições, determinismo, formato comum e a lacuna F1 |
| `tests/test_manifest_corpus_parity.py` | 97 | paridade Rust/Python por seed e checagem de que o corpus não é vácuo |
| `fuzz/regressions/manifests/*.json` | 15 seeds | um por estado semântico |

Contagem final: Rust **331** testes (313 → +18), Python **291** (274 → +17), `unittest` 109 inalterado.

## 9. Achados

### F1. As regras declaradas no manifesto não são aplicadas pelo auditor Rust

**Encontrado por:** leitura dirigida pelo corpus, não pela campanha (nenhum crash).

O bloco `rules` é validado quanto ao vocabulário (`unknown_tensors` ∈ {reject, report}; dois booleanos obrigatórios) e depois **não é usado**. `manifest_v2.rs` lê `require_all_source_tensors` para `_require_all` e descarta; `unknown_tensors` só é checado contra os dois literais aceitos. O auditor Python, ao contrário, aplica os dois em `verify_source`, onde a fonte existe.

Reprodução (`.tmp-phase4/phaseFuzz/60-rules-finding.txt`):

| Caso | Rust `inspect` | Python `verify_source` |
|---|---|---|
| `unknown_tensors: reject`, nome do manifesto ausente da fonte | aceita, exit 0, sem achados | recusa: `manifest entry has no matching source tensor` |
| `unknown_tensors: report` | — | aceita com achado `manifest_entry_without_source_tensor` |
| `require_all_source_tensors: true`, fonte com tensor omitido | aceita | recusa: `manifest omits source tensors: model.norm.weight` |

**Impacto:** um manifesto que declara `reject` é aceito pelo CLI Rust mesmo quando nenhum dos seus nomes existe no container auditado. A regra é decorativa no caminho Rust. `require_all_source_tensors` é, além disso, redundante para manifestos v2 aceitos: a impressão digital já exige todos os slots, então a omissão é recusada antes da auditoria (`seed_v2_missing_slot.json`).

**Não corrigido nesta fase.** Aplicar a regra muda semântica de auditoria e código de saída — fora do mandato de uma fase de fuzzing e vedado pela proibição de alterar a política silenciosamente. O comportamento atual está **fixado** por `the_declared_rules_are_not_enforced_by_the_rust_audit`, para que a correção seja uma decisão explícita com teste a atualizar. Recomendação: decidir entre aplicar `unknown_tensors` contra o conjunto de tensores do container ou recusar o campo como não suportado.

### F2. No Rust, "identidade verificada" não recomputa o hash do payload

Já registrado na P0-4G, reconfirmado aqui: `ManifestIdentity::payload_sha256` significa "todas as entradas declaram um SHA-256 bem formado", não "o hash confere com o conteúdo". O CLI Rust nunca vê a fonte, então não pode recomputar; o auditor Python, que vê, recomputa em `verify_source`. A política não é afetada (a substituição continua exigindo estrutura **e** hash declarado), mas a força da garantia difere entre os dois consumidores. Registrado, não alterado.

### F3 (auto-encontrado). O alvo de auditoria nasceu com um invariante errado

O primeiro smoke do `fuzz_manifest_audit` caiu numa asserção do próprio alvo: eu afirmava que "container sem declaração ⇒ confiança `unresolved`", mas a substituição por manifesto produz legitimamente `manifest_declared`. A asserção foi corrigida para o conjunto de confianças admissíveis. Vale registro porque mostra que as asserções do alvo são **de carga**, não decorativas — e porque o produto não foi alterado para satisfazer um oráculo errado.

### Nenhuma falha de memória

Nenhum panic, abort, overflow ou relatório do ASAN nas 90 036 execuções das campanhas. Como diz a §10.1, isso é ausência de evidência de crash, não prova de ausência.

## 10. Limitações

1. **Smoke e campanha curta não são prova.** 90 mil execuções em ~2 minutos por alvo não sustentam afirmação de ausência de bugs. Uma campanha longa (horas, multi-host) não foi executada por não haver autorização.
2. **Somente Windows/MSVC e nightly.** Não houve execução em Linux/macOS nem em runner remoto; nenhum resultado de outra plataforma é afirmado.
3. **O ASAN depende do `PATH` local.** Sem o diretório da runtime MSVC no `PATH`, os binários não iniciam; em outro host o caminho difere.
4. **Atribuição por estado não instrumentada.** A §5.4 mede quantos manifestos mutados foram aceitos e quantos casam nomes, não a distribuição final de `confirmed`/`conflict`/`unknown` durante a mutação. Os estados são provados pelos seeds e pelas regressões.
5. **Limites dos alvos.** Entrada ≤ 256 KiB e amostragem de 16 entradas por documento: um manifesto com um milhão de entradas é rejeitado ou amostrado, não auditado por inteiro. São limites do alvo, não do produto.
6. **O lado container é fixo.** O `fuzz_manifest_audit` fuzza a declaração, não o container; o lado container já é coberto por `fuzz_ops_audit`/`fuzz_ops_vq` desde a P0-2, e nenhum deles foi alterado.
7. **Corpus gerado é local.** `fuzz/corpus/` continua ignorado; só os 15 seeds versionados são reproduzíveis por checkout.
8. **Paridade medida por aceitação.** O teste Rust/Python compara o veredito (aceita/recusa), não a mensagem nem os contadores da auditoria; a divergência F1 fica fora desse escopo porque exige uma fonte.
9. **`cargo build` sem a flag do fuzz não linka** (símbolos `sancov`), condição já registrada na P0-2; a verificação de tipos foi feita com `cargo check` dentro de `fuzz/`.

## 11. Portões executados

| Portão | Comando | Resultado |
|---|---|---|
| formatação | `cargo fmt --all -- --check` | 0 |
| formatação (fuzz) | `cargo fmt --manifest-path fuzz/Cargo.toml -- --check` | 0 |
| testes Rust | `cargo test --workspace --all-targets --no-fail-fast` | 331 passaram em 22 binários, exit 0 |
| lints | `cargo clippy --workspace --all-targets -- -D warnings` | 0 |
| lints (fuzz) | `cargo clippy --manifest-path fuzz/Cargo.toml --bins -- -D warnings` | 0 |
| build fuzz | `cargo +nightly fuzz build` | 0 |
| smoke fuzz | 300 execuções por alvo, ASAN | 0 crashes |
| campanha | 2 × 120 s, `-rss_limit_mb=2048 -timeout=25` | 0 crashes, 0 timeouts |
| deny (fuzz) | `cargo deny --manifest-path fuzz/Cargo.toml check licenses sources` | `licenses ok, sources ok`, exit 0 |
| deny (workspace) | `cargo deny check licenses sources` | exit 0, `licenses ok, sources ok` (um aviso pré-existente de concessão de licença não utilizada) |
| testes Python | `python -m pytest tests -q` | 291 passaram, exit 0 |
| sintaxe | `python -m compileall -q tools tests` | 0 |

Nenhuma ferramenta esteve indisponível e nenhum portão deixou de ser executado. `cargo +nightly fuzz build` sem argumento constrói todos os alvos e é o comando registrado; cada alvo também foi construído isoladamente.

## 12. Git

| Commit | Conteúdo |
|---|---|
| `9f213e1` `test(fuzz): fuzz the architectural manifest and role resolution` | `fuzz/Cargo.toml` (+2 bins), `fuzz/README.md`, 2 alvos novos, 15 seeds em `fuzz/regressions/manifests/`, `crates/hpsi-ops/tests/manifest_fuzz_regressions.rs`, `tests/test_manifest_corpus_parity.py` |
| `docs: record architectural manifest fuzzing (P0-4I)` | este relatório |

Staging conferido com `git status --porcelain` e `git diff --cached --name-status` antes de cada commit; nunca foi usado `git add -A`. Os 42 itens não rastreados originais e `.tmp-phase4/phaseGen/` permanecem preservados; nenhum deles foi adicionado.

## 13. Evidências

Diretório `.tmp-phase4/phaseFuzz/` (não rastreado, preservado):

| Arquivo | Conteúdo |
|---|---|
| `10-seed-verdicts.txt` | veredito Rust de cada um dos 15 seeds |
| `20-smoke-v2.txt`, `21-smoke-audit.txt` | smoke de 300 execuções |
| `22-campaign-fuzz_manifest_v2.txt`, `22-campaign-fuzz_manifest_audit.txt` | campanhas de 120 s com `-print_final_stats` |
| `30-corpus-reach.txt` | aceitação e casamento de nomes no corpus crescido |
| `40-fmt.txt`, `41-fmt-fuzz.txt`, `42-test.txt`, `43-clippy.txt`, `44-deny-fuzz.txt`, `45-clippy-fuzz.txt`, `46-regressions.txt`, `47-pytest.txt`, `48-compileall.txt`, `49-deny-workspace.txt` | portões |
| `50-fuzz-build.txt` | build completo do pacote de fuzz |
| `51-smoke-final-v2.txt`, `51-smoke-final-audit.txt` | smoke final, após a última alteração |
| `60-rules-finding.txt` | reprodução do achado F1 (Rust vs Python) |
| `corpus-v2*`, `corpus-audit*` | corpus local das campanhas |
| `synthetic/`, `make_manifest_seeds.py` | modelo sintético e gerador dos seeds (não versionados) |
