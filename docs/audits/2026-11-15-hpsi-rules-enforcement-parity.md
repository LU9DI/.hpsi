# HPSI — Paridade de aplicação das regras do manifesto (P0-4I-R1)

**Data:** 2026-11-15
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD na origem:** `5fda36aef877bb5fa29940e4afe4581ae5a2f4da`
**Commit de implementação/testes:** `aeca0eb` (`feat(ops): enforce the manifest's declared rules in both auditors`)
**Natureza:** correção da divergência F1 da P0-4I. Nenhum peso, container ou byte do formato físico v0.1 foi alterado; nenhum modelo foi baixado; a política de resolução de papéis da P0-4G não mudou. Sem push, merge, tag, release, publicação ou deploy; P0-4J, P0-4K e P0-5 não iniciados.

---

## 1. Objetivo e resultado

A P0-4I registrou que o parser Rust validava o vocabulário de `rules` e depois não aplicava todas as restrições. Esta missão inventaria os três campos, corrige a causa, torna as duas implementações equivalentes e prova a equivalência com uma tabela normativa lida por ambas.

| Item | Resultado |
|---|---|
| Inventário | 3 campos, todos com comportamento definido e testado nas duas linguagens |
| Causa raiz | o parser tratava `rules` como sintaxe a validar, não como política a carregar |
| Rust | `ManifestRules` + `check_manifest_rules` + aplicação em `audit_container` |
| Python | regra extraída para `check_manifest_rules`, usada por `verify_source` |
| Tabela normativa | 18 casos, lidos por Rust e Python independentemente |
| Testes | Rust 339 (era 331), Python 297 (era 291), `unittest` 112 |
| Fuzzing | 76 102 + 69 139 execuções, 0 crashes, ASAN |
| Dados reais | SmolLM2: `verify` exit 0, 0 violações, 0 achados, contadores P0-4G idênticos |
| Corpus completo comparado | 1 079 manifestos; 6 divergências, todas de uma causa **pré-existente e alheia a `rules`** (§9, F2) |

**Veredito: PASS** para o objetivo da fase — as três regras de `rules` são aplicadas com semântica equivalente nas duas implementações, com prova por tabela compartilhada e por auditoria de container e de fonte. A ressalva importante: **paridade de corpus inteiro não foi atingida** — 6 de 1 079 documentos mutados ainda divergem, por uma regra de versão 1 sem relação com `rules`, registrada em §9 (F2) e deliberadamente não alterada (§7.4).

## 2. Pré-verificação

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD completo | `5fda36aef877bb5fa29940e4afe4581ae5a2f4da` (esperado `5fda36a`, confirmado) |
| Árvore rastreada | limpa |
| Índice | nada preparado |
| P0-4G (`8e41771`), P0-4H (`3036af5`), P0-4I (`9f213e1`, `5fda36a`) | relidos; o achado F1 da P0-4I é a origem desta fase |
| Itens não rastreados | 42 originais preservados; `.tmp-phase4/phaseGen/` e `.tmp-phase4/phaseFuzz/` preservados |

Nenhuma divergência.

## 3. Inventário de `rules` (manifesto v2)

O bloco é obrigatório em manifestos v2 (`deny_unknown` sobre exatamente estes três campos) e inexistente em v1.

| Campo | Significado | Domínio | Rust antes | Python antes | Rejeição |
|---|---|---|---|---|---|
| `unknown_tensors` | o que fazer com uma entrada do manifesto que o artefato não declara | `"reject"` \| `"report"` | vocabulário validado; **nada aplicado** | aplicado em `verify_source`: `reject` → erro, `report` → achado | valor fora do domínio → manifesto recusado ao carregar |
| `require_sha256` | toda entrada precisa declarar SHA-256 do payload | `true` \| `false` | aplicado ao carregar (`validate_identity`) | aplicado ao carregar (`_load_v2`) | `true` e entrada sem hash → manifesto recusado |
| `require_all_source_tensors` | todo tensor de origem do artefato precisa ser descrito | `true` \| `false` | lido para `_require_all` e **descartado** | aplicado em `verify_source`: `true` → erro, `false` → achado | tensor de origem omitido com `true` → violação |

Os três campos são obrigatórios e booleanos; um campo desconhecido dentro de `rules` é rejeitado por `deny_unknown` (as duas implementações recusam). Não existe valor `"allow"`: `unknown_tensors` aceita apenas `reject` e `report`, e `"allow"` é rejeitado como valor fora do domínio — coberto por teste nos dois lados.

### 3.1 Causa raiz de F1

Duas causas, não uma:

1. **O bloco não era carregado.** `facts_from_object` validava `unknown_tensors` contra os dois literais e lia `require_all_source_tensors` para uma variável descartada (`let _require_all = required_bool(...)?`). `ArchitectureFacts` — a estrutura que a auditoria recebe — não tinha campo onde guardar o bloco, então a auditoria não tinha o que aplicar. O parser tratava `rules` como **sintaxe a validar**, não como **política a carregar**. No Python, `self.manifest["rules"]` existia e `verify_source` o aplicava contra a fonte.
2. **A visão reduzida não serve para aplicar regras.** `ArchitectureFacts.expectations` omite entradas v2 que não declaram orientação nem papel — e uma norma declara exatamente isso: nada. Um manifesto de 11 entradas produz 8 expectativas. Aplicar as regras sobre `expectations` reportaria 5 tensores desconhecidos onde há 8. Foi o que a primeira versão da correção fez, e o teste de auditoria apontou (§5.2).

A correção carrega `ManifestRules` em `ArchitectureFacts` e mantém `entry_names` — todos os tensores que o documento descreve, na ordem do documento — separado de `expectations`, a visão que a auditoria de orientação usa.

## 4. Política definida

`check_manifest_rules(rules, entries, declared)` é a única definição das regras, e é uma função pura de três argumentos:

* `entries`: nomes que o manifesto descreve, na ordem do documento;
* `declared`: nomes de tensores de origem que o artefato declara;
* `rules`: o bloco validado.

Regras, em ordem:

| Situação | Tipo | Severidade | Detalhe |
|---|---|---|---|
| entrada do manifesto sem tensor declarado, `unknown_tensors="reject"` | `unknown_tensor` | `violation` | `<nome>: manifest entry has no matching source tensor` |
| entrada do manifesto sem tensor declarado, `unknown_tensors="report"` | `unknown_tensor` | `finding` | idem |
| tensor declarado não descrito, `require_all_source_tensors=true` | `omitted_source_tensor` | `violation` | `<nome>: source tensor is not described by the manifest` |
| tensor declarado não descrito, `require_all_source_tensors=false` | `omitted_source_tensor` | `finding` | idem |

Decisões que a política fixa, e que os testes fixam com ela:

* **As duas direções são verificadas.** "O manifesto descreve o artefato" e "o artefato está inteiramente descrito" são afirmações diferentes; uma regra que só olhasse um lado deixaria a outra em silêncio.
* **Comparação exata.** Sem dobra de caixa, sem normalização Unicode, sem trim, sem prefixo. Um manifesto que escreve o nome de outro jeito descreve outro tensor.
* **Ordem determinística.** Entradas na ordem do documento, omissões ordenadas: dois relatórios do mesmo par são idênticos.
* **`finding` não é recusa.** `report` e `require_all_source_tensors=false` produzem achado, não falha — e nunca confirmam nada.
* **Violação não apaga estado.** Uma violação diz que o manifesto não descreve o artefato; ela não reescreve o que o container declara. A resolução de papéis da P0-4G continua idêntica (provado em §5.3).

## 5. Mudanças

### 5.1 Rust

| Arquivo | Mudança |
|---|---|
| `crates/hpsi-ops/src/orientation.rs` | `ManifestRules`, `UnknownTensorPolicy`, `RuleBreachKind`, `RuleSeverity`, `RuleBreach`, `check_manifest_rules`; `ArchitectureFacts.rules` e `ArchitectureFacts.entry_names`; `OrientationAudit.rule_violations`, `OrientationAudit.rule_findings` e `OrientationAudit.rules`; aplicação em `audit_container`; `TensorIndex::names` |
| `crates/hpsi-ops/src/orientation/manifest_v2.rs` | o bloco passa a ser carregado em `ManifestRules` e devolvido em `facts.rules`; `entry_names` recebe todas as entradas do documento |
| `crates/hpsi-ops/src/lib.rs` | exporta os tipos e a função |
| `apps/hpsi-cli/src/orientation.rs` | linha `manifest rules summary:` e linhas `manifest rule violation:` / `manifest rule finding:`; notas explicando o efeito |
| `apps/hpsi-cli/src/main.rs` | `verify` falha quando `rule_violations` não está vazio |

O nome do conjunto declarado vem da procedência (`user.source_tensors`). Um container que não declara nada é verificado contra os tensores que ele de fato contém — é tudo o que ele afirma sobre si — e tensores-companheiros que um codec materializa nunca são exigidos num manifesto, porque não são tensores de origem.

Saída adicional é **aditiva**: `orientation summary:`, `role resolution summary:` e o resto do formato existente não mudaram; `verify` só passou a falhar em casos que antes eram silenciosamente aceitos.

### 5.2 Python

| Arquivo | Mudança |
|---|---|
| `tools/audit_hpsi_container.py` | `check_manifest_rules` (função pura), constantes `UNKNOWN_TENSOR_POLICIES`, `RULE_BREACH_KINDS`, `RULE_SEVERITIES`; `verify_source` decide a severidade por ela e mantém as mensagens e os formatos de achado históricos |
| `tests/test_audit_hpsi_container.py` | testes de auditoria para `require_all_source_tensors` (ambos os valores) e para "quem decide é a função compartilhada" |

O Python não mudou de comportamento observável: as mensagens (`manifest entry has no matching source tensor`, `manifest omits source tensors: …`) e os dicionários de achado (`manifest_entry_without_source_tensor`, `source_tensors_omitted_from_manifest`) continuam idênticos. O que mudou é que a decisão de severidade passou a vir da mesma função que o Rust usa.

### 5.3 O erro que a primeira versão cometeu

A primeira aplicação usou `facts.expectations` como conjunto de entradas. O teste de auditoria falhou com 5 violações onde o cálculo manual previa 8, e a diferença eram exatamente as três normas do manifesto — entradas reais, que a visão de orientação descarta por não declararem orientação nem papel. Corrigido com `entry_names`; o teste que pegou isso continua no arquivo, agora passando.

## 6. Tabela normativa compartilhada

`tests/fixtures/manifest_rules_cases.json` (18 casos) segue o padrão já usado por `embedding_layout_cases.json` e `identity_alias_cases.json`: uma tabela, duas implementações independentes, nenhuma chamando a outra. Cada caso é `(rules, entries, declared)` e o esperado é a **lista exata de breaches**, incluindo `kind`, `severity`, `subject` e o texto do `detail` — a mensagem faz parte do contrato.

| Caso | Cobre |
|---|---|
| `all_match_reject`, `all_match_report` | par limpo, nenhuma regra dispara |
| `unknown_entry_rejected` / `_reported` | entrada sem tensor, nas duas políticas |
| `omitted_source_required` / `_permitted` | tensor omitido, nos dois valores |
| `both_directions_*` | as duas direções no mesmo par |
| `artifact_declares_nothing_*` | artefato sem declaração (o caso do container legado) |
| `manifest_describes_nothing_*` | manifesto vazio |
| `names_are_case_sensitive` | sem dobra de caixa |
| `unicode_names_match` / `unicode_names_differ` | comparação byte a byte em nomes não-ASCII |
| `whitespace_is_significant` | sem trim |
| `order_follows_manifest_then_sorted_omissions` | ordem determinística |
| `require_sha256_is_a_parse_time_rule` | o booleano não altera os resultados de correspondência |

Consumidores: `crates/hpsi-ops/tests/manifest_rules_parity.rs` (4 testes, incluindo cobertura de todos os tipos e severidades e o fato de que um manifesto v1 não aplica nada) e `tests/test_manifest_rules_parity.py` (3 testes). Ambos exigem que a tabela seja substancial, tenha ids únicos, cubra os dois tipos, as duas severidades, as duas políticas e os dois valores de cada booleano, e contenha ao menos um caso limpo.

## 7. Testes

### 7.1 Negativos, nas duas linguagens

| Cenário pedido | Rust | Python |
|---|---|---|
| `unknown_tensors: reject` com tensor desconhecido | violação; `verify` falha | `HpsiFormatError`, auditoria abortada |
| `unknown_tensors: report` com tensor desconhecido | achado; `verify` passa | achado `manifest_entry_without_source_tensor` |
| tensor ausente (omitido pelo manifesto) | violação com `require_all=true`; achado com `false` | erro / achado, conforme o valor |
| tensor extra (manifesto descreve o que o artefato não tem) | violação/achado conforme a política | idem |
| duplicidade de nomes e aliases | recusa ao carregar (já existia) | recusa ao carregar (já existia) |
| conflito de papel | `role_conflicts`, tensor sem status; inalterado | inalterado |
| agrupamento incompatível | recusa ao carregar (já existia) | recusa ao carregar (já existia) |
| hash e identidade inconsistentes | recusa ao carregar / identidade não verificada | recusa ao carregar / `verify_source` recomputa |
| campos de `rules` desconhecidos | recusa (`deny_unknown`) | recusa (`deny`) |
| combinações inválidas de regras | valor fora do domínio → recusa | valor fora do domínio → recusa |

Transcrição dos controles pela CLI em `.tmp-phase4/phaseRules/20-negative-controls.txt`:

| Variante do manifesto | `inspect` | `verify` | Contagem |
|---|---|---|---|
| `reject` + `require_all=true` | exit 0, relata | exit 1 | 12 violações, 0 achados |
| `reject` + `require_all=false` | exit 0, relata | exit 1 | 11 violações, 1 achado |
| `report` + `require_all=true` | exit 0, relata | exit 1 | 1 violação, 11 achados |
| `report` + `require_all=false` | exit 0, relata | **exit 0** | 0 violações, 12 achados |

`inspect` continua saindo 0 com achados: esse é o contrato documentado dele — relata — e `verify` é o comando que afirma. A regra é aplicada nos dois; o que difere é o contrato de cada comando, não a semântica da regra. O Python aborta a auditoria na violação, o que é a forma mais forte da mesma decisão.

### 7.2 Contagens

| Suíte | Antes | Agora |
|---|---|---|
| Rust (`cargo test --workspace --all-targets`) | 331 | **339** |
| pytest | 291 | **297** |
| `unittest discover -s tests` | 109 | **112** |

Nenhum teste foi enfraquecido. Os 15 seeds da P0-4I e os testes de regressão que os fixam continuam presentes e inalterados; o único teste substituído é o que fixava o comportamento antigo de F1, trocado por quatro testes que fixam o comportamento correto. O arquivo de regressões passou de 18 para 22 testes.

### 7.3 Fuzzing

Alvos recompilados com ASAN e reexecutados, como a missão pede.

| Alvo | Execuções (120 s) | `cov` | `ft` | Corpus | RSS de pico | Crashes |
|---|---:|---:|---:|---|---:|---:|
| `fuzz_manifest_v2` | 76 102 | 2 319 | 7 013 | 557 / 922 KB | 497 MB | 0 |
| `fuzz_manifest_audit` | 69 139 | 2 440 | 6 392 | 522 / 944 KB | 519 MB | 0 |

O alvo de auditoria passou a verificar também as regras: uma violação só pode existir se o manifesto declarou a política correspondente; um achado só pode existir sob `report`/`false`; sem bloco de regras, as duas listas são vazias; e o manifesto rejeitado continua não alterando nenhum contador. Nenhum artefato de crash foi criado.

Alcance do corpus crescido (medição com o espelho Python, que a tabela normativa mostra concordar): 33 de 557 e 28 de 522 unidades aceitas, todas com bloco de regras aplicado.

### 7.4 O corpus completo, comparado

`.tmp-phase4/phaseRules/33-corpus-parity.py` roda os 1 079 manifestos produzidos pelas duas campanhas da P0-4I pelos dois auditores, contra o mesmo container, e compara (aceito?, violações, achados).

Resultado: **1 073 de 1 079 idênticos; 6 divergências, todas com a mesma causa** (§9, F2). Nenhuma divergência é sobre `rules`: em todas, os dois lados concordam sobre as contagens de violações e achados (zero, porque o documento é recusado por Rust antes de qualquer regra).

## 8. Compatibilidade

| Requisito | Verificação |
|---|---|
| manifesto v1 preserva o comportamento anterior | `facts.rules` é `None`; nenhuma regra é aplicada; o teste `a_version_1_manifest_declares_no_rules_and_none_are_applied` confirma que o conflito histórico da P0-4G continua sendo reportado; o seed v1 da P0-4I mantém o mesmo veredito |
| manifesto v2 aplica as regras declaradas | violações e achados, conforme a política; 12 testes de auditoria e 18 casos de tabela |
| política P0-4G inalterada | `the_rules_never_change_a_role_resolution`: mesmos estados, mesma confiança, mesmo `roles_resolved_from_manifest` com as regras recusando ou apenas reportando |
| formato físico v0.1 intocado | nenhuma alteração em `hpsi-format`; container e modelo do SmolLM2 com os mesmos SHA-256 (`51b5c339…`, `5af571cb…`) |
| containers e pesos não modificados | `verify` do SmolLM2 executado em modo leitura; nenhum artefato reescrito |
| sem dependências novas | nenhuma adição a `Cargo.toml`/`pyproject`; só `serde_json`/stdlib já presentes |

Validação em dados reais (`.tmp-phase4/phaseRules/21-smollm2.txt`), container SmolLM2 + fixture v2:

```
verify exit=0
orientation summary: rank2=211 confirmed=211 … roles_declared=211 …
role resolution summary: policy=v2 unknown=0 confirmed=211 conflict=0 resolved_from_manifest=211 …
manifest rules summary: unknown_tensors=reject require_sha256=true require_all_source_tensors=true violations=0 findings=0
```

O manifesto real declara as regras mais estritas e o artefato real as satisfaz integralmente — a mudança não introduz falso positivo no caso que importa.

## 9. Achado F2 (pré-existente, fora do escopo de `rules`)

O diferencial do corpus completo encontrou uma divergência real que **não** é sobre `rules`:

| Documento | Rust | Python |
|---|---|---|
| manifesto **v1** com `index_axis` numa entrada sem o papel `embedding_table` | recusa: `index_axis is only meaningful alongside the embedding_table role` | aceita |

* **Onde:** `crates/hpsi-ops/src/orientation.rs` (parser v1, linha 1109) recusa a combinação; `ArchitectureOracle._load_v1` no Python não aplica essa regra.
* **Quando surgiu:** antes desta fase. O diff desta missão não toca no caminho v1 de nenhuma das duas implementações.
* **Impacto:** só na aceitação do manifesto. O eixo órfão não altera a auditoria — sem papel, `effective_orientation` continua derivando do que o manifesto declara, e nada é confirmado por ele.
* **Não corrigido:** a §6 da missão proíbe alterar comportamento de manifesto v1; alinhar exigiria escolher entre endurecer o Python (mudando o que ele aceitava) ou afrouxar o Rust (mudando o que ele recusava). Nenhuma das duas é decisão de uma fase de paridade de `rules`.
* **Registrado nos dois lados:** `a_version_1_entry_with_an_index_axis_but_no_table_role_is_refused` (Rust) e `test_a_version_1_entry_with_an_index_axis_and_no_table_role_is_accepted_today` (Python) fixam as leituras atuais, para que o alinhamento futuro seja uma decisão explícita com testes a atualizar. Reprodução em `.tmp-phase4/phaseRules/40-f2-divergence.txt`.

Outra assimetria conhecida, também fora do escopo e já registrada na P0-4I: o Rust nunca recomputa o SHA-256 do payload (não vê a fonte), então "identidade verificada" ali significa hash declarado e bem formado; o Python recomputa em `verify_source`.

## 10. Limitações

1. **Paridade de corpus total não é 100 %.** 6 de 1 079 documentos divergem por F2 (§9). A afirmação desta fase é sobre `rules`; nada aqui sustenta que os dois auditores aceitam exatamente o mesmo conjunto de documentos.
2. **`inspect` e a auditoria Python têm contratos diferentes.** `inspect` relata e sai 0; o Python aborta na violação; `verify` falha nos dois. A regra é a mesma, a apresentação não.
3. **O conjunto declarado vem da procedência.** Um container sem procedência é comparado com os tensores que contém. É uma escolha documentada, não uma equivalência com o arquivo de origem que o Python recebe.
4. **`require_sha256` continua sendo regra de carregamento** e não aparece na tabela de correspondência; seu efeito é testado nos dois lados pelo caminho de parse, não pela tabela.
5. **O corpus comparado é local.** Os 1 079 manifestos vêm das campanhas da P0-4I e não são versionados; a comparação é reproduzível só com o corpus preservado em `.tmp-phase4/phaseRules/`.
6. **Somente Windows/MSVC** para o fuzzing, com a dependência já conhecida da runtime ASAN no `PATH`.
7. **Sem novos gates de mutação ou cobertura de linha.** `cov`/`ft` são contadores do libFuzzer.

## 11. Git

| Commit | Conteúdo |
|---|---|
| `aeca0eb` `feat(ops): enforce the manifest's declared rules in both auditors` | biblioteca, parser v2, CLI, auditor Python, tabela normativa, testes Rust e Python |
| `docs: record rules enforcement parity (P0-4I-R1)` | este relatório |

Staging conferido com `git status --porcelain` e `git diff --cached --name-status` antes de cada commit; nunca foi usado `git add -A`. Os 42 itens não rastreados originais, `.tmp-phase4/phaseGen/` e `.tmp-phase4/phaseFuzz/` permanecem preservados.

## 12. Portões executados

| Portão | Comando | Resultado |
|---|---|---|
| formatação | `cargo fmt --all -- --check` | 0 |
| formatação (fuzz) | `cargo fmt --manifest-path fuzz/Cargo.toml -- --check` | 0 |
| testes Rust | `cargo test --workspace --all-targets --no-fail-fast` | **339** em 23 binários, exit 0 |
| lints | `cargo clippy --workspace --all-targets -- -D warnings` | 0 |
| lints (fuzz) | `cargo clippy --manifest-path fuzz/Cargo.toml --bins -- -D warnings` | 0 |
| testes Python | `python -m pytest tests -q` | **297**, exit 0 |
| testes Python (unittest) | `python -m unittest discover -s tests` | **112**, exit 0 |
| sintaxe | `python -m compileall -q tools tests` | 0 |
| deny (workspace) | `cargo deny check licenses sources` | exit 0, `licenses ok, sources ok` |
| deny (fuzz) | `cargo deny --manifest-path fuzz/Cargo.toml check licenses sources` | exit 0 |
| build fuzz | `cargo +nightly fuzz build` | exit 0 |
| smoke/campanha ASAN | 2 × 120 s com `-rss_limit_mb=2048 -timeout=25` | 0 crashes, 0 timeouts, 0 artefatos |
| controles negativos | 4 variantes × 2 comandos pela CLI + auditoria Python | conforme §7.1 |
| corpus completo | `33-corpus-parity.py` sobre 1 079 manifestos | 1 073 idênticos, 6 divergências (F2) |

Nenhum portão deixou de ser executado; nenhuma ferramenta esteve indisponível.

## 13. Evidências

Diretório `.tmp-phase4/phaseRules/` (não rastreado, preservado):

| Arquivo | Conteúdo |
|---|---|
| `10-fmt.txt`, `10b-fmt-fuzz.txt`, `11-test.txt`, `12-clippy.txt`, `13-clippy-fuzz.txt`, `14-pytest.txt`, `15-unittest.txt`, `16-compileall.txt`, `17-deny.txt`, `18-deny-fuzz.txt` | portões |
| `20-negative-controls.txt` | as quatro variantes de regras pela CLI, `inspect` e `verify` |
| `21-smollm2.txt`, `21-smollm2-verify.txt` | validação em dados reais, com os SHA-256 antes/depois |
| `30-fuzz-build.txt`, `30b-fuzz-build-final.txt` | build ASAN inicial e confirmação de que o binário corresponde à árvore final |
| `31-campaign-v2.txt`, `31-campaign-audit.txt` | campanhas de 120 s |
| `32-corpus-reach.txt` | aceitação no corpus crescido |
| `33-corpus-parity.py`, `33-corpus-parity.txt` | diferencial Rust/Python sobre 1 079 manifestos |
| `40-f2-divergence.txt` | os seis documentos de F2, com os dois vereditos |
| `variants/`, `corpus-v2/`, `corpus-audit/` | manifestos usados nos controles e no diferencial |
