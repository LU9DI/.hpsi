# D-15AD — Caracterização controlada G0/G1

- **Data:** 2026-12-04 (America/Sao_Paulo)
- **Repositório:** C:/Users/lucas/HPSI
- **Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
- **HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
- **Natureza:** caracterização documental e de testes, somente G0/G1
- **Implementação de produção:** NOT_AUTHORIZED
- **G2–G9:** NOT_EXECUTED

G0_G1_STATUS: PARTIAL_G0_COMPLETE_G1
PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED
G2_G9: NOT_EXECUTED
R2: OPEN
B3_6: BLOCKED
COMMIT_CREATED: NO
REMOTE_OPERATION: NONE

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

**Veredito:** G1 está concluído; G0 está materialmente reconciliado, mas a aceitação G0 do D-15AC não fecha integralmente porque o golden v3 depende de um fixture externo ausente. D-15AD **não** é declarado concluído.

---

## 1. Objetivo, escopo e limite

Esta etapa executa somente **G0 (baseline e reconciliação)** e **G1 (fixtures e inventário AC1)** do plano D-15AC, após a autorização do proprietário de 2026-12-04.

O escopo inclui:

- registrar o baseline Git antes de qualquer escrita;
- reconciliar os requisitos G0/G1 do D-15AC com parsers, APIs, fixtures e testes existentes;
- registrar o comportamento **atual** de Rust e Python, por dialeto, nos casos G;
- criar somente fixtures e testes de caracterização previstos para G1;
- preservar integralmente fixtures, testes, documentos e código pré-existentes;
- registrar comandos, resultados, contagens, exclusões, divergências e hashes.

O escopo exclui:

- alterar parser, schema, CLI, contrato ou qualquer código de produção;
- corrigir comportamento, normalizar, converter ou autocorrigir documentos;
- implementar D1–D7, R-2, R-2a, R-2b, R-2c ou B3.6;
- executar G2–G9;
- instalar dependências, acessar rede, criar commit, push, merge, rebase, tag, release ou deploy;
- declarar paridade integral ou fechar R-2/B3.6.

Nenhum arquivo de produção foi alterado. Nenhum download ou operação remota foi realizado.

---

## 2. Baseline Git inicial e final

### 2.1 Estado inicial, antes de qualquer escrita

| Item | Valor |
|---|---|
| Repositório principal | C:/Users/lucas/HPSI |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| Staged | 0 |
| Tracked modificados | 0 |
| Untracked | 96 |
| Stash | 0 |
| Alterações em docs/.hpsi | 0 |

O trabalho foi realizado no repositório principal, não no repositório aninhado docs/.hpsi.

### 2.2 Estado final, após este relatório

| Item | Valor |
|---|---|
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| Staged | 0 |
| Tracked modificados | 0 |
| Untracked | 104 (96 pré-existentes + 7 artefatos G1 + este relatório) |
| Stash | 0 |
| Alterações em docs/.hpsi | 0 |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

Os 7 artefatos G1 são os três fixtures e os quatro runners descritos na seção 4. O relatório é o oitavo arquivo novo.

### 2.3 Integridade dos predecessores

| Arquivo | Bytes | SHA-256 |
|---|---:|---|
| docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md | 70.582 | C348842084F72ECF5FA0784916553AA9C76C2B53CCF20ED75F204F27A8E1A110 |
| docs/audits/2026-12-04-hpsi-d15ab-d6b-local-manifest-reconciliation.md | 31.772 | 3A71C78ED77247C12A4B170B58F69C91B57331C35C2089D274A394E96C9167B2 |
| docs/audits/2026-12-04-hpsi-d15aa-owner-decisions-record.md | 19.082 | 99EC9F605F0A8FB1B26073B182460C9AD39249DD33C115E85125994785BA4CE1 |
| tests/fixtures/identity_alias_cases.json | 15.571 | 2ABE3823E73F36F097A367259604209C12AD3849AC3FF44CB04A6324EE05E727 |
| fuzz/regressions/manifests/seed_v2_duplicate_alias.json | 5.005 | AA3DD227847D322C9BCC652E0C0C2BBE8D05FE5439BC6CBA6D4C7FDAAD58E2C2 |

Os três documentos precursores e as duas fixtures históricas acima permanecem byte a byte inalterados.

---

## 3. Decisões aprovadas aplicadas

| Decisão | Aplicação nesta etapa | Efeito |
|---|---|---|
| D4 sem prefixo | Os alvos de G01/G02/G08/G09/G13/G14 usam a mensagem D4 completa, começando em alias "...", sem alias_entry: | Dados de alvo prontos para G2/G3; não executados |
| D4 não usa role_evidence como fonte independente | G17 registra evidência não efetiva; v1 rejeita por pertinência e v2/v3 não emitem cross | Preserva a leitura aprovada |
| D1-A somente no admission documental | Nenhuma unicidade foi imposta em ArchitectureFacts, ArchitectureOracle.__init__ ou apply_architecture_roles | R-2c permanece OPEN |
| AC3/DEC-INTRA | G04 e G05 preservam a assimetria v1/v2/v3; nenhuma dedup nova | R-2b permanece OPEN |
| R-2a | G06/G07/G13 mantêm o self-alias v1 aceito e o residual explicitamente aberto | R-2a permanece OPEN |
| AC4 / T15-C1 | Nenhum conversor de produção foi criado; T15-C1 não foi executado | Sem equivalência de conversão afirmada |
| D6-B | Os 21 manifests locais foram usados como regressão de corpus | 19 embutidos + 2 standalone; 8 aceitos / 13 rejeitados |
| Sem códigos novos | Somente códigos existentes aparecem; v3 usa v3.schema.duplicate_alias ou v3.schema.duplicate_name | Nenhum contrato novo |
| Sem correção silenciosa | expect registra o observado; target registra o alvo D4; os dois não se misturam | Nenhuma expectativa foi ajustada para “passar” |

O template D4 usado nos alvos é exatamente:

    alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter

Não há prefixo alias_entry: nem código de erro novo.

---

## 4. Arquivos e fixtures criados

### 4.1 Fixtures

| Arquivo | Bytes | Linhas | Conteúdo |
|---|---:|---:|---|
| tests/fixtures/identity_uniqueness_cases.json | 207.302 | 6.360 | 17 casos G01–G17 (com G05b), documentos v1/v2/v3, expect por versão e dialeto, target D4 apenas nos casos previstos |
| tests/fixtures/identity_message_encoding_cases.json | 3.065 | 81 | 10 vetores G15 target-only: aspas, barra invertida, newline, tab, NUL, DEL, C1, Unicode, U+2028, combining |
| tests/fixtures/identity_corpus_baseline.json | 13.273 | 333 | 21 casos D6-B: 19 embutidos + 2 standalone; 8 aceitos / 13 rejeitados; bytes, SHA-256 e mensagens por dialeto |

O fixture de unicidade tem:

- format hpsi-identity-uniqueness-cases;
- version 1;
- case_ids com os 17 IDs;
- id, category, order, documents.v1/v2/v3, expect.v1/v2/v3, notes;
- expect por dialeto, com verdict, code e message;
- target somente em G01, G02, G08, G09, G13 e G14, e somente para v1/v2;
- divergences com seis registros explícitos;
- message_dialect_note para a diferença de aspas entre Debug/Rust e repr/Python.

G15 é um fixture separado porque é dados de serialização futura, não comportamento atual. G18 é uma invariante de não mutação executada pelos runners, não uma linha de fixture.

### 4.2 Runners

| Arquivo | Bytes | Linhas | Papel |
|---|---:|---:|---|
| crates/hpsi-ops/tests/identity_uniqueness.rs | 9.575 | 243 | 6 testes Rust: schema/IDs, expect atual, divergência G05b, alvos D4, G15 e G18 |
| crates/hpsi-ops/tests/identity_corpus_baseline.rs | 3.978 | 99 | 2 testes Rust: forma do corpus e replay dos 21 manifests |
| tests/test_identity_uniqueness.py | 7.290 | 141 | 6 testes Python equivalentes, com expectativas do dialeto Python |
| tests/test_identity_corpus_baseline.py | 2.933 | 64 | 2 testes Python: forma do corpus, materialização, bytes, SHA-256 e mensagens |

Nenhum teste de exit code de CLI foi criado; isso pertence a G7. Nenhum teste de produção novo foi necessário em G1.

---

## 5. Testes, comandos e resultados

### 5.1 G0 — baseline

Todos os comandos foram executados em C:/Users/lucas/HPSI, sem instalação de dependências e sem rede.

| # | Comando | Exit | Resultado |
|---|---|---:|---|
| G0-R1 | C:/Users/lucas/.cargo/bin/cargo.exe test --offline -p hpsi-ops --test identity_alias_parity --test manifest_fuzz_regressions -- --test-threads=1 | 0 | 5 passed + 22 passed; 0 failed; 0 ignored |
| G0-P1 | C:/Users/lucas/AppData/Local/Programs/Python/Python314/python.exe tests/test_identity_alias_parity.py -v | 0 | 8 tests; OK |
| G0-P2 | C:/Users/lucas/AppData/Local/Programs/Python/Python314/Scripts/pytest.exe -q tests/test_manifest_corpus_parity.py | 0 | 18 passed em 8,37 s |
| G0-R2 | C:/Users/lucas/.cargo/bin/cargo.exe test --offline -p hpsi-ops --test manifest_v2 --test manifest_v3 -- --test-threads=1 | 1 | v2: 11 passed; v3: 12 passed, 1 failed |
| G0-P3 | C:/Users/lucas/AppData/Local/Programs/Python/Python314/Scripts/pytest.exe -q -rs tests/test_manifest_v3.py tests/test_manifest_v3_fixtures.py | 1 | 95 passed, 4 failed, 2 skipped em 28,89 s |

Saídas relevantes:

- G0-R1: test result: ok. 5 passed; 0 failed; 0 ignored; test result: ok. 22 passed; 0 failed; 0 ignored.
- G0-P1: Ran 8 tests; OK.
- G0-P2: 18 passed in 8.37s.
- G0-R2: v2 11/11; v3 12/13, falha em every_case_matches_the_frozen_report.
- G0-P3: 95 passed, 4 failed, 2 skipped; as quatro falhas e as duas skips apontam para o mesmo fixture externo ausente.

Falha externa do v3:

    caminho ausente: C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors
    Rust: crates/hpsi-ops/tests/manifest_v3.rs:173, source opens
    Python: tools/manifest_v3.py:1464, FileNotFoundError
    Python: 4 failed (P2, P2-noconfig, parity case-by-case, CLI exit codes)
    Python: 2 skipped (pinned Pythia model is not present)

Não foi feito download. Não foi criado modelo sintético para forçar o golden a passar.

Consequência para G0: os critérios centrais “Rust 5+22 e Python 8+18 verdes” foram atendidos; T16 fechou em 19 embutidos (6 aceitos / 13 rejeitados) e T19 fechou em 21 (8/13). O golden v3 não fecha integralmente, e a contagem T17 (15 seeds v2, 6/9) não foi rederivada nesta etapa. Por isso G0 é **parcial**, não aceito integralmente.

### 5.2 G1 — execução dos novos runners

| # | Comando | Exit | Resultado |
|---|---|---:|---|
| G1-B | C:/Users/lucas/.cargo/bin/cargo.exe test --offline -p hpsi-ops --test identity_uniqueness --test identity_corpus_baseline --no-run | 0 | binários compilados |
| G1-R | C:/Users/lucas/.cargo/bin/cargo.exe test --offline -p hpsi-ops --test identity_uniqueness --test identity_corpus_baseline -- --test-threads=1 | 0 | 2 passed (corpus) + 6 passed (unicidade); 0 failed; 0 ignored |
| G1-P | C:/Users/lucas/AppData/Local/Programs/Python/Python314/python.exe -m unittest discover -s tests -p "test_identity_*.py" -v | 0 | 16 tests; OK (8 históricos + 2 corpus + 6 unicidade) |

Saídas exatas dos resultados:

    running 2 tests
    test every_corpus_case_reports_the_rust_characterization ... ok
    test the_baseline_records_the_d15ab_corpus_shape ... ok
    test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

    running 6 tests
    test current_behavior_matches_the_characterization ... ok
    test encoding_cases_are_well_formed_target_data_only ... ok
    test parsing_the_fixture_does_not_mutate_it ... ok
    test targets_are_complete_data_and_are_not_executed ... ok
    test the_fixture_covers_the_g1_ids_and_their_categories ... ok
    test the_known_v2_entry_discard_divergence_is_recorded ... ok
    test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out

    Ran 16 tests in 0.605s
    OK

Não houve caso skipped, ignored ou filtrado em G1. Os testes Python escrevem o progresso em stderr; o exit code real foi 0.

### 5.3 Matriz G1 observada

A = aceita; R = rejeita. A coluna Alvo registra target existente, não executado.

| Caso | Categoria | v1 R/P | v2 R/P | v3 R/P | Alvo |
|---|---|---|---|---|---|
| G01 | cross literal puro, canônico primeiro | A/A | R/R | R/R | v1/v2 R |
| G02 | cross literal puro, alias primeiro | A/A | R/R | R/R | v1/v2 R |
| G03 | alias-alias declarado | R/R | R/R | R/R | — |
| G04 | intra aliases | A/A | A/A | R/R | — |
| G05 | intra role_evidence relevante | R/R | R/R | A/A | — |
| G05b | intra role_evidence descartada | R/R | A/R | A/A | — |
| G06 | self-alias explícito | A/A | A/A | R/R | — |
| G07 | self-alias derivado | A/A | A/A | A/A | — |
| G08 | cross derivado, canônico primeiro | A/A | A/A | A/A | v1 R |
| G09 | cross derivado, alias primeiro | A/A | A/A | A/A | v1 R |
| G10 | shared alias + cross + self | R/R | R/R | R/R | — |
| G11 | nome canônico duplicado | R/R | R/R | R/R | — |
| G12 | alias-alias efetivo derivado | R/R | A/A | A/A | — |
| G13 | self explícito + cross | A/A | R/R | R/R | v1/v2 R |
| G14 | inversão de ordem | A/A | R/R | R/R | v1/v2 R |
| G16 | positivo de controle | A/A | A/A | A/A | — |
| G17 | evidência não efetiva | R/R | A/A | A/A | — |

Observações da matriz:

- G05b v2 é a única divergência de **veredito**: Rust aceita, Python rejeita.
- G01/G02/G08/G09/G13 v1 ainda **aceitam** o cross; isso é o comportamento atual, não o alvo D4. O alvo D4 está registrado como target e só G2/G3 o tornará executável.
- G04 v3 rejeita nos dois dialetos, mas com detalhe diferente; G02/G13 v2 e G05b v1 também têm mensagens diferentes por dialeto.
- G17 confirma que role_evidence não é fonte independente de cross; v2/v3 aceitam, v3 ignora a evidência.
- G15 não aparece nesta matriz porque é dados de encoding target-only, não comportamento atual.

### 5.4 Cobertura AC1 e T01–T20

Os sete casos obrigatórios da AC1 têm linha:

| Caso AC1 | Cobertura |
|---|---|
| Cross literal puro | G01, G02 |
| Alias-alias explícito-explícito | G03 |
| INTRA em aliases | G04 |
| INTRA em role_evidence | G05, G05b |
| Self-alias explícito e derivado | G06, G07 |
| Colisões de identidade | G10, G11, G12, G13 |
| Colisões dependentes de ordem | G02, G09, G14 |

Mapeamento T:

- T01/T02: G01/G02;
- T03: G10;
- T04: G12;
- T05: G06;
- T06: G07;
- T07: G16;
- T08a/T08b: G08/G09;
- T09: G11;
- T11: G04;
- T12: G13;
- T13: G02/G09/G14;
- T14: paridade observada G01–G14, com as divergências registradas;
- T16: 19 embutidos, 6 aceitos / 13 rejeitados;
- T19: 21 D6-B, 8 aceitos / 13 rejeitados;
- T20: G03.

Não executados nesta etapa:

- T10: suíte v3 existente, não alterada;
- T15/T15-C1: conversão e oráculo, sem produção;
- T17: seeds v2 existentes, não rederivados;
- T18: suíte v3 existente; a contagem agregada continua pendente de G7;
- exit codes de CLI: G7.

Isso não é paridade integral. É caracterização de G0/G1 no subconjunto executado.

---

## 6. SHA-256

### 6.1 Artefatos novos

| Arquivo | SHA-256 |
|---|---|
| tests/fixtures/identity_uniqueness_cases.json | 7867E93E1BCABB939407044EF8189D3DC944071248F122F6ACE6AD651D09CD88 |
| tests/fixtures/identity_message_encoding_cases.json | 1A7474FCBD4CF388C5E4CC53CE516748B52A47C0D3D311E1D78612E9E180F180 |
| tests/fixtures/identity_corpus_baseline.json | F32A67FAF733ADF64C223F0A8628062E295BE50C59F52A432475580BF825011E |
| crates/hpsi-ops/tests/identity_uniqueness.rs | 3DC11100D517B33D42F8748952E8F303A511D89C6991F2FBF467166A7377C8D5 |
| crates/hpsi-ops/tests/identity_corpus_baseline.rs | 2A71B7010F46526059827612357290CA5856A28D528757F738AFFF872F321133 |
| tests/test_identity_uniqueness.py | FAAF44A82B180B313275985E56A59EC63F28245A5C27690E157A3AB58A5C56E4 |
| tests/test_identity_corpus_baseline.py | E73782540A329290E43AC41CEE9CF6AAAD9747679E247F4D4596F9B12B7FCC05 |

O hash deste relatório é medido após a escrita final e informado na resposta de encerramento; um arquivo não pode conter seu próprio hash estável.

### 6.2 Corpus e fonte

- O fixture identity_corpus_baseline.json contém os 21 hashes SHA-256 exatos do D-15AB, incluindo o primeiro em 3B4DBFD9E33E6AC70406A5001EB06028B9EE8EB98C45CCE6780A5B73FA0E4794.
- O teste Python materializa os 19 embutidos, recalcula bytes e SHA-256 e confere os 21; todos batem.
- O relatório D-15AB usado como fonte tem SHA-256 3A71C78ED77247C12A4B170B58F69C91B57331C35C2089D274A394E96C9167B2.
- O fixture histórico identity_alias_cases.json tem SHA-256 2ABE3823E73F36F097A367259604209C12AD3849AC3FF44CB04A6324EE05E727 e não foi alterado.

---

## 7. Divergências, exclusões e limitações

### 7.1 Divergências Rust/Python registradas

| Caso | Versão | Tipo | Observação |
|---|---|---|---|
| G05b | v2 | veredito | Rust aceita; Python rejeita. Rust descarta a entrada sem orientação/roles antes do bridge v1; Python valida a evidência duplicada. R-2b conhecido. |
| G02 | v2 | mensagem | Rust: names another manifest entry; Python: is declared more than once. Mesmo veredito R. |
| G04 | v3 | mensagem | Rust: collides with the name or another alias of this entry; Python: already belongs to. O parser Python declara o conjunto local, mas não o alimenta, e cai no dono global. Mesmo código e veredito. |
| G05b | v1 | mensagem | Rust: appears twice in role_evidence; Python: states neither weight_orientation nor tensor_role. Mesmo veredito R. |
| G13 | v2 | mensagem | Rust: names another manifest entry; Python: is declared more than once. Mesmo veredito R. |
| G11 | v1 | mensagem | Rust: declares the same tensor twice; Python: declares it twice. Mesmo veredito R. |

Além dessas, todas as mensagens v1/v2 rejeitadas apresentam diferença de apresentação de aspas: Rust usa aspas duplas de Debug; Python usa aspas simples de repr. O template D4 target usa JSON canônico com aspas duplas. Essa diferença é registrada em message_dialect_note e não foi colapsada.

### 7.2 Assimetrias estruturais preservadas

- v3 ignora role_evidence para identidade; G05, G05b, G07, G12, G17 confirmam.
- v1 deriva aliases de role_evidence quando aliases está vazio; v2/v3 não derivam.
- v2 usa bridge v1 para algumas entradas, mas descarta entradas sem orientação/roles; G05b v2 é a evidência.
- v3 rejeita self e intra com v3.schema.duplicate_alias; v1/v2 aceitam self e deduplicam intra.
- v3 rejeita nome duplicado com v3.schema.duplicate_name; v1/v2 usam mensagens textuais existentes.
- G04 v3 e G02/G13 v2 mostram que a ordem das checagens altera o detalhe, embora não o veredito.

### 7.3 Limitações de G0

- O golden v3 não fecha: P2/P2-noconfig dependem de C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors, ausente. Sem download, não há como executar esses casos.
- Rust v3: 12 passed, 1 failed; Python v3: 95 passed, 4 failed, 2 skipped.
- T17 não foi rederivado; a suíte existente de fuzz/regressões passou 22/22.
- A contagem T18 continua documentalmente divergente (74 casos, 71 com expect_codes não vazio); G7 deve reconciliar. Não foi usada como asserção cega.

### 7.4 Limitações de G1

- G15 é target-only; nenhuma paridade de encoding atual é afirmada. Os 10 vetores só serão executáveis quando houver implementação D4 autorizada.
- O teste de corpus verifica bytes, SHA-256, veredito e mensagem por dialeto; não é uma nova varredura de fontes externas.
- Nenhum teste de exit code de CLI foi executado; isso é G7.
- Não há paridade integral: 6 divergências explícitas e a diferença de aspas permanecem.
- O D-15AD não implementa D1–D7 e não corrige nenhuma dessas divergências.

---

## 8. Confirmação de que não houve alteração de produção

- git diff: vazio.
- git diff --cached: vazio.
- Tracked modificados: 0.
- Staged: 0.
- Nenhum parser Rust ou Python foi alterado.
- Nenhum schema, contrato, CLI, ferramenta ou fixture histórica foi alterado.
- Nenhuma conversão, normalização, deduplicação ou autocorreção foi introduzida.
- Nenhuma dependência foi instalada.
- Os únicos arquivos novos são os 7 artefatos G1 e este relatório.
- O build gerou somente artefatos ignorados em target/ e caches de teste; nenhum deles é entrega.

---

## 9. Confirmação de que não houve commit nem operação remota

COMMIT_CREATED: NO
REMOTE_OPERATION: NONE

Não houve git add, commit, push, pull, fetch, merge, rebase, tag, release, publish ou deploy. Não houve acesso a rede. Não houve alteração de remoto.

---

## 10. Estado de R-2, R-2a, R-2b, R-2c e B3.6

| Item | Estado | Evidência |
|---|---|---|
| R-2 | OPEN | D1–D7 não implementados; somente caracterização |
| R-2a | OPEN | Self-alias v1 preservado; residual explícito |
| R-2b | OPEN | G04/G05/G05b preservam a assimetria intra; G05b v2 diverge |
| R-2c | OPEN | D1-A não aplicado às APIs públicas |
| B3.6 | BLOCKED | Nenhuma liberação automática; decisão do proprietário |

O fechamento de R-2, R-2a, R-2b ou R-2c não ocorreu. B3.6 não foi iniciado, liberado ou desbloqueado.

---

## 11. Declarações finais

G0_G1_STATUS: PARTIAL_G0_COMPLETE_G1

PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED

G2_G9: NOT_EXECUTED

R2: OPEN

R2A: OPEN

R2B: OPEN

R2C: OPEN

B3_6: BLOCKED

COMMIT_CREATED: NO

REMOTE_OPERATION: NONE

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

**D-15AD não é declarado concluído.** G1 está concluído no escopo autorizado; G0 permanece parcial por limitação externa do golden v3 e pela contagem T17 não rederivada. G2–G9 não foram executados.

