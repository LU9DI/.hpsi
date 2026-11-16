# HPSI — P0-4M: linha de base dourada do manifesto v3 e portão de implementação

**Data:** 2026-11-16
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base:** `ee8def3762925097fa35cebd187dd515b7183191` (`ee8def3`, P0-4L) — HEAD real confirmado
**Natureza:** captura e congelamento de evidências. Nenhum parser v3, nenhuma alteração de código de produto, nenhum byte de v1/v2 ou do formato físico v0.1, nenhum download, nenhuma inferência.

**Veredito: linha de base congelada e verificada. A implementação pode começar quando o dono do projeto aprovar as quatro lacunas de §8, e não antes.**

---

## 0. Convenções

| Marca | Significado |
|---|---|
| **[F]** | medido nesta fase, com artefato e hash preservados |
| **[H]** | estimativa ou hipótese |
| **[D]** | decisão pendente de aprovação |
| **[R]** | recomendação |

---

## 1. Pré-check **[F]**

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `ee8def3762925097fa35cebd187dd515b7183191` — igual à base |
| Árvore rastreada | limpa antes da captura |
| Índice / staged | vazio |
| Não rastreados | 47 preservados; acrescentado `.tmp-phase4/phaseV3/` (evidência da captura) |
| Operações destrutivas | nenhuma |
| Artefatos de origem | presentes e com hash conferido antes e depois (§7) |

---

## 2. O que foi congelado

Tudo em `tests/fixtures/manifest_v3/` (novo, 14 arquivos, 313 781 bytes). Nada foi adicionado ao código de produto e nenhum teste existente foi alterado.

| Arquivo | Bytes | Conteúdo |
|---|---:|---|
| `inventory.json` | 7 891 | inventário de todos os artefatos: origem, versão, tamanho, hash, mais os scripts de reprodução |
| `error-codes.json` | 15 477 | os 56 códigos do contrato, com plano, gravidade, saída, rebaixabilidade e `test_id` |
| `golden/smollm2-v2.json` | 200 248 | veredito completo do SmolLM2 em v2, com as tabelas das duas implementações e a paridade |
| `golden/manifest-seeds.json` | 13 507 | os 15 seeds com veredito Rust e Python e o resumo |
| `golden/manifest-rules-cases.json` | 10 934 | os 18 casos normativos de `rules` com os breaches esperados |
| `corpus/cases.json` | 10 577 | 16 casos (2 positivos, 14 negativos) com códigos esperados |
| `corpus/manifest-untied.json` | 14 592 | documento v3 de referência, modelo sintético não atado (34 entradas) |
| `corpus/manifest-tied.json` | 14 281 | documento v3 de referência, modelo sintético atado (33 entradas) |
| `corpus/config-untied.json`, `corpus/config-tied.json` | 689 | as configurações correspondentes |
| `corpus/tiny-untied.safetensors` | 6 481 | modelo sintético não atado |
| `corpus/tiny-tied.safetensors` | 6 140 | modelo sintético atado |
| `corpus/tiny-forged-mask.safetensors` | 6 481 | arquivo forjado: bytes de peso no slot da máscara |
| `corpus/tiny-tampered-invfreq.safetensors` | 6 481 | arquivo forjado: `inv_freq` fora da forma fechada |

Os quatro `.safetensors` são **sintéticos**: um GPT-NeoX de 2 camadas, `hidden 8`, `vocab 16`, 8 posições, gerado localmente. Não são pesos de modelo algum, não vieram de download e existem para que o corpus caiba na revisão de código — o artefato real é a referência da captura do Pythia, não do corpus.

---

## 3. SmolLM2: veredito congelado **[F]**

Par de entrada: `model.safetensors` (sha256 `5af571cb…`), container `smollm2-135m-instruct.hpsi` (`51b5c339…`) e o manifesto v2 rastreado.

Duas identidades do manifesto são registradas, porque não são a mesma:

| Identidade | Bytes | SHA-256 |
|---|---:|---|
| blob do HEAD | 155 337 | `e324854dad56f9b62bed516aa8afe91f70837f86ac0894506685b52010b659da` |
| cópia no working tree (CRLF) | 162 978 | `22f6132af21934c11bb9a51393a236d61a990e0dda06b55e8a51531a9876eb91` |

A distinção vem da P0-4H e agora está no fixture, para que nenhum implementador a redescubra.

| Saída | Rust (`inspect`) | Python (`audit`) |
|---|---|---|
| documento aceito | sim, exit 0 | sim, `manifest_version: 2` |
| tensores descritos | 211 linhas `orientation tensor=` | `tensors_described: 211` |
| rank-2 confirmados | `rank2=211 confirmed=211` | `architecture_confirmed: 211` |
| resolução de papel | `policy=v2 confirmed=211 resolved_from_manifest=211 conflict=0` | `role_confirmed_by_manifest: 211` |
| regras | `violations=0 findings=0` | sem achados |
| integridade do container | — | `integrity_failures: []` |

**Paridade linha a linha [F]:** os 211 tensores foram comparados em quatro campos — presença, `resolved_role`, `source_shape` e `effective_orientation` — com **0 divergências**. O resultado está em `parity.divergences: []`.

Uma divergência de **vocabulário**, não de veredito, ficou registrada no fixture: `roles_declared` vale 211 no Rust (tensores rank-2 confirmados) e 272 no Python (entradas do manifesto que declaram papel, incluindo as 61 normas). Um implementador que comparasse esses dois números acharia um bug que não existe.

---

## 4. Os 15 seeds **[F]**

Container comum: `fuzz/regressions/fuzz_ops_audit/seed_valid_provenance.hpsi`.

| Veredito | Quantidade | Seeds |
|---|---:|---|
| aceitos | 6 | v1 legacy, v2 valid tied, v2 no hashes, v2 role conflict, v2 roles multi, v2 unknown roles |
| recusados | 9 | deep nesting, bad grouping, bad hash, duplicate alias, duplicate name, missing slot, truncated, unknown field, wrong shape |

`verdict_parity: true` em 15 de 15. Para cada seed ficam congelados: bytes, SHA-256, veredito, código de saída, mensagem de erro (quando houver), os resumos do Rust e, do lado Python, versão e número de expectativas.

O corpus continua exercitando os dois vereditos — a checagem de não vacuidade da P0-4I continua satisfeita.

---

## 5. Os 18 casos de regras **[F]**

Artefato rastreado `tests/fixtures/manifest_rules_cases.json` (blob `9ccd155c…`, working tree `4c43b629…`). O golden registra o fixture inteiro, os dois consumidores (`crates/hpsi-ops/tests/manifest_rules_parity.rs`, `tests/test_manifest_rules_parity.py`) e o resumo: 18 casos, os dois `kind` e as duas `severity` representados. Nenhuma interpretação foi reescrita: o que está congelado é o mesmo arquivo que as duas implementações já leem.

---

## 6. Os 56 códigos e a associação de testes **[F]**

`error-codes.json` é derivado do contrato da P0-4L por parsing do próprio documento, com o hash do contrato registrado ao lado — a derivação é verificável, não digitada à mão.

| Dimensão | Distribuição |
|---|---|
| por plano | `schema` 28, `profile` 18, `source` 9, `content` 1 |
| gravidade | 55 violações, 1 achado fixo (`v3.source.config_file_unverified`) |
| rebaixáveis por `rules` | exatamente 2 (`v3.profile.unexpected_tensor`, `v3.source.omitted`) |
| código de saída | 29 com 2, 26 com 1, 1 com 0 |

Cada código carrega `test_id = T/<code>`. A associação é mecânica e única; o teste de completude exigido pelo contrato (§14.1 da P0-4L) pode ser escrito como "todo código deste arquivo tem um teste com esse identificador", sem lista paralela para manter em sincronia.

---

## 7. Corpus positivo e negativo **[F]**

Dezesseis casos: 2 positivos, 14 negativos. As mutações são **RFC 6902 sobre um documento base**, não documentos duplicados — o corpus é legível, revisável e a diferença entre casos é explícita.

| ID | O que tenta | Códigos esperados |
|---|---|---|
| `P-untied` | documento íntegro, embeddings não atados | nenhum |
| `P-tied` | documento íntegro, atados, com `absent` | nenhum |
| `N-mask-as-matrix` | máscara declarada `matrix` | `v3.profile.class_mismatch` |
| `N-mask-as-auxiliary` | máscara declarada `auxiliary` (escape) | `v3.profile.class_mismatch` |
| `N-weight-in-mask-slot` | bytes de peso no slot da máscara, documento coerente | `v3.content.predicate`, `v3.source.shared_group_unequal` |
| `N-invfreq-tampered` | `inv_freq` fora do vetor congelado, mesmo comprimento | `v3.content.predicate` |
| `N-mask-wrong-layer` | máscara da camada 0 declarada na camada 1 | `v3.profile.layer_mismatch` |
| `N-predicate-absent` | máscara sem o predicado exigido | `v3.schema.field_required` |
| `N-predicate-kind` | predicado de tipo desconhecido | `v3.schema.predicate` |
| `N-qkv-splits` | splits que não somam o eixo | `v3.schema.fusion` |
| `N-qkv-shape` | QKV com shape de projeção simples | `v3.profile.shape_mismatch`, `v3.source.shape_mismatch` |
| `N-scalar-rank1` | constante escalar declarada rank-1 | `v3.profile.shape_mismatch`, `v3.source.shape_mismatch` |
| `N-missing-bias` | viés removido do documento | `v3.profile.missing_slot`, `v3.source.omitted` |
| `N-duplicate-name` | entrada duplicada | `v3.schema.duplicate_name` |
| `N-require-predicates` | regra desliga a verificação de conteúdo | `v3.schema.rules` |
| `N-fingerprint-unknown` | perfil não registrado | `v3.profile.not_registered` |

**Verificação do corpus [F]:** as 16 mutações foram aplicadas por um harness descartável (`.tmp-phase4/phaseV3/verify_corpus.py`) e submetidas ao verificador de referência da P0-4K. Resultado: **16 casos, 0 falhas** — cada mutação produz exatamente os códigos congelados, e os dois positivos não produzem nenhum.

Duas notas sobre a ponte:

1. O protótipo da P0-4K é anterior ao contrato e emite códigos próprios num só plano. A correspondência está numa tabela explícita no harness (`MAP`/`OVERRIDES`), e os fixtures falam o vocabulário do **contrato** (`v3.*`), não o do protótipo.
2. Os documentos congelados usam a forma do contrato — um campo `class`, sem `kind` — e não a do protótipo (`parameter_class` + `kind`), que a decisão D13 substituiu. O harness converte para falar com o protótipo; o fixture não carrega a forma antiga.

---

## 8. Lacunas explícitas **[D]**

O portão não está totalmente fechado. Quatro lacunas, todas de natureza diferente, nenhuma bloqueante por si:

| # | Lacuna | Por que existe | O que fecha |
|---|---|---|---|
| **L1** | Não existe documento v3 derivado do **Pythia real** nos fixtures | o documento real tem 39 KB e 94 entradas; derivá-lo exige o `config.json` e o censo, hoje fora do repositório | ou commitar o documento (39 KB) e o `config.json` (567 B), ou aceitar que o corpus fica no modelo sintético e o Pythia entra na fase de implementação |
| **L2** | A re-derivação dos fixtures depende dos scripts em `.tmp-phase4/` (não rastreados) | a missão proíbe código de produto nesta fase, e os scripts de captura são código, ainda que descartável | commitar os cinco scripts como ferramentas de teste (`tests/tools/`), ou aceitar os fixtures como artefatos congelados e não re-deriváveis sem eles |
| **L3** | Os 56 `test_id` estão atribuídos, mas nenhum teste existe | implementar os testes é a própria fase de implementação | a suíte de implementação, com o teste de completude do contrato |
| **L4** | O corpus cobre 14 dos 56 códigos | 14 negativos cobrem as fronteiras de máscara/peso, fusão e atação; o resto é mecânico | a suíte completa da fase de implementação (o contrato já exige um caso por código) |

Nenhuma dessas lacunas impede começar: L3 e L4 são o trabalho em si; L1 e L2 são escolhas de escopo que exigem decisão de quem mantém o repositório.

---

## 9. Execução dos testes de referência **[F]**

Nenhum artefato de origem foi modificado; os hashes antes e depois são idênticos (§10).

| Suíte | Comando | Resultado |
|---|---|---|
| Rust | `cargo test --workspace --all-targets --no-fail-fast` | **339** testes em 23 binários, 0 falhas |
| Python | `python -m pytest tests -q` | **297** testes, exit 0 |
| Paridade | `pytest` dos 4 arquivos de paridade | **38** testes, exit 0 |
| Corpus v3 | `verify_corpus.py` | 16 casos, 0 falhas |
| Paridade SmolLM2 | captura `smollm2` | 211 tensores, 0 divergências |

Os arquivos de paridade são `test_manifest_corpus_parity.py` (18), `test_manifest_rules_parity.py` (3), `test_identity_alias_parity.py` e `test_embedding_layout_parity.py` — as quatro superfícies onde as duas implementações já existiam.

---

## 10. Integridade dos artefatos **[F]**

SHA-256 antes e depois da fase, idênticos byte a byte:

| Artefato | SHA-256 |
|---|---|
| SmolLM2 `model.safetensors` | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| SmolLM2 `smollm2-135m-instruct.hpsi` | `51b5c339d5043bccc603cd5e9b237272725df6142514b642a4986ad312f60cb8` |
| Pythia `model.safetensors` | `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` |
| `tests/fixtures/smollm2-135m-instruct.manifest.v2.json` (worktree) | `22f6132af21934c11bb9a51393a236d61a990e0dda06b55e8a51531a9876eb91` |
| `tests/fixtures/manifest_rules_cases.json` (worktree) | `4c43b6292e5f61ecd76afd7734aeec48960233285184cff782325599f8412113` |

O `inventory.json` registra 13 fixtures e 12 arquivos externos, cada um com origem, tamanho e hash, mais o hash dos cinco scripts de reprodução. Uma conferência mecânica de todos os hashes do inventário contra os arquivos em disco: **0 divergências**.

---

## 11. Git **[F]**

| Item | Estado |
|---|---|
| Código de produto alterado | **nenhum** |
| Testes existentes alterados | **nenhum** |
| Arquivos preparados | 15: os 14 fixtures de `tests/fixtures/manifest_v3/` e este relatório |
| `git add -A` | não usado |
| Evidências não rastreadas | `.tmp-phase4/phaseV3/` (captura, harness, logs) e as pastas anteriores |
| Operações destrutivas | nenhuma |

---

## 12. Conclusão

**[F]** As evidências exigidas pelo contrato v3 estão congeladas, com hash e com verificação: as duas implementações concordam em 211 de 211 tensores no SmolLM2; os 15 seeds mantêm veredito e paridade; os 18 casos de regras estão fixados com seus dois consumidores; os 56 códigos estão num registro derivado do próprio contrato, com associação de teste mecânica; e há um corpus de 16 casos cujas mutações foram todas reconferidas contra o verificador de referência, com 0 falhas.

**[D]** Quatro lacunas estão declaradas em §8, nenhuma delas uma surpresa: duas são escolhas de escopo (L1, L2 — commitar ou não o documento do Pythia e os scripts de captura), e duas são o trabalho que a própria implementação fará (L3, L4).

**[R]** Começar a implementação do v3 com L1 e L2 decididas. Se a decisão for commitar os scripts de captura em `tests/tools/`, L2 desaparece e os fixtures tornam-se re-deriváveis; se não, eles são o que o nome diz — congelados, verificados por hash e não regeneráveis sem as ferramentas preservadas em `.tmp-phase4/`.
