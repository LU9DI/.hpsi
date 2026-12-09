# HPSI D-15Q — Inventário local de manifestos v1 (R-2)

**Data:** 2026-12-01  
**Missão:** D-15Q — inventário local de manifestos v1 para o R-2  
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`  
**HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`  
**Veredito:** `INVENTORY_COMPLETE_WITHIN_SCOPE`  
**R-2:** permanece aberto; nenhuma alternativa foi aprovada.  
**B3.6:** permanece bloqueado; não foi iniciado.

> Este documento é um inventário, não uma decisão. A decisão final sobre R-2, D2 e D3
> continua reservada ao owner. Nenhum código, teste, workflow, fixture, contrato ou
> manifesto foi alterado. O único caminho novo é este artefato.

## 1. Escopo e limites

### 1.1 Incluído

- Fixtures versionados que contêm manifestos `format = hpsi-architecture-manifest`,
  `version = 1`, inclusive manifestos embutidos em tabelas de casos.
- Arquivos de corpus/fuzz já existentes no repositório (`fuzz/regressions/...`).
- Testes Rust e Python que criam ou consomem manifestos v1.
- Exemplos e documentação que contenham manifestos v1 ou afirmações diretas sobre
  o comportamento v1.
- Diretórios locais explicitamente conhecidos e já usados pelo projeto. Não houve
  varredura de disco fora do repositório nem acesso a diretórios pessoais não
  registrados. Uma listagem recursiva do repositório, já em execução, foi concluída
  durante a etapa; ela não foi usada para selecionar manifestos e não alterou arquivos.

### 1.2 Não incluído

- Manifestos externos ao repositório: nenhum caminho externo foi registrado para
  inspeção nesta etapa. O impacto externo permanece `[UNVERIFIED]`.
- Diretórios temporários/untracked `.tmp-gpt2-conv1d-test`, `.tmp-gpt2-final`,
  `.tmp-phase4`, `.venv-capture`, `target`, `.pytest_cache`, `__pycache__` e
  `.specify`: classificados como `[OUT_OF_SCOPE]`; não foram inspecionados quanto a
  conteúdo de manifestos. Uma listagem ampla já em execução incluiu nomes de
  arquivos desses diretórios, mas nenhum conteúdo foi usado no inventário.
- Backups untracked, inclusive `tests/test_validate_calibration_bundle.py.bak`:
  `[OUT_OF_SCOPE]`; preservados sem inspeção.
- O harness temporário de D-15N-R em `C:/Users/lucas/AppData/Local/Temp/hpsi-d15n/`
  não foi reexecutado nem revalidado. Seus resultados são citados como evidência
  histórica `[E]` de D-15N-R, não como execução desta etapa.
- Nenhum teste foi executado nesta etapa. A validação foi estática, para não criar
  arquivos, não sobrescrever fixtures e não alterar o estado do repositório.

### 1.3 Contagem principal

- **21 manifestos v1** encontrados em fixtures/corpus persistentes:
  **19 embutidos** em `tests/fixtures/identity_alias_cases.json` e **2 standalone**
  (`seed_v1_legacy.json` e `seed_manifest_valid.json`).
- **0 exemplos completos e parseáveis de manifesto v1** encontrados apenas em
  documentação. Há fragmentos ilustrativos e uma afirmação histórica divergente,
  tratados na seção 8.
- **1 arquivo** com `version: 1` mas `format` diferente (`seed_manifest_bad_format.json`):
  não é um manifesto v1 e foi excluído da contagem.
- **2 fixtures de esquema** com `version: 1` no topo, mas sem manifesto v1 no corpo
  (`manifest_rules_cases.json` e `embedding_layout_cases.json`): o `version` pertence
  ao formato da tabela de casos, não a um manifesto de arquitetura.

### 1.4 Exclusões verificadas

- **7 manifestos v3 em arquivos individuais**, todos com
  `format = hpsi-architecture-manifest` e `version = 3`, foram abertos e
  excluídos: `tests/fixtures/manifest_v3/corpus/manifest-tied.json`,
  `manifest-untied.json`; `.../container/documents/manifest-clean.json`,
  `manifest-extra.json`, `manifest-other.json`, `manifest-rank1.json`; e
  `.../real-pythia70m/manifest-v3.json`. Nenhum é v1.
- `tests/fixtures/manifest_v3/suite/cases.json` também contém manifestos v3
  embutidos; é uma suíte de casos, não um arquivo de manifesto individual. Seus
  casos v3 não são contados entre os 21 v1 e não foram reclassificados aqui.
- `tests/fixtures/manifest_v3/golden/manifest-seeds.json` é um registro de
  veredito dos seeds, não um manifesto. O `version: 1` da linha 71 descreve o
  resultado Python do `seed_v1_legacy.json`; não há manifesto v1 embutido ali.
- `seed_manifest_bad_format.json` tem `version: 1`, mas `format: other`; foi
  aberto e excluído por não ser um manifesto de arquitetura.
- Uma listagem direcionada de caminhos tracked e untracked cujo nome contém
  `v1`, `alias` ou `manifest`, excluindo os diretórios da seção 1.2, não revelou
  nenhum outro candidato v1 além dos já contados. Isso complementa, mas não
  substitui, a inspeção de conteúdo: ela cobre nomes, não arquivos sem esses
  termos no nome.

## 2. Método

1. Confirmar branch, HEAD, índice vazio, ausência de modificações tracked e lista
   inicial de untracked.
2. Localizar candidatos por conteúdo (`hpsi-architecture-manifest`) e por
   `version: 1`, em diretórios de fixtures, corpus, testes e documentação.
3. Para cada candidato: registrar caminho, tamanho e SHA-256 dos bytes exatos;
   distinguir `format`/`version` do documento do `format`/`version` da fixture.
4. Para cada manifesto v1: listar `name` canônico, `aliases` explícitos e aliases
   de `role_evidence`.
5. Calcular o conjunto de aliases efetivos: se `aliases` estiver ausente/vazio, o
   parser usa os aliases de `role_evidence`; se estiver presente, usa o conjunto
   explícito. Essa regra existe em Rust (`orientation.rs:1096–1102`) e Python
   (`audit_hpsi_container.py:685–688`).
6. Comparar, para cada par de entradas: alias efetivo de uma com `name` da outra
   (cross-entry), alias efetivo com alias efetivo (alias-alias) e alias com o
   próprio `name` (self-alias).
7. Distinguir ocorrência literal de colisão efetivamente reconhecida pelo parser.
   Uma colisão só é considerada reconhecida quando o fluxo de validação chega à
   checagem de duplicidade; se outra regra falha antes, a ocorrência não prova
   aceitação nem rejeição daquela colisão.
8. Registar a ordem de declaração. **O1** = entrada canônica primeiro, entrada
   com o alias depois. **O2** = entrada com o alias primeiro, entrada canônica
   depois. Essa convenção é a mesma de D15P e de `docs/research/hpsi-r2-alias-namespace-decision.md`.
9. Não executar parsers nem testes. O comportamento é classificado como `[C]`
   (inspeção de código/fixture), `[E]` (execução já registrada em documento
   anterior) ou `[I]` (inferência não executada).

### 2.1 Classes de resultado

| Classe | Significado neste documento |
|---|---|
| `[CONFIRMED]` | Ocorrência ou comportamento sustentado por código, fixture ou execução já registrada. |
| `[NOT_FOUND]` | Nenhuma ocorrência dentro do escopo inspecionado. |
| `[UNVERIFIED]` | Não executado, externo ou dependente de decisão; nenhuma conclusão operacional. |
| `[OUT_OF_SCOPE]` | Caminho ou classe de documento deliberadamente excluído. |

### 2.2 Gate inicial

| Item | Valor |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Índice | 0 entradas |
| Modificações tracked | 0 |
| Untracked inicial | 77 caminhos |
| D15P / D15O / R-2 / D15N-R | todos presentes |
| `.git/index.lock` | ausente |
| Captura inicial | `C:/Users/lucas/AppData/Local/Temp/hpsi-d15q-status-before.txt`, 77 linhas, SHA-256 `DBB2463A3A6D9FC3DAD776400DED2FFE5CBE78E9DD25A5AC1969120E94C3C86E` |

## 3. Inventário de arquivos e hashes

Os hashes abaixo são SHA-256 dos bytes exatos do arquivo, calculados nesta etapa.

| Arquivo | Bytes | SHA-256 | Manifestos v1 | Classificação |
|---|---:|---|---:|---|
| `tests/fixtures/identity_alias_cases.json` | 15.571 | `2ABE3823E73F36F097A367259604209C12AD3849AC3FF44CB04A6324EE05E727` | 19 embutidos | fixture principal de identidade/aliases |
| `fuzz/regressions/manifests/seed_v1_legacy.json` | 432 | `A9C6858D2765000B438A785EE6023412EAB4C8A2B57BD247F477FB469029796A` | 1 standalone | corpus/fuzz v1 válido, sem aliases |
| `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | 147 | `E004B3382597D41127E1B74AAF2AC373576F2DBAF20641E2EADFCE92C6EC3953` | 1 standalone | corpus/fuzz v1 válido, sem aliases |
| `fuzz/regressions/fuzz_entry_layout/seed_manifest_bad_format.json` | 43 | `149542199051005C2BA93FBA73D3F94D79DC711B4DB40A631F2894DE87270194` | 0 | `version: 1`, `format` desconhecido; não é manifesto v1 |
| `tests/fixtures/manifest_rules_cases.json` | 13.153 | `4C43B6292E5F61ECD76AFD7734AEEC48960233285184CFF782325599F8412113` | 0 | esquema de fixture v1; casos testam `rules` v2 |
| `tests/fixtures/embedding_layout_cases.json` | 10.901 | `62D5FE8CCCF438B6091261D3919B36528A12A2C9515CD656425A34CBD9940D1F` | 0 | tabela de layout; não contém manifesto |
| `tests/fixtures/smollm2-135m-instruct.manifest.v2.json` | 162.978 | `22F6132AF21934C11BB9A51393A236D61A990E0DDA06B55E8A51531A9876EB91` | 0 | manifesto v2; fora do alvo v1 |
| `docs/audits/2026-11-14-hpsi-architectural-manifest-plan.md` | 19.250 | `6EC647174701EEC7024704F64B40A55D37CBCCCCF817EA447B0C6DCF3403AAE6` | 0 | documento histórico; afirmação divergente sobre v1 |
| `docs/orientation-policy.md` | 20.788 | `A5B665C4BCB01040225E89A76B4711F308727FF5279ECF4CADB1C5A40A6FEF39` | 0 | contrato/política; §8, linhas 294–296 |

### 3.1 Fontes de código consultadas

| Arquivo | Bytes | SHA-256 | Uso |
|---|---:|---|---|
| `crates/hpsi-ops/src/orientation.rs` | 118.110 | `31B5AD67D35F42220092ADBBB636F1F4844EB5CD99400EAA2BE1A699E12DDC50` | parser v1 Rust; aliases e duplicidade |
| `crates/hpsi-ops/src/orientation/manifest_v2.rs` | 41.170 | `6C6290396D733A10D7429C6EACA65ADCB7F5A7390CC7AF38DD92D22A466B1423` | parser v2 Rust; `validate_identity` |
| `crates/hpsi-ops/src/orientation/manifest_v3/schema.rs` | 55.218 | `459290F28FE0BC25A40C2E2FB0C7AD08AE83C859EAF10C143BF01ED726919EFA` | parser v3 Rust; `parse_entry` |
| `tools/audit_hpsi_container.py` | 132.793 | `D4177EDF55479A064B0AB43FC125B2C007AC0DA629B857D16B7F2249FB0B1834` | parser v1 Python; `ArchitectureOracle.load` |
| `tools/manifest_v3.py` | 123.215 | `90C71C7EE6A2A6A9972C6FF70CB7AA3C9767CF03C27D7F68E363FC45EC8D708C` | parser v3 Python |

## 4. Inventário dos 19 manifestos embutidos

Legenda: `S-E` = self-alias explícito em `aliases`; `S-D` = self-alias derivável de
`role_evidence`; `C` = alias efetivo igual ao `name` de outra entrada; `AA` = alias
efetivo igual a alias efetivo de outra entrada. `S-D*` indica candidato derivado que
pode não ser alcançado porque outra regra falha antes; somente os cinco casos
aceitos provam tolerância do parser ao self-alias.

| Caso | Entradas | Self-alias | Cross literal | Alias-alias | Expectativa da fixture |
|---|---:|---|---|---|---|
| `tied_both_roles_with_pairing` | 1 | `S-E` (`transformer.wte.weight`) | — | — | aceita |
| `positional_table_without_orientation` | 1 | `S-D` (`transformer.wpe.weight`) | — | — | aceita |
| `untied_equal_values_stay_two_entries` | 2 | `S-E` (as duas entradas) | — | — | aceita |
| `conv1d_pairing` | 1 | `S-D` (`transformer.h.0.attn.c_attn.weight`) | — | — | aceita |
| `pairing_fills_in_missing_aliases` | 1 | `S-D` (`transformer.wte.weight`) | — | — | aceita |
| `legacy_entry_without_new_keys` | 2 | — | — | — | aceita |
| `role_missing_from_tensor_role` | 1 | `S-D*` (`transformer.wte.weight`) | — | — | rejeita: `which tensor_role does not declare` |
| `declared_role_without_evidence` | 1 | — | — | — | rejeita: evidência ausente |
| `evidence_alias_not_declared` | 1 | `S-E` (`transformer.wte.weight`) | — | — | rejeita: alias não declarado |
| `duplicate_evidence_alias` | 1 | `S-D*` (`transformer.wte.weight`) | — | — | rejeita: alias repetido em `role_evidence` |
| `shared_alias_across_identities` | 2 | `S-E` + `S-D` | `C` (`transformer.wte.weight` → `lm_head.weight`) | `AA` (`lm_head.weight`) | rejeita: `is declared twice` |
| `embedding_without_index_axis` | 1 | `S-D*` (`transformer.wte.weight`) | — | — | rejeita: `without an index_axis` |
| `evidence_axis_disagrees_with_entry` | 1 | `S-D*` (`transformer.wte.weight`) | — | — | rejeita: eixo divergente |
| `linear_role_with_conv1d_layout` | 1 | `S-D*` (`proj.weight`) | — | — | rejeita: layout não implicado |
| `projection_row_claims_an_axis` | 1 | `S-D*` (`proj.weight`) | — | — | rejeita: eixo em projeção |
| `blank_alias_in_evidence` | 1 | — | — | — | rejeita: alias vazio |
| `evidence_row_without_a_role` | 1 | `S-D*` (`proj.weight`) | — | — | rejeita: papel ausente |
| `unknown_role_token_in_evidence` | 1 | — | — | — | rejeita: `role_token_unknown` |
| `axis_one_table_pairing` | 1 | `S-D*` (`transformer.wte.weight`) | — | — | rejeita: `axis_one_unsupported` |

### 4.1 Contagens

- **19** manifestos v1 embutidos; **6 aceitos** e **13 rejeitados** pela expectativa
  declarada da fixture.
- **Self-alias:** **15/19** documentos contêm self-alias literal ou derivável;
  **4** têm self-alias explícito (`tied`, `untied`, `evidence_alias_not_declared`,
  `shared`) e **12** têm candidato derivado (com sobreposição em `shared`).
  **5** casos aceitos provam tolerância: **2 explícitos** (`tied`, `untied`) e
  **3 derivados** (`positional`, `conv1d`, `pairing`).
- **Cross-entry literal:** **1 caso / 1 par** (`shared_alias_across_identities`).
  Não há caso puro, e esse único caso é reconhecido como alias-alias.
- **Alias-alias cross-entry:** **1 caso** (`shared_alias_across_identities`);
  existe também um alias repetido dentro de `role_evidence` (`duplicate_evidence_alias`),
  que não é alias-alias entre entradas.
- **Ordem:** **0 fixtures O1 puros**; **1 fixture O2 literal** (`shared`), mas não
  puro; **0 fixtures O1/O2 puros** em qualquer dos dois sentidos.

### 4.2 O caso `shared_alias_across_identities`

O documento declara, nesta ordem:

1. `transformer.wte.weight`, com `aliases: [transformer.wte.weight, lm_head.weight]`
   e `role_evidence` para os dois nomes.
2. `lm_head.weight`, sem `aliases`, mas com `role_evidence` cujo alias é
   `lm_head.weight`.

O parser v1 deriva, para a segunda entrada, o alias `lm_head.weight` a partir de
`role_evidence` porque `aliases` está ausente. A checagem de duplicidade então vê
`lm_head.weight` já reivindicado como alias pela primeira entrada e rejeita com
`is declared twice`.

**Classificação:** a ocorrência literal é cross-entry (`alias` da entrada 1 = `name`
da entrada 2), mas a colisão efetivamente reconhecida é **alias-alias**. O caso
**não** é evidência de aceitação de cross-entry puro. Ele também mostra que uma
checagem cross-entry futura pode competir com a checagem alias-alias pela ordem e
pela mensagem; D4/D5 precisam fixar isso.

## 5. Os dois manifestos standalone

### 5.1 `fuzz/regressions/manifests/seed_v1_legacy.json`

- 432 bytes; SHA-256 `A9C6858D2765000B438A785EE6023412EAB4C8A2B57BD247F477FB469029796A`.
- Duas entradas: `model.layers.0.mlp.down_proj.weight` (papel
  `linear_projection`, orientação `linear_out_in`) e `model.embed_tokens.weight`
  (papel `embedding_table`, eixo 0).
- Sem `aliases`; sem `role_evidence`; sem self-alias; sem colisão.
- Consumido por `crates/hpsi-ops/tests/manifest_fuzz_regressions.rs` como o seed v1
  de política de papéis e de ausência de `rules`.

### 5.2 `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json`

- 147 bytes; SHA-256 `E004B3382597D41127E1B74AAF2AC373576F2DBAF20641E2EADFCE92C6EC3953`.
- Uma entrada: `dense.weight`, orientação `linear_out_in`; sem aliases; sem
  `role_evidence`; sem colisão.
- É um seed de layout/fuzz, não um manifesto de modelo real.

## 6. Matriz de comportamento R-2

Evidência: `[E]` execução já registrada; `[C]` inspeção de código/fixture; `[I]`
inferência não executada. Nenhuma linha abaixo foi executada nesta etapa.

| Tipo / ordem | Rust v1 | Python v1 | Fixtures v1 | Impacto potencial |
|---|---|---|---|---|
| Alias de X = `name` de C, cross-entry, geral | aceita O1 `[CONFIRMED][E]`; aceita O2 `[CONFIRMED][C]` | aceita O1/O2 `[CONFIRMED][C]`; O1 não reexecutado | 0 casos puros; 1 caso literal mascarado como alias-alias | Se V1-IN, manifestos v1 externos puros passam a falhar; nenhum positivo v1 no repositório para remover |
| Ordem O1: C primeiro, X depois | aceita `[CONFIRMED][E]` (D15N-R) | aceita `[CONFIRMED][C]` | 0 fixtures puros | Cobertura de teste ausente; caso de aceitação precisa ser criado antes de V1-IN |
| Ordem O2: X primeiro, C depois | aceita `[CONFIRMED][C]`; execução `[UNVERIFIED]` | aceita `[CONFIRMED][C]`; execução `[UNVERIFIED]` | 1 literal (`shared`), mas rejeitado como alias-alias; 0 puros | Ordem inversa não testada; um patch que só trate O1 deixaria O2 aberto |
| Self-alias (`alias == own name`) | aceita e preserva `[CONFIRMED][C]`; 5 fixtures aceitos | aceita e preserva `[CONFIRMED][C]`; 5 fixtures aceitos | 15/19 com self; 5 aceitos (2 explícitos + 3 derivados) | Se D3 rejeitar self no v1, 5 positivos mudam; se só self explícito, 2 mudam |
| Alias = alias de outra entrada | recusa `[CONFIRMED][E]` (D15N-R); `[CONFIRMED][C]` | recusa `[CONFIRMED][C]` | 1 caso cross-entry (`shared`); 0 positivos | Deve ser preservado; nova checagem cross-entry não pode remover essa rejeição |

### 6.1 Leitura da matriz

- **Rust/Python v1 estão alinhados por inspeção:** ambos comparam `name` com nomes
  anteriores (`orientation.rs:1169–1173`; `audit_hpsi_container.py:699–707`) e
  alias com aliases anteriores (`orientation.rs:1177–1186`;
  `audit_hpsi_container.py:692–698`), sem inserir nomes canônicos no conjunto de
  aliases e sem comparar alias com `name` anterior ou futuro.
- **O1 executado:** D15N-R registrou `ALIAS_CANONICAL=ACCEPTED` com
  `dense.weight` primeiro e `other.weight` com alias `dense.weight` depois.
  Isso é evidência Rust; Python O1 é inspeção.
- **O2 não executado:** é inferência de código em ambas as linguagens.
- **Alias-alias executado:** D15N-R registrou `ALIAS_DUPLICATE=ERR`; a fixture
  `shared` fixa a mesma rejeição, mas por alias derivado.
- **Self-alias:** não há rejeição em v1; v2 descarta o self antes de validar
  (`manifest_v2.rs:470`); v3 recusa (`schema.rs:823–830`;
  `tools/manifest_v3.py:786–795`).

## 7. Cobertura de testes

| Área | Evidência de cobertura | Lacuna para R-2 |
|---|---|---|
| Rust v1 — paridade de identidade | `crates/hpsi-ops/tests/identity_alias_parity.rs` lê os 19 casos e compara o resultado com a expectativa; inclui `shared` e os self-alias aceitos | Nenhum caso cross-entry puro; nenhum O1/O2 puro |
| Rust v1 — contrato de identidade | `crates/hpsi-ops/tests/identity_alias_contract.rs:185–245` cria tied/untied com self explícito; `:800–812` testa alias-alias; `:814–832` testa aliases sem pairing | Não testa alias cross-entry contra `name` alheio |
| Python v1 — paridade | `tests/test_identity_alias_parity.py` lê os mesmos 19 casos | Mesma lacuna de cross-entry puro |
| Python v1 — auditor | `tests/test_audit_hpsi_container.py:341–351` define `_write_manifest` v1; `:354–398` testa nomes exatos, nome duplicado, formato/versão | Sem teste de alias/canonical ou self-alias |
| Python v1 — capture/corpus | `tests/test_capture_identity_manifest.py:243–281` cria um v1 com evidência divergente; `tests/test_manifest_corpus_parity.py:94–127` cria um v1 com eixo sem papel | Nenhum alias/collision |
| Rust v1 — fuzz | `manifest_fuzz_regressions.rs:270–275,451–467` consome `seed_v1_legacy.json`; `:480–506` fixa a divergência v1 de eixo sem papel | Nenhum seed v1 com alias cross-entry |
| CLI | `apps/hpsi-cli/tests/cli.rs:99–109` e `:500–509` criam manifestos v1 temporários | Sem alias/collision; apenas parse inicial |
| v2 | `crates/hpsi-ops/tests/manifest_v2.rs:208–218` testa alias cross-entry canônico-primeiro contra `gate_proj`; v2 rejeita | Sem teste O2 v2; self descartado, não recusado |
| v3 | `tests/fixtures/manifest_v3/suite/cases.json:302–321` (N31) testa self-alias e espera `v3.schema.duplicate_alias` | Nenhum caso cross-entry v3; N31 é só self |

**Conclusão de cobertura:** a suíte prova alias-alias e self-alias, e prova que o
caso literal `shared` é rejeitado — mas não prova cross-entry puro em nenhuma ordem.
Os testes de paridade não falham hoje porque não existe caso puro; a lacuna é de
cobertura, não uma divergência Rust/Python observada.

## 8. Exemplos e documentação

- `docs/audits/2026-11-14-hpsi-architectural-manifest-plan.md:80` afirma que
  `aliases em conflito entre entradas` são rejeitados e cita `orientation.rs:663`.
  A inspeção atual mostra que a linha 663 trata de `role_evidence index_axis` e que
  a checagem v1 de duplicidade está em `orientation.rs:1169–1187`, apenas
  nome-vs-nome e alias-vs-alias. A afirmação histórica está **divergente** do
  código atual e não deve ser usada como evidência de comportamento.
- `docs/transformer-activation-capture.md:73–91` mostra um registro de calibração
  v2 (`canonical_name`, `aliases`, `evidence`), não um manifesto de arquitetura v1.
  Não entra na contagem.
- `docs/research/hpsi-r2-alias-namespace-decision.md` usa fragmentos `C`/`X` para
  definir O1/O2 (linhas 148–160), mas não contém manifestos v1 completos. É
  documentação de análise, não fixture executável.
- `docs/orientation-policy.md:294–296` exige que um alias pertencente a outra
  identidade seja recusado pelos dois auditores. O v1 não cumpre essa exigência no
  plano cross-entry; v2/v3 cumprem.

**Classificação documental:** `[CONFIRMED][C]` a divergência do texto histórico;
`[OUT_OF_SCOPE]` os fragmentos ilustrativos; `[NOT_FOUND]` exemplos v1 completos
em documentação.

## 9. Impacto potencial e compatibilidade

### 9.1 Fixtures do repositório

- Não há **positivo puro** de cross-entry v1. Portanto, uma regra V1-IN restrita a
  cross-entry não precisa remover nenhum positivo existente.
- O único caso literal (`shared`) já é rejeitado. Se a nova regra for aplicada
  antes da checagem alias-alias, a mensagem pode mudar; a fixture e os testes de
  paridade esperam o fragmento `is declared twice`. D4/D5 devem preservar texto e
  precedência, ou atualizar a expectativa de forma explícita.
- O caso `shared` também demonstra que `cross-entry literal` e `colisão reconhecida`
  não são a mesma coisa quando a entrada canônica deriva alias de
  `role_evidence`.

### 9.2 Self-alias

- **5 casos aceitos** contêm self-alias efetivo: `tied` e `untied` (explícito),
  `positional`, `conv1d` e `pairing` (derivado).
- Se D3 optar por rejeitar self-alias no v1 **depois da derivação**, os 5 casos
  positivos mudam. Se a regra valer apenas para `aliases` explícitos, 2 casos mudam
  (`tied`, `untied`). Essa diferença precisa estar explícita na decisão D3.
- Se D3 mantiver KEEP/V3-TARGET com v1 inalterado, nenhum desses 5 casos muda e a
  divergência v1–v2–v3 permanece documentada como residual.

### 9.3 Consumidores e risco

- `ArchitectureFacts::from_json` e `ArchitectureOracle.load` falham no parse antes
  de o payload ser lido pelo CLI `--architecture`; uma regra V1-IN falha cedo.
- O resolvedor exato de VQ usa `name` e não consulta aliases (D15N-R). O risco
  imediato é de namespace, relatórios e futuros consumidores alias-aware, não de
  seleção silenciosa de payload.
- Manifestos v1 externos com colisão cross-entry são desconhecidos; o impacto de
  V1-IN é `[UNVERIFIED]` e não pode ser quantificado por este inventário.

## 10. Limitações e itens não verificados

1. **O2 não executado:** a aceitação da ordem alias-primeiro é inspeção de código
   em Rust e Python, não execução.
2. **Nenhum caso puro O1/O2:** o único caso cross-entry é mascarado por alias-alias;
   não há fixture positiva para provar aceitação pura.
3. **Nenhum manifesto externo:** não houve varredura fora do repositório, rede ou
   acesso a diretório pessoal; o universo externo permanece fora do inventário.
4. **Temporários e caches:** `.tmp-*`, `target`, `.venv-capture`, `.specify`,
   `.pytest_cache`, `__pycache__` e backups `.bak` não foram inspecionados quanto a
   conteúdo; nomes podem ter aparecido em listagem ampla já em execução. Todos foram
   classificados como `[OUT_OF_SCOPE]` e preservados.
5. **Nenhum teste executado nesta etapa:** os resultados de fixtures são
   expectativas declaradas, não reexecução. A única execução citada é a de D15N-R.
6. **D15N-R não revalidado:** o log e o hash são os registrados em D15N-R; não
   foram recalculados nesta etapa.
7. **Documentação histórica divergente:** a afirmação de
   `2026-11-14-hpsi-architectural-manifest-plan.md:80` não corresponde ao código
   atual; correção documental não foi feita nesta missão.
8. **Contagem de fixture:** o `version: 1` no topo de
   `identity_alias_cases.json` é o formato da tabela, não a versão de cada
   manifesto; os 19 manifestos internos foram contados separadamente.

## 11. Recomendações para D2 e D3

> Recomendações de inventário, não aprovação. D2 e D3 continuam
> `[OWNER_DECISION_REQUIRED]`.

### 11.1 D2 — escopo legado do v1

- O inventário **não encontrou positivo puro** de cross-entry v1 no repositório;
  uma V1-IN de cross-entry não exige remoção de fixture positiva.
- Se D2 escolher **V1-IN**, a decisão deve incluir: (a) nota de quebra para
  manifestos v1 externos; (b) casos O1 e O2 puros em Rust/Python; (c) preservação
  da rejeição alias-alias; (d) definição de precedência/texto para o caso
  `shared`, que já é rejeitado por alias-alias; (e) confirmação de que o payload
  não é lido antes do erro.
- Se D2 escolher **V1-FREEZE**, R-2 permanece residual no v1; os 21 documentos
  v1 inventariados não mudam, e o caso `shared` continua rejeitado por
  alias-alias. Não se pode declarar R-2 fechado.

### 11.2 D3 — self-alias

- A decisão deve distinguir **self explícito** de **self derivado de
  `role_evidence`**. Hoje o parser v1 trata os dois como aliases efetivos.
- Se D3 mantiver **KEEP** ou **V3-TARGET com v1 inalterado até D2**, os 5 casos
  positivos permanecem; a divergência v1–v2–v3 fica registrada.
- Se D3 aplicar rejeição de self ao v1, o inventário mostra **5 positivos**
  afetados após derivação (2 explícitos + 3 derivados); uma regra restrita a
  `aliases` explícitos afeta **2**. D5 deve fixar qual definição vale e ajustar
  as expectativas de forma explícita.
- A recomendação preliminar de D15P (V3-TARGET: v3 restritivo; v1 inalterado até
  D2) é compatível com este inventário, mas não é uma decisão desta missão.

### 11.3 D4/D5 — forma de erro e matriz

- D4: preservar a rejeição alias-alias e escolher texto estável para a nova
  colisão cross-entry; não introduzir código v3 novo. O caso `shared` precisa
  continuar com mensagem que a fixture de paridade reconheça, ou a fixture deve
  ser atualizada por decisão explícita.
- D5: incluir casos puros O1/O2, self explícito e derivado, alias-alias,
  manifestos válidos e o caso `shared`; verificar paridade Rust/Python e a
  cobertura de slot v3.

## 12. Veredito e decisão

**Veredito:** `INVENTORY_COMPLETE_WITHIN_SCOPE`.

O inventário local está completo dentro do escopo autorizado: 21 manifestos v1
persistentes/embutidos foram localizados, hasheados e classificados; os 19 casos
da fixture principal foram analisados individualmente; os dois seeds standalone
foram lidos; a cobertura Rust/Python foi mapeada; e as lacunas externas e de
execução foram declaradas. Não há evidência de divergência Rust/Python no v1
dentro dos casos existentes.

**A decisão final sobre R-2, D2 e D3 permanece reservada ao owner.** Este
documento não aprova A/B/C, não escolhe V1-IN/V1-FREEZE, não define self-alias e
não libera B3.6. R-2 continua aberto.
