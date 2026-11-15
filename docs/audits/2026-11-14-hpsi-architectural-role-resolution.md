# HPSI — Resolução arquitetural de papéis (P0-4G)

**Data:** 2026-11-14
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD na origem:** `7ec983a12d5eb307626bbe823f1768ab94b8fbd5`
**Commit de implementação/testes:** `8e41771` (`feat(ops): resolve architectural roles against a v2 manifest`)
**Natureza:** política de resolução de papel aplicada explicitamente em Rust e Python, testes, fixture reutilizada e validação real no SmolLM2 já baixado. Nenhum byte do formato físico v0.1, peso, container ou metadata foi alterado. Sem push, merge, tag, release, publicação ou deploy; P0-5 não iniciado.

---

## 1. Objetivo e escopo

A P0-4F mostrou um conflito de semântica: o importador sem calibração grava `tensor_role=unknown` em todas as entradas, e um manifesto que declara o papel verdadeiro era lido como **contradição**, descartando a entrada no Rust (`rank2=0`) e bloqueando a confirmação de orientação no Python. A saída usada naquela fase — gerar um manifesto sem papéis — era um contorno, não uma política.

Esta missão define e aplica a política que resolve `unknown` contra uma declaração externa verificável, preservando integralmente a leitura dos manifestos v1 e o formato físico.

Fora de escopo, por decisão da missão: inferência, download de modelos, alteração de pesos/containers, manifesto embutido e P0-5.

## 2. Política formal

### 2.1 Definições

| Termo | Significado |
|---|---|
| papel do container | `tensor_role` gravado na proveniência; pode ser **ausente**, `unknown`, ou um papel específico |
| papel do manifesto | conjunto `tensor_role[]` que a definição do modelo (manifesto externo) evidencia |
| papel resolvido | conjunto que o consumidor deve honrar depois da política |
| origem | de onde veio a resolução: `unresolved`, `container`, `manifest`, `agreement` |
| confiança | força da evidência: `unresolved`, `manifest_declared`, `agreement` |

`unknown` **não é curinga**: é ausência de declaração. Por isso ele nunca produz "agreement"; quando o manifesto supre o papel, a origem é `manifest` e a confiança é `manifest_declared`, estritamente mais fraca que `agreement`.

### 2.2 Estados

| Estado | Definição |
|---|---|
| `unknown` | o container declara `unknown` ou não declara papel, e nada externo resolveu |
| `confirmed` | container e manifesto apresentam papéis compatíveis, **ou** o manifesto fornece um papel válido para um campo que o container não confirmou |
| `conflict` | duas declarações explícitas e incompatíveis; nenhum lado vence e o tensor é recusado |

### 2.3 Tabela de estados e transições

| Container | Manifesto | Política | Estado | Papel resolvido | Origem | Confiança |
|---|---|---|---|---|---|---|
| `unknown` ou ausente | v2 declara `R` (um ou mais), identidade provada | v2 | `confirmed` | `{R…}` | `manifest` | `manifest_declared` |
| `unknown` ou ausente | v2 declara `R`, identidade **não** provada | v2 | `unknown` + nota | — | `container`/`unresolved` | `unresolved` |
| `unknown` ou ausente | v2 declara apenas `unknown`/nenhum papel | v2 | `unknown` | — | `container`/`unresolved` | `unresolved` |
| `R` | contém `R` (mesmo evidenciando outros, ex. embedding amarrado) | v2 | `confirmed` | conjunto do manifesto; `primary` só quando é único | `agreement` | `agreement` |
| `R` | não contém `R` | v2 | `conflict` | — (tensor descartado) | `unresolved` | `unresolved` |
| `unknown` | v1 declara `R` | v1 | `conflict` (**semântica antiga preservada**) | — | `unresolved` | `unresolved` |
| ausente | v1 declara `R` | v1 | `unknown` | — | `unresolved` | `unresolved` |
| `R` | v1 contém `R` | v1 | `confirmed` | `{R}` | `agreement` | `agreement` |
| `R` | sem manifesto | v1 (default) | `unknown` | — | `container` | `unresolved` |
| qualquer | manifesto sem papel para o tensor | v1/v2 | `unknown` | — | `container`/`unresolved` | `unresolved` |

Transições observáveis (mesmo artefato, manifesto diferente):

| De | Para | Gatilho |
|---|---|---|
| `conflict` | `confirmed` | trocar manifesto v1 por v2 com identidade provada (é o caso real do SmolLM2) |
| `confirmed` | `unknown` | remover os hashes por tensor do manifesto v2 (identidade não provada) |
| `agreement` | `conflict` | o container passar a declarar um papel que o manifesto não evidencia |
| `unknown` | `confirmed` | manifesto v2 passar a evidenciar papel para o tensor |
| qualquer | `conflict` | aparecerem duas declarações explícitas incompatíveis |

O estado é sempre do **par** (container, manifesto) e é recalculado a cada auditoria; nada é gravado no container.

### 2.4 Condição de identidade (`identity_verified`)

Um manifesto só pode **suprir** papel (estado `confirmed`, origem `manifest`) quando prova a identidade do tensor por dois sinais independentes:

1. **fingerprint estrutural** — slots `layer{index,block}`, shapes derivados de `architecture.config` e dtype do modelo, todos validados; nomes não participam da decisão;
2. **hash de payload por tensor (SHA-256)** — presente em todas as entradas.

O auditor Python vai além e **recomputa** o SHA-256 de cada payload contra a fonte, além do SHA-256 do arquivo, shape e dtype. Sem esses dois sinais, o papel permanece `unknown` e a nota diz por quê. Nome isolado nunca prova identidade.

### 2.5 O que a política não faz

- Não infere papel de nome, sufixo, rank ou shape.
- Não usa precedência silenciosa: conflito é diagnóstico, não desempate.
- Não converte papel confirmado em confirmação de layout, nem o contrário.
- Não altera a confirmação de orientação de um tensor cujo papel não foi resolvido (as duas dimensões continuam independentes).
- Não muda o comportamento de `apply_architecture_roles` no import (a rota de importação continua explícita e inalterada).

## 3. Implementação

### 3.1 Rust (`hpsi-ops`)

Novos tipos públicos em `crates/hpsi-ops/src/orientation.rs`:

| Tipo | Papel |
|---|---|
| `RoleResolutionPolicy` | `V1`/`V2`; versionada pelo manifesto, nunca pelo container |
| `RoleState` | `Unknown`/`Confirmed`/`Conflict` |
| `RoleResolutionOrigin` | `Unresolved`/`Container`/`Manifest`/`Agreement` |
| `RoleConfidence` | `Unresolved`/`ManifestDeclared`/`Agreement` |
| `RoleResolution` | estado, conjunto resolvido, papel primário, origem, confiança, nota |
| `RoleConflict` | tensor, papel do container, papéis do manifesto, diagnóstico renderizado |
| `ManifestIdentity` | `structural_fingerprint`, `payload_sha256`, `verified()` |

- `resolve_role` implementa a tabela da §2.3; é chamada por `audit_entry`, que passa a receber `&mut Vec<RoleConflict>`.
- `ArchitectureFacts` ganhou `role_policy` e `identity`; o caminho v1 fixa `V1`/`None`, e `manifest_v2::facts_from_object` marca `V2` e calcula a identidade (fingerprint sempre validado; `payload_sha256` só quando todas as entradas declaram hash).
- `TensorOrientationFacts` ganhou `role_resolution` e os acessores `effective_roles()`, `resolved_role()`, `is_projection()` (que agora considera o conjunto resolvido).
- `OrientationAudit` ganhou `roles_resolved_from_manifest`, `role_conflicts`, `role_policy` e `count_role_state`.
- `resolve_vq_layout` usa o conjunto **resolvido**: um papel indexado suprido pelo manifesto fecha o caminho matvec mesmo com `--allow-unverified`; embedding amarrado (tabela **e** projeção) mantém o caminho de projeção, como antes.
- `audit_entry` mantém o diagnóstico v1 **byte a byte** (`declared role X but the model definition evidences only [Y], refusing to treat the container as valid`).

### 3.2 Python (`tools/audit_hpsi_container.py`)

- `resolve_role(container_role, manifest_roles, manifest_version, identity_verified)` — mesma tabela, implementada independentemente (sem chamar Rust).
- `role_assurance()` — dimensão centrada no container (`role_confirmed` só em agreement), espelhando `RoleAssurance` do Rust; `classify_role()` reporta o estado combinado, incluindo o novo `role_confirmed_by_manifest`.
- `classify_orientation()` aceita a resolução e só encurta o veredito quando o papel **não** foi estabelecido (o `role_unknown` deixa de esconder um layout confirmável).
- `ArchitectureOracle.identity_verified()` e `verified_payloads`: o hash declarado é uma alegação até `verify_source` recomputá-lo do arquivo e de cada payload.
- `audit()` emite por tensor `role_state`, `role_resolution_origin`, `role_resolution_confidence`, `resolved_role(s)`, `role_assurance`, nota; conflitos geram achado `role_conflict` além do `role_disagrees_with_architecture` já existente. O resumo ganhou `role_policy`, `identity_verified`, `role_states`, `role_origins`, `role_assurance`, `roles_resolved_from_manifest`, `role_conflicts`.
- O manifesto v1 **não** é lido sob a política nova (`policy_applies` só para v2), então rótulos e achados v1 permanecem os de antes.

### 3.3 CLI

`inspect`/`verify` imprimem, por tensor, `role_state`, `role_origin`, `role_confidence`, `resolved_role`, `resolved_roles` (quando >1) e `role_note`; e uma linha própria `role resolution summary: policy=… unknown=… confirmed=… conflict=… resolved_from_manifest=… agreements=… container_only=…`. A linha `orientation summary:` existente mantém o formato, para não quebrar consumidores que a analisam.

## 4. Testes

### 4.1 Rust — 9 novos casos (`crates/hpsi-ops/tests/role_resolution.rs`, 581 linhas)

O harness usa metadados de proveniência escritos à mão (não saída do importador) e um manifesto Llama v2 completo porém pequeno (1 camada, `hidden=16`, 11 entradas), cujo fingerprint não depende de nomes — o que também prova que nome não é identidade.

| Caso | Cobre |
|---|---|
| `a_v2_manifest_supplies_the_role_of_a_container_that_never_established_it` | `unknown` no container + papel no manifesto v2; distinção container/manifesto/resolvido, origem e confiança |
| `a_v2_manifest_supplied_indexed_role_keeps_the_tensor_out_of_matvec` | papel indexado suprido fecha `resolve_vq_layout` mesmo com aceitação explícita |
| `agreement_is_reported_apart_from_a_manifest_substitution` | papéis iguais nos dois lados → `agreement`, `role_assurance=Confirmed` |
| `two_explicit_incompatible_declarations_are_a_conflict_not_a_precedence` | conflito explícito: diagnóstico com os dois lados e a política, tensor sem status, `verify` falharia |
| `a_v1_manifest_keeps_the_original_reading_of_unknown` | regressão v1: `unknown` explícito + manifesto ≠ ⇒ conflito com a mensagem antiga |
| `unknown_on_both_sides_stays_unknown` | `unknown` nos dois lados permanece `unknown` |
| `a_manifest_without_payload_hashes_cannot_supply_a_role` | identidade não provada ⇒ nenhum papel suprido, com nota |
| `a_container_without_a_manifest_reads_exactly_as_before` | regressão sem manifesto (estados, origens, gate `--allow-unverified`) |
| `a_missing_or_duplicated_tensor_is_a_finding_not_a_guess` | tensor ausente e entrada duplicada |

### 4.2 Python — 21 novos casos (`tests/test_audit_hpsi_container.py`)

Cobrem: tabela completa de `resolve_role` (14 combinações container × manifesto v1/v2 × identidade), `unknown` não-curinga, identidade não provada, conflito explícito, leitura v1 preservada, efeito da resolução no veredito de orientação/papel, identidade v2 provada por payload (e invalidada por hash trocado), manifesto sem hashes, e regressões existentes (hash de arquivo/payload, shape/dtype, duplicatas, política de desconhecidos), que continuam passando.

### 4.3 Resultados

| Suíte | Comando | Resultado |
|---|---|---|
| Rust (fmt) | `cargo fmt --all -- --check` | exit 0 |
| Rust (clippy) | `cargo clippy --workspace --all-targets -- -D warnings` | exit 0 |
| Rust (testes) | `cargo test --workspace --all-targets --no-fail-fast` | **313 passed, 0 failed** (21 binários), exit 0 |
| Python (pytest) | `python -m pytest tests -q` | **242 passed**, exit 0 |
| Python (unittest) | `python -m unittest discover -s tests` | **109 passed**, exit 0 |
| Python (unittest, descoberta padrão) | `python -m unittest discover` | 0 testes, exit 5 — **pré-existente**: `tests/` não é pacote e os casos pytest não são `TestCase` |
| Python (bytecode) | `python -m compileall -q tools tests` | exit 0 |

Baseline P0-4F: 304 testes Rust e 221 Python. Delta: +9 e +21, nenhuma falha nova.

## 5. Validação real no SmolLM2

Snapshot já presente (`%LOCALAPPDATA%\Temp\hpsi-p04d-smollm2`); nenhum download, nenhuma inferência.

| Entrada | SHA-256 (antes = depois) |
|---|---|
| `model.safetensors` | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| `smollm2-135m-instruct.hpsi` | `51b5c339d5043bccc603cd5e9b237272725df6142514b642a4986ad312f60cb8` |
| `tests/fixtures/smollm2-135m-instruct.manifest.v2.json` | `22f6132af21934c11bb9a51393a236d61a990e0dda06b55e8a51531a9876eb91` |

### 5.1 Comandos e exit codes

| # | Comando | Exit | Tempo |
|---|---|---|---|
| 1 | `python tools/audit_hpsi_container.py --source <model.safetensors> --hpsi <container> --architecture tests/fixtures/smollm2-135m-instruct.manifest.v2.json --out …` | 0 | 32 s |
| 2 | `target/debug/hpsi.exe inspect <container> --architecture <manifesto v2>` | 0 | 220 ms |
| 3 | `target/debug/hpsi.exe verify <container> --architecture <manifesto v2>` | 0 | 2,6 s |
| 4 | `target/debug/hpsi.exe verify <container>` (sem manifesto) | 0 | — |
| 5 | `target/debug/hpsi.exe inspect <container> --architecture <manifesto v1 derivado>` | 0 | — |
| 6 | `target/debug/hpsi.exe inspect <container> --architecture <manifesto sem papéis da P0-4F>` | 0 | — |

### 5.2 Resultado com o manifesto v2 completo

| Medida | Rust | Python |
|---|---|---|
| rank-2 auditados | 211 | 211 |
| orientação confirmada | 211 | 211 |
| `declared_not_verified` / `square_not_verifiable` | 0 / 0 | 0 / 0 |
| papéis `unknown` (container) | 211 | 211 |
| papéis resolvidos pelo manifesto | 211 | 211 |
| acordos | 0 | 0 |
| conflitos | 0 | 0 |
| achados | 0 | 0 |
| papel resolvido | 210 `linear_projection` + 1 `embedding_table` | idem |
| estados | `confirmed=211` | `confirmed=211` |

Por tensor (Python): 60 matrizes quadradas (`q_proj`/`o_proj`) e 151 retangulares, todas `architecture_confirmed`; 211/211 com `shape_matches_oracle=True` e `quantization_distortion_basis=architecture_oracle`. Papéis: `origin=manifest`, `confidence=manifest_declared`, `role_assurance=role_declared_not_confirmed` em 211 (o container nunca declarou papel algum; a confirmação é externa). As 61 normas (rank-1) permanecem `unknown`, `not_a_matrix`, sem papel no manifesto.

Integridade: **1947** registros CRC32C verificados, `integrity_failures=[]`, **61/61 tensores RAW byte-idênticos**, 272 tensores de origem contabilizados. Distorção (registro, não critério): pooled `0,8073852279595319`, média por tensor `0,8000993834496973` contra o oráculo lógico e `1,1657960104979712` contra a transposta — exatamente os valores da P0-4F, o que mostra que a política não tocou um byte do que é decodificado.

### 5.3 Paridade Rust/Python

Comparação campo a campo nos 211 rank-2 (12 campos: orientação, assurance, papel do container, papéis do manifesto, role_assurance, role_state, role_origin, role_confidence, resolved_role, logical_shape, square, physical_layout): **2532 comparações, 0 divergências**. Somente o token de assurance difere por nome histórico (`architecturally_confirmed` no Rust vs `architecture_confirmed` no Python) e é mapeado na comparação.

### 5.4 Compatibilidade real com leitores v1

Manifesto v1 derivado do fixture (211 entradas com papel, sem as 61 normas, que o v1 não aceita sem papel nem orientação), SHA-256 `d924ce97e508d1161f357dd93d92b60df4bbb854386f366b6fcc8ba83c1b97c7`:

| Implementação | Resultado |
|---|---|
| Rust `inspect` | `rank2=0`, 211 achados, `role resolution summary: policy=v1 conflict=211`; mensagem `declared role unknown but the model definition evidences only [linear_projection], refusing to treat the container as valid` |
| Python `audit` | `orientation_statuses={role_unknown: 211}`, `role_statuses={role_contradiction: 211}`, `role_states={conflict: 211}`, 211 achados `role_conflict` + 211 `role_disagrees_with_architecture` |

Isto reproduz **exatamente** o comportamento da P0-4F com manifesto v1 (rank2=0, 211 achados), agora com diagnóstico estruturado. Nenhum leitor v1 foi alterado e o formato físico continua intocado.

Manifesto sem papéis da P0-4F (`manifest-rolefree.json`): `confirmed=211`, `role_states unknown=210 confirmed=1` (o embedding mantém o papel), 0 achados — o resultado que antes exigia remover os papéis agora é obtido com o manifesto completo.

## 6. Diferenças Rust/Python

| Aspecto | Rust | Python |
|---|---|---|
| Verificação de identidade | fingerprint + presença de hash por tensor (o CLI não recebe a fonte) | idem + SHA-256 recomputado do arquivo e de cada payload |
| População dos resumos de papel | apenas rank-2 (211 no SmolLM2) | todas as entradas de proveniência (272; 61 rank-1 como `not_a_matrix`) |
| Rótulo de assurance confirmada | `architecturally_confirmed` | `architecture_confirmed` |
| Nome do estado de papel suprido | `role_confirmed_by_manifest` (equivalente em `role_status` do Python); Rust separa `role_assurance` (container) de `role_state/origin` | `classify_role` combina estado+origem; `role_assurance` reproduz a dimensão do container |
| Manifesto v2 malformado | falha no parse (todas as validações de schema/fingerprint) | falha no parse e, adicionalmente, na verificação da fonte |
| Destino de um conflito | entrada em `invalid` (faz `verify` falhar), tensor sem status | status `role_conflict` + achados `role_conflict` e `role_disagrees_with_architecture` |

Nenhuma dessas diferenças altera o veredito por tensor no caso real (0 divergências em 2532 comparações); todas são de vocabulário, população ou profundidade de verificação, e estão refletidas nos relatórios JSON.

## 7. Limitações restantes

1. **Hash de payload no Rust**: o CLI não recebe a fonte, então valida formato/estrutura e a *presença* do hash; a recomputação por conteúdo só existe no auditor Python. Continua sendo uma limitação arquitetural, agora explicitada como condição de identidade.
2. **Fingerprint**: só Llama `tie_word_embeddings=true` sem bias. Untied, bias, MoE e outras famílias exigem fingerprint próprio; até lá, manifestos dessas famílias não são aceitos (falha fechada).
3. **`other` vs `unknown`**: `unknown` resolvido pelo manifesto entra no caminho de projeção quando o papel resolvido é de projeção; `other` continua fechando o caminho. Papéis futuros (`norm`, `bias`) vivem em `parameter_class`, não em `tensor_role`.
4. **Import**: `apply_architecture_roles` continua sendo a rota de importação explícita; esta missão não a alterou nem a unificou com a política de auditoria.
5. **Fuzzing** do parser v2 e da política: não adicionado (mantém a lacuna D5 da P0-4F).
6. **Tolerâncias numéricas**: nenhum limiar de qualidade foi aprovado; a distorção continua registro.
7. **Gerador do manifesto**: continua não versionado (lacuna D4 da P0-4F); a fixture é o artefato versionado.
8. **`manifest.model.files`**: o manifesto v1 derivado é um artefato de teste local desta missão (`.tmp-phase4/phaseRole/`), não versionado.

## 8. Regressão e estado final

| Gate | Resultado |
|---|---|
| `cargo fmt --all -- --check` | 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | 0 |
| `cargo test --workspace --all-targets --no-fail-fast` | 313 passed / 0 failed |
| `python -m pytest tests -q` | 242 passed |
| `python -m unittest discover -s tests` | 109 passed |
| `python -m compileall -q tools tests` | 0 |
| Falhas novas | nenhuma |
| Falhas pré-existentes | `python -m unittest discover` sem `-s tests` descobre 0 testes (exit 5), condição anterior a esta missão |
| Bloqueios | nenhum gate bloqueado nesta missão |

### Git

- HEAD inicial: `7ec983a12d5eb307626bbe823f1768ab94b8fbd5` (branch `feat/hpsi-v0.2-p0-4-smollm2-t0`), árvore limpa em arquivos rastreados, **41 itens não rastreados** preservados.
- Commit 1 (implementação + testes): `8e41771` — 7 arquivos (`+1574 / −56`), staging conferido arquivo a arquivo; `git add -A` não foi usado.
- Commit 2 (este relatório): somente o arquivo deste documento.
- Sem `git reset`, `git clean`, push, merge, tag, release, deploy ou alteração de pesos/containers.
- Os 41 itens não rastreados continuam não rastreados; nenhum arquivo existente foi apagado, substituído ou reorganizado.

## 9. Veredito

**PASS**, com as limitações da §7 explicitamente registradas.

Todos os requisitos da missão foram executados e comprovados com resultados reproduzíveis: a política formal existe e está aplicada nas duas implementações; a distinção entre papel declarado, papel do manifesto, papel resolvido, origem e confiança é observável por tensor; `unknown` não é curinga; manifesto sem identidade provada não confirma papel; conflitos explícitos geram diagnóstico e recusa; v1 permanece idêntico (comprovado em dados reais); o formato físico e os bytes dos tensores não mudaram; e a paridade Rust/Python no SmolLM2 é total (211/211 orientações confirmadas, 211/211 papéis resolvidos, 0 conflitos, 0 achados, 0 divergências em 2532 comparações).

Nenhuma homologação de produção é declarada: as limitações da §7 (fingerprint restrito a Llama tied/sem bias, hash de payload não verificado no CLI Rust, fuzzing ausente, gerador não versionado) continuam abertas.
