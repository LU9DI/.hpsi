# D-15AB — Reconciliação local D6-B dos 21 manifests v1

- **Data:** 2026-12-04 (America/Sao_Paulo)
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `D6B_LOCAL_RECONCILIATION_COMPLETE`
- **Natureza:** segunda reconciliação local, somente leitura, dos 21 manifests v1 inventariados no D-15Q.
- **Execução D6-B:** autorizada nesta etapa e concluída somente em leitura.
- **Implementação:** `NOT_AUTHORIZED`
- **R-2:** `OPEN`
- **R-2a:** `OPEN` — alternativa A aprovada, risco residual preservado
- **R-2b:** `OPEN`
- **R-2c:** `OPEN`
- **B3.6:** `BLOCKED`
- **Cobertura externa:** não afirmada

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

**Veredito:** `D6B_LOCAL_RECONCILIATION_COMPLETE`.

---

## 1. Objetivo, escopo e limite

Este documento executa a segunda reconciliação local D6-B, somente leitura, dos **21 manifests v1** já inventariados no D-15Q. Ele não implementa, não corrige, não normaliza, não converte e não cria manifesto no repositório.

A execução foi autorizada pelo pedido D-15AB. O D-15AA havia registrado D6-B com `EXECUTION_AUTHORIZATION = NOT_AUTHORIZED`; essa ata não é reaberta nem reinterpretada. A autorização desta etapa vale somente para leitura, execução dos parsers existentes e registro documental.

### 1.1 Universo exato

| Origem | Manifestos | Forma |
|---|---:|---|
| `tests/fixtures/identity_alias_cases.json` | 19 | objetos `manifest` embutidos, um por caso |
| `fuzz/regressions/manifests/seed_v1_legacy.json` | 1 | arquivo standalone |
| `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | 1 | arquivo standalone |
| **Total** | **21** | **19 embutidos + 2 standalone** |

Todos têm `format = hpsi-architecture-manifest` e `version = 1`. Nenhum manifesto v2, v3, externo ou de outro corpus foi contado; as 19 materializações descritas em §2.4 são representações dos objetos embutidos, não inputs adicionais.

### 1.2 O que esta etapa não é

- Não é implementação, correção, migração ou conversão de manifesto.
- Não é decisão sobre D1–D7, R-2, R-2a, R-2b, R-2c ou B3.6.
- Não é cobertura de manifests externos, de produção, de outros repositórios ou de fontes de rede.
- Não é auditoria independente e não substitui revisão adversarial.
- Não é autorização para iniciar B3.6, alterar parsers, alterar fixtures ou executar testes de implementação.

Nenhum acesso a rede, serviço externo, repositório remoto ou fonte externa foi realizado. Nenhuma dependência foi instalada. Nenhum manifesto foi alterado para passar.

---

## 2. Gate, integridade e baseline

### 2.1 Estado do repositório

| Item | Inicial (antes da escrita) | Final (após a escrita) |
|---|---:|---:|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Entradas untracked | 94 | 95 |
| Entradas staged | 0 | 0 |
| Arquivos tracked modificados | 0 | 0 |
| Stash | 0 | 0 |
| Relatório D-15AB | ausente | presente |

O único caminho novo é este relatório. `docs/.hpsi` não foi usado como worktree. O baseline inicial de 94 entradas coincide com o gate desta etapa; o valor final de 95 inclui este documento.

### 2.2 Documentos de referência preservados

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15Q inventário v1 | 28002 | 427 | `19FE7A0B96E96F7413E70AECE09FB990C67064CCC5FDFFFBB1D8F74917AC96A2` |
| D-15AA ata de decisões | 19082 | 438 | `99EC9F605F0A8FB1B26073B182460C9AD39249DD33C115E85125994785BA4CE1` |
| D-15Z dossiê | 48618 | 805 | `F70DE3D5FE29AD4FB3B8E6073946AAE8F07787C4821DF164E00E4604AB154E8C` |
| D-15Z matriz | 28760 | 450 | `05177A4F12A1A6637BA1F3966C0988CAC855E39115A73D753167293A185FD7AE` |
| D-15Z matriz revisão-01 | 8561 | 164 | `D14323A14286652FB894B1F9B6C6E31301AABE8B144ECEAA5A842B8719BD6958` |

Os bytes, linhas e hashes acima foram medidos nesta etapa e coincidem com os valores registrados pelos documentos predecessores. Nenhum deles foi reescrito.

### 2.3 Inputs hasheados

| Arquivo | Bytes | Manifestos | SHA-256 |
|---|---:|---:|---|
| `tests/fixtures/identity_alias_cases.json` | 15571 | 19 embutidos | `2ABE3823E73F36F097A367259604209C12AD3849AC3FF44CB04A6324EE05E727` |
| `fuzz/regressions/manifests/seed_v1_legacy.json` | 432 | 1 standalone | `A9C6858D2765000B438A785EE6023412EAB4C8A2B57BD247F477FB469029796A` |
| `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | 147 | 1 standalone | `E004B3382597D41127E1B74AAF2AC373576F2DBAF20641E2EADFCE92C6EC3953` |

O hash inicial e o hash final dos três inputs são iguais. Os dois seeds standalone coincidem com o D-15Q. A fixture principal coincide com o D-15Q e com o SHA-256 `2ABE3823...E727`.

### 2.4 Materialização dos 19 embutidos

Para executar os parsers por arquivo, cada objeto `manifest` embutido foi materializado fora do repositório em UTF-8, com `JSON.stringify(manifest, null, 2)` e um LF final. Para os 19 embutidos, o hash da linha correspondente na tabela §3.1 é o SHA-256 desses bytes materializados; não é o hash de um arquivo tracked. Para os dois standalone, o hash é o do arquivo original. A âncora do arquivo-fonte é o hash da fixture na tabela §2.3.

Os dois standalone foram lidos dos caminhos originais, sem cópia. Nenhum byte de fixture foi alterado. Os artefatos temporários ficaram em `C:/Users/lucas/AppData/Local/Temp/hpsi-d15ab-cVm207` e não são necessários para a leitura deste relatório.

---

## 3. Inventário e classificação dos 21 manifests

### 3.1 Caminho, tamanho, hash, versão e aliases

| # | Caminho / caso | Bytes | SHA-256 | v | Aliases declarados | Aliases derivados |
|---:|---|---:|---|---:|---|---|
| 1 | `tests/fixtures/identity_alias_cases.json#tied_both_roles_with_pairing` | 864 | `3B4DBFD9E33E6AC70406A5001EB06028B9EE8EB98C45CCE6780A5B73FA0E4794` | 1 | lm_head.weight; transformer.wte.weight | — |
| 2 | `tests/fixtures/identity_alias_cases.json#positional_table_without_orientation` | 484 | `94D682B98FDA47AD8471829FF174A680870D4159C7AA901832A60084E69B3D0C` | 1 | — | transformer.wpe.weight |
| 3 | `tests/fixtures/identity_alias_cases.json#untied_equal_values_stay_two_entries` | 999 | `1315742446ED137343565156729C25789D2CF550A210EC26C2E67B55F8EB99AC` | 1 | e1: transformer.wte.weight; e2: lm_head.weight | — |
| 4 | `tests/fixtures/identity_alias_cases.json#conv1d_pairing` | 565 | `9A304D659A813C32F39A969C9D2B7D99314E4B1DFEF9D017AEC46548E68A77A7` | 1 | — | transformer.h.0.attn.c_attn.weight |
| 5 | `tests/fixtures/identity_alias_cases.json#pairing_fills_in_missing_aliases` | 484 | `266A8E95101841EE8E6FEC5D5D5CF82BF960362BE65338614373B30BFA88DFDC` | 1 | — | transformer.wte.weight |
| 6 | `tests/fixtures/identity_alias_cases.json#legacy_entry_without_new_keys` | 273 | `F1FA422F51EAD168257F246AB665F4B3D699D93294368A7FF7782DBC5A70D042` | 1 | — | — |
| 7 | `tests/fixtures/identity_alias_cases.json#role_missing_from_tensor_role` | 727 | `DE4D45D88A06DD7A6D17603A2CDCD18911DF73E80CB95024B51B839BC2D72F90` | 1 | — | lm_head.weight; transformer.wte.weight |
| 8 | `tests/fixtures/identity_alias_cases.json#declared_role_without_evidence` | 563 | `713BF0069B03A8E0477BEA2FF7E0D6C940B8E01151A1044A18D710D3EBC1F00B` | 1 | — | lm_head.weight |
| 9 | `tests/fixtures/identity_alias_cases.json#evidence_alias_not_declared` | 529 | `3BA7CADEED058DF42BB2A360AEA72BD7FFC09F9780F086C771F7EDC4689DC49B` | 1 | transformer.wte.weight | — |
| 10 | `tests/fixtures/identity_alias_cases.json#duplicate_evidence_alias` | 698 | `9DA2860436523E9AC9AD08D40CACD7D7E8064DBBD483E6677F903B9D6DAC3499` | 1 | — | transformer.wte.weight ×2 |
| 11 | `tests/fixtures/identity_alias_cases.json#shared_alias_across_identities` | 972 | `E2570A3D4280400A8B891BABEABD6872347F93B6F770C145552074C7BBE7780A` | 1 | e1: transformer.wte.weight; lm_head.weight | e2: lm_head.weight |
| 12 | `tests/fixtures/identity_alias_cases.json#embedding_without_index_axis` | 457 | `FBC2B36163977148C1D5DE6D52C69237CAFE2102CCFD73C0AFDB009B50FC76FB` | 1 | — | transformer.wte.weight |
| 13 | `tests/fixtures/identity_alias_cases.json#evidence_axis_disagrees_with_entry` | 484 | `FFB0FFE3711A78C0EB6E92764314E86A734D3E677E1F406CBEAA7B0B8F7E44ED` | 1 | — | transformer.wte.weight |
| 14 | `tests/fixtures/identity_alias_cases.json#linear_role_with_conv1d_layout` | 496 | `03D7B1B7E57EB55D43E3FD9DE791FB8471C8ECF090CD9644B9648747C68E7D40` | 1 | — | proj.weight |
| 15 | `tests/fixtures/identity_alias_cases.json#projection_row_claims_an_axis` | 523 | `AE9639FE8FA9ECD5F9052140DFB72081570CF66E0AF7F1BB62C6141AFBE41434` | 1 | — | proj.weight |
| 16 | `tests/fixtures/identity_alias_cases.json#blank_alias_in_evidence` | 487 | `40BAB8822496546FCFE7263BAEF955491292CA57CB5E8A628F116889EB8B91C1` | 1 | — | — |
| 17 | `tests/fixtures/identity_alias_cases.json#evidence_row_without_a_role` | 401 | `A798793AD5D453284962D575A02468CB7659AF2AF26DE80BAABA82A8CBC21497` | 1 | — | proj.weight |
| 18 | `tests/fixtures/identity_alias_cases.json#unknown_role_token_in_evidence` | 239 | `B2F9F973BCE4580AA27281DD0E8E64AB6750BFAF87012007696B16C2E563581B` | 1 | — | — |
| 19 | `tests/fixtures/identity_alias_cases.json#axis_one_table_pairing` | 484 | `89787F4A442C9E170D8A1F4330DE4F284493CD2317E7FD6DD05C2F05448414BC` | 1 | — | transformer.wte.weight |
| 20 | `fuzz/regressions/manifests/seed_v1_legacy.json` | 432 | `A9C6858D2765000B438A785EE6023412EAB4C8A2B57BD247F477FB469029796A` | 1 | — | — |
| 21 | `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | 147 | `E004B3382597D41127E1B74AAF2AC373576F2DBAF20641E2EADFCE92C6EC3953` | 1 | — | — |

Notas: `e1`/`e2` distinguem entradas quando há mais de uma. `×2` marca aliases repetidos em `role_evidence`. `—` significa ausência. O hash dos 19 embutidos é o do artefato materializado descrito em §2.4.

### 3.2 Matriz de classes por manifesto

| # | Caso | DECL_AA | EFF_AA | CROSS | INTRA | SELF | DUP_NAME | R | Observação |
|---:|---|---:|---:|---:|---|---:|---:|---|---|
| 1 | `tied_both_roles_with_pairing` | — | — | — | — | S-E | — | A | A; self explícito |
| 2 | `positional_table_without_orientation` | — | — | — | — | S-D | — | A | A; self derivado |
| 3 | `untied_equal_values_stay_two_entries` | — | — | — | — | S-E (2) | — | A | A; dois self explícitos |
| 4 | `conv1d_pairing` | — | — | — | — | S-D | — | A | A; self derivado |
| 5 | `pairing_fills_in_missing_aliases` | — | — | — | — | S-D | — | A | A; aliases ausentes |
| 6 | `legacy_entry_without_new_keys` | — | — | — | — | — | — | A | A; sem aliases |
| 7 | `role_missing_from_tensor_role` | — | — | — | — | S-D* | — | R | R; self derivado não alcançado |
| 8 | `declared_role_without_evidence` | — | — | — | — | — | — | R | R; sem self |
| 9 | `evidence_alias_not_declared` | — | — | — | — | S-E | — | R | R; self explícito |
| 10 | `duplicate_evidence_alias` | — | — | — | 1 (role_evidence) | S-D* | — | R | R; INTRA em role_evidence |
| 11 | `shared_alias_across_identities` | — | 1 | 1 | — | S-E + S-D | — | R | R; AA efetivo + cross literal |
| 12 | `embedding_without_index_axis` | — | — | — | — | S-D* | — | R | R; self derivado não alcançado |
| 13 | `evidence_axis_disagrees_with_entry` | — | — | — | — | S-D* | — | R | R; self derivado não alcançado |
| 14 | `linear_role_with_conv1d_layout` | — | — | — | — | S-D* | — | R | R; self derivado não alcançado |
| 15 | `projection_row_claims_an_axis` | — | — | — | — | S-D* | — | R | R; self derivado não alcançado |
| 16 | `blank_alias_in_evidence` | — | — | — | — | — | — | R | R; alias em branco |
| 17 | `evidence_row_without_a_role` | — | — | — | — | S-D* | — | R | R; self derivado não alcançado |
| 18 | `unknown_role_token_in_evidence` | — | — | — | — | — | — | R | R; tensor_role inválido |
| 19 | `axis_one_table_pairing` | — | — | — | — | S-D* | — | R | R; self derivado não alcançado |
| 20 | `seed_v1_legacy` | — | — | — | — | — | — | A | A; sem aliases |
| 21 | `seed_manifest_valid` | — | — | — | — | — | — | A | A; sem aliases |

Legenda: `A` = aceito pelo parser; `R` = rejeitado. `DECL_AA` = `DECLARED_ALIAS_ALIAS`; `EFF_AA` = `EFFECTIVE_ALIAS_ALIAS`; `CROSS` = `CROSS_LITERAL`; `INTRA` = `INTRA_ALIAS`; `DUP_NAME` = nomes canônicos repetidos. `S-E` = self-alias explícito; `S-D` = self-alias derivável; `S-D*` = candidato derivado que não é alcançado porque uma regra anterior rejeita o documento. Categorias não são mutuamente exclusivas.

---

## 4. Classificação de aliases e colisões

### 4.1 Regras aplicadas

- `DECLARED_ALIAS_ALIAS`: dois aliases **explícitos** de entradas distintas colidem.
- `EFFECTIVE_ALIAS_ALIAS`: dois aliases **efetivos** de entradas distintas colidem. O alias efetivo é o `aliases` explícito quando presente; se `aliases` está ausente ou vazio, é o conjunto ordenado e deduplicado dos aliases de `role_evidence`.
- `CROSS_LITERAL`: um alias efetivo de uma entrada é igual ao `name` canônico de outra entrada.
- `INTRA_ALIAS`: o mesmo alias aparece mais de uma vez dentro da mesma entrada, seja em `aliases`, seja em `role_evidence`.
- `SELF_ALIAS_EXPLICIT` / `SELF_ALIAS_DERIVED`: um alias explícito ou derivado é igual ao `name` da própria entrada.
- `DUPLICATE_NAME`: dois `name` canônicos são iguais.

O v1 aceita self-alias, rejeita alias-alias e nome canônico repetido, e deduplica aliases intra-entrada. O v2 descarta self-alias e não deriva aliases; o v3 rejeita self e alias intra-entrada com `v3.schema.duplicate_alias`. Essa assimetria é a decisão `INTRA-3` do D-15AA e **não** foi alterada aqui.

Referências de código consultadas: `crates/hpsi-ops/src/orientation.rs:998-1020` (leitura e deduplicação de `aliases`), `:1096-1102` (derivação v1 a partir de `role_evidence`) e `:1169-1186` (nome canônico e alias duplicados); `tools/audit_hpsi_container.py:685-707` (oráculo Python independente).

### 4.2 Contagens

- **`DECLARED_ALIAS_ALIAS` = 0 casos.** Nenhum par de entradas declara explicitamente o mesmo alias. O caso `shared_alias_across_identities` tem um lado explícito e o outro derivado.
- **`EFFECTIVE_ALIAS_ALIAS` = 1 caso / 2 pares direcionais.** O caso é `shared_alias_across_identities`; o alias `lm_head.weight` é efetivo nas duas entradas.
- **`CROSS_LITERAL` = 1 caso / 1 par.** O mesmo `shared_alias_across_identities`: o alias `lm_head.weight` da entrada 1 é o `name` da entrada 2.
- **`INTRA_ALIAS` = 1 caso.** `duplicate_evidence_alias` repete `transformer.wte.weight` em `role_evidence`; não há duplicata no array `aliases` explícito em nenhum dos 21.
- **Self-alias = 15/19 embutidos (15/21 no total).** Quatro casos têm self explícito (`tied`, `untied`, `evidence_alias_not_declared`, `shared`) e doze têm candidato derivado, com sobreposição em `shared`. Cinco casos aceitos provam tolerância: dois explícitos (`tied`, `untied`) e três derivados (`positional`, `conv1d`, `pairing`). Os outros dez casos com self são rejeitados por outra regra.
- **`DUPLICATE_NAME` = 0.** Nenhum `name` canônico se repete.

### 4.3 O caso `shared_alias_across_identities`

O documento declara, nesta ordem:

1. `transformer.wte.weight`, com `aliases: [transformer.wte.weight, lm_head.weight]` e `role_evidence` para os dois nomes.
2. `lm_head.weight`, sem `aliases`, mas com `role_evidence` cujo alias é `lm_head.weight`.

O parser v1 deriva `lm_head.weight` para a segunda entrada e, ao checar duplicidade, encontra o alias já reivindicado pela primeira. A rejeição é `alias "lm_head.weight" is declared twice`. A ocorrência literal é cross-entry, mas a colisão reconhecida é **alias-alias efetivo**, não um cross literal puro. Isso confirma o D-15Q e não cria evidência de aceitação de O1/O2 puro.

### 4.4 O caso `duplicate_evidence_alias`

`transformer.wte.weight` aparece duas vezes em `role_evidence`. O v1 rejeita antes de derivar e deduplicar, com `appears twice in role_evidence`. Isso é `INTRA_ALIAS` de evidência, não alias-alias entre entradas. O caso não exercita a deduplicação de `aliases` explícitos.

### 4.5 O caso `evidence_alias_not_declared`

A entrada declara `aliases: [transformer.wte.weight]`, mas a evidência usa `lm_head.weight`, que não está entre os aliases declarados. O self explícito existe, porém a rejeição ocorre antes de qualquer teste de colisão. O caso não é evidência de cross literal.

### 4.6 Casos com self derivado não alcançado

`role_missing_from_tensor_role`, `embedding_without_index_axis`, `evidence_axis_disagrees_with_entry`, `linear_role_with_conv1d_layout`, `projection_row_claims_an_axis`, `evidence_row_without_a_role` e `axis_one_table_pairing` contêm candidato `S-D*`, mas a validação falha antes da derivação ou da checagem de duplicidade. Eles são classificados como candidatos, não como prova de aceitação ou rejeição de self.

---

## 5. Execução Rust/Python

### 5.1 Suítes existentes

| Verificação | Comando | Resultado | Exit |
|---|---|---|---:|
| Rust identity/fuzz | `cargo test --offline -p hpsi-ops --test identity_alias_parity --test manifest_fuzz_regressions -- --test-threads=1` | 5 testes de identidade + 22 de regressão: todos `ok` | 0 |
| Python identity | `.venv-capture\Scripts\python.exe tests/test_identity_alias_parity.py -v` | 8 testes: `OK` | 0 |
| Python corpus | `Python314\Scripts\pytest.exe -q tests/test_manifest_corpus_parity.py` | 18 testes: `18 passed` | 0 |
| Tentativa inicial no venv | `.venv-capture\Scripts\python.exe -m pytest ...` | `No module named pytest` | 1 |

A tentativa inicial no venv não foi corrigida por instalação. O `pytest` já existente em `C:\Users\lucas\AppData\Local\Programs\Python\Python314\Scripts\pytest.exe` foi usado somente para o corpus. Nenhum código, teste ou fixture foi alterado.

### 5.2 Execução por arquivo

Para o Rust, cada manifesto foi passado ao CLI existente:

~~~text
hpsi inspect tests/fixtures/manifest_v3/container/containers/legacy.hpsi --architecture <manifest>
~~~

O parser carrega a arquitetura antes do container. O container `legacy.hpsi` é apenas um destino válido para os casos aceitos retornarem `0`; ele não é um dos 21 manifests, não foi alterado e o `inspect` registrou `payload_bytes_read_during_inspect: 0`.

Para o Python, cada objeto foi passado a `ArchitectureOracle.load_document` (embutidos) ou `ArchitectureOracle.load` (standalone), sem compartilhar código com o Rust.

| # | Caso | Rust (exit / resultado) | Python | Acordo | Resultado |
|---:|---|---|---|---|---|
| 1 | `tied_both_roles_with_pairing` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |
| 2 | `positional_table_without_orientation` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |
| 3 | `untied_equal_values_stay_two_entries` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |
| 4 | `conv1d_pairing` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |
| 5 | `pairing_fills_in_missing_aliases` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |
| 6 | `legacy_entry_without_new_keys` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |
| 7 | `role_missing_from_tensor_role` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 8 | `declared_role_without_evidence` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 9 | `evidence_alias_not_declared` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 10 | `duplicate_evidence_alias` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 11 | `shared_alias_across_identities` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 12 | `embedding_without_index_axis` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 13 | `evidence_axis_disagrees_with_entry` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 14 | `linear_role_with_conv1d_layout` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 15 | `projection_row_claims_an_axis` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 16 | `blank_alias_in_evidence` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 17 | `evidence_row_without_a_role` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 18 | `unknown_role_token_in_evidence` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 19 | `axis_one_table_pairing` | 1 / REJECTED | REJECTED | SIM | REJEITADO |
| 20 | `seed_v1_legacy` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |
| 21 | `seed_manifest_valid` | 0 / ACCEPTED | ACCEPTED | SIM | ACEITO |

**Contagem:** 8 aceitos e 13 rejeitados em ambas as implementações. Os 19 embutidos dividem-se em 6 aceitos e 13 rejeitados; os 2 standalone são aceitos.

### 5.3 Matriz de concordância

| Dimensão | Rust | Python | Concordância |
|---|---:|---:|---:|
| 21 manifests | 8 A / 13 R | 8 A / 13 R | 21/21 |
| 19 embutidos | 6 A / 13 R | 6 A / 13 R | 19/19 |
| 2 standalone | 2 A / 0 R | 2 A / 0 R | 2/2 |
| Rejeições | 13 | 13 | 13/13 no mesmo desfecho |
| Aceitações | 8 | 8 | 8/8 no mesmo desfecho |

Não há inversão aceito/rejeitado. Todas as 13 rejeições contêm o fragmento de regra esperado pela fixture e pela inspeção do D-15Q.

### 5.4 Divergências observadas

| ID | Onde | Rust | Python | Classificação |
|---|---|---|---|---|
| D-1 | 13 rejeições | aspas duplas em nomes | aspas simples em nomes | cosmética |
| D-2 | `evidence_axis_disagrees_with_entry` | `Some(1)` / `Some(0)` | `1` / `0` | cosmética, representação de `Option` |
| D-3 | mensagens Rust | prefixo `<manifest>: ` | sem prefixo de caminho | cosmética |

Nenhuma divergência altera a regra, o desfecho, o tensor nomeado ou o alias nomeado. As mensagens completas estão no Anexo A; o prefixo de caminho do Rust foi omitido ali para manter o corpo legível.

### 5.5 Reproduibilidade

- O CLI foi reconstruído com `cargo build --offline -p hpsi-cli` antes da segunda execução.
- A segunda execução Rust dos 21 manifests produziu **0 alterações** de resultado ou mensagem em relação à primeira.
- A segunda execução Python produziu **0 alterações** de resultado, mensagem ou aliases.
- Os hashes dos 21 artefatos materializados foram rechecados após as execuções: **0 mismatches**.
- Os hashes da fixture e dos dois standalone foram rechecados: **iguais** aos iniciais.

---

## 6. Lacunas locais, divergências e riscos residuais

1. **Cobertura externa desconhecida.** Os 21 manifests são locais e não são inventário universal. Nenhuma compatibilidade externa é afirmada.
2. **Cross literal puro ausente.** O único cross literal local (`shared`) é mascarado por alias-alias efetivo. Não há caso O1/O2 puro, aceito ou rejeitado, que prove o comportamento de cross literal isolado.
3. **Alias-alias explícito-explícito ausente.** `DECLARED_ALIAS_ALIAS = 0`; o único alias-alias efetivo usa um alias derivado. A checagem de dois aliases explicitamente declarados não é exercitada por este corpus.
4. **INTRA explícito ausente.** O único `INTRA_ALIAS` está em `role_evidence`; a deduplicação de um array `aliases` explícito com repetição não é exercitada.
5. **Self-alias em v1.** Cinco positivos locais aceitos; a alternativa A preserva o comportamento. R-2a continua `OPEN`; nenhum inventário externo prova compatibilidade.
6. **Assimetria intra-entrada.** v1/v2 deduplicam, v3 rejeita. A decisão `INTRA-3` documenta, mas não remove, a assimetria. R-2b continua `OPEN`.
7. **Template D4 não executado.** O diagnóstico observado em `shared` é o alias-alias histórico (`is declared twice`), não o template cross literal do D-15AA §4.3. O template e seus casos de aspas, barras, controles e Unicode continuam sem validação de runtime.
8. **API pública fora de D1-A.** `ArchitectureOracle.__init__`, construção direta de `ArchitectureFacts` e `apply_architecture_roles` não estão cobertos pela garantia documental. R-2c continua `OPEN`.
9. **Sem auditoria independente.** Esta é uma reconciliação local executada por uma implementação de auditoria; não substitui revisão adversarial independente.
10. **Ambiente de teste.** O venv não contém `pytest`; o corpus usou o `pytest` já instalado no Python314. Nenhuma dependência foi instalada. Isso é uma condição de reprodução, não uma falha de parser.

---

## 7. Estados exigidos

| Item | Estado |
|---|---|
| R-2 | `OPEN` |
| R-2a | `OPEN` — alternativa A aprovada; risco residual preservado |
| R-2b | `OPEN` — `INTRA-3` documentado; sem mudança de runtime |
| R-2c | `OPEN` — D1-A limita a garantia à admissão documental |
| B3.6 | `BLOCKED` |
| Implementação | `NOT_AUTHORIZED` |
| Execução D6-B | `AUTHORIZED_AND_COMPLETED_READ_ONLY_NESTA_ETAPA` |
| Cobertura externa | `NÃO_AFIRMADA` |

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 8. Recomendação

1. Aceitar este relatório como **evidência local** de que os 21 manifests foram processados e que Rust/Python concordam nos 21 desfechos.
2. **Não fechar R-2, R-2a, R-2b ou R-2c** e **não liberar B3.6** com base nesta etapa.
3. Manter a implementação em `NOT_AUTHORIZED`; qualquer alteração de parser, fixture, schema, contrato ou teste exige decisão e autorização próprias.
4. Se o proprietário quiser reduzir as lacunas, a próxima etapa deve tratar, separadamente: cross literal puro O1/O2, alias-alias explícito-explícito, INTRA explícito, template D4 e API pública fora de D1-A.
5. Não apresentar este resultado como inventário universal ou compatibilidade externa.

---

## 9. Estado final do Git

| Item | Valor |
|---|---|
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Entradas untracked | 95 |
| Entradas staged | 0 |
| Arquivos tracked modificados | 0 |
| Stash | 0 |
| Relatório D-15AB | `docs/audits/2026-12-04-hpsi-d15ab-d6b-local-manifest-reconciliation.md` |

O único caminho novo é este relatório. Nenhum commit, push, merge, rebase, tag, release ou deploy foi feito. O repositório aninhado `docs/.hpsi` permaneceu intocado.

As métricas de bytes, linhas e SHA-256 integral deste arquivo são medidas após o fechamento e registradas na entrega D-15AB; um arquivo não pode conter o hash integral de si mesmo sem alterar o próprio hash.

---

## Anexo A — Mensagens completas das 13 rejeições

O prefixo `<manifest_path>: ` das mensagens Rust foi omitido para legibilidade; o corpo abaixo é o corpo exato emitido pelo parser. As mensagens Python são integrais. Todos os exits são `1`.

### role_missing_from_tensor_role

**Rust** — exit `1`:

~~~text
transformer.wte.weight: role_evidence names embedding_table for alias "transformer.wte.weight", which `tensor_role` does not declare
~~~

**Python** — exit `1`:

~~~text
transformer.wte.weight: role_evidence names embedding_table for alias 'transformer.wte.weight', which `tensor_role` does not declare
~~~

### declared_role_without_evidence

**Rust** — exit `1`:

~~~text
transformer.wte.weight: `tensor_role` names embedding_table with no role_evidence naming the module that evidences it
~~~

**Python** — exit `1`:

~~~text
transformer.wte.weight: `tensor_role` names embedding_table with no role_evidence naming the module that evidences it
~~~

### evidence_alias_not_declared

**Rust** — exit `1`:

~~~text
transformer.wte.weight: role_evidence alias "lm_head.weight" is not among `aliases`
~~~

**Python** — exit `1`:

~~~text
transformer.wte.weight: role_evidence alias 'lm_head.weight' is not among `aliases`
~~~

### duplicate_evidence_alias

**Rust** — exit `1`:

~~~text
transformer.wte.weight: alias "transformer.wte.weight" appears twice in `role_evidence`
~~~

**Python** — exit `1`:

~~~text
transformer.wte.weight: alias 'transformer.wte.weight' appears twice in `role_evidence`
~~~

### shared_alias_across_identities

**Rust** — exit `1`:

~~~text
lm_head.weight: alias "lm_head.weight" is declared twice, by "lm_head.weight" and "transformer.wte.weight"; one name belongs to one parameter
~~~

**Python** — exit `1`:

~~~text
lm_head.weight: alias 'lm_head.weight' is declared twice, by 'lm_head.weight' and 'transformer.wte.weight'; one name belongs to one parameter
~~~

### embedding_without_index_axis

**Rust** — exit `1`:

~~~text
transformer.wte.weight: role_evidence for alias "transformer.wte.weight" names embedding_table without an index_axis
~~~

**Python** — exit `1`:

~~~text
transformer.wte.weight: role_evidence for alias 'transformer.wte.weight' names embedding_table without an index_axis
~~~

### evidence_axis_disagrees_with_entry

**Rust** — exit `1`:

~~~text
transformer.wte.weight: role_evidence for alias "transformer.wte.weight" claims index_axis Some(1) while the entry declares Some(0)
~~~

**Python** — exit `1`:

~~~text
transformer.wte.weight: role_evidence for alias 'transformer.wte.weight' claims index_axis 1 while the entry declares 0
~~~

### linear_role_with_conv1d_layout

**Rust** — exit `1`:

~~~text
proj.weight: role_evidence for alias "proj.weight" pairs role linear_projection with orientation "conv1d_in_out", which that role does not imply
~~~

**Python** — exit `1`:

~~~text
proj.weight: role_evidence for alias 'proj.weight' pairs role linear_projection with orientation 'conv1d_in_out', which that role does not imply
~~~

### projection_row_claims_an_axis

**Rust** — exit `1`:

~~~text
proj.weight: role_evidence `index_axis` is only meaningful for embedding_table, not linear_projection
~~~

**Python** — exit `1`:

~~~text
proj.weight: role_evidence `index_axis` is only meaningful for embedding_table, not linear_projection
~~~

### blank_alias_in_evidence

**Rust** — exit `1`:

~~~text
proj.weight: manifest role_evidence lacks a non-empty `alias`
~~~

**Python** — exit `1`:

~~~text
proj.weight: manifest role_evidence lacks a non-empty `alias`
~~~

### evidence_row_without_a_role

**Rust** — exit `1`:

~~~text
proj.weight: manifest role_evidence lacks a non-empty `tensor_role`
~~~

**Python** — exit `1`:

~~~text
proj.weight: manifest role_evidence lacks a non-empty `tensor_role`
~~~

### unknown_role_token_in_evidence

**Rust** — exit `1`:

~~~text
proj.weight: role_token_unknown: unknown tensor_role "linear"
~~~

**Python** — exit `1`:

~~~text
proj.weight: role_token_unknown: unknown tensor_role 'linear'
~~~

### axis_one_table_pairing

**Rust** — exit `1`:

~~~text
transformer.wte.weight: axis_one_unsupported: an embedding table indexed on axis 1 groups its features along the source rows, which v0.1 can only record as conv1d_in_out with calibration provenance; and an indexed table must not carry calibration. No producer path can write this combination, so it is rejected rather than guessed
~~~

**Python** — exit `1`:

~~~text
transformer.wte.weight: axis_one_unsupported: an embedding table indexed on axis 1 groups its features along the source rows, which v0.1 can only record as conv1d_in_out with calibration provenance; and an indexed table must not carry calibration. No producer path can write this combination, so it is rejected rather than guessed
~~~


---

## Anexo B — Ficha de integridade documental

| Campo | Valor |
|---|---|
| Bytes do arquivo final | medido após o fechamento; ver entrega D-15AB |
| Linhas do arquivo final | medido após o fechamento; ver entrega D-15AB |
| SHA-256 integral | medido após o fechamento; ver entrega D-15AB |
| Auto-referência | impossível; o valor integral não é gravado dentro do próprio arquivo |

