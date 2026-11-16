# HPSI v0.2 — P0-4N: reprodutibilidade dos artefatos dourados do manifesto v3

**Data:** 2026-11-16
**Base:** `09d9ad489a06e121eaf34522bb9cde06f0a07483` (P0-4M)
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Natureza:** ferramentas, fixtures e testes. Nenhuma mudança de produto, nenhum parser v3, nenhum
peso baixado, nenhum formato físico alterado.
**Veredito:** **PASS** — L1 e L2 fechados. A reprodução inteira parte do repositório versionado.
Três defeitos foram encontrados nos artefatos congelados em P0-4M e corrigidos aqui; um deles
tornava o corpus inútil como linha de base.

---

## 1. Pré-checagem

```
branch          feat/hpsi-v0.2-p0-4-smollm2-t0
HEAD            09d9ad489a06e121eaf34522bb9cde06f0a07483   (== base pedida)
arquivos rastreados limpos     sim
staged                          0
untracked                      48   (42 de linha de base + 6 de P0-4M)
```

`git status --porcelain` completo em `.tmp-phase4/phaseV3N/00-status-before.txt`. Nenhuma operação
destrutiva foi executada: sem `reset`, `clean`, `checkout`, `restore`, `rebase`, push, merge, tag ou
release. Os 48 itens não rastreados continuam no lugar; os desta fase estão listados em §9.

---

## 2. L1 — o documento v3 real

### 2.1 Origem

O artefato é `EleutherAI/pythia-70m-deduped`@`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, já
presente em disco desde P0-4J. **Nada foi baixado nesta fase.** As duas únicas leituras:

| Arquivo | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 567 | `002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43` |
| `model.safetensors` | 166 029 852 | `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` |

Ambos batem com o que P0-4J mediu. O gerador recusa continuar se o SHA-256 do modelo ou o tamanho
divergirem do fixado, e recalcula os 94 digests por `data_offsets` — sem carregar tensor algum, sem
cliente HF, sem `trust_remote_code`, sem inferência.

### 2.2 O que foi versionado

```
tests/fixtures/manifest_v3/real-pythia70m/config.json           567 B   002050231a…
tests/fixtures/manifest_v3/real-pythia70m/payload-digests.json  11 212 B  (94 SHA-256, nenhum peso)
tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json      34 392 B  94 entradas
```

Redução de 4 828× em relação ao container. O documento contém: identidade do modelo (id, revisão,
licença, arquivo de pesos com bytes e digest), configuração embutida verbatim (20 chaves),
`config_file` com o digest dos bytes do arquivo, regras, proveniência, `absent` vazio e 94 entradas
de tensor com nome, shape, dtype, digest, classe, camada, papel de embedding, fusão QKV e predicado.

Composição por classe, idêntica ao censo de P0-4J:

```
embedding_matrix  2      matrix  24      norm  26
bias             24      mask     6      constant 12        total 94
```

**Não há dado sensível**: nenhum peso, nenhum token, nenhum vocabulário. Só nomes públicos de
tensor, shapes, inteiros e SHA-256 de payloads.

### 2.3 O que o documento prova

1. Que a arquitetura medida em P0-4J tem uma descrição v3 completa e executável: 94 slots, 94
   tensores, zero sobra, zero falta.
2. Que os três predicados de conteúdo são verificáveis sobre o artefato real sem chamar `pow` nem
   libm, porque o contrato congela os bytes de referência (§7.2) e o documento declara exatamente
   esses digests:

   | Predicado | Referência congelada | Digest no documento |
   |---|---|---|
   | `causal_mask_tril` | 2048² triângulo inferior inclusive, `U8` | `83dd5f1a…`, **1 digest para 6 cópias** |
   | `negative_infinity_scalar` | `F16` `0xFC00` | `67587acca92f43dc…` (= `sha256(00 fc)`) |
   | `rope_inv_freq` | 8×`F16`, base 10000, dim 16, `00 3c 0f 35 …` | `bc1eefad23c5747b…`, **1 digest para 6 cópias** |

   Essa comparação é aritmética sobre dois artefatos independentes — o texto do contrato e o
   documento — e por isso é um teste, não uma alegação (§5, teste 6).
3. Que o perfil `hpsi-fp/gpt_neox/1` deriva 94 slots de um `config.json` de 567 bytes e que o
   documento real e o sintético concordam em `format`, `version`, `fingerprint`, `class` e
   `model_type`.

### 2.4 O que o documento **não** prova

1. **Não prova que o arquivo em disco corresponde ao documento.** Isso é o plano fonte/conteúdo, e
   exige ler os payloads e aplicar os predicados (implementação, §16 de P0-4L). O documento declara
   os digests; ninguém os conferiu contra o arquivo *nesta fase* além do próprio gerador no momento
   da captura.
2. **Não prova que o documento é aceito por um verificador v3.** Não existe parser v3 no produto; o
   contrato é normativo, não executável. O que existe é o protótipo de P0-4K, que fala um vocabulário
   ligeiramente diferente (§4.2) e por isso *não* foi versionado.
3. **Não prova que o GPT-NeoX é suportado.** P0-4J continua valendo: o produto responde
   `UNSUPPORTED` e continuará respondendo até a implementação de P0-4L.
4. Não prova nada sobre inferência, qualidade, licença além do campo declarado, nem sobre revisões
   futuras de `pythia-70m-deduped`.

---

## 3. L2 — scripts: inventário, dependências, seleção

### 3.1 Inventário

`.tmp-phase4` contém 25 scripts Python anteriores a esta fase (`32-l2-inventory.txt`; os dois
criados aqui são de evidência e estão em §9), agrupados em seis origens:

| Grupo | Scripts | O que fazem | Veredito |
|---|---:|---|---|
| `baseline/pre-phase4-sources/` | 3 | cópias dos tools de P0-3 medidos antes da fase | rejeitado: são cópias do que já está em `tools/` |
| `baseline/phase3-audit/` | 3 | comparação e sondagens de P0-3 | rejeitado: fase encerrada |
| `probes/` | 7 | sondagens pontuais de papéis e casos críticos | rejeitado: perguntas já respondidas e fixadas em testes |
| `phaseFuzz/make_manifest_seeds.py` | 1 | gera os 15 seeds de manifesto | **rejeitado como ferramenta**: os seeds são fixtures congelados, e o teste 11 agora reproduz o veredito de cada um; o gerador voltaria a produzir a mesma coisa |
| `phaseNeoX/` | 5 | censo, sondagens de validador, inventário | rejeitado: evidência de P0-4J, já citada no relatório daquela fase |
| `phaseNeoXDesign/` | 3 | protótipo do perfil e verificador v3 | **rejeitado de propósito** (§3.2) |
| `phaseV3/capture.py` | 1 | captura os dourados de P0-4M | **substituído**: as partes determinísticas viraram `tools/manifest_v3_fixtures.py`; as partes que dependem de binários continuam como captura, e o teste as reproduz em memória |
| `phaseV3/verify_corpus.py` | 1 | aplica os 16 casos ao protótipo | rejeitado de propósito (§3.2); evidência preservada |
| `phaseRules/33-corpus-parity.py` | 1 | diferencial de 1 079 manifestos | rejeitado: evidência de P0-4I-R1 |

### 3.2 O que foi versionado, e o que deliberadamente não foi

**Versionado** (`tools/manifest_v3_fixtures.py`, 589 linhas, sem dependências além da biblioteca
padrão):

* `real` — emite o documento v3 real a partir do `config.json` fixado + tabela de digests; recalcula
  do modelo quando ele está presente e **recusa** se algo divergir.
* `synthetic` — emite as 2 configurações, os 4 `.safetensors` e os 2 documentos do corpus.
* `inventory` — recalcula o inventário.
* `capture-real` — grava a tabela de digests a partir do modelo (usado uma vez, nesta fase).

**Não versionado: o protótipo de P0-4K** (`profile.py`, `verify.py`, `controls.py`,
`verify_corpus.py`). A justificativa não é preguiça, é desenho: versioná-lo seria versionar um
**segundo validador v3** com vocabulário divergente do contrato — exatamente o tipo de segunda fonte
de verdade que D13/D14 eliminaram. A obrigação de um validador é passar a suíte de 56 códigos
(§9 de P0-4L), não coincidir com um protótipo. Os artefatos do protótipo ficam no diretório de
evidência, com os digests registrados em §6.

Dependências do protótipo que ficaram fora do repositório, e o que as substitui:

| Dependência | Substituto versionado |
|---|---|
| derivação de slots do `config.json` | `expected_slots()` em `tools/manifest_v3_fixtures.py` |
| payloads sintéticos (máscara, −∞, RoPE) | `payload_for()` — mesmas fórmulas, mesmos bytes |
| escrita de `.safetensors` | `safetensors_bytes()` |
| forma canônica do documento | `canonical()` / `write_canonical()` |
| veredito dos 16 casos | congelado em `corpus/cases.json` (`expected_codes`) |
| veredito dos 15 seeds | congelado em `golden/manifest-seeds.json` |

---

## 4. Defeitos encontrados

Esta é a parte que justifica a fase. Nenhum destes apareceria sem tentar reproduzir do zero.

### 4.1 O corpus congelado em P0-4M não estava na forma do contrato (grave)

Os documentos-base do corpus usavam o vocabulário do **protótipo**, não o do contrato:

| | P0-4M (commitado) | Contrato v3 |
|---|---|---|
| classe do tensor | `parameter_class` **e** `kind` | `class` (D13: um campo só) |
| identidade da config | `architecture.config_sha256` | `architecture.config_file {path,bytes,sha256}` |
| embeddings atados | ausente | `absent: [{name, reason}]` |

Consequência: um verificador v3 conforme teria recusado **todos os 16 casos no plano de esquema**
(`unknown_field` para `config_sha256`, `missing_field` para `absent` e `class`). A linha de base não
era uma linha de base.

Pior: a expectativa de `N-mask-as-matrix` aplica `/tensors/<mask>/class` — sobre um documento que não
tinha `class`, o patch **acrescentava** o campo, e a ponte do harness (`to_prototype`) o consumia
como se fosse declarado. O caso passava por acidente.

Correção: o corpus é agora gerado por `tools/manifest_v3_fixtures.py` na forma canônica do contrato
(§12), com `absent` e `config_file`. Os 16 casos foram re-verificados: **16/16, 0 falhas**, com os
mesmos códigos esperados.

### 4.2 Vocabulário de predicado divergente entre protótipo e contrato

O protótipo chama o predicado de `fp16_negative_infinity`; o contrato o chama de
`negative_infinity_scalar` (nome independente de dtype, porque cobre BF16 e F32). Os fixtures seguem
o contrato. A ponte do harness passou a traduzir os três nomes; a divergência está registrada aqui e
em §3.2 como razão para não versionar o protótipo.

### 4.3 Digests congelados presos ao CRLF (portabilidade)

`golden/manifest-seeds.json` registrava o SHA-256 da **árvore de trabalho**, que no Windows tem
CRLF, enquanto o blob commitado tem LF:

```
seed_deep_nesting.json   árvore (CRLF) cd3788c5…  blob (LF) 3c10b842…
```

Em um clone Linux o teste de reprodução falharia — não por regressão, por fim de linha. É a mesma
lição de P0-4H, agora na direção oposta.

Correção, em duas partes:

1. `.gitattributes` fixa `text eol=lf` para todo fixture cujo digest é sobre bytes
   (`tests/fixtures/manifest_v3/**/*.json`, `tests/fixtures/smollm2-*.json`,
   `tests/fixtures/manifest_rules_cases.json`, `fuzz/regressions/manifests/*.json`) e `-text` para os
   `.safetensors`.
2. O golden passa a registrar **as duas** formas (`sha256` da árvore, `head_blob_sha256` do blob em
   LF) e o teste compara a forma canônica. `cases.json` idem: os digests de `documents/` eram os da
   cópia CRLF (14 592 B) e agora são os da forma LF (12 877 B).

Um teste novo (17) falha se alguém acrescentar um fixture com digest sem a proteção de fim de linha.

### 4.4 `cases.json` podia ficar obsoleto em silêncio

O gerador reescreve os documentos mas não os digests que `cases.json` declara sobre eles. Agora
`refresh_case_hashes()` recalcula `sources` e `documents` a cada emissão, e o teste 14 confere.

Nada disto alterou expectativa semântica: `old["cases"] == new["cases"]`, `placeholders` e `summary`
idênticos (verificado campo a campo).

---

## 5. Reprodução — resultados

Suíte versionada: `tests/test_manifest_v3_fixtures.py` (555 linhas, 17 testes).

| # | Teste | Reproduz | Resultado |
|---:|---|---|---|
| 1 | corpus sintético byte a byte | os 9 arquivos do corpus em diretório temporário | idêntico |
| 2 | documentos canônicos | §12 (indent 1, ASCII, LF, sem newline final) | conforme |
| 3 | atado vs não atado | `absent`, ausência de `embed_out`, papel `output_embedding` | conforme |
| 4 | documento real a partir da tabela | `manifest-v3.json` em diretório temporário | idêntico |
| 5 | documento real contra o modelo fixado | 94 digests recalculados do arquivo (skip se ausente) | executa: idêntico |
| 6 | referências congeladas do contrato | `bc1eefad…`, `sha256(00 fc)`, `83dd5f1a…` | 6+6+6 entradas conferem |
| 7 | censo e ausência de pesos | 94 entradas, classes, digests, < 64 KiB | conforme |
| 8 | proveniência fixada | id, revisão, bytes, SHA-256 do peso e da config | conforme |
| 9 | **56 códigos** | registro derivado do texto do contrato | 56/56, 0 divergência |
| 10 | vocabulário | chaves, classes, predicados ∈ contrato | conforme |
| 11 | **15 seeds** | veredito Rust + Python por seed, contra o golden | 15/15, paridade |
| 12 | **211 expectativas SmolLM2** | oráculo Python v2 contra o golden | 211/211, 0 divergência |
| 13 | **18 casos de regras** | fixture contra golden | 18/18 |
| 14 | hashes do corpus | `sources`/`documents` vs arquivos | conforme |
| 15 | inventário | bytes e digest de cada fixture | 16/16 |
| 16 | **16 casos do corpus** | patches RFC 6902 aplicam sobre o documento que nomeiam | 16/16, nenhum nome inventado |
| 17 | proteção de fim de linha | `git check-attr` em todo arquivo com digest | conforme |

O teste 16 verifica a *aplicabilidade* e a forma dos patches; o *significado* dos códigos esperados é
obrigação do contrato e será descarregado pela suíte de 56 códigos (L3 de P0-4M). A re-verificação
semântica dos 16 casos contra o protótipo foi feita nesta fase e está registrada em
`.tmp-phase4/phaseV3N/47-corpus.txt`: **16 casos, 0 falhas**.

---

## 6. Hashes antes e depois

Artefatos de origem, medidos no início e no fim da fase (`40-hashes-before.txt`,
`48-hashes-final.txt`) — **5/5 idênticos**:

```
3da38833…  hpsi-p04j-pythia70m/model.safetensors
00205023…  hpsi-p04j-pythia70m/config.json
22f6132a…  tests/fixtures/smollm2-135m-instruct.manifest.v2.json   (árvore CRLF)
4c43b629…  tests/fixtures/manifest_rules_cases.json                (árvore CRLF)
1c0ad3bc…  fuzz/regressions/fuzz_ops_audit/seed_valid_provenance.hpsi
```

O `config.json` commitado em `real-pythia70m/` é byte-idêntico à cópia fixada (`00205023…`).

Fixtures do diretório `manifest_v3` (17 arquivos, 358 134 bytes), alterados nesta fase:

| Arquivo | Antes | Depois | Δ |
|---|---:|---:|---:|
| `corpus/manifest-untied.json` | 13 936 | 12 877 | −1 059 |
| `corpus/manifest-tied.json` | 13 640 | 12 649 | −991 |
| `corpus/config-untied.json` | 329 | 328 | −1 |
| `corpus/config-tied.json` | 328 | 327 | −1 |
| `corpus/cases.json` | 10 210 | 10 333 | +123 |
| `golden/manifest-seeds.json` | 13 034 | 14 638 | +1 604 |
| `inventory.json` | 7 689 | 8 567 | +878 |
| `real-pythia70m/*` (3 novos) | — | 46 171 | +46 171 |

JSON de sementes, manifesto SmolLM2 e casos de regras: **intocados** (0 linhas em
`git status`), apesar da nova política de fim de linha.

---

## 7. Portões

| Portão | Resultado |
|---|---|
| `cargo fmt --all -- --check` | 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | 0 |
| `cargo test --workspace` | **339** testes, 0 falhas |
| `pytest tests/` | **314** testes (297 → +17), 0 falhas |
| `python -m unittest discover -s tests` | **112**, OK |
| `python -m compileall tools tests` | 0 |
| corpus contra o protótipo | 16 casos, 0 falhas |
| reprodutibilidade dos fixtures | 17/17 |

Nenhuma linha de Rust, nenhuma linha de produto foi alterada nesta fase.

---

## 8. O que continua aberto

1. **L3 de P0-4M** — os 56 `test_id` não têm teste. É a suíte da implementação; o registro está
   pronto e o teste 9 impede que ele derive do contrato.
2. **L4 de P0-4M** — o corpus cobre 14 dos 56 códigos. Os 42 restantes precisam de casos quando a
   implementação existir.
3. **Protótipo não versionado** (§3.2) — decisão consciente; a re-verificação semântica desta fase
   ficou em evidência, não em código.
4. `python -m unittest discover` sem `-s tests` continua achando 0 testes (exit 5) — pré-existente,
   fora de escopo.

---

## 9. Arquivos e commits

**Commit 1 — `d38bead` — ferramentas e fixtures (13 arquivos, +3164/−223)**

```
. gitattributes                                              (novo, 14 linhas)
+ tools/manifest_v3_fixtures.py                               (novo, 589 linhas)
+ tests/test_manifest_v3_fixtures.py                          (novo, 555 linhas)
+ tests/fixtures/manifest_v3/real-pythia70m/config.json        (novo, 567 B)
+ tests/fixtures/manifest_v3/real-pythia70m/payload-digests.json (novo, 11 212 B)
+ tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json   (novo, 34 392 B)
M tests/fixtures/manifest_v3/corpus/{manifest,config}-{untied,tied}.json
M tests/fixtures/manifest_v3/corpus/cases.json
M tests/fixtures/manifest_v3/golden/manifest-seeds.json
M tests/fixtures/manifest_v3/inventory.json
```

**Commit 2 — este relatório.**

Evidência (não rastreada, preservada) em `.tmp-phase4/phaseV3N/`: `00-status-before.txt`,
`10-fmt.txt`, `12-clippy.txt`, `20-real-vs-synthetic.{py,txt}`, `30-l1-identity.{py,txt}`,
`32-l2-inventory.txt`, `40-hashes-before.txt`, `41-cargo-test.txt`, `42-pytest.txt`,
`43-unittest.txt`, `44-compileall.txt`, `45-hashes-after.txt`, `46-fixtures.txt`, `47-corpus.txt`,
`48-hashes-final.txt`.

---

## 10. Veredito

| Item | Estado |
|---|---|
| **L1** documento v3 real recuperado, verificado e versionado | **FECHADO** — 94 entradas, 34 392 B, sem pesos; o que prova e o que não prova está em §2.3/§2.4 |
| **L2** scripts essenciais versionados, reprodução determinística, testes de integridade | **FECHADO** — gerador sem dependências, 17 testes, 6 suítes de dourados reproduzidas |
| Reprodução: 15 seeds, 18 regras, 56 códigos, 16 casos, 211 expectativas, documento real | **6/6** |
| Parser v3, produto, v1/v2, formato físico | **intocados** |

O que a fase entrega, além dos artefatos: um corpus que **é** um documento v3 (antes não era), um
registro de códigos que não pode derivar do contrato sem falhar, e a garantia de que um clone em
qualquer plataforma reproduz os mesmos bytes.
