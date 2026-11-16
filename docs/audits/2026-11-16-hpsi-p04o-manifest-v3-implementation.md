# P0-4O — Implementação do manifesto v3, quatro planos de verificação e perfil GPT-NeoX

**Data:** 2026-11-16
**Base:** `d4c9534` (relatório do P0-4N)
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Commits desta fase:** `920a29e`, `a38cdd8`, `b1da7e6`, `d9cc35f`, e o commit deste relatório, o último da série
(`git log --oneline d4c9534..HEAD`)
**Contrato aplicado:** `docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md`
**Projeto aplicado:** `docs/audits/2026-11-16-hpsi-p04k-gpt-neox-design.md`

**Veredito: implementação concluída — GPT-NeoX permanece UNSUPPORTED.**

O contrato do P0-4L virou código executável nas duas linguagens, com 74 casos que cobrem os 56
códigos, paridade byte a byte entre Rust e Python e todos os portões em exit 0. O suporte a
GPT-NeoX, porém, **não** é declarado: dos dez critérios do §13 do projeto, oito estão
integralmente satisfeitos, um está parcialmente satisfeito (item 2, metade relativa ao
`inspect` de container) e um não pode ser satisfeito pelo que foi validado (item 9 obriga a
declarar os tamanhos: só 70M foi medido). O perfil registra **um** tamanho de RoPE, e a
configuração que derive outro é recusada com `v3.profile.config_key` em vez de ser verificada
com a forma errada — o que é o comportamento correto e, ao mesmo tempo, a razão de o veredito
continuar UNSUPPORTED.

---

## 1. O que foi implementado

### 1.1 Rust (`crates/hpsi-ops`)

| Arquivo | Linhas | Papel |
|---|---:|---|
| `src/sha256.rs` | 246 | SHA-256 próprio (FIPS 180-4), incremental, com vetores NIST |
| `src/orientation/manifest_v3/codes.rs` | 203 | os 56 códigos fechados do §10, com plano, severidade e código de saída |
| `src/orientation/manifest_v3/schema.rs` | 1671 | plano 1: validação estrutural e o limite de 64 MiB |
| `src/orientation/manifest_v3/profile.rs` | 519 | plano 2: `hpsi-fp/gpt_neox/1`, derivação de 94 slots, comparação tipada |
| `src/orientation/manifest_v3/planes.rs` | 500 | planos 3 e 4: fonte e conteúdo |
| `src/orientation/manifest_v3/mod.rs` | 622 | orquestração, relatório ordenado, exit codes, fingerprint |
| `tests/manifest_v3.rs` | 463 | 13 testes: 74 casos, catálogo, censo, determinismo, limites, v2 |

O SHA-256 foi escrito no repositório porque o §14.3 G6 proíbe dependência nova. Ele é
conferido contra os vetores do NIST dentro do próprio arquivo e, de forma independente, contra
`hashlib` do Python: `sha256(00 3c 0f … 2e 0d)` tem de ser
`bc1eefad23c5747bfeb45b2b15d8fd8b2c9b1680d8bb36d6d7eebbf673b3f7d0`, e é. `cargo deny check`
passa sem nenhuma licença nova porque não há nenhum crate novo — a alternativa (usar `sha2`)
teria resolvido o problema técnico criando o problema de política.

### 1.2 CLI (`apps/hpsi-cli`)

```
hpsi manifest-verify <manifest.json> --source <model.safetensors> [--config <config.json>]
```

87 linhas mais o roteamento em `main.rs`. O limite de 64 MiB é aplicado **antes de decodificar**:
`read_bounded` lê no máximo `64 MiB + 1` bytes e, se o documento passar disso, o relatório
contém uma única linha `v3.schema.limit` e a saída é 2 — não uma mensagem de erro sem código.
A ordem das operações é a do contrato: tamanho, versão, esquema, perfil, fonte, conteúdo.

Os comandos existentes não foram tocados; `hpsi inspect`, `verify`, `calibrate`,
`safetensors-inspect` e `safetensors-import` conservam texto de ajuda e comportamento, e os
dourados v1/v2 continuam verdes. `cli_meta.rs` ganhou uma asserção de que o novo comando
aparece na ajuda.

### 1.3 Espelho Python

| Arquivo | Linhas | Papel |
|---|---:|---|
| `tools/manifest_v3.py` | 2211 | segunda implementação independente do mesmo contrato |
| `tools/manifest_v3_suite.py` | 358 | materializa os casos, roda Rust e Python, compara com o ouro |
| `tests/test_manifest_v3.py` | 220 | 84 testes: 74 casos, catálogo, paridade, limites, CLI |

O espelho não decide nada: ele existe para ser comparado. O contrato decide. A paridade é
exigida nas três direções — Rust contra o ouro, Python contra o ouro, Rust contra Python numa
execução nova — e não apenas na direção que o gerador do ouro escolheu.

### 1.4 Fuzzing

`fuzz/fuzz_targets/fuzz_manifest_v3.rs` (107 linhas) alimenta o verificador com bytes
arbitrários e uma fonte fixa válida. Quatro invariantes são exigidas em toda entrada: sem
pânico; código de saída entre 0 e 2; toda linha nomeia um código do catálogo fechado de 56; e
o mesmo par (documento, fonte) produz o mesmo relatório, já ordenado, com a falha de esquema
como única linha quando ocorre. A fonte é aberta uma vez por processo, para que a taxa da
campanha meça o documento e não o sistema de arquivos.

---

## 2. Números

| Medida | Antes (P0-4N) | Agora |
|---|---:|---:|
| Testes Rust | 339 | **355** |
| Testes pytest | 314 | **398** |
| Testes unittest | 112 | **112** |
| Casos da suíte v3 | — | **74** |
| Códigos do catálogo cobertos | — | **56/56** |
| Arquivos de fixture v3 | 17 | **28** |
| Diff da fase | — | 42 arquivos, +9954 / −236 |

Os 74 casos distribuem-se por código de saída em 7 com 0, 35 com 1 e 32 com 2. Dos sete com
0, três são documentos sem nenhuma linha (`P2`, `P3`, `P4`) e quatro são documentos que só
produzem achados (`P5`, `P6`, `P2-noconfig`, `N42`) — a distinção importa, porque um achado que
fosse contado como positivo esconderia que o verificador teve algo a dizer. Três pares diferem
num único campo (`N13`/`N13-bias`, `N15`/`N15-coherent`, `P-tied`/`P-tied-reason`), o que fixa
a granularidade dos códigos: duas entradas que diferem num campo têm de diferir num código, e
duas que diferem só na apresentação não podem.

---

## 3. Portões

| Portão | Comando | Resultado |
|---|---|---|
| Formatação | `cargo fmt --all -- --check` | exit 0 |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` | exit 0 |
| Testes Rust | `cargo test --workspace` | exit 0, 355 testes |
| Testes Python | `pytest tests/` | exit 0, 398 testes |
| unittest | `python -m unittest discover -s tests` | exit 0, 112 testes |
| Sintaxe | `python -m compileall -q tools tests` | exit 0 |
| Dependências | `cargo deny check` | exit 0 (nenhum crate novo) |
| Fuzz build | `cargo +nightly fuzz build fuzz_manifest_v3` | exit 0 |
| Fuzz campanha | `-max_total_time=180` | 11 496 execuções, 0 crashes, 0 artefatos |
| Suíte v3 | `tools/manifest_v3_suite.py --check` | 74 casos, 0 falhas |

A campanha de fuzz correu 181 s, acima dos 60 s exigidos pelo critério 8. A taxa (≈63
execuções/s) é baixa porque cada execução percorre um documento real de 34 KB contra uma fonte
de 40 KB com 94 tensores, e o verificador calcula SHA-256 de payloads; não é uma medida de
desempenho, é uma medida de cobertura de caminhos.

---

## 4. Critérios do §13, um a um

| # | Critério | Situação | Evidência |
|---|---|---|---|
| 1 | `derive_profile(config)` = `4 + 15 × layers` = 94 slots, zero diferenças contra o artefato | **satisfeito** | `the_profile_derived_from_the_pythia_configuration_matches_the_census`: 94 slots, 76 parâmetros, 18 buffers, 6 máscaras num único grupo |
| 2 | Container real + manifesto real: `verify` exit 0, 0 violações, 0 achados; `inspect` mostra 76/6/12 | **parcial** | `verify` exit 0, 0/0 confirmado nas duas linguagens; **não existe container GPT-NeoX** e `hpsi inspect` opera sobre `.hpsi`, não sobre Safetensors — a metade `inspect` não foi executada |
| 3 | T6–T17 produzem o código previsto e saída não-zero | **satisfeito** | tabela do §5; todos em exit 1 ou 2 |
| 4 | Dourados SmolLM2 (211) e 15 seeds byte a byte idênticos | **satisfeito** | testes de paridade v1/v2 verdes, inalterados |
| 5 | v2 com `gpt_neox` recusado; v3 com `llama` recusado por `fingerprint_id` | **satisfeito** | `v2` intocado; `N24` (`v3.profile.not_registered`) e `N25` (`v3.schema.fingerprint`) |
| 6 | Duas execuções do gerador produzem o mesmo SHA-256 | **satisfeito** | `test_the_real_document_is_reproduced_from_the_digest_table` (P0-4N, ainda verde) |
| 7 | Todos os portões em exit 0, sem dependência nova | **satisfeito** | §3 |
| 8 | Fuzz v3 ≥ 60 s: 0 crashes, 0 timeouts, 0 artefatos | **satisfeito** | 181 s, 11 496 execuções |
| 9 | O relatório declara quais tamanhos foram validados e quais não | **satisfeito por este documento** | §6 |
| 10 | Nenhuma alteração em `crates/hpsi-format` nem no comportamento v1/v2 | **satisfeito** | `git diff --stat d4c9534..HEAD` não toca `crates/hpsi-format`; dourados v1/v2 verdes |

Oito satisfeitos, um parcial, nenhum violado. O item 2 é o que impede a declaração de suporte:
sem um container GPT-NeoX, "container real + manifesto real" não tem segundo termo. Produzir
esse container exigiria uma alteração em `crates/hpsi-format`/import, proibida nesta fase, e
não é o mesmo que verificar o manifesto — é outra fase.

---

## 5. T6–T17 na implementação

O projeto numerou os controles; o contrato renomeou alguns códigos. A tabela abaixo é o
mapeamento executável, e cada linha é um caso que roda nas duas linguagens e compara com o
ouro.

| Controle | Caso(s) | Código observado | Saída |
|---|---|---|---|
| T6 máscara declarada como matriz/norma | `N1`, `N2` | `v3.profile.class_mismatch` | 1 |
| T7 peso no lugar da máscara | `N3` | `v3.content.predicate` | 1 |
| T8 máscara com um byte alterado | `N4` | `v3.content.predicate` | 1 |
| T9 máscara de outra camada | `N6` | `v3.source.shared_group_unequal`, `sha256_mismatch`, `content.predicate` | 1 |
| T10 QKV com forma de `q_proj` | `N11`, `N14` | `v3.profile.shape_mismatch` | 1 |
| T11 `splits` que não somam | `N12`, `N13`, `N13-bias` | `v3.schema.fusion`, `v3.profile.fusion_mismatch` | 2, 1 |
| T12 `masked_bias` declarado `[1]` | `N35`, `N5` | `v3.schema.shape`, `v3.profile.shape_mismatch` | 2, 1 |
| T13 `inv_freq` fora da forma fechada | `N15`, `N15-coherent` | `v3.content.predicate` | 1 |
| T14 viés ausente / tensor extra | `N16`, `N17` | `v3.profile.missing_slot`, `v3.profile.unexpected_tensor` | 1 |
| T15 atado com cabeça, e não atado com payloads iguais | `P-tied`, `P-tied-reason`, `N20` | `v3.profile.tied_mismatch`, `v3.source.tied_payload_equal` | 1 |
| T16 `require_predicates: false` | `N29` | `v3.schema.rules` | 2 |
| T17 documento v3 com fingerprint desconhecido | `N25`, `N24` | `v3.schema.fingerprint`, `v3.profile.not_registered` | 2, 2 |

O T16 é o único cujo código mudou de plano em relação ao projeto (`rules` saiu de perfil para
esquema): `require_predicates` é uma obrigação estrutural, não uma comparação com o perfil, e
o §2 do contrato decidiu que obrigação estrutural mora no plano 1.

---

## 6. Tamanhos validados e não validados

**Validado, com o artefato real:** `EleutherAI/pythia-70m` — 6 camadas, `hidden_size` 512, 8
cabeças, 94 tensores, 166 029 852 bytes, `sha256` do payload
`3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`.

**Não validado:** 160M, 410M, 1B, 1.4B, 2.8B, 6.9B, 12B, e qualquer modelo GPT-NeoX que não o
Pythia-70M. Não foi baixado, não foi inspecionado e nada neste relatório afirma sobre eles.

Isso não é uma omissão: é uma recusa medida. O perfil registra `rotary_dim = 16` porque foi
isso que o censo do P0-4J mediu. A derivação exige que `rotary_pct × head_dim` seja
exatamente 16, e uma configuração que derive 32 produz

```
violacao v3.profile.config_key: `config.rotary_pct`: derives rotary dimension 32; this profile registers only 16
```

com saída 1, nas duas linguagens. Ou seja: uma variante maior do Pythia é **recusada**, não
verificada com a forma errada. Registrar o tamanho observado em vez de inferir a família foi a
decisão do P0-4O; a consequência é que cada tamanho adicional é uma medição adicional, não um
`if`.

---

## 7. Defeitos encontrados durante a fase

1. **Offset de Safetensors.** `SafeTensorInfo::data_start`/`data_end` são relativos à região de
   dados, não ao arquivo. O plano 3 somava o offset errado e lia o payload deslocado em 8 +
   `header_len` bytes; os testes com fonte sintética passavam porque o deslocamento caía dentro
   do buffer. Corrigido em `planes.rs` com `region = 8 + header_len` explícito, e coberto por
   um caso cujo payload é lido por offset (`P-source-sha`).
2. **`duplicate_name` e `duplicate_alias` no mesmo mapa.** Um alias repetido era reportado como
   nome duplicado. Separados em dois mapas, com os dois códigos distintos e um caso cada
   (`N30`, `N31`).
3. **Atado/não atado inferido por contagem de papéis.** A primeira versão decidia o modo atado
   contando papéis, o que fazia um papel errado aparecer como `tied_mismatch`. Passou a ser
   decidido pela **presença** de `embed_out.weight`: um papel errado agora reporta
   `role_mismatch`, e o caso `P-role` fixa isso.
4. **Documento acima do limite não tinha código.** A primeira versão devolvia erro sem linha.
   Agora há `oversized_report`, com uma linha `v3.schema.limit` e saída 2, exercitada por
   `N38`, por um teste Rust, por um teste Python e por uma das invariantes do fuzz.
5. **`rotary_pct` do corpus sintético.** O corpus usava `hidden_size` 8, o que derivava
   `rotary_dim` 2 e fazia todos os casos sintéticos serem recusados pelo perfil. O corpus foi
   regenerado com `hidden_size` 32 e `rotary_pct` 1.0 — a correção foi no fixture, não no
   perfil, porque afrouxar o perfil seria inferir.
6. **`golden-lines.json` desatualizado ao acrescentar um código a `N6`.** O caso `N6` passou a
   acumular três violações; a captura foi refeita e `--check` confirma 74/74.

Nenhum desses defeitos estava no contrato; todos estavam na distância entre o contrato e o
código, que é exatamente o que a suíte existe para medir.

---

## 8. O que uma leitura futura não deve concluir

- **"O HPSI suporta GPT-NeoX."** Não suporta. Suporta verificar um manifesto que descreve o
  Pythia-70M, com quatro planos, e recusa o que não consegue verificar.
- **"O perfil cobre a família Pythia."** Cobre um tamanho. Cada outro tamanho exige uma
  medição; a recusa é explícita.
- **"Paridade Rust/Python significa correção."** Significa que as duas linguagens erram juntas
  ou acertam juntas. A correção vem do contrato e dos 74 casos; a paridade impede que uma
  linguagem aceite o que a outra recusa.
- **"Os 56 códigos são exaustivos da realidade."** São exaustivos do contrato. Um arquivo
  estranho que não se encaixe em nenhum deles deve produzir a violação mais próxima por plano,
  e o fuzz verifica que nenhum código fora do catálogo é inventado.

---

## 9. Testes não executados

Declarados explicitamente, como nas fases anteriores:

- **`inspect` sobre container GPT-NeoX** (critério 2, segunda metade): não existe container
  GPT-NeoX e criar um exigiria alterar import/`hpsi-format`, fora do escopo autorizado.
- **Campanha de fuzz longa** (horas, múltiplos workers): só a campanha de 181 s foi executada.
- **Variantes maiores do Pythia**: nenhuma foi baixada; a recusa por `config_key` foi
  demonstrada com uma configuração derivada da real (`head_dim` 128), não com o artefato.
- **Outros modelos GPT-NeoX** (GPT-NeoX-20B, Dolly, StableLM): não inspecionados.
- **Carga/inferência com o manifesto aprovado**: o P0-4O verifica documentos; não carrega
  pesos e não executa modelo.
- **`python -m unittest discover` sem `-s tests`** continua encontrando zero testes (exit 5),
  defeito pré-existente e não relacionado, registrado desde o P0-4G.

---

## 10. Reprodução

```sh
# verificação do artefato real, nas duas linguagens
./target/debug/hpsi.exe manifest-verify \
  tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json \
  --source "$PYTHIA/model.safetensors" \
  --config tests/fixtures/manifest_v3/real-pythia70m/config.json
python tools/manifest_v3.py \
  tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json \
  --source "$PYTHIA/model.safetensors" \
  --config tests/fixtures/manifest_v3/real-pythia70m/config.json

# a suíte inteira: Rust == Python == ouro
python tools/manifest_v3_suite.py --check

# os portões
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
pytest tests/
python -m unittest discover -s tests
python -m compileall -q tools tests
cargo deny check
cargo +nightly fuzz run fuzz_manifest_v3 -- -max_total_time=180
```

Evidência desta fase em `.tmp-phase4/phaseV3O/`: `10-fmt.txt`, `11-test.txt`, `12-clippy.txt`,
`13-cli-test.txt`, `14-pytest.txt`, `15-unittest.txt`, `16-compileall.txt`, `17-deny.txt`,
`20-real.txt`, `21-suite.txt`, `22-refusal.txt`, `23-hashes-before.txt`, `00-make-cases.py`.

---

## 11. Conclusão

O P0-4O entrega o que o P0-4L especificou e o P0-4K projetou: quatro planos de verificação
separados, 56 códigos fechados, um perfil derivado de configuração, três predicados
declarativos que nunca executam código vindo do manifesto, e duas implementações que não
discordam em nenhum dos 74 casos.

O que ele não entrega — e não deveria entregar sem uma fase própria — é a declaração de suporte
a GPT-NeoX. Dois dos dez critérios do §13 continuam abertos: falta um container real (item 2) e
falta medir os outros tamanhos da família (item 9). Enquanto faltarem, o veredito é
**UNSUPPORTED**, e a ferramenta diz isso com um código, não com uma promessa.
