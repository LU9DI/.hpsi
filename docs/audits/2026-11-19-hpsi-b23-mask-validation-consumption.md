# B2.3 — Validação e consumo seguro das máscaras de atenção

**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD-base exigido:** `909235e5b4fc006efc01c4a9bf07309232c97ef7`
**HEAD inicial observado:** `909235e5b4fc006efc01c4a9bf07309232c97ef7` — idêntico
**HEAD final do código:** `0c75dad` · **HEAD final do repositório:** este commit de documentação
**Relatórios de referência:** P0-4S (`2026-11-18-hpsi-p04s-…`), B2.1 (`2026-11-19-hpsi-b21-cpu-lookup.md`), B2.2 (`2026-11-19-hpsi-b22-differential-validation.md`)
**Veredito:** `B2_3_PASS` (§17)

GPT-NeoX permanece `UNSUPPORTED`. B2.4 não foi iniciado.

---

## 0. Resumo

O consumo das seis máscaras `gpt_neox.layers.{0..5}.attention.bias` está agora atrás de
um único construtor, `MaskSet::verify`, e não existe outro caminho para ler uma máscara.
Ele faz, nesta ordem:

1. **verificação completa do manifesto v3 em quatro planos** (`schema`, `binding`,
   `profile`, `source`, `content`), em modo container e com `--binding required`;
2. **validação própria de máscara**: estrutura (classe, rank, forma, dtype, predicado,
   codec, bytes lógicos), semântica (varredura integral do triângulo inferior com a
   diagonal, byte a byte), identidade (SHA-256 recalculado de cada payload) e igualdade
   do `shared_group` (`causal_mask`);
3. **seis identidades preservadas**: seis `tensor_id`, seis faixas de blocos, seis spans
   de payload, seis digests recalculados. Nenhuma deduplicação, nenhuma leitura de
   `representation_ref`.

O consumo é por **janela de linhas** no buffer do chamador, com revalidação do triângulo
de cada linha retornada; o módulo aloca uma linha (`side` bytes) durante a verificação e
**nada por leitura**.

Evidência medida neste host:

| Medida | Resultado |
| --- | --- |
| Seis máscaras reais verificadas | `side=2048`, `sha256=83dd5f1a…` nas seis, `ones=2 098 176` em cada |
| Identidades | `tensor_id` `[6, 25, 44, 63, 82, 101]`, primeiros blocos `[790, 904, 1018, 1132, 1246, 1360]`, 64 blocos e 4 194 304 B por máscara |
| Janela de 1 linha no artefato real | 2 048 B lidos, não 4 MiB |
| Janelas da varredura de evidência (6 máscaras × 10 linhas) | 122 880 B lidos, 18 leituras |
| Pico de working set, artefato real, I/O direto | **5,32 MiB** (mediana de 5 execuções) |
| Gate completo sobre o artefato real (v3 + máscaras) | 255 ms (mediana, I/O direto), 309 ms numa execução de evidência, 125 ms com o container em memória |
| `hpsi verify` sobre máscara corrompida com CRC refeito | **exit 0** — e o gate B2.3 recusa |

Uma descoberta que o relatório registra em §13: o plano `profile` do v3 já recusa a maior
parte das adulterações de documento que a missão pede para testar. O valor de B2.3 não é
substituir o v3, é (a) impedir que exista consumo sem ele, (b) impedir consumo com uma
contagem de camadas diferente da que o modelo exige, e (c) provar identidade e janela por
tensor de forma independente do relatório.

---

## 1. Pré-check e preservação

| Verificação | Comando | Resultado |
| --- | --- | --- |
| Branch | `git rev-parse --abbrev-ref HEAD` | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `git rev-parse HEAD` | `909235e5b4fc006efc01c4a9bf07309232c97ef7` — igual à base exigida |
| Índice | `git diff --cached --stat` | vazio |
| Rastreados modificados | `git status --porcelain` | 0 (`tracked modified: 0`) |
| Não rastreados | `git status --porcelain` | **55** preexistentes, todos preservados |
| Stash | `git stash list` | vazio |
| Operações destrutivas | — | nenhuma |

Os 55 itens são os 54 herdados até P0-4S mais `.tmp-phase4/phaseS/` de B2.1/B2.2. Nenhum foi
movido, reescrito ou removido. Ao final restam os mesmos 55 **mais** 5 itens de scratch desta
fase (§14.3), todos não rastreados: esta fase não apagou nem renomeou nada.

Documentos lidos integralmente antes de qualquer código: P0-4S (884 linhas), B2.1 (477),
B2.2 (420), e as implementações v3 `orientation/manifest_v3/{mod,schema,container,planes,
profile,codes}.rs`, `apps/hpsi-cli/src/manifest_v3.rs`, `tools/manifest_v3.py`,
`tools/manifest_v3_container_mutate.py`.

Superfície de evidência reutilizada, aberta em modo leitura:
`.tmp-phase4/phaseV3R/pythia94.hpsi`
(`sha256 b55d0b6edff56f125550726ef4eb8b33e0ce1b7bf68e505698f0b2c204559479`, 29 844 284 B),
`tests/fixtures/manifest_v3/real-pythia70m/{manifest-v3.json,config.json}`. Nada foi baixado.

---

## 2. Escopo

Implementado: `crates/hpsi-ops/src/attention_mask.rs`, exportado como
`hpsi_ops::attention_mask`; exemplo de evidência `examples/mask_evidence.rs`; testes de
integração e paridade.

Não implementado, por limite da missão: `matvec`, inferência, loader geral, constantes
(B2.4), integração de modelo (B2.6), deduplicação, mudanças no formato v0.1, nos contratos
v1/v2 ou nos 71 códigos normativos v3. Nenhuma fixture dourada foi alterada.

`representation_ref` **não é lido**: uma máscara é um payload `U8` `RAW`, e o módulo nunca
consulta a representação quantizada de um tensor.

---

## 3. Contrato implementado

```rust
// crates/hpsi-ops/src/attention_mask.rs

pub const MASK_GROUP: &str = "causal_mask";
pub const MASK_PREDICATE: &str = "causal_mask_tril";
pub const MAX_MASK_SIDE: u64 = 1_048_576;

pub enum MaskFailure {
    ManifestInvalid, ManifestUnverified, MaskAbsent, MaskAmbiguous,
    Structure, Semantics, Identity, SharedGroup, Consumption,
}

pub struct MaskError { pub failure: MaskFailure, pub name: String, pub detail: String }

pub struct MaskIdentity {
    pub name: String, pub layer_index: u64, pub tensor_id: u32,
    pub first_block: u64, pub block_count: u32,
    pub payload_start: u64, pub payload_end: u64,
    pub sha256: String, pub ones: u64,
}

pub struct MaskSet { /* privado */ }

impl MaskSet {
    /// O único construtor: v3 completo (binding required) e então as validações de máscara.
    pub fn verify(document: &[u8], container: &ContainerSource,
                  config: Option<&[u8]>, expected_members: Option<usize>)
        -> Result<Self, MaskError>;

    pub fn group(&self) -> &str;
    pub fn fingerprint(&self) -> &str;
    pub fn manifest_sha256(&self) -> &str;
    pub fn side(&self) -> u64;
    pub fn masks(&self) -> &[MaskIdentity];
    pub fn len(&self) -> usize;
    pub fn mask(&self, index: usize) -> Option<&MaskIdentity>;

    /// Lê `output.len()/side` linhas completas e revalida o triângulo de cada uma.
    pub fn read_window(&self, container: &ContainerSource, index: usize,
                       start_row: u64, output: &mut [u8]) -> Result<(), MaskError>;

    /// Conveniência de uma linha; `output` tem exatamente `side` bytes.
    pub fn read_row(&self, container: &ContainerSource, index: usize,
                    row: u64, output: &mut [u8]) -> Result<(), MaskError>;
}
```

`expected_members` é o número de camadas que a definição do modelo exige — `Some(6)` para
Pythia-70M. Quando presente, o documento precisa declarar exatamente essa quantidade, com
índices de camada `0..n` sem repetição.

`MaskSet` não tem outro construtor, não é `Default`, e `read_window`/`read_row` são métodos
dele. Consumir uma máscara sem passar por `verify` não é uma convenção: não é expressável.

---

## 4. Ordem das barreiras e por que `hpsi verify` não basta

`MaskSet::verify` faz, em ordem:

1. `parse` do documento (falha → `manifest-invalid`);
2. `verify_container(..., BindingMode::Required)` e exige `exit_code() == 0` e
   `summary.declared` (falha → `manifest-unverified`, com até quatro causas nomeadas);
3. coleta do grupo `causal_mask` no documento, checagem de completude
   (`expected_members`) e de máscaras fora do grupo;
4. por tensor: estrutura, identidade, `shared_group` e varredura semântica integral.

O passo 2 é o que a missão exige: **`hpsi verify` isolado não substitui
`manifest-verify`**. Medido nos artefatos de P0-4S, todos com CRC32C recalculado:

| Artefato | `hpsi verify` | `hpsi manifest-verify` | gate B2.3 |
| --- | --- | --- | --- |
| `.tmp-phase4/phaseS/mask-leak.hpsi` | **exit 0** (`OK: verified 1475 CRC32C records`) | exit 1: `v3.source.sha256_mismatch`, `v3.source.shared_group_unequal`, `v3.content.predicate` — `row 100 column 500 is 1, expected 0` | `verified=false`, `failure=manifest-unverified`, `v3_exit=1` |
| `mask-domain.hpsi` | **exit 0** | exit 1, com as três classes e a coordenada | recusado |
| `mask-diagonal.hpsi` | **exit 0** | exit 1, `row 1999 column 1999 is 0, expected 1` | recusado |

E o próprio teste Rust fecha o argumento sem depender de artefato externo: um container
mutado em memória com **todos os CRC32C refeitos** passa em `ModelReader::verify_all()` e
é recusado por `MaskSet::verify` (`a_leaked_upper_triangle_cell_with_a_valid_crc_is_refused`,
`an_inverted_mask_with_a_valid_crc_is_refused`, `a_domain_byte_with_a_valid_crc_is_refused`,
`a_missing_diagonal_cell_with_a_valid_crc_is_refused`).

---

## 5. Validação estrutural

Antes de ler um byte de payload:

| Regra | Rejeita |
| --- | --- |
| `class == mask` | máscara classificada como matriz, viés, etc. |
| `dtype == U8` (documento **e** container) | `F16`, `F32`, qualquer outro tipo |
| `shape == [1, 1, R, R]`, `R > 0` | rank 3, rank 2, forma não quadrada, `[1, 2, 8, 8]`, `R = 0` |
| `R <= MAX_MASK_SIDE` | lado absurdo, antes de qualquer alocação |
| `predicate.kind == causal_mask_tril`, sem `base`/`dim` | predicado ausente ou de outra família |
| `layer.index` presente | máscara sem posição no modelo |
| `sha256` presente, 64 dígitos hex minúsculos | digest ausente ou malformado |
| codec do container `== 1` (RAW) | payload sob codec sem decodificador |
| `logical_nbytes == R·R` com `checked_mul` | divergência entre dimensão e bytes |
| `block_count > 0` | tensor sem blocos |
| nome único no container | `duplicate_names()` para esta máscara |
| disposição de proveniência ≠ `quantize_vq` | máscara "quantizada", cuja identidade seria declaração |

`MaskSet::verify` também recusa qualquer tensor de classe `mask` que não esteja em
`shared_group = causal_mask`: sem grupo, a identidade dele nunca seria comparada com a dos
irmãos (o buraco que P0-4S §3.6 registrou como "máscara sem grupo declarado").

---

## 6. Validação semântica integral

`scan_mask` lê **todas** as `R` linhas de cada máscara, uma por vez, com um buffer de `R`
bytes, e aplica `check_pattern`:

- byte diferente de `0` e `1` → erro de domínio, com a coordenada (`is 3, expected 1`);
- `row[r][c]` diferente de `1` para `c <= r` ou de `0` para `c > r` → erro de triângulo com
  coordenada exata (`row 100 column 500 is 1, expected 0 (lower triangle inclusive)`);
- a contagem de uns é acumulada e registrada por máscara (`ones`).

No artefato real, as seis máscaras somam `2048 × 2049 / 2 = 2 098 176` uns e
`2048 × 2047 / 2 = 2 096 128` zeros cada, com `2048/2048` linhas conformes — medido pelo
módulo e reconferido em Python a partir dos bytes do container (§12).

Custo de leitura da validação: uma linha residente por vez. Nenhuma cópia densa dos 4 MiB
por camada é criada em momento algum; o pico de working set do processo completo é 5,32 MiB
(§11).

---

## 7. Identidade SHA-256 e `shared_group`

Para cada membro do grupo:

1. `entry.sha256` precisa existir;
2. `container.digest(name)` — SHA-256 recalculado sobre os blocos de payload, não lido de
   declaração — precisa ser **igual** ao declarado;
3. o digest recalculado e o declarado precisam ser iguais aos do primeiro membro do grupo.

O teste `the_committed_fixture_masks_verify_and_keep_two_independent_identities` e o teste
Python `test_the_six_real_masks_verify_and_stay_six` provam os dois lados: **igualdade** e
**independência**.

---

## 8. As seis máscaras continuam seis

Medido no artefato real (`real-file-0.json`):

| # | `tensor_id` | 1º bloco | blocos | span de payload (bytes) | `sha256` | `ones` |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 6 | 790 | 64 | 3 406 544 – 7 600 848 | `83dd5f1a…` | 2 098 176 |
| 1 | 25 | 904 | 64 | 7 812 834 – 12 007 138 | `83dd5f1a…` | 2 098 176 |
| 2 | 44 | 1 018 | 64 | 12 219 124 – 16 413 428 | `83dd5f1a…` | 2 098 176 |
| 3 | 63 | 1 132 | 64 | 16 625 414 – 20 819 718 | `83dd5f1a…` | 2 098 176 |
| 4 | 82 | 1 246 | 64 | 21 031 704 – 25 226 008 | `83dd5f1a…` | 2 098 176 |
| 5 | 101 | 1 360 | 64 | 25 437 994 – 29 632 298 | `83dd5f1a…` | 2 098 176 |

Seis ids distintos, seis faixas de blocos distintas, seis spans distintos, **um** digest
compartilhado. O Python confirma que os seis payloads são byte-idênticos e que cada span lido
do arquivo cru é exatamente o payload daquele tensor — igualdade provada, identidade
preservada, nenhuma deduplicação.

Na fixture commitada, o mesmo padrão em escala pequena: `tensor_id` 4 e 23, primeiros blocos
4 e 23, spans 19 800–19 864 e 23 146–23 210, digest `d2c74034…`, 36 uns em cada.

---

## 9. Consumo por janela

`read_window(container, index, start_row, output)`:

- `output.len()` precisa ser múltiplo de `side`; `rows = len / side`;
- `start_row + rows <= side`, senão `consumption`;
- o container precisa ainda carregar o mesmo tensor, com a mesma forma, o mesmo código de
  codec e o mesmo span de payload verificado, senão `consumption` ("the container is not
  the artifact this mask set was verified against");
- a leitura é uma única chamada `read_logical` sobre as linhas pedidas;
- **cada linha retornada é revalidada** (`check_pattern` com o índice absoluto da linha);
- `output` vazio é a operação neutra, aceita apenas com `start_row <= side`.

Contagem de bytes lidos, medida com um `RandomAccessSource` instrumentado:

| Leitura | Bytes lidos |
| --- | --- |
| 1 linha da fixture (8 B) | 8 |
| 1 linha de cada uma das 2 máscaras | 16 |
| máscara inteira da fixture (8×8) | 64 |
| mesma janela repetida | 64 outra vez (nenhum cache intermediário) |
| 1 linha da máscara real (2048 B) | 2 048 |
| janela vazia | 0 |
| varredura de evidência no artefato real (6 máscaras × `4+4+2` linhas) | 122 880 (`6 × 10 × 2048`), em 18 leituras |

Nenhuma alocação proporcional à máscara: a saída é do chamador; o módulo não guarda cópia.

---

## 10. Matriz de testes positivos e negativos

Cada exigência da missão, com o teste que a cobre e o resultado observado.

| # | Caso exigido | Teste | Observado |
| --- | --- | --- | --- |
| 1 | seis máscaras reais passam | `the_six_pythia_masks_verify_when_the_pinned_artifact_is_present` + `test_the_six_real_masks_verify_and_stay_six` | `side=2048`, 6 máscaras, `ones` e digest corretos |
| 2 | fixture commitada passa | `the_committed_fixture_masks_verify_and_keep_two_independent_identities` | 2 identidades, digest `d2c74034…` |
| 3 | máscara não triangular | `a_leaked_upper_triangle_cell…` / `test_a_leaked_upper_triangle_cell_is_refused_despite_a_valid_crc` | CRC válido; `v3_exit=1`; `manifest-unverified` |
| 4 | máscara invertida | `an_inverted_mask…` / `test_an_inverted_mask…` | recusado |
| 5 | dimensões incorretas | `a_non_square_or_odd_shape_is_refused`, `test_a_mask_of_the_wrong_shape_or_rank_is_refused[dims]` | recusado (`profile`/`source`) |
| 6 | rank incorreto | `a_rank_three_mask_is_refused`, `[rank3]`, `[rank2]` | recusado |
| 7 | dtype incorreto | `a_non_u8_mask_is_refused`, `test_a_mask_of_the_wrong_dtype_is_refused` | recusado |
| 8 | CRC recalculado com payload alterado | os quatro testes `…_with_a_valid_crc_is_refused` + `crc_records_ok` no Python | `verify_all()` Ok / CRC Ok e mesmo assim recusado |
| 9 | SHA incompatível | `a_mask_without_a_digest_is_refused_as_an_identity_failure`, `test_a_declared_digest_mismatch_is_refused` | recusado |
| 10 | divergência no `shared_group` | `test_a_divergent_shared_group_member_is_refused` | recusado (`shared_group_unequal`) |
| 11 | máscara ausente | `the_expected_member_count_is_enforced`, `test_a_verified_pair_can_still_fail_the_model_layer_count`, `test_the_six_real_masks_fail_the_layer_count_when_one_is_missing` | `mask-absent`, com **`v3_exit = 0`** |
| 12 | duplicação / referência ambígua | `duplicate_layer_indices_are_ambiguous`, `test_a_duplicated_mask_entry_is_refused`, `test_a_duplicated_layer_index_is_refused` | recusado |
| 13 | manifesto inválido | `a_mask_set_cannot_be_built_from_an_unverified_manifest`, `test_an_invalid_manifest_is_refused_before_anything_is_read` | `manifest-invalid` |
| 14 | manifesto não verificado | os casos de CRC válido acima, `the_container_without_a_manifest_is_not_consumable…`, `mask-leak.hpsi` | `manifest-unverified` |
| 15 | janela fora do domínio / buffer errado | `consumption_refuses_windows_that_leave_the_verified_set` | `consumption` |
| 16 | janela custa a janela | `a_window_reads_only_the_rows_it_returns` | 8, 16, 64, 2 048 B — exatos |

Casos adicionais fora da lista: lado acima de `MAX_MASK_SIDE` sem alocação, linha de
tamanho errado, linha fora da máscara, byte `255`, diagonal removida, máscara sem
`layer.index`, predicado com `base`/`dim`, máscara de classe diferente, máscara sem grupo.

**Contagem:** 18 testes unitários no módulo, 12 de integração, 19 de paridade Python = 49.

---

## 11. Benchmarks e memória

Protocolo: build `release` do exemplo, uma thread, `Instant::now()` por fase, mediana de 5–10
execuções, cache de arquivo quente, pico de working set por `GetProcessMemoryInfo` em
polling de 5 ms. Nada aqui é portável; o que é portável são as razões.

### 11.1 Artefato real de Pythia-70M (29 844 284 B, seis máscaras de 4 MiB)

| Fase | Mediana | Observação |
| --- | --- | --- |
| `verify_container` isolado (`v3_exit`) | 338–500 ms | leitura + 68 SHA-256 + 6 predicados + binding |
| `MaskSet::verify` (v3 de novo + máscaras) | **255 ms** (125–309 ms) | segunda execução, cache quente; 125 ms no modo memória |
| janelas de evidência (18 janelas, 122 880 B) | **5,9–6,2 ms** | ~20 MB/s, dominado pela revalidação linha a linha |
| parede do processo inteiro | 627 ms (min 565, máx 857) | inclui abertura, duas verificações e escrita do JSON |
| pico de working set (I/O direto) | **5,32 MiB** | mediana de 5 execuções |

Referência de CLI no mesmo host, mesmo artefato:

| Comando | Mediana | Pico |
| --- | --- | --- |
| `hpsi verify` | 442 ms | 3,94 MiB |
| `hpsi manifest-verify … --binding required` | 1 256 ms | 4,48 MiB |

O `manifest-verify` medido aqui é mais lento que os 428 ms de P0-4S; os números não são
comparáveis entre fases (build, cache e carga do host diferem) e a diferença não é atribuída
a esta fase, que não tocou o verificador.

### 11.2 Separação medido / estimado / teórico

- **Medido:** pico 5,32 MiB no caminho com I/O direto; 122 880 B de leitura para 60 linhas de
  evidência; 2 048 B por linha isolada; 125–309 ms de gate com cache quente (mediana 255 ms com I/O direto); 50 331 756 B
  lidos pelo gate quando o container está em memória (68 digests + 6 varreduras + a segunda
  verificação).
- **Estimado:** uma janela `[T, T]` completa com `T = 2048` custa 4 MiB de leitura e nenhuma
  alocação do módulo; o pico do processo continua dominado pela verificação, não pela janela.
- **Teórico:** `O(side)` de buffer durante a verificação, `O(1)` de temporários por leitura,
  `O(rows · side)` de bytes lidos por janela. Nenhuma medição contradiz.

O caso `real-memory` tem pico de 33,8 MiB porque o **harness de evidência** carrega o
container inteiro em um `Vec` para instrumentar leituras; isso não é o módulo. O caso
`--file-backed` é o que mede o caminho de produto.

---

## 12. Paridade Rust/Python

`tests/test_attention_mask_parity.py` (19 testes) usa `examples/mask_evidence.rs` como
driver e reconstrói tudo de forma independente em Python, a partir dos bytes crus do
container (`tools/manifest_v3_container_mutate.py`):

| Verificação | Rust | Python |
| --- | --- | --- |
| digest por máscara | `container.digest` | `hashlib.sha256(payload)` |
| população de uns | `scan_mask` | `payload.count(1)` |
| triângulo | `check_pattern` linha a linha | `triangular(payload, side)` |
| janelas | `read_window` | fatiamento do payload |
| identidade | `tensor_id`, blocos, span | offsets do diretório de tensores/blocos |
| CRC válido no negativo | `verify_all()` | `crc_records_ok()` |

As janelas comparadas são idênticas byte a byte (`hex`), nas 18 janelas do artefato real e
nas 6 da fixture. Os negativos com CRC refeito são recusados dos dois lados.

Comando: `python -m pytest tests/test_attention_mask_parity.py -q` → **19 passed** (3 min 52 s,
inclui build release do exemplo).

---

## 13. O que o v3 já fechava, e o que B2.3 acrescenta

Experimento desta fase (`.tmp-phase4/phaseB23-exp/`): mutações de documento com o container
**revinculado** à declaração nova, para que o plano `binding` não mascare o resultado.

| Mutação de documento | Resultado do v3 | Resultado do gate B2.3 |
| --- | --- | --- |
| remover `predicate` das duas máscaras | exit 2 — `v3.schema.rules` (`rules.require_predicates` must be true) | recusado |
| duplicar `layer.index` | exit 1 — `v3.profile.layer_mismatch` | recusado |
| remover `shared_group` | exit 1 — `v3.profile.shared_group_mismatch` | recusado |
| declarar máscara ausente inexistente | exit 1 — `v3.profile.absent_unexpected` | recusado |
| duplicar entrada de máscara | exit 1 — `v3.schema.duplicate_name` | recusado |
| forma/rank/dtype divergentes | exit 1 — `v3.source.shape_mismatch` / `dtype_mismatch` | recusado |
| **exigir 6 camadas de um modelo com 2** | **exit 0** | **`mask-absent`** |

Leitura honesta: o verificador v3, com o plano `profile`, já é forte o suficiente para
recusar todas as adulterações de **documento** testadas. As contribuições reais de B2.3 são:

1. **a barreira de sequência** — não existe caminho de código que consuma máscara sem
   `verify_container` em modo container e `binding required`; `hpsi verify` (CRC) não é
   aceito em lugar nenhum;
2. **a contagem de camadas** — o v3 não sabe quantas camadas o runtime espera; o gate exige
   `expected_members` e índices `0..n`;
3. **identidade por tensor e janela** — seis SHA-256 recalculados e revalidados por leitura,
   com prova de que a leitura custa a janela;
4. **defesa em profundidade** — se o predicado do documento for afrouxado em uma versão
   futura do contrato, a varredura semântica do módulo continua valendo.

Isso está registrado como limitação de valor, não como defeito: a missão pediu as duas
camadas, e as duas existem.

---

## 14. Gates executados

### 14.1 Comandos e resultados

| Gate | Comando | Resultado |
| --- | --- | --- |
| Formatação | `cargo fmt --all -- --check` | limpo |
| Rust, workspace, todos os alvos | `cargo test --workspace --all-targets` | **exit 0** — 32 alvos de teste, **478 passed**, 0 failed, 1 ignored |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` | zero |
| Python, suíte inteira | `python -m pytest tests -q` | **exit 0** — **752 passed** em 5 min 36 s |
| Casos dourados | `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` |
| Licenças/advisories | `cargo deny check` | `advisories ok, bans ok, licenses ok, sources ok` (aviso preexistente `license-not-encountered: Unicode-3.0`) |

Baseline de B2.2: 448 Rust, 733 Python, 74 dourados. Delta: **+30 Rust** (18 unitários +
12 de integração), **+19 Python**, 74 inalterado. Nenhum teste preexistente mudou de
resultado; nenhuma fixture dourada foi tocada.

Nota operacional: uma primeira execução de `python -m pytest tests -q` produziu 17 falhas e
54 erros porque o `PATH` do processo não continha `~/.cargo/bin`, e os testes que chamam
`cargo run` não conseguiam resolver o executável (o erro do `subprocess` foi
`FileNotFoundError: shell not found`). Reexecutada com o `PATH` correto, a suíte passou
inteira. É condição do ambiente de execução, não do repositório; os testes de B2.2 têm a
mesma dependência.

### 14.2 Medições

`python .tmp-phase4/phaseB23/measure.py` → `measurements.json` (§11). Cinco execuções no
artefato real, dez na fixture, três no modo memória, três por comando de CLI.

### 14.3 Itens não rastreados ao final

| Item | Natureza |
| --- | --- |
| os **55** preexistentes | preservados, intocados |
| `.tmp-phase4/phaseB23/` | medições, evidências por caso, `measure.py` |
| `.tmp-phase4/phaseB23-exp/` | pares documento+container do experimento de §13 |
| `.tmp-phase4/phaseB23-build.log` | log de build |
| `.tmp-phase4/phaseB23-pytest.log` | log da suíte Python |
| `.tmp-phase4/phaseB23-real-filebacked.json` | evidência avulsa do artefato real |

Total: **60** não rastreados no fim (55 + 5). Nenhum `git add -A`. Nenhum `push`, `merge`,
`rebase`, `reset`, `clean`, `tag`, `release`, publicação ou deploy.

---

## 15. Git

| Ordem | SHA | Assunto |
| --- | --- | --- |
| 1 | `52446e5` | `feat(mask): validação e consumo de máscaras causais` |
| 2 | `a25296e` | `test(mask): positivos, negativos e independência das máscaras` |
| 3 | `0c75dad` | `test(mask): paridade cross-language e evidência de janelas` |
| 4 | este commit | `docs(b2.3): validação e consumo seguro das máscaras` |

Diffstat acumulado contra a base `909235e` (sem este relatório):

```
 crates/hpsi-ops/examples/mask_evidence.rs          |  261 +++++
 crates/hpsi-ops/src/attention_mask.rs              | 1217 ++++++++++++++++++++
 crates/hpsi-ops/src/lib.rs                         |    2 +
 crates/hpsi-ops/src/orientation/manifest_v3/mod.rs |   10 +-
 crates/hpsi-ops/tests/attention_mask.rs            |  565 +++++++++
 tests/test_attention_mask_parity.py                |  460 +++++++++
 6 files changed, 2510 insertions(+), 5 deletions(-)
```

As 5 linhas removidas em `manifest_v3/mod.rs` são a consolidação de imports: `Entry`,
`LayerRef` e `Predicate` passam a ser reexportados (necessários para o tipo público
`MaskSet::verify` e para os testes unitários) e `Artifact` entra na reexportação de
`container`. Nenhuma linha de lógica do verificador mudou, nenhum código normativo foi
adicionado ou removido.

---

## 16. Limitações

1. **Um host, um build.** Windows, `rustc` 1.85.0, release. Os tempos não são portáveis. A
   dispersão é alta (parede do artefato real: 565–857 ms; `hpsi verify`: até 11,6 s em uma
   execução, mediana 442 ms).
2. **O artefato real é scratch não rastreado.** Os testes dos seis casos reais são pulados
   (`eprintln` explícito no Rust, `skipif` no Python) quando
   `.tmp-phase4/phaseV3R/pythia94.hpsi` não existe. A fixture commitada de duas máscaras
   cobre o mesmo caminho em escala pequena; nenhum teste baixa modelo.
3. **A maior parte dos negativos é recusada pelo v3, não pelo módulo.** Medido e registrado
   em §13. A contribuição verificável de B2.3 é a barreira, a contagem de camadas e a
   identidade/janela por tensor.
4. **A validação é uma varredura, não um digest.** `scan_mask` relê os 4 MiB de cada máscara
   (24 MiB no total) na verificação; é o preço de validar semântica célula a célula, e está
   incluído nos 125–309 ms medidos.
5. **O gate reexecuta a verificação.** `MaskSet::verify` chama `verify_container` por conta
   própria; quem já verificou o mesmo par paga a verificação duas vezes. Não há API para
   reaproveitar um `Report`, de propósito: aceitar um relatório de fora reabriria a porta
   que a fase fecha.
6. **`config_file` ausente é um achado, não uma violação.** `v3.source.config_file_unverified`
   é *finding* por contrato; a suíte aceita um `MaskSet` sem o config e registra isso em
   `a_mask_set_cannot_be_built_from_an_unverified_manifest`. O config não carrega semântica
   de máscara.
7. **Sem medição de atenção.** Nenhum consumidor de atenção existe; este módulo entrega a
   leitura validada da máscara, não um kernel de atenção nem uma taxa de tokens.
8. **`shared_group_unequal` continua ancorado no primeiro membro.** A atribuição de culpa
   registrada em P0-4S §3.4 não foi alterada; o módulo complementa com `sha256` por tensor.
9. **Não há CLI nova.** O caminho de produto é a biblioteca; a evidência usa um exemplo. Uma
   decisão de expor `hpsi mask-verify` pertence a uma fase de CLI, não a B2.3.

---

## 17. Critérios de saída e veredito

| # | Critério da missão | Evidência | Estado |
| --- | --- | --- | --- |
| 1 | As seis máscaras reais passam | §8, testes Rust e Python | cumprido |
| 2 | Validação semântica integral | §6, `scan_mask` + `check_pattern`, 2048/2048 linhas | cumprido |
| 3 | Independência preservada | §8, seis ids/blocos/spans, sem dedup | cumprido |
| 4 | `shared_group` e identidade comprovados | §7, seis SHA-256 recalculados iguais ao declarado | cumprido |
| 5 | Consumo bloqueado sem manifesto verificado | §4, `MaskSet` sem outro construtor; `hpsi verify` exit 0 recusado | cumprido |
| 6 | Negativos rejeitados corretamente | §10, 16 categorias, 49 testes | cumprido |
| 7 | Nenhuma alocação insegura | `unsafe_code = forbid`; `try_reserve_exact`; um `expect` guardado; sem índice direto | cumprido |
| 8 | Paridade aplicável | §12, 19 testes, janelas byte a byte | cumprido |
| 9 | Suítes existentes verdes | §14, 478 Rust / 752 Python / 74 dourados | cumprido |
| 10 | Limites de escopo | sem matvec, inferência, loader, B2.4, dedup, formato/contratos | cumprido |

### `B2_3_PASS`

As seis máscaras reais de Pythia-70M verificam com padrão triangular integral, digest
`83dd5f1a…` nas seis, `2 098 176` uns em cada e seis identidades independentes provadas por
`tensor_id`, faixa de blocos e span de payload. O consumo é impossível sem a verificação
completa do manifesto em modo container e `binding required`, impossível com contagem de
camadas diferente da exigida, e cada janela lida é revalidada e custa exatamente a janela.
Os negativos exigidos pela missão são todos recusados, inclusive os que passam em
`hpsi verify` com CRC32C recalculado. Os 74 casos dourados permanecem idênticos, e nenhuma
suíte preexistente mudou de resultado.

A ressalva registrada em §13 — a maior parte dos negativos de documento já ser recusada pelo
plano `profile` do v3 — não desloca o veredito: a missão pediu validação estrutural,
semântica, de identidade e de `shared_group` antes de qualquer consumo, e essa validação
existe, é independente do relatório e é medida. O que ela **não** faz está escrito em §16.

**B2.3 encerrado. B2.4 não iniciado. GPT-NeoX permanece `UNSUPPORTED`.**
