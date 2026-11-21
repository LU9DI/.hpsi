# HPSI v0.2 — B2.5: loader seguro e validação de limites

**Data:** 2026-11-20
**Fase:** B2.5 (portão 6 de P0-4S)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base (HEAD de entrada):** `443927a3bdcd81908cd3f0a60d7a4c0a7950cc63` — `docs(b2.4): auditoria de TOCTOU e imutabilidade do MaskSet`
**Veredito:** **`B2_5_PASS`**

---

## 0. Resumo executivo

Não existia loader. Existiam três afirmações independentes e nenhum ponto que as
juntasse:

| Camada | Decide | Não pode decidir |
| --- | --- | --- |
| parser (`hpsi-format`) | o arquivo é estruturalmente um contêiner v0.1 | se os bytes significam o que dizem |
| verificador (`manifest_v3`) | o contêiner corresponde ao documento | se o modelo executa corretamente |
| **loader (esta fase)** | o que é residente, qual orçamento, quando recusar | semântica de atenção, correção numérica |

B2.5 implementa esse terceiro ponto como `hpsi_ops::loader::SafeLoader`, com uma
ordem estrita de portões em que **nenhum byte de payload é lido antes de a
estrutura, as dimensões, a âncora de forma e o manifesto terem sido decididos**, e
em que uma falha em qualquer portão devolve `Err` — não existe `LoadedModel`
parcialmente construído.

O buraco medido em P0-4S §6.3 (tensor `Opaque` com `dims[0] = 2^40`, sem
`source_shape`, sem documento v3, `verify exit 0`) foi reproduzido dentro da suíte e
fechado: `ModelReader` + `verify_all` continuam aceitando o arquivo — o que é
correto, porque CRC32C não é semântica — e o loader o recusa antes de ler um byte
de payload.

O que foi entregue, em números:

- **1.315 linhas** de `crates/hpsi-ops/src/loader.rs` (implementação + 5 testes
  unitários), **1.225 linhas** de suíte adversarial (**32 testes**), **350 linhas**
  de instrumentação de medição.
- **531 testes Rust** (base 494), **753 testes Python** (inalterado), **74 casos
  dourados** (inalterados), `clippy` e `rustfmt` limpos.
- Pico de working set de uma carga real de Pythia-70M: **34 033 664 B = 32,46 MiB**
  para **25 247 852 B = 24,08 MiB** residentes, contra um orçamento declarado de
  **256 MiB**.
- Custo total de uma carga: **936,3 ms** (mediana de 5 execuções, `--release`),
  dos quais **922,7 ms** são verificação de manifesto e snapshot de máscara — ou
  seja, 98,6% do tempo é provar, não carregar.

Nada foi deduplicado, nenhum contrato v1/v2 mudou, nenhum codec novo entrou, o
kernel de B2.1 não foi tocado, GPT-NeoX continua `UNSUPPORTED`, e nenhum artefato
foi baixado.

---

## 1. Base, pré-check e estado do repositório

Verificado antes de qualquer escrita:

| Item | Valor observado |
| --- | --- |
| `git rev-parse --abbrev-ref HEAD` | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| `git rev-parse HEAD` | `443927a3bdcd81908cd3f0a60d7a4c0a7950cc63` |
| HEAD esperado do registro de B2.4 | `443927a3bdcd81908cd3f0a60d7a4c0a7950cc63` |
| Índice rastreado | limpo (0 modificados) |
| Não rastreados | 61 entradas, todas pré-existentes |
| Stashes | nenhum |

O HEAD coincidia com o commit do relatório de B2.4, como exigido. Os 61 não
rastreados (` .tmp-phase4/*`, `fuzz/coverage/`, `prepare_gpt2_test.py`, os três
`.bak` de 2026-11-04) foram preservados: nenhum `git add` os tocou, e nenhum
comando destrutivo foi executado.

Ao final, os não rastreados são **62**: os 61 anteriores mais
`.tmp-phase4/phaseB25/` (saída de medição desta fase).

---

## 2. Auditoria: o que o parser já garantia, e o que faltava

### 2.1 Garantias herdadas (não reimplementadas)

`ModelReader::open` já valida, antes de qualquer leitura de payload: IDs
estritamente crescentes; `name_ref` dentro do metadata; `logical_nbytes` e `rank`
contra os limites; faixas de blocos contíguas cobrindo exatamente o diretório;
`logical_offset` contíguo por tensor; cobertura de blocos igual a
`logical_nbytes`; payload dentro da região; `payload_length ≤ 64 MiB` por bloco;
`RAW` com `payload_length == logical_length`; sobreposição de payload (inclusive
intervalo curto aninhado em longo); cobertura de integridade; ciclos de referência.
Em `tensor.rs`, dimensões ativas não nulas, inativas nulas, contagem de elementos
com `checked_mul`, bits por elemento com `checked_mul`, e
`expected_bytes == logical_nbytes` — **exceto** para `DType::Opaque`.

O loader **não** repete essas checagens. Ele as pressupõe e acrescenta o que elas
não podem dar: semântica, orçamento e política.

### 2.2 A lacuna que o loader precisava fechar

P0-4S §6.3 mediu seis cenários. O único com `verify exit 0` é este:

> tensor `Opaque` isolado, `dims[0] = 2^40`, proveniência **sem** `source_shape`,
> contêiner **sem** documento v3 → **`verify exit 0`**

A obrigação registrada lá é textual: *"nenhuma dimensão é confiável sem (a)
`expected_bytes == logical_nbytes` do formato, ou (b) `source_shape` da
proveniência, ou (c) o documento v3. Para `Opaque`, (b) ou (c) são obrigatórios."*

O loader implementa exatamente essa disjunção como `ShapeAnchor`:

```rust
pub enum ShapeAnchor {
    /// The dtype's byte count and `logical_nbytes` agree: the format proved it.
    DtypeBytes,
    /// The v3 document declares the shape (`shape`, `rank`, `dtype`).
    Manifest,
    /// The provenance anchor declares `source_shape`, and the document is silent.
    Provenance,
}
```

`resolve_anchor` recusa `Opaque` quando não há nem `Manifest` nem `Provenance`, e
limita toda âncora como qualquer outra afirmação de forma (uma âncora com `2^40`
é recusada como `Limits`, não aceita por ser "só uma âncora").

Uma sutileza deliberada: `resolve_anchor` **não exige que as âncoras concordem**.
Para um tensor VQ, `store` pode ser `[rows, cols]` empacotado e a proveniência
`source_shape` pode ser a forma desempacotada; exigir igualdade recusaria o
artefato real por uma razão que não é um defeito. Cada âncora é limitada
individualmente, e a concordância é matéria do verificador v3
(`v3.source.shape_mismatch`), que roda depois.

### 2.3 Produtos e dimensões auditados

| Grandeza | Onde é limitada | Como |
| --- | --- | --- |
| dimensões × dtype → bytes | `hpsi-format::tensor` | `checked_mul` do produto, depois `bits_per_element` |
| elementos de qualquer forma | `LoaderLimits::max_elements_per_tensor` | `bound_elements` com `try_fold` + `checked_mul` |
| `logical_nbytes` por tensor | `max_bytes_per_tensor` | traduzido para `ReaderLimits::max_tensor_logical_bytes` |
| payload por bloco | `max_payload_bytes_per_block` | idem, `ReaderLimits` |
| contagem de tensores/blocos | `max_tensors` / `max_blocks` | idem, `ReaderLimits` |
| bytes de diretório | `max_directory_bytes` | idem, `max_total_directory_bytes` |
| bytes de metadado | `max_metadata_bytes` | idem |
| tamanho do arquivo | `max_file_bytes` | idem |
| documento v3 | `max_manifest_bytes` | antes de `parse` |
| total residente | `max_resident_bytes` | projetado antes da 1ª leitura, checado de novo a cada payload |

---

## 3. Desenho: a ordem dos portões

```
load(document, source, config)
 │
 ├─ 0  tamanho do documento ≤ max_manifest_bytes          → Limits
 ├─ 1  ModelReader::open com limites do perfil            → Container | Limits
 │      (cabeçalho, metadados, diretórios: ainda nenhum payload)
 ├─ 2  parse(document)                                    → Manifest
 ├─ 3  plan():                                            → Limits | Anchor | Missing | Ambiguous | Identity | Budget
 │      3.1  nome duplicado no documento?
 │      3.2  para CADA fonte do contêiner (mesmo as que o documento omite):
 │             limite de source_shape da proveniência
 │             limite de logical_nbytes
 │             limite de shape do contêiner
 │             resolve_anchor(dtype, shape, doc_shape, prov_shape)
 │      3.3  para cada entrada do documento:
 │             achado no contêiner? senão Missing
 │             codec RAW? senão Container
 │             disposição quantize_vq → QuantizedSource (nunca carregado)
 │             sha256 declarado? senão Identity
 │             total projetado ≤ max_resident_bytes? senão Budget
 ├─ 4  verify_container(..., BindingMode::Required)        → Manifest
 │      e o contêiner precisa DECLARAR o manifesto verificado
 ├─ 5  MaskSet::verify (B2.4)                              → Mask
 ├─ 6  para cada payload: 1 leitura, 1 digest, 1 dono      → Origin | Identity | Budget
 └─ 7  índice de nomes                                     → Ambiguous
```

Três propriedades do desenho merecem registro:

**Passo 3.2 roda sobre as fontes do contêiner, não sobre o documento.** É o que
torna o fechamento de P0-4S §6.3 independente das regras do verificador: uma fonte
que o documento não menciona não pode escapar do limite de 2^32 elementos só
porque nenhuma entrada a descreve. O teste
`the_container_is_bounded_even_for_tensors_the_document_omits` é esse caminho.

**O passo 4 exige `summary.declared`.** `verify_container` tem
`BindingMode::Optional`, e `legacy.hpsi` passa por ele. O loader não usa optional:
um contêiner que não declara o manifesto contra o qual foi verificado não tem
identidade, e carregá-lo seria consumir bytes cuja origem ninguém afirmou.

**O passo 6 é a única leitura de payload do loader.** Medido: 62 leituras para 62
tensores no Pythia, 22 para 22 na fixture. O `LoadingEvidence` conta as leituras
que o *loader* faz separadamente das que a verificação e o snapshot já fizeram.

---

## 4. Ameaças e controles

Cada linha é uma ameaça nomeada, o controle que a recusa, e o teste que a prova.
Nenhum teste depende de tempo, sleep ou escalonamento: limites são exercitados
configurando-os, falhas de I/O são injetadas por contagem de leitura, e o ataque é
uma reescrita de bytes em memória.

| # | Ameaça | Controle | Teste |
| --- | --- | --- | --- |
| 1 | Dimensões absurdas (`u64::MAX`) fazem o produto transbordar e virar um tamanho pequeno | `checked_mul` no produto do formato; `bound_elements` com `try_fold` + `checked_mul` no loader | `extreme_dimensions_are_refused_before_any_payload_is_read`, `an_element_count_that_overflows_is_an_error_and_not_a_wrap` |
| 2 | Rank acima do conceito do contêiner | `max_rank` do formato, rebaixável pelo perfil | `a_rank_above_the_format_ceiling_is_refused`, `the_loader_profile_can_lower_the_rank_ceiling_below_the_format_ceiling` |
| 3 | `dtype` incompatível com o tamanho declarado | `expected_bytes == logical_nbytes`, exceto `Opaque`; `Opaque` cai na âncora | `a_dtype_incompatible_with_the_declared_size_is_refused` |
| 4 | Payload mais curto do que os diretórios exigem | `file_size` e `validate_regions` do formato | `a_payload_shorter_than_the_directories_require_is_refused` |
| 5 | Payload acima do orçamento do perfil | `max_bytes_per_tensor` traduzido ao formato; nada é lido | `a_payload_above_the_profile_is_refused_before_it_is_read` |
| 6 | Offset/length de bloco fora da região de payload | `validate_payload_ranges` + `checked_add` | `an_offset_outside_the_payload_region_is_refused`, `a_payload_length_above_the_profile_per_block_ceiling_is_refused` |
| 7 | Contagens de tensores/blocos gigantes (bomba de diretório) | `max_tensors`/`max_blocks` recusados enquanto o cabeçalho é lido | `excessive_counts_are_refused_by_the_profile_and_not_by_the_file` |
| 8 | Documento v3 gigante (bomba de JSON) | `max_manifest_bytes` antes de `parse` | `a_document_above_the_profile_is_refused_before_it_is_parsed` |
| 9 | Documento contraditório: nome duplicado, digest ausente | `parse` recusa duplicata; loader recusa `Identity` sem `sha256` | `a_document_that_declares_one_tensor_twice_is_ambiguous`, `a_document_entry_without_a_digest_is_refused_as_an_identity_failure` |
| 10 | `Opaque` sem âncora: dimensão é afirmação não verificada (P0-4S §6.3) | `resolve_anchor` exige `Manifest` ou `Provenance` | `an_opaque_tensor_with_no_anchor_is_refused` |
| 11 | `Opaque` com âncora inválida: a âncora também é uma afirmação | `bound_elements` sobre `source_shape` da proveniência | `an_opaque_tensor_with_an_invalid_anchor_is_refused` |
| 12 | Manifesto ausente ou inválido no caminho v3 | `BindingMode::Required` + `summary.declared` obrigatório | `a_container_without_a_manifest_cannot_be_loaded`, `a_malformed_document_is_refused_before_the_container_is_consulted`, `the_container_that_declares_no_manifest_still_verifies_in_optional_mode_but_not_here` |
| 13 | Referências duplicadas/ambíguas na proveniência | `ContainerSource::duplicate_names()` → `Ambiguous` | `duplicate_provenance_names_are_ambiguous` |
| 14 | Falha de I/O no meio de um payload | `MaskFailure::Origin` / `LoadFailure::Origin`; o buffer é local e é descartado | `a_partial_read_produces_no_model`, `an_io_failure_on_a_late_payload_leaves_nothing_consumable` |
| 15 | Estouro do orçamento residente | projeção antes da 1ª leitura + checagem incremental por payload | `a_budget_refusal_is_not_an_allocation_failure`, `the_resident_ceiling_defaults_to_the_b2_4_bound_and_is_enforced` |
| 16 | Dado parcialmente carregado consumível após erro | o tipo não tem construtor parcial; `load` devolve `Result<LoadedModel, _>` | `a_failed_load_leaves_no_structure_behind_and_no_bytes_read_afterwards` |
| 17 | Bytes diferentes dos validados por substituição de conteúdo (B2.4) | `MaskSet` é imutável e o loader o consome sem reabrir a origem | `the_mask_set_keeps_b2_4_ownership_and_is_not_copied_twice` |
| 18 | Instrumentação alterando o resultado | `load` = `load_measured` sem os relógios | `the_measured_entry_point_loads_exactly_what_the_plain_one_does` |

### 4.1 O fechamento de P0-4S §6.3, medido de novo

`the_measured_p0_4s_hole_is_closed_at_the_loader_boundary` reconstrói o cenário
exato com o `ModelWriter` e afirma duas coisas em sequência:

```rust
// 1. a integridade aceita: CRC32C não é semântica
let reader = RawReader::open(source, &ReaderLimits::default()).expect("o parser aceita");
assert!(reader.verify_all().is_ok());

// 2. o loader recusa, antes de ler um byte de payload
let error = load_synthetic(container).expect_err("o loader deve recusar P0-4S §6.3");
assert_eq!(error.failure, LoadFailure::Limits);   // 2^40 > 2^32
```

A primeira asserção não é uma regressão a corrigir: o parser está certo em aceitar
um arquivo estruturalmente válido. A segunda é a obrigação que faltava.

---

## 5. Limites: o perfil de runtime é independente do arquivo

`LoaderLimits::default()` — um perfil de **runtime**, não de formato. O loader só
pode **apertar** os limites do formato, nunca afrouxá-los: `reader_limits()`
traduz cada campo com `min()` contra `ReaderLimits::default()`. Um operador não
consegue, por configuração, desligar uma garantia estrutural.

| Campo | Padrão | Referência medida |
| --- | --- | --- |
| `max_file_bytes` | 1 GiB | Pythia-70M: 29 844 284 B |
| `max_manifest_bytes` | 64 MiB | contrato v3 (`MAX_MANIFEST_BYTES`) |
| `max_metadata_bytes` | 16 MiB | igual ao formato |
| `max_tensors` | 4 096 | Pythia: 120 físicos; GPT-NeoX 44 camadas: ~1 060 |
| `max_blocks` | 65 536 | Pythia: 1 474; 44 camadas: ~11 000 |
| `max_directory_bytes` | 64 MiB | formato permite 2 GiB |
| `max_bytes_per_tensor` | 64 MiB | Pythia: 4 MiB (uma máscara) |
| `max_elements_per_tensor` | 2^32 | Pythia: 25 755 648 (embedding) — e recusa os 2^40 de §6.3 |
| `max_payload_bytes_per_block` | 4 MiB | Pythia: 65 536 B |
| `max_rank` | 8 | formato: 8 |
| `max_resident_bytes` | **256 MiB** = `MAX_SNAPSHOT_BYTES` de B2.4 | Pythia: 24,08 MiB |

`MAX_RESIDENT_BYTES` é o mesmo número de `MAX_SNAPSHOT_BYTES` por uma razão: o
conjunto de máscaras é a maior estrutura residente única, e um único teto cobre
os dois em vez de dois tetos que podem divergir.

Os dois orçamentos são **separados** de propósito: `max_bytes_per_tensor` não
reescreve `max_payload_bytes_per_block` (um tensor é pelo menos um bloco, mas o
teto por tensor é uma política de memória e o teto por bloco é uma política de
leitura). O teste unitário
`the_profile_can_only_lower_the_format_ceilings` fixa isso.

---

## 6. Testes

### 6.1 Suíte adversarial — `crates/hpsi-ops/tests/loader.rs` (32 testes)

Duas classes de fixture:

- o contêiner comitado `tests/fixtures/manifest_v3/container/containers/bound.hpsi`,
  reescrito **em memória** nos offsets do cabeçalho (`tensor_count` em 48,
  `block_count` em 64), da entrada de tensor (128 B: rank em 4, dtype em 5,
  `logical_nbytes` em 24, dimensões em 32) e da entrada de bloco (64 B:
  `payload_offset` em 32, `payload_length` em 40). Cada ataque é um delta pequeno
  sobre um contêiner que de resto verifica;
- contêineres sintéticos escritos por `hpsi_format::ModelWriter`, para o que a
  fixture não consegue expressar (um `Opaque` com `2^40` e sem âncora; proveniência
  com nome duplicado).

Mapa dos 16 cenários exigidos para os testes:

| Cenário exigido | Teste |
| --- | --- |
| dimensões extremas | 4, 5 (`extreme_dimensions…`, `an_element_count_that_overflows…`) |
| rank incompatível | 6, 7 |
| dtype × payload incompatível | 8 |
| payload curto | 9 |
| payload longo / acima do perfil | 10, 12 |
| offset/length fora dos limites | 11 |
| contagens excessivas de tensores/blocos | 13 |
| documento acima do limite | 14 |
| metadados contraditórios | 15, 16, 24 |
| `Opaque` sem âncora | 18, 20 |
| `Opaque` com âncora inválida | 19 |
| manifesto ausente/inválido no caminho v3 | 21, 22, 31 |
| referências duplicadas/ambíguas | 24 |
| leitura/alocação parcial | 25, 26, 27 |
| limite de snapshot | 28 |
| nenhum dado parcial consumível após erro | 29, 30 |

Lista completa, na ordem do arquivo:

1. `the_committed_fixture_loads_with_its_masks_and_one_copy_of_every_payload`
2. `a_quantized_source_is_reported_and_never_loaded_as_a_payload`
3. `the_real_pythia_model_loads_within_the_profile`
4. `extreme_dimensions_are_refused_before_any_payload_is_read`
5. `an_element_count_that_overflows_is_an_error_and_not_a_wrap`
6. `a_rank_above_the_format_ceiling_is_refused`
7. `the_loader_profile_can_lower_the_rank_ceiling_below_the_format_ceiling`
8. `a_dtype_incompatible_with_the_declared_size_is_refused`
9. `a_payload_shorter_than_the_directories_require_is_refused`
10. `a_payload_above_the_profile_is_refused_before_it_is_read`
11. `an_offset_outside_the_payload_region_is_refused`
12. `a_payload_length_above_the_profile_per_block_ceiling_is_refused`
13. `excessive_counts_are_refused_by_the_profile_and_not_by_the_file`
14. `a_document_above_the_profile_is_refused_before_it_is_parsed`
15. `a_document_that_declares_one_tensor_twice_is_ambiguous`
16. `a_document_entry_without_a_digest_is_refused_as_an_identity_failure`
17. `the_container_is_bounded_even_for_tensors_the_document_omits`
18. `an_opaque_tensor_with_no_anchor_is_refused`
19. `an_opaque_tensor_with_an_invalid_anchor_is_refused`
20. `the_measured_p0_4s_hole_is_closed_at_the_loader_boundary`
21. `a_container_without_a_manifest_cannot_be_loaded`
22. `a_malformed_document_is_refused_before_the_container_is_consulted`
23. `the_manifest_gate_runs_before_any_snapshot_is_taken`
24. `duplicate_provenance_names_are_ambiguous`
25. `a_partial_read_produces_no_model`
26. `an_io_failure_on_a_late_payload_leaves_nothing_consumable`
27. `a_budget_refusal_is_not_an_allocation_failure`
28. `the_resident_ceiling_defaults_to_the_b2_4_bound_and_is_enforced`
29. `a_failed_load_leaves_no_structure_behind_and_no_bytes_read_afterwards`
30. `the_mask_set_keeps_b2_4_ownership_and_is_not_copied_twice`
31. `the_container_that_declares_no_manifest_still_verifies_in_optional_mode_but_not_here`
32. `the_measured_entry_point_loads_exactly_what_the_plain_one_does`

### 6.2 Testes unitários — `loader.rs`, módulo `tests` (5 testes)

1. `the_profile_can_only_lower_the_format_ceilings` — cada campo traduzido é
   `min()` contra o formato; um perfil generoso não eleva nada; e o teto por
   tensor não reescreve o teto por bloco.
2. `the_default_resident_ceiling_is_the_b2_4_snapshot_ceiling`.
3. `the_element_bound_refuses_overflow_and_extremes` — `u64::MAX × 2` recusa por
   overflow, `2^33` recusa por limite, rank 0 vale 1 elemento.
4. `a_format_limit_is_attributed_to_the_profile_and_not_to_corruption` —
   `FormatError::LimitExceeded` → `Limits`; todo o resto → `Container`.
5. `the_vocabularies_overlap_exactly_where_they_should` — os quatro `dtype` que o
   documento sabe nomear; `Mask` é a única classe que não é payload.

### 6.3 Determinismo

Nenhum teste dorme, mede tempo ou depende de escalonamento. O que poderia ser
temporal é substituído por:

- falha de I/O **injetada por índice de leitura** (`ProbeSource::poison_from`),
  não por atraso;
- orçamento exercitado **configurando-o**, até o byte (`residente - 1` recusa,
  `residente` aceita, `+1` aceita);
- concorrência, onde houver, por threads joinadas (B2.4).

O único `std::thread` no arquivo de exemplo é o medidor externo; a suíte não usa
threads.

---

## 7. Medições

### 7.1 Método

Instrumentação dentro do loader (`SafeLoader::load_measured` → `LoadPhases`), com
relógios em volta de cada estágio **no estágio que o executa**, e contadores de
bytes incrementados pela leitura que os realiza. Nenhum número desta seção é uma
subtração de duas outras medições.

`LoadPhases` reporta `total_nanos` e cada estágio; a diferença entre eles é o
índice de nomes e as cópias para o modelo, e é reportada como resto, não atribuída
a um estágio que não a fez.

Um invólucro de `RandomAccessSource` (`examples/loader_evidence.rs`) conta as
leituras do processo inteiro e as separa em "antes" e "depois" do início da região
de payload, o que distingue as leituras do loader das que a verificação v3 e o
snapshot de B2.4 já fazem.

Comandos:

```bash
cargo build -q --release -p hpsi-ops --example loader_evidence
./target/release/examples/loader_evidence.exe fixture     # 5 execuções
./target/release/examples/loader_evidence.exe pythia      # 5 execuções
./target/release/examples/loader_evidence.exe pythia load # 1 carga isolada
```

As saídas brutas estão em `.tmp-phase4/phaseB25/` (não rastreado):
`fixture-run1..5.json`, `pythia-run1..5.json`, `ws-pythia-*.json`.

### 7.2 Tempo por estágio — `--release`, mediana de 5 execuções

`fixture` (`bound.hpsi`, 26 492 B, 2 máscaras, 22 tensores):

| Estágio | Mediana | mín | máx |
| --- | --- | --- | --- |
| `open` (cabeçalho + metadados + diretórios + parse do documento) | 1,778 ms | 1,128 | 1,950 |
| `plan` (limites de dimensão + âncoras) | 0,052 ms | 0,047 | 0,115 |
| `verify` (v3 quatro planos) | 3,606 ms | 1,536 | 6,321 |
| `mask` (snapshot + verificação B2.4) | 2,140 ms | 1,209 | 2,341 |
| `payload` (22 leituras + digests) | 0,251 ms | 0,150 | 0,294 |
| **total** | **7,420 ms** | 5,040 | 10,988 |

`pythia` (`.tmp-phase4/phaseV3R/pythia94.hpsi`, 29 844 284 B, 6 máscaras, 62
tensores carregados, 26 fontes quantizadas):

| Estágio | Mediana | mín | máx |
| --- | --- | --- | --- |
| `open` | 3,237 ms | 2,556 | 6,016 |
| `plan` | 0,142 ms | 0,120 | 0,350 |
| `verify` | 425,841 ms | 337,168 | 469,136 |
| `mask` | 496,878 ms | 438,464 | 571,237 |
| `payload` | 1,237 ms | 1,139 | 2,489 |
| **total** | **936,259 ms** | 824,459 | 1 017,471 |

Leitura: **98,6% do tempo é provar** (425,8 + 496,9 = 922,7 ms de 936,3 ms), e
1,2 ms são a leitura materializada. Isso é o desenho funcionando — o custo está
onde a garantia está, não na cópia.

### 7.3 Memória

Pico de working set medido **de fora do processo** (`Win32_Process` via
`System.Diagnostics.Process`, amostragem a cada 1 ms com `Refresh()`; o valor é um
high-water mark amostrado e monotônico, não um pico instantâneo garantido).

Comando (o script está em `%TEMP%` e não é entregável):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File peakws.ps1 pythia load
```

| Execução | Pico observado | O que está vivo |
| --- | --- | --- |
| `open` (só parser) | 3 465 216 B = 3,30 MiB | diretórios + metadados |
| `verify` (parser + v3) | 4 567 040 B = 4,36 MiB | + relatório v3 (digests transmitidos em buffer de 64 KiB) |
| `masks` (só o conjunto B2.4) | 29 675 520 B = 28,30 MiB | 24 MiB de snapshot + base |
| **`load` (uma carga completa)** | **34 033 664 B = 32,46 MiB** | snapshot de 24 MiB + 80 KiB de payloads + base |

Razões que importam:

- **32,46 MiB para 24,08 MiB residentes = 1,348×.** O excedente é o transiente do
  `Vec<u8>` → `Arc<[u8]>` do snapshot (uma cópia por máscara, 4 MiB) e a base do
  processo. Não há segunda cópia residente: `resident_bytes()` é exatamente
  `snapshot_bytes() + Σ payloads`, e o teste
  `the_committed_fixture_loads_with_its_masks_and_one_copy_of_every_payload`
  afirma essa igualdade.
- **O pico é do loader, não do instrumento.** O exemplo lê oito bytes do
  cabeçalho, nunca o arquivo inteiro: ler 29,8 MB para descobrir o offset do
  payload teria colocado o tamanho do contêiner no high-water mark. E o modo
  `load` faz uma única carga; o modo `full` faz quatro e mede 59,8 MiB, o que é
  um artefato do exemplo (dois modelos vivos), não do loader.
- **Orçamento declarado 256 MiB, uso 24,08 MiB → folga de 10,6×.** Um
  GPT-NeoX de 44 camadas teria 44 × 4 MiB = 176 MiB de máscaras e continuaria
  dentro do teto; 64 camadas (256 MiB) não.

`fixture`: pico de 4 407 296 B = 4,20 MiB, dominado pela base do processo
(1,69 MiB só no `open`). Os picos por estágio da fixture ficaram abaixo da
granularidade da amostragem (o processo termina em ~7 ms) e por isso não são
reportados: um número que a amostragem não viu não é uma medição.

### 7.4 Contagem de cópias e origem

| Alvo | payloads carregados | cópias | leituras do loader | bytes do loader | leituras totais | bytes totais |
| --- | --- | --- | --- | --- | --- | --- |
| `fixture` | 22 tensores + 2 máscaras | 24 | 22 | 1 572 B | 88 | 3 728 B |
| `pythia` | 62 tensores + 6 máscaras | 68 | **62** | **82 028 B** | 25 492 | 100 827 568 B |

"Leituras do loader" é uma por tensor carregado: uma leitura, um digest, um dono.
O total inclui o que a verificação v3 e o snapshot de B2.4 leem para provar o que
depois o loader consome — 24 576 leituras de 4 KiB são os 6 × 4 MiB de máscara
percorridos pelos dois gates.

### 7.5 Comportamento junto ao limite

Três cargas **reais**, não extrapolação. Pythia, `resident_bytes = 25 247 852`:

| Orçamento | Resultado | Bytes de payload lidos |
| --- | --- | --- |
| 25 247 851 | `Budget`: *"the projected resident total is already 25247852 bytes at this tensor, above the profile ceiling of 25247851"* | **0** |
| 25 247 852 | `ok`, residente 25 247 852 | 82 028 |
| 25 247 853 | `ok`, residente 25 247 852 | 82 028 |

O teto é inclusivo e exato: um byte abaixo recusa antes de qualquer alocação, o
valor exato carrega. Na fixture: 1 699 recusa com 0 bytes lidos, 1 700 e 1 701
carregam.

### 7.6 Atribuição de erros

`FormatError::LimitExceeded` é traduzido para `LoadFailure::Limits`, não para
`Container`: um limite do formato violado é o **perfil** recusando, e o operador
precisa saber se a resposta é "aumente o orçamento" ou "o arquivo está corrompido".
Qualquer outro erro do formato é `Container`. Fixado por
`a_format_limit_is_attributed_to_the_profile_and_not_to_corruption`.

---

## 8. Regressões e paridade

| Gate | Comando | Resultado B2.4 | Resultado B2.5 |
| --- | --- | --- | --- |
| Testes Rust | `cargo test --workspace` | 494 passed, 0 failed, 1 ignored | **531 passed, 0 failed, 1 ignored** |
| Testes Python | `python -m pytest tests -q` | 753 passed | **753 passed** |
| Casos dourados | `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` | **`casos: 74; falhas: 0`** |
| Lint | `cargo clippy -q --workspace --all-targets` | 0 warnings | **0 warnings** |
| Formatação | `cargo fmt --all --check` | limpo | **limpo** |
| CLI v3 | `hpsi manifest-verify … --container pythia94.hpsi` | `exit 0` | **`exit 0`**, `violacoes=0 achados=0` |

Delta de testes Rust: **+37** = 5 unitários + 32 de integração. Nenhum teste de
B2.1–B2.4 foi alterado, removido ou afrouxado; nenhuma fixture foi reescrita.

`python -m pytest tests -q` precisa de `cargo` no `PATH` porque os testes de
paridade invocam `cargo run --example mask_evidence`. Sem isso, 17 falhas e 55
erros por `FileNotFoundError: cargo` — erro de ambiente, não de código, e
reproduzido igualmente na base `443927a`.

### 8.1 Paridade Python

O loader **não** tem espelho Python, e isso é deliberado, pela mesma razão que o
snapshot de B2.4 não tem: o que ele prova é *ownership* e *orçamento* — um
`Arc<[u8]>` por payload, um total residente, uma recusa antes da alocação. Nada
disso é observável em Python sem inventar uma abstração que não existe no
contrato. A paridade que existe (máscara, orientação, regras de manifesto,
fixtures, integridade) continua passando sem alteração.

---

## 9. Critérios de aceite

Forma operacional das obrigações de P0-4S §6.3, §6.4, §6.7 e do portão 6, mais os
itens (A)–(D) da missão. Todos os onze são **PASS**.

| # | Critério | Estado | Evidência |
| --- | --- | --- | --- |
| 1 | (A) Limites explícitos **antes** de qualquer alocação; `checked_mul`/`checked_add` em todo caminho; overflow recusado antes de alocar; nada alocado a partir de metadado não confiável sozinho; limites independentes do que o arquivo declara | PASS | §3, §5; testes 4, 5, 10, 13, 14, 17 |
| 2 | (B) Validação semântica/estrutural; manifesto v3 obrigatório no caminho v3; contratos v1/v2 preservados; distinções de classe preservadas; referências duplicadas/ausentes/ambíguas recusadas | PASS | §3 passos 2, 3, 4; testes 6, 8, 15, 16, 21, 22, 24 |
| 3 | (C) Snapshot imutável de B2.4 consumido; nenhuma reabertura de arquivo externo; `MAX_SNAPSHOT_BYTES = 256 MiB` preservado; sem cópias redundantes; nenhuma estrutura parcial exposta em falha | PASS | `the_mask_set_keeps_b2_4_ownership_and_is_not_copied_twice`, `the_resident_ceiling_defaults_to_the_b2_4_bound_and_is_enforced`, §7.3 |
| 4 | (D) Formato físico v0.1, contratos v1/v2, 74 dourados e kernel de B2.1 intocados; sem dedup | PASS | §8; `git diff --stat 443927a..HEAD` toca apenas `hpsi-ops` |
| 5 | Aritmética de dimensões é `checked` e o produto não transborda silenciosamente | PASS | testes 4, 5 |
| 6 | `Opaque` sem âncora é recusado; `Opaque` com âncora inválida é recusado; o buraco de P0-4S §6.3 é reproduzido e fechado | PASS | testes 18, 19, 20; §4.1 |
| 7 | Nenhuma leitura de payload antes da validação | PASS | testes 10, 13, 14, 27, 29 medem `payload_bytes_read() == 0` nas recusas |
| 8 | Erros determinísticos e rastreáveis: cada `LoadError` nomeia a falha, o tensor e a grandeza; causas distintas não colapsam | PASS | `LoadFailure` com 10 variantes; §7.6; todo teste afirma variante **e** detalhe |
| 9 | Orçamento de memória declarado, projetado antes da 1ª leitura, checado incrementalmente, e **pico medido ≤ orçamento** | PASS | §7.3: 32,46 MiB medidos vs 256 MiB declarados; §7.5 |
| 10 | Nenhum dado parcialmente carregado é consumível após erro | PASS | testes 25, 26, 27, 29; API `Result`, sem construtor parcial |
| 11 | Sem dependências novas, sem `unsafe`, sem `push`/`merge`/`rebase`/`reset`/`clean`/`tag`/`release`/`deploy`; GPT-NeoX continua `UNSUPPORTED` | PASS | `git diff --stat 443927a..HEAD -- '*Cargo.toml' Cargo.lock` vazio; `grep -c unsafe` = 0 nos três arquivos novos; §10 |

Nenhum critério ficou `PARTIAL`. Não há evidência faltando que eu tenha
consciência: por isso o veredito é `B2_5_PASS` e não `B2_5_PARTIAL`.

---

## 10. Não-escopo confirmado

Não foi implementado, e não deveria ter sido:

- `matvec` e qualquer runtime de inferência;
- geração de tokens;
- loader de produção completo de GPT-NeoX;
- integração de modelo ponta a ponta (é B2.6);
- codecs novos (nenhum `codec ≠ 1` é aceito: o loader recusa qualquer coisa que
  não seja `RAW`);
- deduplicação de máscaras (portão 5 de P0-4S, deliberadamente separado);
- mudança no formato físico v0.1;
- mudança nos contratos v1/v2;
- download de modelo ou dependência;
- instalação de toolchain.

GPT-NeoX continua `UNSUPPORTED`. O loader não promove arquitetura: ele verifica
que o contêiner declara um fingerprint (`hpsi-fp/gpt_neox/1`) e o propaga em
`LoadedModel::fingerprint()`, sem afirmar que o runtime sabe executá-lo.

Uma decisão de escopo que vale registrar: **fontes quantizadas (VQ) não são
materializadas**. O documento declara 9 (fixture) e 26 (Pythia) tensores cujo
payload é um par codebook/índices gerado pelo importador; não existe digest no
documento que descreva o payload gerado. Carregá-las entregaria bytes cuja origem
ninguém declarou — exatamente o que esta fase fecha. Elas são limitadas, contadas
e reportadas em `LoadedModel::quantized()` (nome, classe, forma, dtype), e a
resolução da representação é do estágio de runtime (B2.6).

---

## 11. Limitações conhecidas e riscos residuais

1. **A cópia `Vec<u8>` → `Arc<[u8]>` do snapshot custa 4 MiB transitórios por
   máscara.** B2.4 já a tinha; B2.5 a mede (32,46 MiB de pico para 24,08 MiB
   residentes). Eliminá-la exigiria construir o `Arc<[u8]>` antes de ler, o que
   é possível, mas é uma mudança no mecanismo de B2.4 — fora do escopo desta
   fase e registrada aqui.
2. **O pico de working set é amostrado, não lido de um contador do kernel.** A
   amostragem é de 1 ms sobre um processo de ~1 s; o valor é monotônico e
   consistente com B2.4 (32,36 MiB), mas não é um `PeakWorkingSetSize` lido
   atomicamente no instante da morte do processo. Um loader que alocasse e
   liberasse em menos de 1 ms poderia escapar da amostragem.
3. **`max_elements_per_tensor = 2^32` é política, não teorema.** Um contêiner com
   um tensor `Opaque` de 2^32 elementos e 4 GiB de payload passaria pelo limite
   de elementos e seria recusado pelo limite de 64 MiB por tensor. Os dois limites
   se cobrem; nenhum é derivado do outro.
4. **Fontes quantizadas não são verificadas por digest próprio** (não existe, por
   construção). O que as protege hoje é o `sha256` do documento para o tensor
   lógico, conferido pelo verificador v3 sobre a representação empacotada.
5. **`LoadPhases` mede tempo de parede**, sujeito a variação do host: as tabelas
   de §7.2 dão mín/mediana/máx de 5 execuções em vez de um número só.
6. **O exemplo de medição não é um teste**: ele não falha se os números mudarem.
   Isso é intencional — um gate numérico de desempenho seria uma fonte de
   instabilidade não determinística, que a missão proíbe.

---

## 12. Git: commits, diffstat e comandos

Base: `443927a3bdcd81908cd3f0a60d7a4c0a7950cc63`.

| # | SHA | Mensagem | Diffstat |
| --- | --- | --- | --- |
| 1 | `8a69290` | `feat(loader): carregamento seguro com limites declarados antes da alocação` | `src/loader.rs` +1 315, `src/lib.rs` +5 → 1 320 inserções |
| 2 | `658d1aa` | `test(loader): 32 casos adversariais determinísticos de B2.5` | `tests/loader.rs` +1 225 |
| 3 | `2fcd120` | `test(loader): medir custo e memória do carregamento seguro` | `examples/loader_evidence.rs` +350 |
| 4 | *(este relatório)* | `docs(b2.5): auditoria do loader seguro e da validação de limites` | `docs/audits/2026-11-20-hpsi-b25-safe-loader.md` |

Total: **4 arquivos, 2 895 inserções, 0 remoções** (`git diff --stat 443927a..HEAD`,
sem contar este relatório). Nenhuma linha existente foi removida: B2.5 é aditivo
por construção — o loader é um módulo novo, e a única alteração a um arquivo
existente são 5 linhas de `pub mod`/`pub use` em `lib.rs`.

### 12.1 Uma nota sobre a ordem dos commits

A missão pediu quatro commits por finalidade, na ordem "auditoria+testes,
implementação, regressão/paridade, relatório". A ordem foi ajustada para
"implementação, testes adversariais, medição, relatório" por uma razão mecânica:
a suíte adversarial instancia `SafeLoader`, então um commit que a contivesse antes
da implementação não compilaria, e um commit que não compila não é um ponto de
auditoria — é um ponto de `git bisect` quebrado. As quatro finalidades estão
preservadas; só a primeira e a segunda trocaram de lugar.

A auditoria em si está neste documento (as 18 ameaças de §4, a tabela de limites de
§5, o inventário do que o parser já garantia em §2) e na documentação de módulo de
`loader.rs`, que fixa a mesma ordem de portões no código.

### 12.2 Comandos exatos executados

Pré-check:

```bash
cd /c/Users/lucas/HPSI
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD
git status --porcelain
git stash list
```

Build e testes (o `cargo` não está no `PATH` por padrão neste host):

```bash
export PATH="/c/Users/lucas/.cargo/bin:$PATH"
cargo build -p hpsi-ops --lib
cargo test -q -p hpsi-ops --lib                     # 143 unitários
cargo test -q -p hpsi-ops --test loader             # 32 adversariais
cargo test -q --workspace                           # 531 + 1 ignored
cargo clippy -q --workspace --all-targets           # 0 warnings
cargo fmt --all --check                             # limpo
```

Paridade e dourados:

```bash
export PATH="/c/Users/lucas/.cargo/bin:$PATH"
python -m pytest tests -q                           # 753 passed
python tools/manifest_v3_suite.py --check           # casos: 74; falhas: 0
cargo run -q --release -p hpsi-cli --bin hpsi -- manifest-verify \
  tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json \
  --container .tmp-phase4/phaseV3R/pythia94.hpsi \
  --config tests/fixtures/manifest_v3/real-pythia70m/config.json   # exit 0
```

Medição:

```bash
cargo build -q --release -p hpsi-ops --example loader_evidence
./target/release/examples/loader_evidence.exe fixture
./target/release/examples/loader_evidence.exe pythia
./target/release/examples/loader_evidence.exe pythia open|verify|masks|load
powershell -NoProfile -ExecutionPolicy Bypass -File %TEMP%/peakws.ps1 pythia load
```

Commits (sempre com caminhos explícitos; nunca `git add -A`):

```bash
git add -- crates/hpsi-ops/src/loader.rs crates/hpsi-ops/src/lib.rs
git add -- crates/hpsi-ops/tests/loader.rs
git add -- crates/hpsi-ops/examples/loader_evidence.rs
git add -- docs/audits/2026-11-20-hpsi-b25-safe-loader.md
```

Nenhum `push`, `merge`, `rebase`, `reset`, `clean`, `tag`, `release` ou `deploy`.

---

## 13. Estado dos não rastreados

| Momento | Não rastreados |
| --- | --- |
| Pré-check (entrada) | 61 |
| Fim de B2.5 | **62** |

A diferença é `.tmp-phase4/phaseB25/` (saída de medição desta fase: 24 JSONs —
5 execuções por alvo, 9 leituras de working set por estágio, 3 saídas simples e
1 execução em perfil `debug`). Nenhuma entrada pré-existente mudou de estado.

Preservados e intocados: `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/`,
`.tmp-phase4/` (relatórios, `audit-evidence/`, `baseline/`, `originais/`,
`phase45-e2e/`, `phase48/`, `phaseArch/`, `phaseAuth/`, `phaseB/`, `phaseB24/`,
`phaseV3R/`, logs e backups), `fuzz/coverage/`, `prepare_gpt2_test.py` e os três
`.bak` de 2026-11-04.

O artefato real `.tmp-phase4/phaseV3R/pythia94.hpsi` foi apenas lido. Nenhum
`.bak` foi escrito, nenhum scratch foi commitado, e o teste que usa o artefato se
pula com mensagem quando ele não está presente.

---

## 14. Fechamento

`B2_5_PASS`.

A pergunta que esta fase tinha de responder era: *um consumidor consegue obter
bytes que ninguém validou?* A resposta agora é não, e não por uma checagem a mais,
mas porque o tipo mudou de forma: `LoadedModel` só existe depois de cada portão, e
o único caminho para obtê-lo é um `Result` que só é `Ok` quando o documento, o
contêiner, a forma, o orçamento e a identidade concordam. O buraco medido de
P0-4S §6.3 não é mais um `if` a lembrar: é um estado que o código não consegue
representar.

Próximo passo é revisão humana. B2.6 não foi iniciada.
