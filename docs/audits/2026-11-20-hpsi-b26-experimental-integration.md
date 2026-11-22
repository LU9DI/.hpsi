# HPSI v0.2 — B2.6: integração experimental GPT-NeoX / Pythia-70M

**Data:** 2026-11-20
**Fase:** B2.6 (integração experimental; não é suporte a GPT-NeoX)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base (HEAD de entrada):** `ddc2a81133e0d401186d6b69cd8dacb1cd48bddd` — `docs(b2.5): auditoria do loader seguro e da validação de limites`
**Checkpoint:** `EleutherAI/pythia-70m-deduped`
**Revisão:** `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`
**Artefato lido (nunca baixado):** `.tmp-phase4/phaseV3R/pythia94.hpsi`, 29 844 284 B, SHA-256 `b55d0b6edff56f125550726ef4eb8b33e0ce1b7bf68e505698f0b2c204559479`
**Veredito:** **`B2_6_PASS`** (§13), com uma comparação numérica explicitamente **não executável** nesta fase (§5.2).

---

## 0. Resumo

A pergunta desta fase era dupla: *quais dos componentes de B2.1–B2.5 conseguem
operar juntos sobre o container real do Pythia-70M?* e *o que exatamente impede
os que não conseguem?* A resposta é um caminho vertical mínimo, um instrumento que
o mede, uma matriz de cobertura derivada do que o código **fez** e não do nome dos
tensores, e uma lista nomeada de lacunas.

O caminho construído (`hpsi_ops::integration`) faz, nesta ordem: documento v3
limitado e parseado → identidade do checkpoint (id, revisão, classe, tipo,
fingerprint, digest da configuração) comparada com o pin do chamador → container
limitado e materializado **uma vez** em um buffer imutável → `SafeLoader` de B2.5
(verificação v3 em quatro planos com vínculo obrigatório, 62 payloads, 6 máscaras,
26 fontes quantizadas) → resolução e validação do par VQ do embedding de entrada
→ `HpsiVqExecutor` de B2.1 para decodificar linhas por id absoluto. Loader,
binding e kernel leem **o mesmo `Arc<[u8]>`**: reescrever o arquivo em disco depois
de `open` não altera nem o que foi validado nem o que é decodificado.

Sobre o container real:

| Medida | Valor |
| --- | --- |
| Entradas do documento classificadas | **94**, sem nenhuma `missing` |
| Validadas e carregadas | **62** payloads (82 028 B) + **6** máscaras (25 165 824 B) |
| VQ consumido pela B2.1 | **1** (`gpt_neox.embed_in.weight`, 50 304 × 512, 1 codebook) |
| VQ limitado e não consumível | **25** (QKV fundido, 18 matrizes lineares, cabeça de saída) |
| Tensores físicos do container | **120** = 62 + 6 + 52 (26 pares codebook/índices) |
| Lookup bit a bit idêntico a | 512 valores do **tensor denso original** (fixture), 192 valores do `VqMatrixView`, 6 144 valores de um decodificador **Python independente** (Pythia) |
| Carga completa (mediana de 11, 3 execuções) | **743,6 ms**, dos quais 500,9 ms de loader, 197,9 ms de digest do container e 12,0 ms de binding |
| Pico de working set, caminho vertical | **58,4 MiB** (24,08 MiB residentes + 28,46 MiB de container) |
| Testes | **561 Rust** (+30), **759 Python** (+6), **74 dourados** inalterados |

Três resultados que a fase não previa:

1. **A fixture tiny-tied tem a fonte densa commitada**, e o documento a declara
   pelo nome e pelo digest. O lookup integrado reproduz as 512 amostras
   **bit a bit** (`max |Δ| = 0`, 512/512 bits idênticos). É a única comparação
   com o tensor *original* que o repositório permite — para o Pythia ela é
   impossível sem baixar o checkpoint, o que a missão proíbe.
2. **Editar um documento v3 vinculado nunca chega às regras de shape/dtype/digest.**
   O plano de vínculo recusa primeiro, porque a edição muda o SHA-256 do documento.
   As três regras foram então exercitadas pelo lado do container (fixtures
   `bound-stored-rank1`, `qdeclared-mismatch`, e uma adulteração de proveniência
   feita no teste), e o achado ficou registrado.
3. **Nenhuma linha de B2.1–B2.5 precisou ser corrigida.** O único arquivo
   rastreado modificado é `crates/hpsi-ops/src/lib.rs`, com 7 linhas aditivas. As
   lacunas encontradas são de contrato entre módulos, não defeitos de um deles.

O que esta fase **não** autoriza: GPT-NeoX continua `UNSUPPORTED`. Não há
`matvec`, atenção, RoPE, logits, geração, runtime, nem alegação de fidelidade do
modelo baseada no lookup.

---

## 1. Base, pré-check e artefatos

Verificado antes de qualquer escrita:

| Item | Valor observado |
| --- | --- |
| `git rev-parse --abbrev-ref HEAD` | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| `git rev-parse HEAD` | `ddc2a81133e0d401186d6b69cd8dacb1cd48bddd` |
| HEAD esperado do registro de B2.5 | `ddc2a81` (o commit do relatório de B2.5) |
| Índice | limpo (0 rastreados preparados) |
| Rastreados modificados | 0 |
| Não rastreados | 62, todos preservados |
| Stashes | nenhum |
| Operações destrutivas | nenhuma |

O HEAD coincidia com o commit do relatório de B2.5. Os 62 não rastreados
(`.tmp-phase4/*`, `.tmp-gpt2-*`, `fuzz/coverage/`, `prepare_gpt2_test.py`, os três
`.bak` de 2026-11-04) foram preservados: nenhum `git add` os tocou e nenhum
comando destrutivo rodou. Ao final são **63** — os 62 anteriores mais
`.tmp-phase4/phaseB26/` (saída de medição desta fase).

### 1.1 Relatórios lidos

P0-4J, P0-4S (o documento normativo de B2), B2.1 (kernel de lookup), B2.2
(validação diferencial), B2.3 (validação/consumo de máscaras), B2.4 (TOCTOU e
imutabilidade) e B2.5 (loader seguro). O que cada um fixou e esta fase herdou:

| Fase | Obrigação herdada | Como B2.6 a usa |
| --- | --- | --- |
| P0-4S §5.3 | kernel de lookup por id absoluto, `O(cols)`, sem matriz densa | consumido sem alteração |
| B2.1 | `HpsiVqExecutor::lookup_rows`, arredondamento f32 por adição | chamado uma vez por lote |
| B2.2 | a referência independente é obrigatória; sem epsilon | duas referências independentes (§5) |
| B2.3 | não existe caminho para bytes de máscara fora de `MaskSet::verify` | `mask_row` usa só `read_window` |
| B2.4 | o snapshot é imutável e a origem não é reaberta | o container também passa a ser um buffer único |
| B2.5 | ordem de portões, `Opaque` ancorado, um payload = uma leitura = um digest | chamado sem alteração |

### 1.2 Artefatos: presença e integridade (sem baixar nada)

| Artefato | Bytes | SHA-256 | Uso |
| --- | --- | --- | --- |
| `.tmp-phase4/phaseV3R/pythia94.hpsi` | 29 844 284 | `b55d0b6e…` | container real (apenas lido) |
| `tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json` | 34 392 | `95bc7e36…` | documento v3 (rastreado) |
| `tests/fixtures/manifest_v3/real-pythia70m/config.json` | 567 | `00205023…` | configuração (rastreada) |
| `tests/fixtures/manifest_v3/container/containers/bound.hpsi` | 26 492 | `e0d62f55…` | fixture tiny-tied (rastreada) |
| `tests/fixtures/manifest_v3/corpus/tiny-tied.safetensors` | 38 894 | `91e92c95…` | **fonte densa original** da fixture (rastreada) |

O digest do container foi recalculado pelo caminho (`ContainerSnapshot::Owned`), e
o da configuração é comparado com o que o documento declara antes de o container
ser aberto. Nada foi baixado, escrito ou regravado: o artefato do Pythia foi
somente lido.

---

## 2. O caminho vertical e a ordem dos portões

```
open_path(documento, config, caminho, expectativa, limites)
 │
 ├─ 1  documento ≤ max_manifest_bytes
 ├─ 2  parse(documento)                              → Document | failure `Document`
 ├─ 3  identidade: model.id, revision, license, class, model_type,
 │      fingerprint, e SHA-256(config) == o config declarado
 │      require(expectativa): comparação exata, campo a campo
 │                                                   → failure `Identity`
 ├─ 4  container ≤ max_container_bytes (antes de ler)
 │      leitura única → Arc<[u8]> + SHA-256 do arquivo
 │                                                   → failure `Container` | `Limit`
 ├─ 5  SafeLoader::load_measured(documento, mesma fonte, config)   [B2.5]
 │      v3 quatro planos, BindingMode::Required, um payload = uma leitura = um digest,
 │      MaskSet::verify com snapshot imutável                        → failure `Load`
 ├─ 6  ModelReader::open(mesma fonte) + resolve_vq_layout + checagens do binding
 │      + leitura do par para digest + HpsiVqExecutor::new (prova de consumo)
 │                                                   → failure `Binding` | `Source`
 └─ 7  montagem do valor: só existe se 1–6 passaram
```

Nenhum byte do container é lido antes do passo 3, e nenhum executor é construído
antes de o loader ter produzido um `LoadedModel`. Em qualquer falha o valor não
existe: `open_source` devolve `Result`, e não há construtor parcial.

### 2.1 Propriedade de origem única

`open_path` lê o arquivo **uma vez** em `MemorySource` (um `Arc<[u8]>`) e entrega
clones do mesmo handle ao loader, ao binding e a cada `HpsiVqExecutor`. As
consequências, medidas e não afirmadas:

- `ContainerSnapshot::Owned { bytes, sha256 }` registra o que foi lido;
- o teste `the_lookup_outlives_a_rewritten_origin` copia a fixture, abre, reescreve
  **todos** os bytes do arquivo em disco e verifica que lookup e janela de máscara
  continuam bit a bit idênticos, e que uma abertura nova do mesmo caminho falha;
- `open_source` é a costura para fonte do chamador (usada para injetar falhas de
  leitura) e reporta `ContainerSnapshot::CallerProvided`, sem fingir ownership.

Isto é o que fecha, para o caminho vertical, o mesmo TOCTOU que B2.4 fechou para
as máscaras. Não é o loader que passa a possuir o par VQ: é o **caminho** que
possui o arquivo inteiro (§9, G-1).

### 2.2 O binding do embedding

`EmbeddingBinding` é o encontro de cinco afirmações independentes:

1. **documento**: classe `embedding_matrix`, shape `[rows, cols]`, papel
   `embedding_table`, `index_axis = 0`, digest declarado;
2. **proveniência do container**: `disposition = quantize_vq`, `source_shape` e
   `logical_shape` iguais aos do documento, orientação `linear_out_in`
   (`resolve_vq_layout`, que também valida a consistência física do par);
3. **aritmética do par**: codebook `F32` `[k, 16, 8]` com `512·k` bytes; índices
   `Opaque` rank 1 com exatamente `rows · ceil(cols/8) · k / 2` bytes;
4. **configuração**: `rows == config.vocab_size` e `cols == config.hidden_size`.
   Esta é a única checagem independente do documento **e** da proveniência, e é
   necessária: o fluxo de seletores fixa o produto `rows × cols`, que é simétrico,
   então uma leitura transposta tem o mesmo número de bytes (§5.3);
5. **construtor do kernel**: descritores, alinhamento por linha e partição de
   blocos são revalidados por `HpsiVqExecutor::new`.

O valor registra ainda os digests dos dois payloads lidos e, separadamente, o
digest `source_sha256` que o documento declara para o tensor lógico. Os dois nunca
são apresentados como o mesmo fato.

---

## 3. Matriz de cobertura

### 3.1 Como a matriz é produzida

`coverage_matrix(&document, &integration)` classifica **cada** entrada do
documento a partir do que o loader e o binding efetivamente produziram: presença
em `LoadedModel::tensors()`, presença em `LoadedModel::mask_set().masks()`,
presença em `LoadedModel::quantized()`, e igualdade com o nome do binding. Nenhuma
classificação olha o nome do tensor para decidir o estado — o nome só escolhe o
**subsistema** na tabela agregada do instrumento. Uma entrada que o documento
descreve e o modelo não produziu é `missing`, e o teste positivo exige que esse
número seja zero.

O instrumento (`--example integration_evidence -- matrix pythia`) emite a matriz
completa, uma linha por tensor, com a evidência textual de cada linha; as saídas
estão em `.tmp-phase4/phaseB26/matrix-pythia.json` e `matrix-fixture.json`.

### 3.2 Agregado por subsistema — Pythia-70M deduped

| Subsistema | Tensores | Cobertura | Consumido por | Estado |
| --- | --- | --- | --- | --- |
| `attention_mask` | 6 | `loaded_mask` | `MaskSet::read_window` (via `mask_row`) | **validado e consumível** |
| `embedding_lookup` | 1 | `quantized_consumed` | `HpsiVqExecutor::lookup_rows` | **validado e consumível** (experimental) |
| `attention_qkv_fused` | 6 | `quantized_not_consumed` | — | validado, não consumível: não há separação Q/K/V |
| `linear_matrix` | 18 | `quantized_not_consumed` | — | validado, não consumível: não há `matvec` |
| `output_embedding` | 1 | `quantized_not_consumed` | — | validado, não consumível: não há logits |
| `layer_norm` | 26 | `loaded_payload` | — | validado e carregado; sem operador |
| `bias` | 24 | `loaded_payload` | — | validado e carregado; sem operador |
| `rope_constant` | 6 | `loaded_payload` | — | validado e carregado; sem RoPE |
| `scalar_constant` | 6 | `loaded_payload` | — | validado e carregado; `scalar_bytes()` pronto, sem operador |
| **total** | **94** | — | — | 0 `missing` |

Por classe do documento: `norm` 26, `bias` 24, `matrix` 24 (18 lineares + 6 QKV),
`constant` 12 (6 RoPE + 6 escalares), `mask` 6, `embedding_matrix` 2.

Por classe física do container: **120 tensores** = 62 payloads + 6 máscaras +
52 artefatos de par (26 × codebook/índices). Os 52 nomes de par **não existem** no
documento: são representação gerada, e o documento descreve o tensor lógico.

### 3.3 As seis categorias pedidas

| Categoria | O que cai nela | Nº (Pythia) | Evidência |
| --- | --- | --- | --- |
| validado e carregado | 62 payloads + 6 máscaras | 68 | `LoadedModel::tensors()` / `mask_set()`; digest de cada um reconferido em `audit_boundaries` |
| validado mas não consumível | 25 fontes VQ | 25 | `LoadedModel::quantized()`; sem executor para elas |
| não suportado | 62 payloads (semântica), 25 VQ | — | não há `matvec`, atenção, RoPE, split QKV, logits nem geração |
| derivado | `embed_out.weight` quando `tie_word_embeddings = true` | 1 na fixture, 0 no Pythia | o documento da fixture o declara `absent` com razão `tied_embedding`; no Pythia as duas tabelas existem e têm digests distintos |
| ausente por design | 52 nomes de par VQ; `embed_out.weight` (fiação tied) | 52 / 1 | nomes `.hpsi_vq.*` nunca são entradas do documento; `absent` da fixture |
| bloqueado por requisito de segurança | 26 pares VQ não carregados pelo loader; 6 máscaras fora do caminho de payload | 32 | `SafeLoader` recusa codec ≠ RAW e não materializa VQ sem digest declarado; `model.tensor(<máscara>)` é `None` |

### 3.4 Tied/untied, QKV fundido, ausentes e derivados

- **Untied (Pythia).** `tie_word_embeddings = false`; `embed_in.weight` e
  `embed_out.weight` são dois pares VQ distintos. O binding consome **só** o de
  entrada, porque só ele responde "linha `id`"; a cabeça de saída exige o produto
  completo com o estado oculto.
- **Tied (fixture).** `tie_word_embeddings = true`; o documento lista
  `embed_out.weight` em `absent` com razão `tied_embedding`, e o container não
  carrega payload com esse nome. A matriz o reporta como `absent_by_design` e o
  teste fixa que `model.tensor("embed_out.weight")` é `None`. É a representação
  **derivada** do checkpoint, não um tensor ausente por erro.
- **QKV fundido.** `attention.query_key_value.weight` é uma matriz `[1536, 512]`
  (2 048 na fixture: `[96, 32]`) armazenada como **um** par VQ. O kernel de B2.1
  sabe decodificar linhas dela; o que não existe é a separação em Q/K/V e o
  consumo por cabeça. Por isso `quantized_not_consumed`, e não "não suportado por
  formato".
- **Constantes.** `attention.masked_bias` é rank 0 (2 bytes) e é carregado;
  `rotary_emb.inv_freq` (8 valores) é carregado. Ambos são `loaded_payload` com
  `scalar_bytes()` disponível para o escalar, e nenhum operador os consome.
- **Normas e vieses.** 50 tensores carregados, sem operador. É a maior massa de
  bytes **já pronta** para uma fase de runtime.

---

## 4. Componentes integrados e não integrados

| Componente | Integrado? | Onde |
| --- | --- | --- |
| configuração e identidade do checkpoint | **sim** | `CheckpointIdentity` + `require` |
| documento v3 + parser | **sim** | `manifest_v3::parse` (duas vezes: aqui e no loader, 1,7 ms) |
| manifesto v3, quatro planos, vínculo obrigatório | **sim** | via `SafeLoader` |
| `SafeLoader` (B2.5) | **sim** | uma chamada, perfil próprio |
| snapshots imutáveis de máscara (B2.4) | **sim** | `MaskSet` dentro do `LoadedModel` |
| `MaskSet` (B2.3) | **sim** | `mask_row` → `read_window` |
| tensor RAW → bytes do chamador | **sim** | 62 payloads, 82 028 B |
| kernel CPU de lookup (B2.1) | **sim** | 1 par VQ, `lookup_rows` |
| shape/dtype/digest nos boundaries | **sim** | `EmbeddingBinding` + `audit_boundaries` |
| VQ das 25 outras fontes | **não** | sem `matvec`/atenção/logits (§9, G-4) |
| `matvec`, atenção, RoPE, layer norm | **não** | fora de escopo por missão |
| geração de tokens, KV cache, amostragem | **não** | fora de escopo por missão |
| codecs ≠ RAW, dedup, formato v0.1, contratos v1/v2 | **não tocados** | — |

---

## 5. Verificação numérica

### 5.1 O que foi comparado, bit a bit

| Comparação | Valores | Referência | Resultado |
| --- | --- | --- | --- |
| lookup integrado × **tensor denso original** (fixture tiny-tied) | 512 `f32` (16 × 32) | `tiny-tied.safetensors`, cujo SHA-256 é o que o documento declara | **512/512 bits idênticos**, `max |Δ| = 0` |
| lookup integrado × `VqMatrixView::decode_rows` (fixture) | 192 `f32` (6 ids × 32) | segunda implementação Rust, endereçamento por view, sem blocos | idêntico |
| lookup integrado × decodificador **Python** (Pythia) | 6 144 `f32` (12 ids × 512) | `tools/audit_hpsi_container.py`, leitor independente do formato | idêntico |
| linha repetida no mesmo lote e em lotes diferentes | 512 + 1 536 `f32` | o próprio lookup | idêntico bit a bit |
| digests do codebook e dos índices | 512 B + 1 609 728 B | leitura independente do container (Rust e Python) | idênticos |
| digests das máscaras no snapshot | 6 × 4 MiB | `MaskIdentity::sha256` de B2.3/B2.4 | idênticos |
| digests dos 62 payloads | 82 028 B | `sha256` declarado no documento | idênticos |

Total comparado bit a bit contra uma referência que não é o caminho de produção:
**6 848 valores `f32`** (512 + 192 + 6 144) e **26 858 092 bytes** com digest
recalculado e comparado (25 165 824 de máscaras + 82 028 de payloads + 1 610 240 do
par VQ).

### 5.2 O que não foi comparado, e por quê

**A comparação com o tensor denso original do Pythia não foi executada.** O
arquivo `model.safetensors` (166 029 852 B, SHA-256 `3da38833…`, declarado no
documento) não está no repositório nem no cache local, e a missão proíbe baixar.
A consequência é registrada sem rodeio:

- o `sha256` que o documento declara para `gpt_neox.embed_in.weight`
  (`15f587c4…`) é comparado pelo verificador v3 com o `source_sha256` que o
  **container** declara. Isso é uma identidade **declarada**, não recalculada;
- o CLI confirma o número exato: `identidade: recomputada=68 declarada=26
  indisponivel=0`. Os 26 "declarados" são exatamente as 26 fontes quantizadas;
- portanto esta fase **não** afirma que o par VQ decodifica os pesos originais do
  Pythia. Afirma que decodifica exatamente os bytes que o container armazena, e
  que esses bytes são os que o v3 vinculou ao documento;
- P0-4S mediu, para essa mesma tabela, L2 relativo 0,7863 contra o checkpoint.
  Este relatório **cita** esse número como evidência anterior e **não** o
  re-mediu: sem o arquivo denso, remedi-lo seria inventar uma referência.

Nenhum epsilon foi usado em nenhuma comparação. Onde a comparação existe, ela é
de bits (`to_bits` / `view(np.uint32)`), não de tolerância.

### 5.3 Identidades, e duas que não podem ser confundidas

| Fato | Valor observado |
| --- | --- |
| tensor ids do par | codebook **2**, índices **3** |
| codebook `sha256` | `43254a83c5ef7429471f86933dc54947df95b2111ec84b9e020e70570ded2545` |
| índices `sha256` | `0380ccfa5343c233e859264bca4701dfddd28aef963d9425220324ee1266c8ff` |
| digest **declarado** do tensor lógico | `15f587c4f9c84039feb9d4197d51ff656160ddcd079bce2fc1ef14b0c835b371` |
| tamanho do par | 512 B + 1 609 728 B |
| linhas × colunas | 50 304 × 512, 1 codebook |

Os três digests são diferentes e o teste
`the_pinned_pythia_checkpoint_integrates_end_to_end` afirma explicitamente que o
declarado **não** é igual a nenhum dos dois armazenados. Apresentar o digest do
tensor lógico como se fosse o do par seria a confusão que esta fase evita.

Uma sutileza registrada porque a primeira versão deste relatório a errou: o fluxo
de seletores vale `rows · cols · k / 8` bytes, e o produto é **simétrico** — uma
tabela transposta tem exatamente o mesmo tamanho de índices. O que fixa cada
dimensão separadamente é a comparação com `config.vocab_size` e
`config.hidden_size`, que o binding faz. A aritmética do par sozinha recusaria
apenas shapes não codificáveis.

### 5.4 Divergências legítimas

Nas 512 amostras da fixture, a divergência é **zero** — a tabela da fixture é
representável exatamente pela VQ, e isso é uma propriedade da fixture (sintética),
não do modelo. Não há, portanto, nenhuma divergência numérica legítima a
documentar no único caso em que a comparação com o original foi possível. Para o
Pythia, a divergência esperada (perda de quantização) não é mensurável nesta fase
e **não** é estimada por lookup: um kernel bit-exato sobre a representação não diz
nada sobre a distância entre a representação e o checkpoint original.

Também não se extrapola lookup para `matvec`: o kernel decodifica linhas; nenhuma
afirmação é feita sobre produto matriz-vetor, atenção ou logits.

---

## 6. Testes adversariais de integração

23 testes em `crates/hpsi-ops/tests/integration_b26.rs`. Os 13 cenários exigidos,
o portão que recusa e o teste que o prova:

| # | Cenário exigido | Portão | Teste |
| --- | --- | --- | --- |
| 1 | manifesto/config incompatíveis | `Identity` / `Load` | `a_configuration_that_is_not_the_bound_one_is_refused_before_the_container_is_read`, `a_container_that_declares_a_different_manifest_is_refused_by_the_binding`, `a_document_that_was_edited_cannot_keep_its_binding` |
| 2 | tensor ausente | `Load` → `Missing` | `a_document_entry_the_container_cannot_satisfy_is_refused_as_missing` |
| 3 | shape incorreto | `Load` → `v3.source.shape_mismatch` | `a_container_whose_stored_shape_contradicts_the_document_is_refused` |
| 4 | dtype incorreto | `Load` → `v3.source.dtype_mismatch` | `a_container_whose_declared_dtype_contradicts_the_document_is_refused` |
| 5 | digest incorreto | `Load` → `v3.source.sha256_mismatch` | `a_container_that_declares_a_different_source_digest_is_refused` |
| 6 | snapshot inválido | `Load` → `Mask` | `a_container_whose_mask_was_tampered_is_refused` |
| 7 | budget insuficiente | `Load` → `Budget` / `Limit` / `IntegrationFailure::Limit` | `an_insufficient_resident_budget_is_refused_before_any_payload_is_read`, `a_container_above_the_profile_is_refused_before_it_is_read`, `a_lookup_above_the_profile_is_refused_without_building_an_executor` |
| 8 | máscara sem verificação | `Document` (o schema não descreve máscara sem predicado) | `a_mask_without_a_predicate_cannot_even_be_described` |
| 9 | binding incorreto | `Load` → `v3.binding.manifest_sha256` | `a_container_that_declares_a_different_manifest_is_refused_by_the_binding` |
| 10 | falha durante carregamento | `Load` (plano `source`) | `an_injected_read_failure_while_loading_leaves_no_integration` |
| 11 | falha entre subsistemas | `Source` (depois de um load bem-sucedido) | `a_failure_between_subsystems_leaves_no_integration` |
| 12 | alteração de origem após snapshot | nenhum: os bytes são possuídos | `the_lookup_outlives_a_rewritten_origin` |
| 13 | identidade de checkpoint incompatível | `Identity`, **0 leituras** do container | `a_different_checkpoint_identity_is_refused_before_the_container_is_read` |

Mais, fora da lista obrigatória:

| Teste | O que fixa |
| --- | --- |
| `the_pinned_pythia_checkpoint_integrates_end_to_end` | 62 payloads, 26 VQ, 6 máscaras de lado 2 048, 94 linhas sem `missing`, lookup nas bordas, repetição bit-idêntica, janela causal |
| `the_tied_fixture_reports_the_output_embedding_as_absent_by_design` | fiação tied ⇒ `absent_by_design`, e o lookup continua funcionando |
| `the_lookup_matches_an_independent_decode_of_the_same_bytes` | 192 valores vs `VqMatrixView`, digests do par reconferidos |
| `the_integrated_lookup_reproduces_the_original_dense_embedding_bit_for_bit` | 512 valores vs **tensor denso original** |
| `the_boundary_audit_rechecks_every_loaded_byte` | 2 máscaras (128 B), 22 payloads (1 572 B), par confirmado |
| `a_malformed_document_is_refused_as_a_document_failure` | JSON inválido e JSON que não é v3 → `Document` |
| `a_row_outside_the_table_is_refused_by_the_kernel` | `rows`, `u32::MAX`; a última linha válida continua endereçável |
| `a_request_for_a_tensor_that_is_not_the_embedding_cannot_be_bound` | não existe superfície pública para ligar outro tensor ao kernel |

Determinismo: nenhum teste dorme, mede tempo ou depende de escalonamento. Limites
são exercitados configurando-os; falhas de I/O são injetadas por **intervalo de
bytes**; adulterações de documento são reescritas de JSON em memória; a
adulteração de proveniência troca `"F16"` por `"F32"` — mesmo comprimento, mesmo
offset, sem tocar no resto do container.

### 6.1 Dois achados da suíte

**Editar um documento vinculado nunca alcança as regras de campo.** Qualquer
edição muda o SHA-256 do documento, e o plano de vínculo recusa antes do plano de
fonte. Foi preciso exercitar shape/dtype/digest pelo lado do container
(`bound-stored-rank1.hpsi`, `qdeclared-mismatch.hpsi`, e a troca de
`source_dtype` na proveniência). Isso é defesa em profundidade funcionando, e está
registrado como achado — não como obstáculo.

**Remover o predicado de uma máscara é recusado pelo schema**, não pelo plano de
conteúdo: `v3.schema.field_required`. É o resultado mais forte dos dois (não
existe documento que descreva uma máscara sem predicado), e o teste afirma o
portão correto em vez de forçar o esperado.

---

## 7. Desempenho

### 7.1 Protocolo

- build `--release`; `Instant::now()` em volta da chamada inteira e dentro de cada
  estágio do loader (que já instrumenta os seus);
- **warm-up descartado**: 1 abertura completa antes das 11 medidas; 1 lookup por
  configuração antes das medidas;
- 11 amostras para carga e para o lote maior, 21–201 para os menores;
- mediana, mín, máx, p10 e p90 por configuração; três execuções completas do
  benchmark, reportando a mediana das medianas;
- um host, Windows, sem isolamento de núcleo e sem `criterion`: **nenhum número
  aqui é portável**; o que é portável são as razões e as ordens de grandeza.

### 7.2 Carga completa e estágios

`open_path` sobre o Pythia: leitura do arquivo, digest do container, identidade,
loader, binding. Mediana das medianas de 3 execuções de 11 amostras cada.

| Estágio | Mediana | mín | máx | Fatia |
| --- | --- | --- | --- | --- |
| documento (limite + parse) | 1,09 ms | 1,00 | 5,30 | 0,1% |
| identidade (leitura + comparação + SHA-256 do config) | 0,47 ms | 0,44 | 0,98 | 0,1% |
| leitura do arquivo (29,8 MB) | 15,32 ms | 12,90 | 30,21 | 2,1% |
| **digest do container (SHA-256 do snapshot)** | **197,92 ms** | 192,15 | 461,58 | **26,6%** |
| loader completo (B2.5) | 500,89 ms | 479,58 | 1 160,91 | 67,4% |
| — verificação v3 (quatro planos) | 212,18 ms | 206,57 | 513,46 | 28,5% |
| — snapshot + verificação de máscaras | 279,24 ms | 265,38 | 684,12 | 37,5% |
| — leitura + digest dos 62 payloads | 0,78 ms | 0,72 | 1,55 | 0,1% |
| binding (resolver + checagens + digests + 1 executor) | 12,01 ms | 11,76 | 24,66 | 1,6% |
| resto (conversão `Vec`→`Arc`, plano, montagem) | ~15,9 ms | — | — | 2,1% |
| **total** | **743,55 ms** | 719,45 | 1 498,89 | 100% |

Leitura: **~66% do tempo é provar** (verificação v3 + máscaras = 491,4 ms de
743,6 ms). Outros **27% são nomear o container**: o SHA-256 do snapshot custa
197,9 ms sobre 29,8 MB, mais do que qualquer outra coisa fora o loader, e é o
único custo que não existia em B2.5. Os payloads materializados custam 0,78 ms.

Medido de propósito e mantido como achado (§9, G-9): o digest é o que permite
dizer *quais bytes* foram consumidos, e o preço é 27% de uma carga. Um caminho de
produção tornaria o digest opcional ou o calcularia apenas quando o chamador o
pedisse; nesta fase ele é incondicional porque a evidência depende dele.

As três execuções usadas aqui deram 743,55 / 724,13 / 906,40 ms. Em nove execuções
ao longo da fase, as medianas por execução oscilaram entre **710,8 ms e 1 523,3 ms**,
e o maior valor individual foi 1 498,89 ms. A variância é do host (sem isolamento
de núcleo, com outros processos), não do caminho: os estágios mantêm a proporção
entre execuções. O relatório usa a mediana das medianas e mostra a dispersão em
vez de um número só.

Uma correção de instrumentação que vale registrar: a primeira versão do
benchmark deixava o modelo da iteração anterior ser liberado **dentro** da janela
medida, o que inflava cada carga em ~110 ms (liberar 54 MiB não é carregar). O
modelo anterior agora é liberado antes do relógio começar.

### 7.3 Lookup de embedding

Uma chamada de `lookup_embeddings` inclui construir o executor (codebook + mapa de
blocos). A inicialização isolada foi medida separadamente em **18 µs** (101
amostras; mediana das medianas de 3 execuções).

| Lote (linhas) | Mediana | mín | máx | Linhas/s (derivado) | Saída (MiB/s, derivado) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0,019 ms | 0,017 | 0,063 | ~52 000 | 102 |
| 16 | 0,030 ms | 0,027 | 0,053 | ~537 000 | 1 049 |
| 256 | 0,202 ms | 0,188 | 0,917 | ~1 270 000 | 2 480 |
| 4 096 | 4,878 ms | 3,901 | 12,510 | ~840 000 | 1 640 |
| 32 768 | 38,730 ms | 31,383 | 59,156 | ~846 000 | 1 652 |

Subtraindo a inicialização (18 µs), o kernel entrega ~1,2 µs por linha nos lotes
grandes; no lote de 1 a inicialização domina. As taxas de linhas/s e de MiB/s são
**aritmética derivada** dos tempos medidos (`linhas / mediana`,
`linhas × 512 × 4 / mediana`), não medições independentes — e não são taxa de
geração de tokens: não há geração.

### 7.4 Memória

| Grandeza | Valor | Natureza |
| --- | --- | --- |
| snapshot de máscaras (6 × 4 MiB) | 25 165 824 B = **24,00 MiB** | medido (`MaskSet::snapshot_bytes`) |
| payloads carregados | 82 028 B = 80,1 KiB | medido (`LoadedModel::resident_bytes` − snapshot) |
| total residente do modelo | 25 247 852 B = **24,08 MiB** | medido |
| container possuído | 29 844 284 B = **28,46 MiB** | medido (`ContainerSnapshot::Owned`) |
| pico de working set, `path` | 61 190 144 B = **58,4 MiB** | medido de fora do processo |
| pico de working set, `matrix` | 59 887 616 B = **57,1 MiB** | medido de fora do processo |
| pico de working set, `bench` | 127 844 352 B = **121,9 MiB** | medido de fora do processo |

Razões que importam:

- **58,4 MiB para 24,08 MiB residentes + 28,46 MiB de container = 52,54 MiB.** O
  excedente de ~4,6 MiB é a base do processo (~1,7 MiB), os buffers de leitura e o
  transiente do `Vec<u8>` → `Arc<[u8]>`. Não há segunda cópia residente do
  container: loader, binding e kernel compartilham o mesmo handle.
- **O pico de 121,9 MiB do `bench` é o buffer de saída do lote de 32 768 linhas
  (64 MiB)**, não o caminho de carga. É exatamente o limite
  `MAX_LOOKUP_OUTPUT_BYTES`, e é por isso que ele existe: o pedido do chamador não
  decide a alocação.
- A medição é amostrada de fora a cada 1 ms (`Win32_Process` via PowerShell); é um
  high-water mark amostrado, não um contador do kernel. Um pico mais curto que a
  amostragem escaparia — a mesma ressalva de B2.5.

Comando (o script está em `%TEMP%` e não é entregável):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File %TEMP%\peakws26.ps1 `
  C:\Users\lucas\HPSI\target\release\examples\integration_evidence.exe path
```

### 7.5 Comportamento junto ao limite

Três cargas e seis recusas reais, não extrapolação:

| Caso | Resultado | Bytes lidos |
| --- | --- | --- |
| `max_resident_bytes = 1 699` (fixture, necessário 1 700) | `Load`/`Budget` | **0 leituras na região de payload** (medido pela fonte instrumentada) |
| `max_container_bytes = 1 024` | `Limit` antes da leitura | 0 |
| `max_lookup_rows = 2`, pedido de 3 | `Limit` | — (nenhum executor é construído) |
| `max_lookup_output_bytes = 2 × 32 × 4`, pedido de 2 linhas | `Limit` | — |
| id `= rows` e `u32::MAX` | `Lookup` | — |
| execução sobre container adulterado | `Load` | — |

### 7.6 O que não é medido nem afirmado

Não há tokens/s, geração, inferência, latência ponta a ponta, perplexidade nem
`matvec`. O caminho vertical medido é: identidade + carga + binding + lookup de
linhas + leitura de janela de máscara. Nada além disso é extrapolado.

---

## 8. Regressões e paridade

| Portão | Comando | Base B2.5 | B2.6 |
| --- | --- | --- | --- |
| Testes Rust | `cargo test -q --workspace` | 531 passed, 0 failed, 1 ignored | **561 passed, 0 failed, 1 ignored** |
| Testes Python | `python -m pytest tests -q` | 753 passed | **759 passed** |
| Casos dourados | `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` | **`casos: 74; falhas: 0`** |
| Lint | `cargo clippy -q --workspace --all-targets` | 0 warnings | **0 warnings** |
| Formatação | `cargo fmt --all --check` | limpo | **limpo** |
| CLI v3 | `hpsi manifest-verify … --container pythia94.hpsi` | `exit 0` | **`exit 0`**, `violacoes=0 achados=0`, `confirmadas=94`, `recomputada=68 declarada=26` |

Delta Rust: **+30** = 6 unitários (aritmética de seletores, bytes por dtype,
identidade, config incompatível, documento inválido, limites) + 24 de integração.
Delta Python: **+6** (paridade do lookup integrado e comparação com o tensor
denso). Nenhum teste de B2.1–B2.5 foi alterado, removido ou afrouxado; nenhuma
fixture foi reescrita; os 74 casos dourados não foram tocados.

### 8.1 Um aviso de ambiente, herdado

`python -m pytest tests -q` precisa de `cargo` no `PATH` (os testes de paridade
invocam `cargo run --example`). Sem isso, os testes de paridade falham com
`FileNotFoundError: cargo` — erro de ambiente, não de código, idêntico ao que
B2.5 registrou. Com `cargo` presente, 759 passam.

---

## 9. Lacunas, limites e riscos residuais

**G-1 — o loader não materializa o par VQ; o kernel relê o container.** B2.5
recusa carregar pares VQ porque não existe digest declarado do payload gerado, e
isso continua correto. Consequência: o único jeito de usar o kernel sobre o par é
um `ModelReader`, que lê o container de novo. O caminho vertical fecha o TOCTOU
possuindo o arquivo inteiro uma vez, **não** fazendo o loader poss possuir o par.
Um chamador que use `open_source` é responsável pela imutabilidade da fonte, e
`ContainerSnapshot` diz isso explicitamente.

**G-2 — não há ponte v3 → `ArchitectureFacts`, e o resolvedor de layout é de
`matvec`.** `resolve_vq_layout` recusa papéis que não são projeção com a mensagem
"no lookup kernel is implemented", que B2.1 invalidou; e não existe conversão de
documento v3 para `ArchitectureFacts` (só v1/v2). O binding desta fase usa
`resolve_vq_layout(..., None, allow_unverified = true)` e **reconfirma** a
orientação pelo papel/`index_axis` do documento e pelas duas dimensões da
configuração. Não corrigi `orientation.rs` porque isso mudaria um módulo auditado
fora do escopo desta fase; a correção natural — um `resolve_vq_lookup_layout`
espelhado — é a primeira tarefa de uma fase de consolidação.

**G-3 — o par VQ não tem digest próprio.** `source_sha256` é uma identidade
declarada, e o v3 a reporta como `declared` (26 de 26). O que protege o par é o
CRC32C do container, os descritores físicos e o digest declarado do tensor
lógico — nenhum dos três é um digest recalculado do par. B2.5 já registrava isso
(§11.4); B2.6 o mede e o nomeia. Um atacante que reescrevesse codebook e índices e
recompusesse os CRCs passaria pelo v3; o binding o detectaria apenas contra o
digest que **ele mesmo** registrou na abertura, não contra uma referência externa.

**G-4 — 25 fontes VQ e 62 payloads não têm consumidor.** Sem `matvec`, atenção,
RoPE, layer norm, split QKV e logits, os bytes estão prontos e o runtime não
existe. A matriz de §3 é a medida dessa distância: não é uma lacuna de integração,
é o escopo de B3.

**G-5 — sem fonte densa do Pythia, não há alegação de fidelidade.** Ver §5.2. Uma
fase futura que receba o `model.safetensors` pode executar exatamente o teste da
fixture (bits do denso × bits do lookup) e reportar a divergência legítima da
quantização; esta fase não a estima.

**G-6 — pico de memória amostrado, não atômico.** 1 ms de amostragem sobre ~1 s a
~18 s de processo; um pico mais curto escapa.

**G-7 — `MAX_LOOKUP_ROWS = 2^15` é política acoplada a 64 MiB e à largura do
Pythia.** Para uma tabela mais larga, o teto de bytes é o que recusa primeiro; os
dois limites se cobrem e nenhum é derivado do outro.

**G-9 — o digest do container é incondicional e custa 27% da carga.** O SHA-256 do
snapshot (197,9 ms para 29,8 MB) é o preço de poder nomear exatamente os bytes
consumidos; ele não é exigido por nenhuma garantia de B2.1–B2.5 e um caminho de
produção o tornaria opcional. Nesta fase ele fica porque a evidência e o teste de
paridade dependem dele.

**G-8 — a identidade do checkpoint não cobre o `model.files[]`.** O caminho compara
id, revisão, classe, tipo, fingerprint e o digest da configuração, mas não lê o
`safetensors` original (que não existe aqui). O teste da fixture faz essa checagem
de forma independente para o caso tiny; para o Pythia, ela fica registrada como
não executável.

---

## 10. Critérios de aceitação

| # | Critério | Estado | Evidência |
| --- | --- | --- | --- |
| 1 | Compatibilidade config × v3 × loader × máscaras × RAW × kernel × shapes × dtypes × tied/untied | **PASS** | §3 (94 entradas, 0 `missing`), §4 |
| 2 | Caminho vertical mínimo: identidade → manifesto → loader → snapshot → máscara → lookup → checagens de boundary → leitura que prova a ligação | **PASS** | §2, testes 1–3, 6, 7 |
| 3 | Comparação com referência independente, bit a bit, sem epsilon | **PASS** | §5.1 (6 848 valores, 3 referências) |
| 4 | Comparação do lookup com o **tensor original** | **PASS na fixture; NÃO EXECUTÁVEL no Pythia** | §5.1 / §5.2: 512/512 bits na fixture; fonte densa do Pythia ausente e download proibido |
| 5 | Divergências numéricas legítimas documentadas separadamente | **PASS** | §5.4: zero na fixture; nenhuma estimada para o Pythia, e a razão registrada |
| 6 | Não alegar fidelidade do modelo base pelo lookup | **PASS** | §5.2, §7.6 |
| 7 | Não extrapolar lookup para `matvec` | **PASS** | §5.4, §7.6 |
| 8 | 13 cenários adversariais, falhando no portão correspondente e antes de consumo indevido | **PASS** | §6 (13/13 mapeados) |
| 9 | Nenhum dado parcialmente consumível após falha | **PASS** | §2 (`Result`, sem construtor parcial), testes 10, 11 |
| 10 | Performance apenas de operações implementadas, com warm-up, amostras, medianas e dispersão | **PASS** | §7.1–7.3, com o digest do container medido separadamente |
| 11 | Limites expressos respeitados: sem `matvec`, runtime, geração, codecs, dedup, download, toolchain, formato v0.1, contratos v1/v2, B3; 74 dourados intactos | **PASS** | §8, §11 (`git diff` só toca `hpsi-ops` e um teste Python novo) |
| 12 | Commits separados por finalidade, `git add` por caminho, sem push/merge/rebase/reset/clean/tag/release/deploy | **PASS** | §11 |

Nenhum critério ficou `PARTIAL`. Há **um** critério cumprido apenas onde a
evidência existe (item 4) e um conjunto de lacunas nomeadas em §9. Se o revisor
entender que a comparação com o tensor original do Pythia era obrigatória para o
veredito, a leitura correta desta entrega passa a ser `B2_6_PARTIAL` — e o motivo
é a ausência do `model.safetensors`, não a integração. Registro isso explicitamente
porque a decisão é do revisor, não do implementador.

---

## 11. Git: commits, diffstat e comandos

Base: `ddc2a81133e0d401186d6b69cd8dacb1cd48bddd`.

| # | SHA | Mensagem | Diffstat |
| --- | --- | --- | --- |
| 1 | `c5ab47e` | `feat(integration): caminho vertical experimental GPT-NeoX, identificacao e binding de embeddings` | `src/integration.rs` +1 805, `src/lib.rs` +7, `tests/integration_b26.rs` +1 099 → **2 911** |
| 2 | `038eca0` | `test(integration): instrumento de medicao do caminho vertical` | `examples/integration_evidence.rs` +599 |
| 3 | `321da50` | `test(integration): paridade cross-language do lookup integrado` | `tests/test_b26_integration_parity.py` +198 |
| 4 | `2e5eecd` | `test(integration): comparar o lookup com o tensor denso original da fixture` | +147 / −7 (teste Rust, teste Python, exemplo) |
| 5 | `d6208d1` | `test(integration): medir cada estagio dentro das 11 cargas do benchmark` | `integration_evidence.rs` +30 / −1 |
| 6 | `bf142d5` | `test(integration): medir o digest do container e isolar a liberacao do modelo anterior` | `integration.rs` +7 / −1, `integration_evidence.rs` +20 / −1 |
| 7 | *(este relatório)* | `docs(b2.6): auditoria da integracao experimental com GPT-NeoX` | `docs/audits/2026-11-20-hpsi-b26-experimental-integration.md` |

Diffstat acumulado contra a base, sem este relatório:

```
 crates/hpsi-ops/examples/integration_evidence.rs |  655 +++++++
 crates/hpsi-ops/src/integration.rs               | 1810 ++++++++++++++++++++++
 crates/hpsi-ops/src/lib.rs                       |    7 +
 crates/hpsi-ops/tests/integration_b26.rs         | 1151 ++++++++++++++
 tests/test_b26_integration_parity.py             |  277 ++++
 5 files changed, 3900 insertions(+)
```

**Nenhuma remoção.** O único arquivo rastreado existente alterado são 7 linhas
aditivas em `lib.rs` (`pub mod integration;` e a reexportação dos tipos); as
edições seguintes (commits 4–6) tocam apenas os arquivos novos desta fase. Nenhum
módulo de B2.1–B2.5 foi tocado — e isso é um resultado, não uma omissão: os cinco
componentes compuseram sem correção.

### 11.1 Uma nota sobre a ordem dos commits

A missão pediu cinco finalidades, incluindo "correções estritamente necessárias".
**Não houve correção necessária**, então esse commit não existe. Os outros quatro
estão na ordem de dependência de compilação (o harness antes do instrumento; o
instrumento antes do teste Python que o invoca), que é a mesma razão registrada em
B2.5: um commit que não compila não é ponto de auditoria.

### 11.2 Comandos exatos

Pré-check:

```bash
cd /c/Users/lucas/HPSI
git rev-parse --abbrev-ref HEAD
git rev-parse HEAD
git status --porcelain
git stash list
```

Build, testes e lint (o `cargo` não está no `PATH` por padrão neste host):

```bash
export PATH="/c/Users/lucas/.cargo/bin:$PATH"
cargo test -q -p hpsi-ops --lib integration::          # 6 unitários
cargo test -q -p hpsi-ops --test integration_b26        # 24 de integração
cargo test -q --workspace                               # 561 + 1 ignored
cargo clippy -q --workspace --all-targets               # 0 warnings
cargo fmt --all --check                                 # limpo
```

Paridade e dourados:

```bash
export PATH="/c/Users/lucas/.cargo/bin:$PATH"
python -m pytest tests -q                               # 759 passed
python tools/manifest_v3_suite.py --check               # casos: 74; falhas: 0
cargo run -q --release -p hpsi-cli --bin hpsi -- manifest-verify \
  tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json \
  --container .tmp-phase4/phaseV3R/pythia94.hpsi \
  --config tests/fixtures/manifest_v3/real-pythia70m/config.json   # exit 0
```

Medição:

```bash
cargo build -q --release -p hpsi-ops --example integration_evidence
./target/release/examples/integration_evidence.exe matrix pythia   # matriz completa
./target/release/examples/integration_evidence.exe matrix fixture
./target/release/examples/integration_evidence.exe path            # caminho vertical
./target/release/examples/integration_evidence.exe lookup pythia   # vetores de paridade
./target/release/examples/integration_evidence.exe lookup fixture
./target/release/examples/integration_evidence.exe bench           # 3 execuções
```

Commits (sempre com caminhos explícitos; nunca `git add -A`):

```bash
git add -- crates/hpsi-ops/src/integration.rs crates/hpsi-ops/src/lib.rs \
           crates/hpsi-ops/tests/integration_b26.rs
git add -- crates/hpsi-ops/examples/integration_evidence.rs
git add -- tests/test_b26_integration_parity.py
```

Nenhum `push`, `merge`, `rebase`, `reset`, `clean`, `tag`, `release`, `publish` ou
`deploy`. Nenhuma dependência nova, nenhum `unsafe` (0 ocorrências nos cinco
arquivos), nenhum codec novo, nenhuma deduplicação.

---

## 12. Estado dos não rastreados

| Momento | Não rastreados |
| --- | --- |
| Pré-check (entrada) | 62 |
| Fim de B2.6 | **63** |

A diferença é `.tmp-phase4/phaseB26/` (saída de medição desta fase: 3 execuções do
benchmark, `path`, `lookup`, as duas matrizes, e os logs de `cargo test` e
`pytest`). Nenhuma entrada pré-existente mudou de estado.

Preservados e intocados: `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/`,
`.tmp-phase4/` (relatórios, `audit-evidence/`, `baseline/`, `originais/`,
`phaseV3R/` com o artefato do Pythia, logs e backups), `fuzz/coverage/`,
`prepare_gpt2_test.py` e os três `.bak` de 2026-11-04.

O artefato real `.tmp-phase4/phaseV3R/pythia94.hpsi` foi apenas lido; a única
escrita em disco de um container foi uma **cópia temporária** da fixture de 26 KB
no diretório de temporários, removida ao fim do teste que a criou.

---

## 13. Fechamento

**`B2_6_PASS`** — a integração vertical experimental está comprovada dentro do
escopo: identidade, documento v3, loader seguro, snapshot imutável de máscaras,
kernel de lookup e checagens de fronteira operam juntos sobre o container real do
`EleutherAI/pythia-70m-deduped`; 68 tensores são validados e carregados, 1 é
consumido pelo kernel com paridade bit a bit contra três referências independentes,
e os 25 restantes têm a razão nomeada de não serem consumíveis.

O que este veredito **não** autoriza:

- declarar GPT-NeoX suportado — o fingerprint continua apenas transportado;
- chamar isto de runtime, inferência, geração ou modelo executável;
- afirmar fidelidade ao checkpoint original do Pythia: essa comparação não foi
  executada (§5.2, G-5);
- reutilizar o caminho como produção: ele é experimental, tem uma lacuna de
  contrato aberta (G-2) e três lacunas de identidade/ownership registradas
  (G-1, G-3, G-8).

Próximo passo é revisão humana. B3 e etapas posteriores não foram iniciadas.
