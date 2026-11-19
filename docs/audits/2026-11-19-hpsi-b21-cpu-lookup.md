# B2.1 — Kernel CPU de lookup

**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD base exigido:** `a90ef1c4c7288112b5c96f02fd8714de711383df`
**HEAD inicial observado:** `a90ef1c4c7288112b5c96f02fd8714de711383df` — idêntico
**HEAD final do código:** `53550ce` · **HEAD final do repositório:** este commit de documentação, imediatamente acima de `53550ce`
**Documento normativo:** `docs/audits/2026-11-18-hpsi-p04s-b2-architecture-feasibility.md`
**Veredito:** `B2_1_PASS` (§11)

GPT-NeoX permanece `UNSUPPORTED`. B2.2 não foi iniciado.

---

## 0. Resumo

O kernel existe: `HpsiVqExecutor::lookup_rows` decodifica linhas completas de uma
representação VQ a partir de ids absolutos, lendo apenas os blocos de índice que
intersectam as linhas pedidas, e uma vez por bloco. Não constrói matriz densa, não
deduplica nada, não aloca proporcional a `linhas × colunas` e não tem caminho de GPU.

Medido neste host, sobre a tabela real `gpt_neox.embed_in.weight` (50 304 × 512,
1 codebook, container de B1):

| Lote | Latência mediana | Linhas/s | Bytes residentes do kernel |
| --- | --- | --- | --- |
| 1 linha | 7 µs (5–9 µs em 3 execuções) | ~125 000 | 512 B codebook + 4 KiB bloco + 12 B |
| 64 linhas | 0,76 ms | ~84 000 | + 768 B scratch |
| 4 096 linhas | 7,9 ms (6,7–8,3 ms) | ~520 000 | + 48 KiB scratch |

Contra uma linha de base que relê e revalida uma view por linha pedida, o ganho é de
1,35× a 1,4× em lotes pequenos e de **8× a 10×** em lotes grandes, porque a linha de
base paga uma leitura de bloco e uma validação de view por linha enquanto o kernel
paga uma por bloco distinto.

Três resultados que não estavam previstos no contrato e que este documento registra:

1. **Endereçamento por linha exige contagem par de seletores por linha.** O stream é
   empacotado sobre a matriz inteira, dois seletores por byte. Uma matriz com um grupo
   e um codebook tem um seletor por linha, não tem fronteira de byte e não é
   endereçável por linha: o kernel **recusa** em vez de fatiar no offset errado. A
   regra não foi inventada — é a que `selectors_per_row` já exigia em todos os caminhos
   de container e de encoder.
2. **A ordem de soma importa para bit-exatidão.** Somar centróides de estágios num
   acumulador duplo e arredondar no fim muda 1 ULP. O teste de paridade em Python
   pegou exatamente isso antes de a referência ser corrigida para arredondar cada
   adição em f32.
3. **`lookup` e `matvec` de entrada one-hot concordam, exceto no sinal do zero.** O
   `matvec` soma os zeros exatos dos outros grupos, e `+0.0 + −0.0 = +0.0`; o kernel
   atribui o primeiro estágio e preserva `−0.0`. A diferença é documentada e testada.

---

## 1. Escopo, pré-check e preservação

| Verificação | Resultado |
| --- | --- |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD inicial | `a90ef1c4c7288112b5c96f02fd8714de711383df` — igual à base exigida |
| Índice | vazio |
| Rastreados modificados | 0 |
| Não rastreados | 55 preexistentes, todos preservados |
| Trabalho interrompido | nenhum |
| Operações destrutivas | nenhuma |

Os 55 não rastreados são os 54 herdados de P0-4S mais o diretório de evidência
`.tmp-phase4/phaseS/` desta fase. Nenhum foi movido, reescrito ou removido; o
inventário comparativo está em §9.

### 1.1 Tensão normativa entre missão e P0-4S, resolvida e registrada

P0-4S §10 define **B2.1 como contrato** ("assinatura pública, tipo de erro, documento
de contrato; nenhum código de produto além de tipos e testes de contrato") e coloca a
implementação em **B2.2**. A missão desta fase (§3–§5) pede a implementação do kernel,
a matriz de segurança e os testes diferenciais — exatamente o conteúdo que P0-4S
atribuiu a B2.2 — e ao mesmo tempo proíbe, em §7, "implementar B2.2".

Reconciliação adotada, explicitada aqui porque foi uma decisão e não uma leitura óbvia:
**implementei o kernel conforme as §§3–5 da missão, e tratei a proibição da §7 como
proibição de escopo de B2.2** — nada de loader, inferência, máscaras, constantes,
dedup ou integração. Nada do que P0-4S atribui a B2.2 além do kernel e do seu
diferencial foi tocado. Se a intenção era a leitura literal de P0-4S §10, o veredito
correto desta entrega seria `B2_1_PARTIAL` por escopo excedido, e o código do kernel
seria o artefato excedente — não um defeito de implementação.

---

## 2. Contrato implementado

```rust
// crates/hpsi-ops/src/vq.rs

/// Decodifica uma linha da view (ids relativos à view).
pub fn VqMatrixView::decode_row(&self, row: usize, output: &mut [f32]) -> Result<(), VqError>;

/// Decodifica `rows.len()` linhas da view, ordem preservada, repetição não memoizada.
pub fn VqMatrixView::decode_rows(&self, rows: &[u32], output: &mut [f32]) -> Result<(), VqError>;

/// Decodifica linhas por id absoluto lendo só os blocos que as contêm.
pub fn HpsiVqExecutor::lookup_rows(&mut self, rows: &[u32], output: &mut [f32])
    -> Result<(), VqError>;

/// Conveniência de uma chamada, espelhando `matvec_hpsi_rows`.
pub fn lookup_hpsi_rows(reader: &ModelReader, layout: HpsiVqLayout, rows: &[u32],
                        output: &mut [f32]) -> Result<(), VqError>;
```

**Entrada.** `rows` são ids de linha do tensor lógico; a ordem é preservada e a
repetição decodifica duas vezes em vez de compartilhar buffer. `output` tem
exatamente `rows.len() * cols` elementos, linha `i` em `output[i·cols .. (i+1)·cols]`.

**Saída.** `f32` host-endian, soma aditiva dos centróides na ordem dos estágios.

**Domínio.** `row < layout.rows`, com `rows` vindo do layout verificado pelo
`HpsiVqExecutor::new` contra os descritores do container. Fora do domínio é erro, nunca
`unwrap`, nunca leitura adjacente.

**Precisão.** Aritmética `f32`; estágio 0 **atribui** e os seguintes **somam**, então um
codebook único reproduz o centróide bit a bit, inclusive o sinal de um zero.

**Memória.** `O(cols)` de saída (do chamador), `O(1)` de temporários por linha, um bloco
de índice residente, `12 B` de scratch por linha pedida. O codebook é carregado uma vez
no `new`, não por chamada.

**Limite explícito.** `MAX_LOOKUP_ROWS = 2²⁰` linhas por chamada, o que mantém o scratch
do kernel em 12 MiB independentemente do pedido. O buffer de saída do chamador continua
sendo o limite real: um lote cheio sobre as 512 colunas de Pythia exigiria 2 GiB.

**Determinismo.** A ordem de visita dos blocos é derivada de `(índice do bloco, linha de
destino)` ordenado, não da ordem do pedido, e a soma de cada linha tem ordem fixa. Duas
chamadas com a mesma entrada produzem bits idênticos; a ordem inversa da mesma lista
produz os mesmos blocos de saída, permutados.

---

## 3. Algoritmo

```
lookup_rows(rows, output)
  valida rows.len() * cols == output.len()          (checked_mul, antes de tudo)
  valida rows.len() <= MAX_LOOKUP_ROWS
  se rows vazio -> Ok, sem ler nada
  para cada (destino, id) em rows:
      id < layout.rows ?                    senão erro de domínio
      bloco = partition_point(index_blocks, end_row > id)
      scratch.push({bloco, linha_no_bloco, destino})
  ordena scratch por (bloco, destino)      -- visita determinística
  para cada grupo contíguo de mesmo bloco:
      lê o bloco uma vez em buffer reutilizado (read_block_into)
      para cada slot do grupo:
          seletores = buffer[linha_no_bloco * bytes_por_linha ..][..bytes_por_linha]
          decodifica a linha em output[destino*cols ..][..cols]
```

`decode_selectors_into` é a interpretação única da representação no crate: seletor
`group · codebook_count + stage`, nibble baixo primeiro, centróide
`(stage · 16 + code) · 8`, estágio 0 atribuindo e os demais somando em ordem.

Complexidade: `O(cols)` por linha — 64 gathers e 512 escritas de `f32` para Pythia —
mais `O(k log k)` de ordenação do lote e uma leitura de bloco por bloco tocado. O
caminho `matvec` com vetor one-hot faria `rows · cols/8 · 16` operações para o mesmo
resultado (25,8 M contra 512 na tabela de Pythia), que é a razão de o lookup existir.

---

## 4. Validações

Antes de decodificar qualquer byte:

| Validação | Onde | Rejeita |
| --- | --- | --- |
| formas e `codebook_count` | `selectors_per_row` via `row_selector_bytes` | `cols = 0`, `cols % 8 ≠ 0`, count fora de 1..=4 |
| alinhamento por linha | `row_selector_bytes` | contagem ímpar de seletores por linha (ver §5.1) |
| tamanho do codebook | `decode_selectors_into` e `VqMatrixView::new` | `len ≠ 16 · count`, valores não finitos |
| tamanho do stream | idem | `selectors.len() ≠ bytes_por_linha` |
| tamanho da saída | `decode_row`, `decode_rows`, `lookup_rows` | `output.len()` incompatível |
| ids | `decode_row`, `lookup_rows` | `row ≥ rows`, bloco inexistente |
| somas derivadas | todas | `checked_mul` / `checked_add` em elementos, bits, bytes, offsets e destinos |
| lotes | `decode_rows`, `lookup_rows` | `> 2²⁰` linhas |
| descritores | `HpsiVqExecutor::new` (inalterado) | codebook não `F32`/rank 3/dims exatos, índices não `Opaque`/rank 1/bytes exatos, blocos não alinhados por linha, partição não contígua |

**Nenhuma leitura ou escrita direta em slice.** O decode usa `get`/`get_mut` em
seletores, centróides e destino, então qualquer entrada malformada retorna erro em vez
de indexar fora dos limites. O executor já usava indexação direta em `matvec`; o novo
caminho não.

---

## 5. Lacunas normativas documentadas

### 5.1 Alinhamento por linha (a única lacuna que mudou comportamento)

P0-4S §5.3 descreve `rows: &[u32]` como "ids de linha" sem dizer que o empacotamento de
seletores é feito sobre a matriz inteira. Consequência: com contagem **ímpar** de
seletores por linha, duas linhas compartilham um byte, `linha · bytes_por_linha` não cai
em fronteira e a decodificação por linha é indefinida.

Não inventei uma interpretação: `selectors_per_row` — usado por `VqMatrix::encode`, por
`to_hpsi_tensors` e por `HpsiVqExecutor::new` — já exigia contagem par, e
`HpsiVqExecutor::new` já exigia blocos alinhados por linha. O kernel apenas torna a
pré-condição explícita, com mensagem própria
(`row-addressed decoding requires an even selector count per row`), e o teste
`a_row_without_a_byte_boundary_is_refused_not_misaddressed` prova que a matriz continua
decodificável por `matvec` enquanto o lookup por linha é recusado.

Efeito prático: nenhum. Toda matriz produzida por `VqMatrix::encode` é alinhada.

### 5.2 B2.1 versus B2.2

Registrado em §1.1.

### 5.3 Ordem de soma e o sinal do zero

P0-4S §5.3 especifica `((c₀ + c₁) + c₂) + …`. Implementado literalmente, com estágio 0
atribuindo em vez de somar a um acumulador zerado, para que um codebook único devolva o
centróide exato. O `matvec` de entrada one-hot, por somar os zeros dos outros grupos,
pode devolver `+0.0` onde o kernel devolve `−0.0`; ambos valem `0.0` sob `==`, e a
diferença está confinada ao bit de sinal. Documentado no código, no teste e aqui.

### 5.4 Lote vazio e dimensão vazia

A missão pede "comportamento definido para dimensões vazias, quando permitido pelo
contrato". Definição adotada, e testada:

- **lote vazio** (`rows == []`): sucesso, nenhuma leitura, nenhuma escrita. É a
  operação neutra e é o que um gerador token a token pode emitir no fim de uma sequência.
- **dimensão vazia** (`rows == 0` ou `cols == 0` na matriz): recusada, como o contrato já
  fazia em `VqMatrixView::new` e em todo o caminho de container. Não é representável.

### 5.5 Índices negativos

Não são representáveis: a API toma `u32`. Não existe ponto de entrada com sinal para
testar. O limite alcançável é `0`, `rows` e `u32::MAX`, e os três são testados.

---

## 6. Benchmarks

Protocolo: build `--release`, `Instant::now()` por iteração, uma passagem de aquecimento
descartada, mediana de 200 iterações (lotes ≤ 64) ou 20 (lotes maiores), uma thread, sem
harness estatístico — o workspace não aceita dependência de benchmark e a missão proíbe
instalar uma. **Nenhum número aqui é portável**; o que é portável são as razões.

Máquina: a mesma de P0-4S (Windows, `rustc` 1.85.0). Cache de arquivo quente.

### 6.1 Container real — `gpt_neox.embed_in.weight`, 50 304 × 512, 1 codebook

`.tmp-phase4/phaseV3R/pythia94.hpsi`, codebook tensor 2, índices tensor 3. Três
execuções completas; a coluna é o mediano das medianas.

| Lote | Mediana (min–max entre execuções) | Linhas/s (melhor) | MiB/s decodificados | Blocos tocados | Linha de base por linha | Ganho |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 7 µs (5–9) | 212 766 | 104 | 1 | 9,5 µs | 1,35× |
| 64 | 0,76 ms (0,758–0,817) | 84 377 | 41 | 64 | 1,08 ms | 1,42× |
| 4 096 | 7,9 ms (6,7–8,3) | 610 305 | 298 | 393 | 63 ms | 8,0× |

Leitura: com 4 096 ids aleatórios sobre 50 304 linhas, o kernel toca os 393 blocos de
índice (a tabela inteira, 1,6 MB de seletores) uma vez cada, e decodifica 8 MiB de saída
em 8 ms. A latência de uma linha isolada, 7 µs, já está três ordens de grandeza abaixo de
qualquer orçamento de geração de token — o lookup não é o gargalo, como P0-4S previu.

### 6.2 Varredura sintética

Containers sintéticos determinísticos (`VqMatrix::encode`), 256 linhas, blocos de 8 linhas.

| Caso | Mediana | Linhas/s | MiB/s | Blocos | Ganho vs linha de base |
| --- | --- | --- | --- | --- | --- |
| `cols=512` lote 1 | 2 µs | 625 000 | 1 221 | 1 | 2,1× |
| `cols=512` lote 16 | 9 µs | 1 777 778 | 3 472 | 1 | 4,2× |
| `cols=512` lote 256 | 0,134 ms | 1 913 303 | 3 737 | 1 | 4,1× |
| `cols=64` lote 64 | 9 µs | 7 191 011 | 1 756 | 2 | 4,5× |
| `cols=256` lote 64 | 0,021 ms | 3 033 175 | 2 962 | 2 | 4,4× |
| `cols=1024` lote 64 | 0,067 ms | 956 652 | 3 737 | 1 | 3,6× |
| `cols=512` 2 codebooks lote 64 | 0,062 ms | 1 027 287 | 2 006 | 1 | 3,6× |
| `cols=512` 4 codebooks lote 64 | 0,106 ms | 602 070 | 1 176 | 1 | 4,8× |

O custo cresce linearmente com `cols` (1 024 colunas custam ~3,2× 256 colunas) e cresce
com o número de codebooks (4 codebooks custam ~1,7× 1 codebook em `cols=512`), como a
soma aditiva exige. Nada aqui contradiz `O(cols)`.

### 6.3 Memória

| Medida | Valor | Natureza |
| --- | --- | --- |
| codebook residente | 512 B | medido (layout) |
| buffer de bloco de índice | 4 096 B | medido (descritor do container) |
| scratch | 12 B × linhas pedidas (12 B a 48 KiB nos lotes medidos) | medido (contagem de slots) |
| pico de working set do processo de benchmark completo | **12,6 MiB** | medido (`GetProcessMemoryInfo`, polling de 5 ms) |

Separando as três categorias que a missão exige: **medido** são as quatro linhas acima;
**estimado** é a extrapolação "um lote de 2²⁰ linhas custaria 12 MiB de scratch e
2 GiB de saída" (aritmética sobre os mesmos números); **teórico** é `O(cols)` por linha
com `O(1)` de temporários, que nenhuma medição refutou.

---

## 7. Testes

### 7.1 Suíte do kernel — 21 testes

`crates/hpsi-ops/tests/lookup_kernel.rs`. Os doze casos obrigatórios da missão, na ordem
em que ela os pede:

| # | Caso exigido | Teste |
| --- | --- | --- |
| 1 | lookup básico | `lookup_basic_row_matches_the_reference` |
| 2 | múltiplos índices | `lookup_multiple_ids_preserves_order_and_repetition` |
| 3 | primeiro e último índice válidos | `first_and_last_row_ids_are_valid` |
| 4 | índice fora do intervalo | `row_id_at_and_beyond_the_upper_bound_is_refused` |
| 5 | codebook com uma entrada | `single_codebook_reproduces_its_centroid_exactly`, `a_single_codebook_preserves_the_sign_of_negative_zero` |
| 6 | dimensões mínimas | `minimum_row_addressable_dimensions_decode_two_groups` |
| 7 | dimensões vazias, conforme contrato | `empty_batch_is_a_no_op_and_empty_dimensions_are_refused` |
| 8 | incompatibilidade de dimensões | `incompatible_shapes_are_refused` |
| 9 | overflow | `overflow_in_derived_sizes_is_refused` |
| 10 | truncamento | `truncated_streams_are_refused`, `a_container_whose_index_tensor_is_missing_is_refused_before_decoding` |
| 11 | determinismo | `lookup_is_deterministic_across_calls_and_request_orders` |
| 12 | equivalência byte a byte com referência independente | `container_lookup_matches_the_reference_bit_for_bit`, `additive_codebooks_match_the_reference_bit_for_bit`, `rounding_heavy_weights_also_match_the_reference` |

Mais, fora da lista obrigatória: `lookup_reads_each_touched_index_block_exactly_once`
(uma leitura por bloco distinto, medida por `payload_bytes_read`),
`lookup_agrees_with_a_one_hot_matvec_except_for_the_sign_of_zero`,
`a_row_without_a_byte_boundary_is_refused_not_misaddressed`,
`malformed_selector_streams_never_panic` (todas as 256 corrupções de um byte),
`a_batch_above_the_kernel_row_limit_is_refused_without_allocating_output`.

**A referência é independente.** `reference_row` no arquivo de teste percorre a saída
coluna a coluna (o kernel percorre grupo a grupo), mantém um acumulador por elemento e
não chama nenhuma função do kernel. Toda comparação é por `to_bits`, então um bit de
mantissa divergente reprova.

### 7.2 Paridade cross-language — 5 testes

`tests/test_lookup_kernel_parity.py` decodifica, em Python, os mesmos bytes que o kernel
consumiu (codebook e stream de seletores vêm crus do container) e compara bit a bit com
a saída do kernel, para 1, 3 e 4 codebooks.

Este teste já pagou o seu custo: a primeira versão da referência acumulava em `double` e
divergia do kernel em **1 ULP**; o teste acusou antes de a referência ser corrigida para
arredondar cada adição em `f32`. Ele também tem um teste anti-vacuidade
(`test_the_reference_is_not_vacuous`) que reprova um decodificador que devolvesse zeros,
`NaN`, ou linhas indistinguíveis.

### 7.3 Suítes de regressão

| Suíte | Comando | Resultado |
| --- | --- | --- |
| Rust (workspace, todos os alvos) | `cargo test --workspace --all-targets` | **exit 0** — 28 suítes, **427 passed**, 0 failed, 1 ignored |
| Python | `python -m pytest tests -q` | **exit 0** — **686 passed** em 27 min |
| Casos normativos | `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` |
| Formatação | `cargo fmt --all -- --check` | limpo |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` | zero |
| Licenças/advisories | `cargo deny check` | `advisories ok, bans ok, licenses ok, sources ok` (só o aviso preexistente `license-not-encountered: Unicode-3.0`) |

Baseline de P0-4S: 406 testes Rust, 681 Python, 74 casos. Delta: **+21 Rust** (o arquivo
novo), **+5 Python** (paridade), 74 inalterado. Nenhum teste preexistente mudou de
resultado e nenhuma fixture dourada foi tocada.

### 7.4 Testes não executados

| Não executado | Por quê |
| --- | --- |
| Campanha de fuzz estrutural do kernel | o kernel é determinístico e puro; a corrupção exaustiva de um byte (256 casos) e o limite de lote cobrem os caminhos de erro. Uma campanha libFuzzer dedicada ao kernel é candidata a B2.2 |
| libFuzzer instrumentado | ressalva de host herdada de B1 (`clang_rt.asan_dynamic-x86_64.dll` ausente) |
| Benchmarks de `matvec` completo / geração de tokens | fora de escopo: não há runtime |
| Teste em CI Linux | não há CI nesta sessão; os números são deste host |
| Comparação contra o modelo original em perplexidade | fora de escopo e proibido sem runtime |

---

## 8. Compatibilidade

| Item | Estado |
| --- | --- |
| Formato físico v0.1 | inalterado |
| Contratos v1/v2 | inalterados |
| Contrato v3 e 71 códigos normativos | inalterados; nenhum código novo, `VqError` reaproveitado |
| Fixtures douradas (74) | inalteradas; `--check` verde |
| `docs/format-v0.1.md` | intocado |
| API pública existente | `HpsiVqExecutor` ganhou dois campos privados (`scratch`, `block_buffer`) e um método; `VqMatrixView` ganhou dois métodos; `matvec`/`matvec_rows`/`encode*` inalterados |
| Dependências | nenhuma adição |
| Deduplicação | nenhuma |
| GPT-NeoX | continua `UNSUPPORTED` |

O kernel consome a representação **como ela é**: não muda dtype, não reordena eixos, não
reinterpreta `Opaque`, não converte constantes em parâmetros, não toca máscaras.

---

## 9. Git

| Ordem | SHA | Assunto |
| --- | --- | --- |
| 1 | `884440a` | `feat(vq): kernel CPU de lookup de linhas` |
| 2 | `c7eb9d3` | `test(vq): kernel de lookup contra referência independente` |
| 3 | `f38c0ed` | `test(vq): paridade cross-language e benchmark do kernel de lookup` |
| 4 | `53550ce` | `style(test): usa slice em vez de vec temporário no teste de matvec` |
| 5 | este commit | `docs(b2.1): kernel CPU de lookup` |

O commit 4 existe porque a correção de `clippy::useless_vec` só apareceu quando o
`-D warnings` rodou depois do commit 2; corrigir o commit 2 exigiria rebase, que a missão
proíbe, então a correção foi um commit próprio. Efeito: o commit 2 isolado não passa em
`clippy -D warnings`; o HEAD passa.

Diffstat acumulado contra a base `a90ef1c`:

```
 crates/hpsi-ops/examples/lookup_bench.rs | 408 +++++++++++++++
 crates/hpsi-ops/src/lib.rs               |   2 +-
 crates/hpsi-ops/src/vq.rs                | 332 +++++++++++++
 crates/hpsi-ops/tests/lookup_kernel.rs   | 822 +++++++++++++++++++++++++++++++
 tests/test_lookup_kernel_parity.py       | 140 ++++++
 5 files changed, 1703 insertions(+), 1 deletion(-)
```

(mais este relatório). Índice vazio, árvore rastreada limpa, 55 não rastreados preservados
— os 54 herdados mais `.tmp-phase4/phaseS/` com os JSONs de benchmark, os logs e os
vetores de paridade.

Nenhum `git add -A`. Nenhum `push`, `merge`, `tag`, `release`, `publish` ou deploy.

---

## 10. Limitações conhecidas

1. **Um host, um build.** Os tempos são de Windows/release nesta máquina. A dispersão
   entre execuções do mesmo caso chegou a 25% (lote 4 096: 6,7 a 8,3 ms), o que já é
   maior que qualquer diferença que o relatório precise distinguir.
2. **Harness manual.** Sem `criterion`, os números não têm intervalo de confiança,
   controle de frequência de CPU nem isolamento de núcleo.
3. **Lotes pequenos não ganham do caminho ingênuo por margem grande** (1,35×–1,4×),
   porque a ordenação e o scratch dominam. Para uma linha isolada o ganho é marginal; o
   ganho real está em lotes.
4. **O kernel prova a representação, não o modelo.** P0-4S §5.5 mediu que a decodificação
   das linhas de `embed_in` tem L2 relativo global 0,7863 contra o checkpoint. Um kernel
   bit-exato sobre essa representação continua sendo um modelo distante do original.
5. **Sem medição de `matvec`.** O gargalo de um modelo deste porte é a cabeça de
   vocabulário (25,8 M MACs por token), e não existe benchmark de `matvec` no workspace.
   Este relatório não faz afirmação de taxa de tokens.
6. **`Opaque` continua sem dimensão verificada pelo formato.** O buraco de P0-4S §6.3 não
   é fechado aqui: `HpsiVqExecutor::new` valida os bytes declarados contra o layout, mas
   a obrigação de recusar `Opaque` sem `source_shape` e sem documento é do loader (B2.5).
7. **Nenhum consumidor real existe ainda.** O kernel não está ligado a atenção, máscara,
   RoPE nem grafo: isso é B2.3–B2.6.

---

## 11. Critérios de saída e veredito

Critérios de P0-4S §10 para B2.1, mais os desta missão:

| Critério | Evidência | Estado |
| --- | --- | --- |
| Assinatura pública e tipo de erro | §2 | cumprido |
| Documento de contrato com invariantes e domínio | §2, §3, §5 | cumprido |
| Kernel implementado sem dependência nova | §2, §8 | cumprido |
| Validação completa antes de decodificar | §4 | cumprido |
| Segurança: entradas malformadas não panicam | §7.1, 256 corrupções + limites | cumprido |
| Bit-exatidão contra referência independente | §7.1 (Rust) e §7.2 (Python) | cumprido |
| Determinismo | §7.1, duas ordens de requisição | cumprido |
| Benchmarks medidos, com estimativa e teoria separadas | §6 | cumprido |
| Nenhuma regressão | §7.3 (427 / 686 / 74) | cumprido |
| Escopo: sem loader, inferência, máscara, constante, dedup, B2.2 | §8 | cumprido |
| GPT-NeoX não declarado | §8 | cumprido |

### `B2_1_PASS`

O contrato está implementado, os doze testes obrigatórios e a matriz de segurança estão
verdes, a equivalência bit a bit foi provada por duas referências independentes (uma em
Rust, uma em Python), nenhuma regressão apareceu, e a única lacuna normativa encontrada
foi resolvida por derivação de uma regra já existente no repositório — não por invenção —
e está documentada em §5.1.

A ressalva de escopo de §1.1 é a única coisa que poderia deslocar este veredito para
`B2_1_PARTIAL`: ela depende de qual leitura de P0-4S §10 prevalece, e a decisão é do
revisor, não do implementador.

**B2.1 encerrado. B2.2 não iniciado. GPT-NeoX permanece `UNSUPPORTED`.**
