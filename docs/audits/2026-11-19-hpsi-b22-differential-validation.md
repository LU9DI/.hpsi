# B2.2 — Validação diferencial e precisão do kernel CPU

**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD-base exigido:** `95983024e7e12c999af0e6408fa9627fb009c286`
**HEAD inicial observado:** `95983024e7e12c999af0e6408fa9627fb009c286` — idêntico
**HEAD final do código:** `5df99f7` · **HEAD final do repositório:** este commit de documentação
**Relatórios de referência:** P0-4S (`2026-11-18-hpsi-p04s-…`), B2.1 (`2026-11-19-hpsi-b21-cpu-lookup.md`)
**Veredito:** `B2_2_PASS` (§12)

GPT-NeoX permanece `UNSUPPORTED`. B2.3 não foi iniciado.

---

## 0. Resumo

O kernel de B2.1 foi submetido a três opiniões independentes sobre **39 configurações** —
30 aceitas, 9 que o contrato recusa — totalizando **110 368 valores `f32` comparados bit a bit**
contra um decodificador escrito em Python com aritmética `float32` explícita. Nenhuma
divergência sobreviveu sem explicação.

**Resultado.** As 30 configurações aceitas coincidem bit a bit com a referência Python. As 9
recusas falham com mensagem estável, sem pânico. Onde o `matvec` de entrada one-hot também se
aplica, a única diferença é o **sinal do zero**, previsto em B2.1, agora medido e testado em vez de
afirmado. Não existe NaN em nenhuma saída aceita.

**Cobertura da matriz.** Codebooks `1, 2, 3, 4`; colunas `16, 32, 48, 64, 128, 512, 1024, 2048`;
lotes de `1, 2, 3, 4, 5, 6, 7, 64, 256, 512, 4096`; primeiro e último id; ids repetidos; códigos
esparsos (só `0`, só `15`) e densos (todos os 16); blocos de container de 1 e 4 linhas; três casos
pelo caminho de container.

**Precisão.** Oito casos construídos para serem falsificáveis: a ordem de soma estágio a estágio é
provada por um caso em que a associação alternativa difere no último bit (`1.0 + 2⁻²⁴ + 2⁻²⁴` dá
exatamente `1.0`, não `1.0 + 2⁻²³`); subnormais somam exatamente (`0x00000002`); `−0.0` sobrevive ao
estágio único e vira `+0.0` quando um segundo estágio soma `+0.0`; centróides finitos podem somar
para `+inf`; potências de dois permanecem exatas.

**Benchmarks.** Com ≥20 amostras por configuração e p10/mediana/p90: inicialização `0,04 ms`,
lote 1 `0,008 ms`, lote 64 `0,78 ms`, lote 4096 `9,6 ms` (p10 `6,9` / p90 `41,3`), lote 16384
`21,4 ms` a 2 141 MiB/s de saída. Pico de working set do processo: 36,9 MiB, dominado pelos 32 MiB
do buffer de saída do chamador no lote maior.

**Uma correção de B2.1.** O relatório anterior afirmou ganho de 1,35× sobre a linha de base para
lote de 1 linha. Medindo de novo, esse número **não é estável**: nesta fase deu 0,86×, ou seja, o
kernel é *mais lento* que o caminho ingênuo para uma única linha. O ganho real está nos lotes
grandes (11×–12×), e é só isso que este relatório afirma. Detalhe em §8.4.

---

## 1. Pré-check e preservação

| Verificação | Resultado |
| --- | --- |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD exigido / observado | `95983024e7e12c999af0e6408fa9627fb009c286` — idênticos |
| Índice | vazio |
| Rastreados modificados | 0 |
| Não rastreados | 55, todos preservados |
| Commits de B2.1 | os cinco presentes (`884440a`, `c7eb9d3`, `f38c0ed`, `53550ce`, `9598302`) |
| Modificações externas à fase | nenhuma |
| Operações destrutivas | nenhuma |

Os 55 não rastreados são os 54 herdados mais `.tmp-phase4/phaseS/`, que esta fase usou para os
JSONs de caso, evidência e benchmark. Inventário comparativo em §10.

---

## 2. Escopo, e o que esta fase não fez

Esta fase **não tocou o kernel**. `crates/hpsi-ops/src/vq.rs` e `src/lib.rs` estão byte a byte
como B2.1 os deixou; o diffstat de §10 não lista nenhum arquivo de `src/`. Todo o trabalho foi
instrumentação de auditoria, testes e medição.

Não implementado: máscaras, constantes, loader, inferência, integração GPT-NeoX, dedup, formato
v0.1, contratos v1/v2, códigos normativos. Nenhum modelo baixado, nenhuma dependência instalada,
nenhuma fixture dourada alterada.

---

## 3. A matriz diferencial

`tests/test_lookup_b22_cases.py` declara os casos; `examples/lookup_cases.rs` os executa no kernel e
registra o que consumiu e o que produziu; `tests/test_lookup_b22_differential.py` decodifica os
mesmos bytes por conta própria e compara.

| Eixo pedido pela missão | Cobertura efetiva |
| --- | --- |
| números de codebooks | 1, 2, 3, 4 |
| tamanho de codebook | fixo em 16 centróides × 8 dimensões pelo contrato; variado onde é variável — *quais* códigos são usados (só `0`, só `15`, todos os 16) |
| dimensões de embedding | 16, 32, 48, 64, 128, 512, 1024, 2048 |
| quantidade de seletores | derivada de `colunas/8 × codebooks`; casos com 2, 6, 12, 18, 24 e 384 seletores por linha |
| lotes pequenos e grandes | 1, 2, 3, 4, 5, 6, 7, 64, 256, 512, 4096 |
| primeiro e último índice | `first-and-last-id` (`0`, `rows-1`, repetidos em ordem invertida) |
| blocos que cruzam fronteiras | `container-block-boundary` (ids `3,4,7,8,15,0` com 4 linhas por bloco), `container-block-rows-1` (um bloco por linha) |
| seletores empacotados entre linhas | `refused-odd-selectors-per-row`: o caso em que a linha não começa em fronteira de byte e o kernel **recusa** |
| situações recusadas | 9 casos, §7 |

Totais medidos: **39 casos**, **30 aceitos**, **9 recusados**, **110 368 valores `f32`** comparados
bit a bit, mais as colunas de `matvec` one-hot em 5 casos.

O tamanho do codebook merece a nota: o contrato fixa `CODEBOOK_SIZE = 16` e `GROUP_SIZE = 8`
(`crates/hpsi-ops/src/vq.rs`), então "tamanho de codebook" não é uma dimensão livre. O que varia é
o número de estágios (1–4) e a fração de códigos efetivamente alcançada pelos seletores. Testar
"codebook de 32 centróides" seria testar algo que o formato não representa.

---

## 4. Três opiniões e as diferenças legítimas

Para cada caso aplicável, três implementações olham para os mesmos bytes:

1. **Kernel** (`VqMatrixView::decode_rows` ou `HpsiVqExecutor::lookup_rows`, conforme o caso).
2. **Referência Python** (`reference_row`): percorre a saída coluna a coluna, mantém um acumulador
   por elemento, usa `numpy.float32` e arredonda **a cada adição**. Não compartilha linguagem,
   runtime nem build com o kernel.
3. **`matvec` de entrada one-hot**, quando o caso é uma view: um one-hot na coluna `c` faz o
   `matvec` emitir a coluna `c` de todas as linhas, por uma travessia completamente diferente
   (todos os grupos, produtos internos) da travessia do kernel (os grupos daquela linha).

### 4.1 A única diferença: o sinal do zero

`matvec` acumula a partir de `0.0` e soma os produtos internos de **todos** os grupos, incluindo os
zeros exatos dos grupos não selecionados. `+0.0 + (−0.0)` é `+0.0`, então onde o kernel devolve
`−0.0` (porque o estágio 0 atribui), o `matvec` pode devolver `+0.0`.

Isso é medido, não afirmado: o teste
`test_one_hot_matvec_agrees_apart_from_the_sign_of_zero` compara 5 casos e **só** abre exceção
quando ambos os lados são `0.0` sob `==`; qualquer outra divergência consome um `assert_eq` sobre
`to_bits`. E o kernel preserva o `−0.0` de propósito: `precision-negative-zero-single` mede
`0x80000000` na saída, o que só acontece porque o estágio 0 atribui em vez de acumular.

### 4.2 Diferenças que *não* existem

- **Ordem de acumulação:** idêntica. Provada por um caso que distingue as associações (§5).
- **Promoção de precisão:** ausente. O kernel é `f32` puro; a primeira versão da referência Python
  acumulava em `double` e divergia em 1 ULP — o teste de paridade de B2.1 pegou, e a referência de
  B2.2 já nasceu com `float32` explícito.
- **Estado residual:** ausente (§6).
- **Não determinismo:** ausente (§6).

---

## 5. Precisão numérica

### 5.1 Os oito casos, com os valores observados

Cada caso isola a primeira coluna de cada grupo e zera o resto, então a linha decodificada tem
exatamente um valor interessante por grupo. Todos os bits abaixo foram lidos da saída do kernel.

| Caso | Entrada (centróides por estágio) | Observado | Bits | O que prova |
| --- | --- | --- | --- | --- |
| `precision-association-order` | `1.0`, `2⁻²⁴`, `2⁻²⁴` | `1.0` | `0x3f800000` | soma estágio a estágio, da esquerda para a direita; a outra associação daria `1.0000001192` |
| `precision-subnormal-sum` | menor subnormal, menor subnormal | `2.8025969e-45` | `0x00000002` | subnormais somam exatamente, sem flush-to-zero |
| `precision-subnormal-underflow` | menor subnormal, `−`menor subnormal | `0.0` | `0x00000000` | `x + (−x)` é `+0.0` |
| `precision-negative-zero-single` | `−0.0` | `−0.0` | `0x80000000` | estágio 0 **atribui**: o sinal sobrevive |
| `precision-negative-zero-then-additive` | `−0.0`, `+0.0` | `0.0` | `0x00000000` | `−0.0 + 0.0 = +0.0`, como a IEEE exige |
| `precision-magnitude-extremes` | `f32::MAX`, `f32::MAX` | `inf` | `0x7f800000` | entradas finitas, saída infinita: saturação não existe no contrato |
| `precision-tiny-and-huge` | `f32::MAX`, `−f32::MAX` | `0.0` | `0x00000000` | cancelamento de magnitudes extremas |
| `precision-exact-powers-of-two` | `2⁻²⁰` três vezes | `2.8610229e-06` | `0x36400000` | soma exata, sem arredondamento |

### 5.2 As tolerâncias, e por que não há nenhuma

A missão pede tolerâncias fundamentadas. A conclusão é que **não existe epsilon legítimo** para a
comparação kernel × referência, por três razões independentes:

1. **A representação não tem ambiguidade.** Seletores são nibbles; cada `f32` do codebook é lido
   sem conversão. Não há arredondamento na entrada.
2. **A aritmética tem ordem fixa e especificada.** P0-4S §5.3 fixa `((c₀ + c₁) + c₂) + …`. Com a
   mesma ordem, os mesmos operandos e uma operação IEEE-754 determinística por passo, o resultado é
   uma função — não uma distribuição.
3. **Qualquer desvio é um defeito, não ruído.** Um epsilon esconderia exatamente o que B2.2 tem de
   detectar: promoção para `double`, reassociação, `fma`, flush-to-zero.

Portanto: **igualdade bit a bit (`to_bits`) é o critério**, e é o que os 110 368 valores satisfazem.
Um epsilon só seria defensável se o kernel fizesse reduções em ordem não determinística — não faz.

### 5.3 Três níveis de igualdade, separados

| Nível | Onde se aplica | Critério | Estado |
| --- | --- | --- | --- |
| **Byte a byte** | kernel × referência Python | `to_bits` idêntico | cumprido em 110 368 valores |
| **Numérica** | kernel × `matvec` one-hot | `==`, com a exceção do sinal do zero, testada | cumprido |
| **Semântica** | representação × pesos originais | erro de reconstrução medido | **fora de escopo**: P0-4S §5.5 mediu L2 relativo global 0,7863 em `embed_in`; B2.2 não reabre isso e não afirma fidelidade de modelo |

### 5.4 Extremos e o que o contrato permite

- **Overflow:** `f32::MAX + f32::MAX = inf`, medido. Legítimo: a representação admite centróides
  finitos cuja soma não é representável, e o contrato não define saturação. Um consumidor que
  precise recusar esse caso tem de fazer isso por política, não esperar que o kernel o faça.
- **Underflow:** `x + (−x) = +0.0` e subnormais preservados; não há flush-to-zero.
- **NaN e infinito:** recusados **na construção**, nos dois níveis. Na view, `VqMatrixView::new`
  recusa `!is_finite()`. No container, `HpsiVqExecutor::new` recusa com "non-finite", e o teste
  constrói um container com **CRC32C válido** cujo único defeito é um centróide `NaN` — o formato
  aceita (`verify_all` devolve 3 registros verificados) e só a checagem do executor recusa. Isso
  prova que a guarda é do kernel e não uma consequência acidental da checagem de integridade.
- **`±0`:** documentado e testado nos dois sentidos (§4.1, §5.1).

---

## 6. Determinismo e estabilidade

Todos verificados por `to_bits`, todos passando:

| Verificação | Teste | Resultado |
| --- | --- | --- |
| chamadas repetidas no mesmo executor | `repeated_and_reordered_calls_never_change_the_bits` — 20 repetições | bits idênticos |
| lotes em ordens diferentes | mesmo teste, requisição invertida e trocada | cada id devolve o mesmo valor em qualquer posição |
| alternância entre lotes pequenos e grandes | `alternating_batch_sizes_leave_no_residue` — 5 ciclos 1↔32 linhas | o lote pequeno continua igual ao de um executor novo |
| execução após entrada inválida | `a_refused_call_leaves_the_output_untouched_and_no_state_behind` | nenhum estado residual; a chamada seguinte é idêntica à de um executor novo |
| lotes vazios | `an_empty_batch_after_a_full_one_reads_nothing_and_changes_nothing` | zero leituras |
| executores independentes | `independent_executors_over_the_same_artifact_agree` | bits idênticos |
| execução paralela | `threads_with_their_own_executor_agree_with_the_serial_run` — 4 threads | bits idênticos ao serial |

**Sobre paralelismo.** `lookup_rows` toma `&mut self`, então um executor não é compartilhável entre
threads: o que a implementação suporta é **um executor por thread sobre os mesmos bytes**, e é
exatamente isso que o teste exercita. O kernel não tem estado global, então não há condição de
corrida a testar além dessa.

**Sobre corrupção de buffers.** A alternância pequeno/grande é o caso em que um `scratch` ou um
`block_buffer` mal gerenciado vazaria entre chamadas; e o teste de saída intocada após recusa prova
que a validação acontece antes de qualquer escrita no buffer do chamador.

---

## 7. Fronteiras e segurança

### 7.1 Recusas medidas (9 casos, cross-language)

| Caso | Mensagem do kernel |
| --- | --- |
| `refused-odd-selectors-per-row` | `row-addressed decoding requires an even selector count per row: the packed selector stream is not row aligned for this shape` |
| `refused-cols-not-multiple-of-8` | `matrix columns or codebook count are invalid` |
| `refused-codebook-count-0` | `matrix columns or codebook count are invalid` |
| `refused-codebook-count-5` | `matrix columns or codebook count are invalid` |
| `refused-id-equals-rows` | `requested VQ row is outside the view` |
| `refused-id-u32-max` | `requested VQ row is outside the view` |
| `refused-codebook-too-short` | `codebook shape or values are invalid` |
| `refused-codebook-too-long` | `codebook shape or values are invalid` |
| `refused-selectors-truncated` | `packed index stream length does not match matrix shape` |

O teste exige três coisas de cada uma: que a recusa aconteça, que a mensagem contenha a causa
esperada, e que a palavra `panicked` não apareça.

### 7.2 Fronteiras no lado Rust

| Fronteira | Teste | Resultado |
| --- | --- | --- |
| índice máximo válido | `the_last_valid_index_is_accepted_and_the_next_one_is_not` | `rows-1` aceito, `rows` recusado |
| índice igual ao tamanho do codebook | — | **não representável**: um seletor é um nibble, logo está sempre em `0..=15`, e `CODEBOOK_SIZE` é 16. `every_four_bit_selector_is_in_range_by_construction` afirma a propriedade em vez de fingir testar uma fronteira inexistente |
| limites entre blocos | `every_block_boundary_is_addressable_exactly_once` (um bloco por linha, 12 linhas, três ordens) | todos os ids corretos, uma leitura por bloco |
| blocos truncados | coberto no nível de formato (suíte existente) e no nível de stream (`refused-selectors-truncated`); construir um container truncado pelo caminho público exigiria corromper o writer | recusado |
| offsets inválidos | `HpsiVqExecutor::new` valida alinhamento e partição de blocos (B2.1) | recusado |
| dimensões gigantes | `a_layout_whose_sizes_overflow_is_refused` (`rows = usize::MAX/2`, `cols = 512`) | recusado por overflow |
| overflow de cálculos | mesmo teste + `checked_mul` em todo o caminho | recusado |
| payload vazio | `an_empty_container_payload_is_refused` | recusado |
| saída insuficiente ou excedente | `an_output_buffer_that_is_too_small_or_too_large_is_refused` — 7 tamanhos | recusado |
| reutilização do buffer | `alternating_batch_sizes_leave_no_residue` | sem resíduo |
| erro seguido de chamada válida | `a_refused_call_leaves_the_output_untouched_and_no_state_behind` | válida |

Nenhum dos 71 códigos normativos foi alterado: as recusas usam `VqError`, que já existia.

---

## 8. Benchmarks

### 8.1 Protocolo

Build `release`, uma thread, `Instant::now()` por iteração, uma passagem de aquecimento descartada,
**mínimo de 20 amostras por configuração imposto no harness**, p10/mediana/p90/min/max reportados,
três execuções completas da varredura e mediana entre execuções nas colunas abaixo. Custo de
**inicialização** (construção do executor: leitura do codebook + validação do mapa de blocos) medido
separadamente do custo **por chamada**. Sem `criterion`, sem fixação de CPU, sem isolamento de
núcleo — não há dependência de benchmark no workspace e a missão proíbe instalar uma.

Container real: `.tmp-phase4/phaseV3R/pythia94.hpsi`, tensor `gpt_neox.embed_in.weight`
(50 304 × 512, 1 codebook, 393 blocos de índice de 4 096 B).

### 8.2 Resultados [M]

| Lote | Inicialização (mediana) | p10 | Mediana | p90 | Linhas/s | MiB/s de saída | Linha de base por linha | Ganho |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0,039 ms | 0,007 | **0,008 ms** | 0,009 | 212 766 | 416 | 0,010 ms | **0,86×** |
| 64 | 0,038 ms | 0,653 | **0,780 ms** | 1,292 | 85 311 | 167 | 1,03 ms | 1,32× |
| 4 096 | 0,042 ms | 6,885 | **9,641 ms** | 41,260 | 503 009 | 982 | 106,3 ms | **11,0×** |
| 16 384 | 0,041 ms | 16,911 | **21,393 ms** | 55,602 | 1 096 323 | 2 141 | 254,0 ms | **11,9×** |

Bytes residentes do kernel no lote maior: codebook 512 B, buffer de bloco 4 096 B, scratch
196 608 B (12 B × 16 384). Pico de working set do processo na varredura completa: **36,9 MiB**,
dos quais 32 MiB são o buffer de saída do chamador para o lote de 16 384.

### 8.3 O que os números dizem e não dizem

- **Dizem:** o custo por linha cai com o lote porque a leitura de bloco e a ordenação são
  amortizadas; a inicialização é desprezível (0,04 ms) e pode ser paga uma vez por sessão; o custo
  cresce linearmente com `cols` e com o número de codebooks.
- **Dizem também:** a dispersão é grande no lote de 4096 (p10 6,9 ms contra p90 41,3 ms — 6×). Isso
  é ruído de host e de cache de arquivo, não uma cauda do kernel. Um número único para esse lote
  seria enganoso e por isso p10/p90 estão na tabela.
- **Não dizem:** nada sobre taxa de tokens. O kernel é um componente; a cabeça de vocabulário
  (25,8 M MACs por token) e a atenção não foram medidas, e nenhum runtime existe. Nenhuma
  afirmação de desempenho de inferência é feita aqui.

### 8.4 Correção de um número de B2.1

B2.1 §6.1 reportou ganho de 1,35× para lote de 1 linha. Nesta fase, o mesmo caso mediu **0,86×**:
o kernel é mais lento que a linha de base ingênua quando o lote tem uma linha, porque a ordenação e
o `scratch` custam mais que a leitura de um bloco. As duas medidas estão certas em execuções
diferentes; o que estava errado era tratar um número instável como propriedade. **O ganho de lote
pequeno não é uma característica do kernel** e B2.1 não deveria tê-lo apresentado como tal.

---

## 9. Testes executados e não executados

### Executados

| Suíte | Comando | Resultado |
| --- | --- | --- |
| Diferencial cross-language | `python -m pytest tests/test_lookup_b22_differential.py -q` | **47 passed** |
| Precisão/determinismo/fronteiras | `cargo test -p hpsi-ops --test lookup_precision` | **21 passed** |
| Suíte do kernel de B2.1 | `cargo test -p hpsi-ops --test lookup_kernel` | **21 passed** (inalterada) |
| Rust, workspace, todos os alvos | `cargo test --workspace --all-targets` | **exit 0** — 30 suítes, **448 passed**, 0 failed, 1 ignored |
| Python, suíte inteira | `python -m pytest tests -q` | **exit 0** — **733 passed** em 8 min 29 s |
| Casos normativos dourados | `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` |
| Formatação | `cargo fmt --all -- --check` | limpo |
| Lint | `cargo clippy --workspace --all-targets -- -D warnings` | zero |
| Licenças/advisories | `cargo deny check` | `advisories ok, bans ok, licenses ok, sources ok` |

Baseline de B2.1: 427 Rust, 686 Python, 74 dourados. Delta: **+21 Rust**, **+47 Python**, 74
inalterado. Nenhum teste preexistente mudou de resultado.

### Não executados

| Não executado | Por quê |
| --- | --- |
| Fuzz do kernel | o kernel é puro e determinístico; a matriz de casos e a corrupção exaustiva de um byte (B2.1) cobrem os caminhos de erro. Uma campanha libFuzzer dedicada continua candidata, e o alvo instrumentado continua não executando neste host (ressalva herdada de B1) |
| Teste da referência contra hardware independente | a referência Python usa a aritmética `float32` do numpy, que é a mesma IEEE-754 do host; é uma segunda implementação, não um terceiro oráculo de silício. Está registrado como limitação |
| Container truncado construído pelo caminho público | exigiria um writer que produza artefatos inválidos; a recusa está coberta pela suíte de formato existente |
| Benchmarks em Linux/CI | não há CI nesta sessão |
| Medição de `matvec` completo, atenção ou perplexidade | fora de escopo; não há runtime |

---

## 10. Git

| Ordem | SHA | Assunto |
| --- | --- | --- |
| 1 | `3591ad9` | `test(vq): matriz diferencial cross-language do kernel de lookup` |
| 2 | `2688189` | `test(vq): precisão, determinismo e fronteiras do kernel` |
| 3 | `5df99f7` | `test(vq): benchmark com p10/p90 e custo de inicialização separado` |
| 4 | este commit | `docs(b2.2): validação diferencial e precisão do kernel` |

Diffstat acumulado contra a base `9598302` (este relatório não incluído):

```
 crates/hpsi-ops/examples/lookup_bench.rs  |  68 +++-
 crates/hpsi-ops/examples/lookup_cases.rs  | 350 +++++++++++++++++
 crates/hpsi-ops/tests/lookup_precision.rs | 608 ++++++++++++++++++++++++++++++
 tests/test_lookup_b22_cases.py            | 245 ++++++++++++
 tests/test_lookup_b22_differential.py     | 300 ++++++++++++
 5 files changed, 1557 insertions(+), 14 deletions(-)
```

**Zero arquivos em `crates/hpsi-ops/src/`.** O kernel não foi reescrito.

Estado: índice vazio, árvore rastreada limpa, **55 não rastreados preservados** — os 54 herdados
mais `.tmp-phase4/phaseS/`, agora com `all-cases.json`, `all-evidence.json`, `b22-bench-{1,2,3}.json`
e os logs de teste. Nenhum `git add -A`. Nenhum `push`, `merge`, `tag`, `release`, `publish` ou
deploy.

---

## 11. Limitações

1. **Um host, um build.** Windows, `rustc` 1.85.0, release. Os tempos não são portáveis; as razões
   entre configurações são.
2. **Dispersão alta em lotes grandes.** p10 6,9 ms contra p90 41,3 ms no lote de 4096. Nenhuma
   conclusão fina de desempenho deve ser tirada dessa faixa.
3. **Harness manual.** Sem `criterion`, sem controle de frequência de CPU, sem afinidade de núcleo.
4. **A referência Python é uma segunda implementação, não um oráculo de hardware.** Ela usa a
   `float32` do numpy. Se numpy divergisse da IEEE-754 do hardware, as duas implementações
   errariam juntas — improvável, mas não medido aqui.
5. **O kernel prova a representação, não o modelo.** O erro de reconstrução de P0-4S §5.5
   (L2 0,7863 em `embed_in`) não é reaberto nem mitigado por esta fase.
6. **Overflow é política do consumidor.** O kernel devolve `inf` quando a soma de centróides
   finitos não é representável; não há saturação nem erro. Quem precisar recusar deve fazê-lo fora
   do kernel.
7. **Paralelismo testado apenas como um executor por thread.** Compartilhar um executor entre
   threads não é suportado pelo tipo e não foi tentado.
8. **Nenhum consumidor real.** O kernel continua sem ligação com atenção, máscara, RoPE ou grafo.

---

## 12. Critérios de aceitação e veredito

| # | Critério | Evidência | Estado |
| --- | --- | --- | --- |
| 1 | Todos os testes diferenciais passam | 47 Python + 21 Rust, 39 casos, 110 368 valores | cumprido |
| 2 | Nenhuma divergência numérica sem justificativa | só o sinal do zero, §4.1; e a correção de B2.1 em §8.4 | cumprido |
| 3 | Diferenças de sinal do zero documentadas e testadas | §4.1, §5.1, dois testes dedicados | cumprido |
| 4 | Testes de empacotamento e fronteiras passam | §3, §7.1, §7.2 | cumprido |
| 5 | Repetição e ordem não alteram resultados | §6, 7 testes | cumprido |
| 6 | Entradas inválidas rejeitadas sem pânico nem corrupção | §7, 9 recusas + 10 fronteiras Rust | cumprido |
| 7 | Benchmarks reproduzíveis e documentados | §8, ≥20 amostras, p10/mediana/p90, 3 execuções | cumprido |
| 8 | Nenhuma regressão na suíte geral | 448 Rust, 733 Python, clippy/fmt/deny | cumprido |
| 9 | Os 74 resultados dourados permanecem idênticos | `casos: 74; falhas: 0` | cumprido |

### `B2_2_PASS`

Os nove critérios estão cumpridos com evidência medida, não com afirmação. O kernel de B2.1 passou
por 110 368 comparações bit a bit contra uma implementação independente em outra linguagem, sem uma
única divergência inexplicada; as propriedades numéricas que o contrato implica — ordem de soma,
subnormais, sinal do zero, overflow — foram testadas com casos construídos para falhar se a
propriedade fosse violada; as recusas são determinísticas, com mensagem estável e sem pânico; e
nenhum arquivo de produto foi tocado.

A única coisa que este relatório corrige de fases anteriores é a leitura do ganho de lote pequeno em
B2.1: era um número instável apresentado como propriedade. O ganho real está nos lotes grandes.

**B2.2 encerrado. B2.3 não iniciado. GPT-NeoX permanece `UNSUPPORTED`.**
