# P0-4S — Arquitetura e viabilidade de B2

**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD base exigido:** `ed18ed9cb2e24c30144ef36411b513a241a83500`
**HEAD no início:** `ed18ed9cb2e24c30144ef36411b513a241a83500`
**Natureza desta fase:** investigação documental e experimental. Nenhuma linha de produto foi
escrita, nenhum contrato foi alterado, nenhum tensor foi reimportado, nenhum fixture dourado foi
tocado. GPT-NeoX continua `UNSUPPORTED`.

**Veredito:** `B2_FEASIBLE_WITH_CONDITIONS` (§13).

---

## 0. Resumo executivo

B2 é a etapa que transformaria um container v3 verificado em um modelo que executa. Esta fase
mediu, sobre o artefato real de Pythia-70M produzido por B1, tudo o que B2 herda: as seis máscaras,
as doze constantes, o custo de leitura e verificação, a granularidade de bloco em que um kernel de
lookup teria de trabalhar, e o que cada camada existente aceita e recusa.

Sete resultados organizam o resto do documento.

1. **O container cobre 94/94 tensores.** B1 fechou a lacuna de P0-4P (que importava 88/94 e recusava
   os seis `masked_bias` por não haver rank 0). O artefato tem 29 844 284 B, 120 tensores físicos
   (94 lógicos, 26 deles expandidos em par `codebook`+`indices`), 1 474 blocos e 1 475 registros de
   integridade.

2. **As seis máscaras são bytes idênticos e independentes.** Seis tensores, seis faixas de blocos
   distintas (`790/904/1018/1132/1246/1360`), 64 blocos de 65 536 B cada, `sha256`
   `83dd5f1a…` nos seis, valor idêntico ao declarado no documento. Conteúdo medido célula a célula:
   apenas `0` e `1`, triangular inferior inclusive a diagonal, `2 098 176` uns = `2048·2049/2` e
   `2 096 128` zeros = `2048·2047/2`, `2048/2048` linhas conformes. Sem deduplicação: 24,0 MiB, ou
   **84,85%** do payload.

3. **A camada de container é cega a semântica, e isso está certo.** Três containers com máscaras
   internamente consistentes (todo CRC32C recalculado) mas semanticamente quebradas — triângulo
   superior ligado, valor `3` numa máscara 0/1, diagonal removida — passam em `hpsi verify` com
   `exit 0`, e são recusados por `hpsi manifest-verify` com `v3.source.sha256_mismatch`,
   `v3.source.shared_group_unequal` e `v3.content.predicate` **nomeando a coordenada exata**
   (`row 100 column 500 is 1, expected 0`). A separação parser/verificador funciona; o loader é que
   não pode pular o verificador.

4. **O binding dimensão↔bytes é forte, e a exceção `Opaque` é compensada — com um buraco residual
   estreito e medido.** Dimensões de tensor comum são presas a `logical_nbytes`
   (`tensor.rs:123-147`, com `checked_mul` e mensagem própria) e a orientação prende `Opaque` a
   `source_shape`. Mas um tensor `Opaque` cuja proveniência não declare `source_shape`, num
   container sem documento v3, é aceito por `hpsi verify` com `exit 0` mesmo declarando `2^40` na
   dimensão. É o único ponto em que uma carga futura herdaria uma dimensão não verificada.

5. **Verificar tudo antes de consumir é barato neste tamanho.** Ler os 28,5 MiB: `20,5 ms`
   (1 457 MB/s). `hpsi verify` (CRC dos 1 475 registros): `404 ms`. `hpsi manifest-verify` completo
   (CRC + 68 `sha256` recomputados + 6 varreduras de predicado + binding): `428 ms`. Pico de
   working set nos três casos: **4,4–5,0 MiB**. Não existe trade-off entre verificar e caber na
   memória.

6. **O kernel de lookup é pequeno, e a representação é que é lossy.** Uma linha de embedding custa
   **32 B** de seletores, vive num bloco de 4 096 B (128 linhas por bloco), e decodifica para
   **2 048 B** de F32 a partir de um codebook de 512 B residente: expansão de 64×, complexidade
   `O(cols)`, nenhuma matriz densa. Medido contra o checkpoint de origem, a decodificação das linhas
   de `gpt_neox.embed_in.weight` tem L2 relativo global `0,7863`, co-seno mediano `0,6188` e erro
   absoluto máximo mediano `0,0814`; para `embed_out.weight`, `0,5835` e `0,8135`. Um kernel
   bit-exato sobre essa representação continua sendo um modelo numericamente distante do original:
   **a lacuna de B2 não é o kernel, é a representação**, e B2 não pode prometer qualidade de modelo.

7. **A arquitetura de carga recomendada é C (híbrida).** Estruturas pequenas residentes (184 010 B
   de diretórios + 13 KiB de codebooks) com matrizes grandes lidas por bloco sob demanda. Medido, o
   cenário A custa 28,3 MiB residentes para ganhar `20,5 ms` de leitura; o cenário C custa ~5 MiB e
   paga latência de bloco (`645 µs` por leitura de 1 MiB após `seek`, blocos úteis de 4 KiB a
   64 KiB). Para um artefato deste tamanho, A é viável e C é mais defensável; B puro não se justifica.

As condições que separam este veredito de um `B2_FEASIBLE` simples estão em §13: o kernel não
existe, as decisões de consumo de máscara e de constante não estão tomadas, a decisão de dedup
continua explicitamente fora, e a avaliação de qualidade da representação VQ em tensor real é
ausente — a única evidência de erro existente era sintética (`docs/benchmark-vq.md`).

---

## 1. Base, escopo e pré-check

| Verificação | Resultado |
| --- | --- |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD exigido | `ed18ed9cb2e24c30144ef36411b513a241a83500` |
| HEAD observado | `ed18ed9cb2e24c30144ef36411b513a241a83500` — idêntico |
| Índice | vazio |
| Arquivos rastreados modificados | 0 |
| Arquivos não rastreados | 54 preexistentes, todos preservados |
| `docs/format-v0.1.md` | intocado |
| 74 fixtures dourados | intocados |
| Operações destrutivas | nenhuma |

Comandos do pré-check: `git rev-parse HEAD`, `git status --porcelain`, `git diff --stat`,
`git diff --cached --stat`.

Documentos normativos lidos integralmente antes de qualquer medição: P0-4K (desenho GPT-NeoX,
507 linhas), P0-4L (contrato normativo, 767 linhas), P0-4M (baseline dourada, 224), P0-4N
(reprodutibilidade, 354), P0-4O (implementação v3, 306), P0-4P (integração de container, 579),
P0-4Q (contrato de binding), P0-4R (implementação de B1), P0-4R.1 (fechamento de B1).

Superfície de código inspecionada: `docs/format-v0.1.md`, `crates/hpsi-format/src/{header,metadata,
reader,tensor,limits,source,region,integrity,writer}.rs`, `crates/hpsi-ops/src/{vq,projection,
model_import,model_import_writer,orientation}.rs`, `crates/hpsi-ops/src/orientation/manifest_v3/
{planes,profile,schema}.rs`, `apps/hpsi-cli/src/{main,manifest_v3}.rs`, `tools/manifest_v3*.py`.

### 1.1 O que esta fase não fez

Não iniciou B2. Não escreveu kernel, loader ou runtime de inferência. Não declarou suporte a
GPT-NeoX. Não alterou o formato físico v0.1, nem os contratos v1/v2, nem os 71 códigos normativos.
Não deduplicou nada. Não baixou pesos. Não instalou toolchain, runtime ou dependência. Não
rebaselinou fixture. Não fez `push`, `merge`, `tag`, `release` ou deploy.

---

## 2. Método e disciplina de evidência

Toda afirmação abaixo carrega uma marca:

- **[M] medido** neste host, nesta fase, com o comando citado.
- **[E] estimado** por aritmética sobre medidas, com a premissa declarada.
- **[H] hipótese** arquitetural, explicitamente não verificada.

Nenhum benchmark foi inventado. Onde não existe medição — throughput de matvec neste host, por
exemplo — o documento diz que não existe.

### 2.1 Artefatos de evidência

Quatro scripts read-only, preservados em scratch (fora do repositório versionado, como em P0-4P):

| Script | O que mede |
| --- | --- |
| `.tmp-phase4/phaseS/10-evidence.py` | censo de classes, massa de payload, seis máscaras, doze constantes, custos de leitura/verificação, working set |
| `.tmp-phase4/phaseS/11-lookup.py` | layout de seletores, custo por linha, erro de reconstrução contra o checkpoint |
| `.tmp-phase4/phaseS/12-mask-layers.py` | três máscaras semanticamente quebradas contra `verify` e `manifest-verify` |
| `.tmp-phase4/phaseS/13-dims-gap.py` | binding dimensão↔bytes, incluindo o caso `Opaque` |

Entradas: `.tmp-phase4/phaseV3R/pythia94.hpsi`
(`sha256 b55d0b6edff56f125550726ef4eb8b33e0ce1b7bf68e505698f0b2c204559479`, 29 844 284 B),
`tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json`
(`sha256 95bc7e364ab694db18270faeae330f91b6878aa1d5dc71c1d6e9a8588775ab5b`), e o checkpoint pinado
`C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors`. Todos abertos em modo
leitura; as variantes foram escritas em `.tmp-phase4/phaseS/`.

### 2.2 Host

Windows, `rustc`/`cargo` 1.85.0, Python 3.14.6, `numpy` disponível. Os tempos foram tomados com o
binário **release** (`cargo build --release -p hpsi-cli`, 11 min 22 s); números de build debug
aparecem apenas onde a diferença é ela mesma instrutiva (`verify`: 6 641 ms debug contra 404 ms
release). Leituras repetidas 3–5 vezes, reportado o mediano. Working set medido por
`GetProcessMemoryInfo` em polling de 5 ms sobre o processo filho.

Nenhum número aqui é portável: são deste host, desta cache de arquivo e deste binário. O que é
portável são as razões e as ordens de grandeza relativas ao tamanho do artefato.

---

## 3. S1 — As seis máscaras persistentes

### 3.1 O que os bytes são [M]

| Campo | Valor medido, nas seis |
| --- | --- |
| nome | `gpt_neox.layers.{0..5}.attention.bias` |
| rank / dims | 4 / `[1, 1, 2048, 2048]` |
| dtype | `U8` |
| bytes lógicos | 4 194 304 |
| blocos | 64 por máscara, `65 536 B` cada, sem sobreposição |
| primeira bloco | 790, 904, 1018, 1132, 1246, 1360 (passo 114) |
| `sha256` do payload | `83dd5f1a5a07912d2e7dbb73b75edeb2ce4c1f1d6ec48144a887bd4a4f72325b`, nos seis |
| `sha256` declarado no documento | idêntico nos seis |
| valores presentes | `{0, 1}` apenas; nenhum byte > 1 |
| contagem | uns `2 098 176` = `2048·2049/2`; zeros `2 096 128` = `2048·2047/2` |
| estrutura | triangular inferior **inclusive a diagonal**: `2048/2048` linhas conferem byte a byte |
| `predicate` declarado | `{"kind": "causal_mask_tril"}` |
| `shared_group` | `causal_mask` |

Total: 24,0 MiB, `6 × 4,0 MiB`, **84,85%** do payload e 84,4% do arquivo.

### 3.2 Semântica

A máscara é o fator causal da atenção, não um parâmetro. Em GPT-NeoX ela entra como máscara
multiplicativa `0/1` e o escalar `masked_bias` (S2) supre o valor aditivo que anula as posições.
A forma canônica é [H] — é a da definição do modelo, não algo que o HPSI verifique:

```
peso[i][j] = score[i][j] · mask[i][j] + (1 − mask[i][j]) · masked_bias
           = score[i][j]          se j ≤ i
           = −∞                   se j > i
```

Duas consequências que B2 não pode ignorar:

- **A máscara e `masked_bias` são um par.** O que HPSI pode afirmar com certeza é o byte: a máscara
  seleciona e `masked_bias` é `0xfc00`. Consumir a máscara sem assegurar esse predicado deixa as
  posições futuras com peso finito em vez de zero exato — o resultado deixa de ser causal, e isso
  não produz nenhum erro em tempo de execução.
- **O domínio é booleano estrito.** Não há tolerância numérica: `3` não é "verdadeiro". Medido, o
  predicado do verificador recusa `3` tanto onde espera `1` quanto onde espera `0` (§3.4).

A origem do `−1e9` do `masked_bias` é conjectura registrada em P0-4J (H2); o que é fato é o valor
gravado, `0xfc00`, e o predicado `negative_infinity_scalar`.

### 3.3 Consumo em runtime, e por que não exige cópia integral

Para uma sequência de comprimento `T ≤ 2048`, um passo de atenção precisa apenas do canto
`[T, T]` — e apenas da janela `[key_length − query_length, key_length)` no decode incremental. As
linhas são contíguas no payload: a linha `r` da máscara é o intervalo `[r·2048, (r+1)·2048)`.

- [M] um bloco de máscara tem 65 536 B = 32 linhas de 2 048 B.
- [E] `T = 512` exige `512 × 2 048 B = 1,0 MiB` = 16 blocos consecutivos, lidos sequencialmente.
- [M] uma leitura de 1 MiB após `seek` custa `645 µs` de mediano neste host.

Ou seja: a leitura da máscara pode ser **por janela de linhas**, sem materializar os 4 MiB, e sem
nenhuma reconstrução densa. Não existe, hoje, nenhum consumidor que faça isso — é uma obrigação de
B2, não uma capacidade existente.

### 3.4 Validação de dimensão, conteúdo e valor: quem vê o quê [M]

Três camadas, três respostas, medidas com containers construídos para o teste (todo CRC32C
recalculado, de modo que o artefato é exatamente o que um produtor que reescreveu o arquivo
entregaria):

| Violação injetada | `hpsi verify` (integridade) | `hpsi manifest-verify` (v3) |
| --- | --- | --- |
| triângulo superior ligado: `mask[3][100][500] = 1` | `exit 0` — aceita | `exit 1`: `v3.source.sha256_mismatch`, `v3.source.shared_group_unequal`, `v3.content.predicate` — `row 100 column 500 is 1, expected 0 (lower triangle inclusive)` |
| valor fora do domínio: `mask[0][5][3] = 3` | `exit 0` — aceita | `exit 1`: as três classes acima — `row 5 column 3 is 3, expected 1` |
| diagonal removida: `mask[2][1999][1999] = 0` | `exit 0` — aceita | `exit 1`: as três classes acima — `row 1999 column 1999 is 0, expected 1` |

Três conclusões factuais:

1. **CRC32C não é verificação semântica, e não deveria ser.** A mensagem do próprio CLI separa as
   afirmações: *"container integrity, metadata self-consistency, architectural compatibility and
   reconstruction correctness are separate claims"*.
2. **O predicado v3 valida conteúdo célula a célula e reporta a coordenada.** Não é uma checagem de
   digest: é uma varredura estrutural. Isso é o que impede corrupção silenciosa de atenção quando o
   documento está disponível.
3. **A atribuição de `shared_group_unequal` recai sobre os irmãos, não sobre o mutante.** No caso
   `mask[0]`, as linhas reportadas são `layers.1..5` (que continuam com o digest correto) contra o
   digest exigido pelo grupo, que passou a ser o do `layers.0` corrompido. É uma escolha de âncora
   ("o primeiro digest do grupo é a referência") e o efeito prático é que o tensor errado não é
   nomeado como errado. Com o `sha256_mismatch` presente na mesma saída o diagnóstico permanece
   completo, mas a mensagem isolada de `shared_group_unequal` induz a erro de atribuição. Registrado
   como observação para B2/§11, não como defeito a corrigir nesta fase.

### 3.5 Preservar seis identidades sem deduplicar

Fatos: seis tensores distintos, seis `tensor_id`, seis nomes, seis faixas de blocos disjuntas, seis
registros de integridade próprios, um único digest de payload.

Regra que esta fase registra (sem implementar): **a identidade é do tensor, não do payload.** O
documento declara seis entradas independentes; o container guarda seis cópias; o verificador exige
que as seis permaneçam iguais entre si (`shared_group`) e iguais ao declarado (`sha256`). Qualquer
consumidor pode manter **uma** cópia residente e apontar as seis referências para ela — isso é
aliasing de leitura em RAM, verificável e reversível, e não muda nem o arquivo nem o contrato. O que
está fora de escopo continua sendo a **deduplicação de armazenamento**, que mudaria o mapeamento
tensor→blocos, a contagem de registros de integridade e a semântica de identidade. A decisão de
dedup permanece um portão separado (§9, portão 5).

### 3.6 Máscara ausente, duplicada, divergente

| Situação | Comportamento atual | Código |
| --- | --- | --- |
| máscara ausente no container | `rules.require_all_source_tensors = true` reprova | `v3.source.missing` |
| fonte declara ausente mas o tensor existe | reprovado | `v3.source.absent_present` |
| as seis não são idênticas | reprovado, por grupo | `v3.source.shared_group_unequal` |
| payload difere do declarado | reprovado | `v3.source.sha256_mismatch` |
| não triangular, ou valor ∉ {0,1} | reprovado, com coordenada | `v3.content.predicate` |
| nome duplicado na fonte | rejeitado no parse da fonte (safetensors) | erro de fonte, antes do v3 |
| máscara sem grupo declarado | cada tensor é comparado apenas consigo mesmo | — |

### 3.7 Casos de teste conceituais (para B2, não implementados)

Positivos: máscara canônica aceita; seis cópias idênticas aceitas; janela `[T,T]` com
`T ∈ {1, 2, 512, 2048}`; decode incremental com `query_length = 1`.

Negativos: triângulo superior ligado; diagonal removida; valor `2`; valor `255`; `rank` 3 em vez de
4; `dims` `[1,1,1024,1024]` com 4 MiB de payload; máscara ausente; cinco iguais e uma diferente;
duas máscaras trocadas entre camadas (bytes iguais, então indistinguível — caso que só o `source_sha`
por tensor pega); janela pedida além de `max_position_embeddings`.

---

## 4. S2 — Constantes persistentes

### 4.1 Inventário medido [M]

O container tem exatamente doze tensores de classe `constant`, em seis pares idênticos:

| Tensor | rank / dims | dtype | bytes | payload | `sha256` |
| --- | --- | --- | --- | --- | --- |
| `gpt_neox.layers.{0..5}.attention.masked_bias` | 0 / `[]` | `F16` | 2 | `00 fc` (`0xfc00` = `−∞` fp16) | `67587acca92f43dc…` |
| `gpt_neox.layers.{0..5}.attention.rotary_emb.inv_freq` | 1 / `[8]` | `F16` | 16 | `00 3c 0f 35 66 2e 0c 28 1f 21 7a 1a 19 14 2e 0d` | `bc1eefad23c5747b…` |

Cada família tem **um** digest distinto entre as seis cópias. Doze tensores, 108 B no total.

Não há outros buffers no inventário de Pythia: as 94 entradas se distribuem em `mask` 6,
`constant` 12, `embedding_matrix` 2, `matrix` 24, `bias` 24, `norm` 26 — as 76 restantes são
parâmetros.

### 4.2 Classificação

| Classe | Definição | Membros | Treinável? |
| --- | --- | --- | --- |
| parâmetro | peso aprendido, atualizado por gradiente | 24 `matrix`, 24 `bias`, 26 `norm`, 2 `embedding_matrix` = 76 | sim |
| buffer persistente | tensor não treinável que a arquitetura exige em runtime | 6 `attention.bias` | não |
| constante derivada | valor que a definição do modelo calcula, não aprende | 6 `masked_bias`, 6 `inv_freq` | não |
| dado auxiliar | referenciado por `auxiliary_ref`, fora do grafo de pesos | nenhum neste modelo | — |

A distinção não é cosmética: P0-4K proíbe classificar buffer como parâmetro treinável, e o
`weight_orientation` do v3 não se aplica a tensores que não são matrizes.

### 4.3 Recomputabilidade e tolerância [M]

`inv_freq` é **exatamente** recomputável: para `base = 10000` e `dim = 16`, os oito valores gravados
são, bit a bit, `fp16(1 / 10000^(2i/16))`.

| i | gravado | exato | `fp16(exato)` | bits iguais |
| --- | --- | --- | --- | --- |
| 0 | 1.0 | 1.0 | 1.0 | sim |
| 1 | 0.316162109375 | 0.31622776601683794 | 0.316162109375 | sim |
| 2 | 0.0999755859375 | 0.1 | 0.0999755859375 | sim |
| 3 | 0.0316162109375 | 0.03162277660168379 | 0.0316162109375 | sim |
| 4 | 0.01000213623046875 | 0.01 | 0.01000213623046875 | sim |
| 5 | 0.003162384033203125 | 0.003162277660168379 | 0.003162384033203125 | sim |
| 6 | 0.0010004043579101562 | 0.001 | 0.0010004043579101562 | sim |
| 7 | 0.0003161430358886719 | 0.00031622776601683794 | 0.0003161430358886719 | sim |

Desvio relativo máximo `4,044 × 10⁻⁴`, abaixo do épsilon de unidade do fp16 (`2⁻¹¹ = 4,883 × 10⁻⁴`):
consistente com arredondamento correto para fp16. **O risco não é numérico, é de caminho:** derivar
`inv_freq` em `f32` e mantê-lo em `f32` produz resultados diferentes de ler os 16 B gravados, e essa
diferença aparece em cada posição rotacionada. Regra para B2: ou se lê o tensor, ou se deriva com o mesmo arredondamento fp16 e se
declara a escolha; nunca as duas coisas sem dizer qual.

`masked_bias` **não** é recomputável com segurança: o valor gravado é `−∞`, saturação de `−1e9` em
fp16, e a origem do `−1e9` é conjectura (P0-4J H2). A regra é ler os 2 B e validar o predicado
`negative_infinity_scalar`.

Tabela de decisão para B2:

| Constante | Guardar | Derivar | Tolerância |
| --- | --- | --- | --- |
| `masked_bias` | sim (2 B × 6) | não — origem conjectural | exata: `0xfc00` |
| `inv_freq` | sim (16 B × 6) | possível, com arredondamento fp16 e declaração | exata contra o gravado |

### 4.4 O que nunca pode acontecer

Converter qualquer uma das doze em parâmetro treinável; incluí-las em `weight_orientation`;
aplicar tolerância de ponto flutuante a um predicado de bits; assumir que as seis cópias podem ser
substituídas por uma derivação independente sem comparar com o digest declarado.

---

## 5. S3 — Contrato do kernel de lookup (proposta, não implementada)

### 5.1 O que existe hoje

`HpsiVqExecutor`/`HpsiVqLayout` fazem **matvec por janela de linhas**: carregam o codebook uma vez,
leem apenas os blocos de índice que intersectam as linhas pedidas, e nunca reconstroem a matriz
densa. `VqMatrixView::new` valida: `rows ≠ 0`, `cols ≠ 0` e múltiplo de 8, `codebook_count ∈ 1..=4`,
codebook com `16 · codebook_count` valores finitos, `packed_indices.len() == ceil(rows·cols/8 ·
codebook_count / 2)` com `checked_mul` em toda a cadeia, e nibble alto não usado igual a zero.

Não existe kernel de **lookup de linha**. `matvec` com vetor de entrada one-hot é aritmética
equivalente, mas custa `rows · cols / 8 · 16` operações em vez de `cols` — 25,8 M contra 512 para
`embed_in`. A diferença é justamente o que torna o lookup viável em CPU sem GPU.

### 5.2 Fatos de layout medidos [M]

| Propriedade | `gpt_neox.embed_in.weight` | `embed_out.weight` |
| --- | --- | --- |
| codebook | `[1, 16, 8]` F32, 512 B, 1 bloco | idem |
| índices | `[1 609 728]` `Opaque`, 393 blocos de 4 096 B | idem |
| linhas × colunas | 50 304 × 512 | 50 304 × 512 |
| grupos por linha | 64 | 64 |
| estágios (codebooks) | 1 | 1 |
| seletores por linha | 64 | 64 |
| **bytes por linha** | **32** | **32** |
| linhas por bloco de 4 KiB | 128 | 128 |
| linha decodificada (F32) | 2 048 B | 2 048 B |
| expansão seletor→F32 | 64× | 64× |

A codificação dos seletores, confirmada em `vq.rs::matvec`: índice global do seletor
`(row · 64 + group) · stages + stage`, nibble baixo primeiro, centróide `codebook[stage·128 +
code·8 .. +8]`, soma aditiva entre estágios.

### 5.3 Contrato proposto

```rust
/// Decode `indices.len()` complete rows into `out`, in order, without building
/// a dense matrix and without reading a block that no requested row intersects.
pub fn lookup_rows(
    source: &dyn RandomAccessSource,   // já validado pelo loader
    layout: &HpsiVqLayout,             // provenance + codebook verificados
    rows: &[u32],                      // ids de linha, ordem preservada
    out: &mut [f32],                   // rows.len() · cols
    scratch: &mut BlockCache,          // um bloco de índice por vez
) -> Result<(), LookupError>;
```

**Entrada.** `rows` são ids de linha do tensor lógico (para `embed_in`, ids de token); a ordem é
preservada e a repetição é permitida (o mesmo token em duas posições decodifica duas vezes;
memoizar é otimização, não semântica). `out` tem exatamente `rows.len() · cols` elementos.

**Saída.** F32 host-endian, linha `i` em `out[i·cols .. (i+1)·cols]`, resultado da soma dos
centróides na ordem de estágio.

**Domínio de índice.** `row < rows_declared`, com `rows_declared` vindo da forma lógica verificada,
não de um campo não verificado. Índice fora do domínio: erro, nunca `unwrap`, nunca leitura
adjacente. Ids de token além de `vocab_size`: erro de runtime, não de formato.

**Precisão.** Toda a aritmética em `f32`; a soma é `((c₀ + c₁) + c₂) + …`, ordem fixa por estágio,
sem reordenação paralela. Determinismo é requisito: duas execuções com a mesma entrada produzem
bits idênticos.

**Memória e temporários.** `O(cols)` de saída, `O(1)` de temporários por linha, um bloco de índice
residente. Nenhuma alocação proporcional a `rows · cols`.

**Complexidade.** `O(cols)` por linha — 64 gathers e 512 escritas de `f32` para Pythia. Em lote,
`O(k · cols)`, com `O(k · 32 B)` de leitura útil e `O(blocos tocados)` de leitura real.

**CPU sem GPU.** É a estratégia natural: 32 B de seletores e 512 B de codebook tocam
`2 048 B` de L1. O gargalo de um modelo deste porte não é o lookup, é o `matvec` da cabeça de
vocabulário (§7.4).

**Incremental / streaming.** Viável: o kernel aceita qualquer subconjunto de linhas, então um
gerador token a token pode chamar `lookup_rows` com uma linha por vez, e o cache de blocos absorve
a localidade (128 linhas por bloco).

### 5.4 Testes diferenciais contra implementação de referência

O espelho Python (`tools/manifest_v3.py` e o decodificador usado em `.tmp-phase4/phaseS/11-lookup.py`)
é a referência. Casos: linha zero, linha `rows−1`, linha repetida, lote de 1 e de 512, codebooks
`1..=4` (aditivo), `cols = 8` (um grupo), `cols = 512`, e comparação bit a bit do `f32` produzido.
Negativos: `row = rows`, `row = u32::MAX`, `out` com tamanho errado, `packed_indices` truncado,
nibble alto não-zero, codebook com `NaN`/`∞`, `cols % 8 ≠ 0`, `codebook_count = 0`.

### 5.5 Precisão: o que o kernel pode e não pode prometer [M]

Decodificando 2 000 linhas sorteadas de cada tabela e comparando com as linhas originais em F16 do
checkpoint:

| Métrica | `gpt_neox.embed_in.weight` | `embed_out.weight` |
| --- | --- | --- |
| L2 relativo global | **0,7863** | **0,5835** |
| L2 relativo por linha, mediano | 0,7857 | 0,5817 |
| L2 relativo por linha, p95 | 0,8030 | 0,5992 |
| erro absoluto máximo, mediano | 0,0814 | 0,2669 |
| co-seno, mediano | 0,6188 | 0,8135 |
| co-seno, mínimo | **−0,0787** | 0,4781 |
| linhas com norma < 1% da mediana | 7 / 2000 | 0 / 2000 |

Leituras obrigatórias desses números:

- O kernel pode ser **bit-exato em relação à representação** e ainda assim o modelo estar longe do
  original. Exactidão do kernel e fidelidade do modelo são afirmações separadas, e B2 só pode
  provar a primeira.
- A métrica relativa por linha é **instável** para linhas de norma quase nula (uma linha de
  `embed_in` tem norma `3,7 × 10⁻⁴`; daí um "L2 relativo" de `1055,86` e um co-seno negativo). Um
  critério de aceitação baseado em erro relativo por linha reprovaria linhas legítimas e aprovaria
  desastres. O critério tem de ser global ou por norma absoluta.
- Os números sintéticos de `docs/benchmark-vq.md` (0,763 para um codebook) e estes (0,7863) são
  consistentes em ordem de grandeza: a representação de um codebook é lossy por construção.

---

## 6. S4 — Loader: fronteiras e obrigações

### 6.1 Separação de responsabilidades

| Camada | Decide | Não pode decidir |
| --- | --- | --- |
| parser (`hpsi-format`) | o arquivo é estruturalmente um container v0.1: header, regiões, diretórios, cobertura lógica, sobreposição, limites, referências, ciclos | se os bytes significam o que dizem |
| verificador (`hpsi-ops::manifest_v3`, `hpsi manifest-verify`) | o container corresponde ao documento: identidade, `sha256`, forma, dtype, classe, grupo compartilhado, predicados de conteúdo, binding | se o modelo executa corretamente |
| loader (a construir) | o que residente, o que sob demanda, qual orçamento de memória, quando recusar por política de runtime | semântica de atenção, correção numérica do kernel |
| runtime (a construir) | ordem das operações, máscara, RoPE, atenção | integridade do arquivo |

O loader é o único ponto em que as três afirmações se encontram, e por isso é o único que pode
recusar por qualquer uma delas.

### 6.2 O que o parser já garante [M]

`crates/hpsi-format/src/reader.rs` valida, antes de qualquer leitura de payload: IDs estritamente
crescentes; `name_ref` dentro do metadata; `logical_nbytes` e `rank` contra os limites; faixas de
blocos contíguas e cobrindo exatamente o diretório; `logical_offset` contíguo por tensor; cobertura
de blocos igual a `logical_nbytes`; payload dentro da região de payload; `payload_length ≤ 64 MiB`
por bloco; `RAW` com `payload_length == logical_length`; sobreposição de payload (inclusive intervalo
curto aninhado num longo); cobertura de integridade; ciclos de referência.

E, em `crates/hpsi-format/src/tensor.rs:123-147`: dimensões ativas não nulas, dimensões inativas
nulas, contagem de elementos com `checked_mul` (overflow → erro próprio), bits por elemento com
`checked_mul`, e `expected_bytes == logical_nbytes` — **exceto para `DType::Opaque`**, que por
desenho representa seletores compactados.

Testes existentes que cobrem esses caminhos: `rejects_truncated_file`,
`rejects_overlapping_top_level_regions`, `rejects_payload_offset_overflow`,
`payload_range_validation_rejects_nested_overlap`, `memory_source_rejects_out_of_bounds_range`,
`rejects_overlapping_payload_blocks`, `a_document_is_never_parsed_above_the_limit`,
`rank_zero_is_matched_against_an_empty_shape_and_never_a_mismatch`.

### 6.3 A exceção `Opaque`, medida [M]

A exceção do formato é compensada duas vezes, e sobra um buraco estreito:

| Cenário | Resultado medido |
| --- | --- |
| índices VQ declaram `[999]` em vez de `1 609 728` | `verify exit 1` — `orientation contract violated`, contrato de layout físico |
| índices VQ declaram `2^40` | `verify exit 1` — mesma via |
| índices VQ declaram `[0]` | `verify exit 1` — `active dimensions must be non-zero` |
| tensor `Opaque` isolado, `dims[0] = 2^40`, proveniência com `source_shape` | `verify exit 1` — `source_shape [512] does not match the stored tensor shape [1099511627776]` |
| mesmo tensor, proveniência **sem** `source_shape`, container **sem** documento v3 | **`verify exit 0`** |
| o mesmo, com documento v3 | `exit 1` — `v3.source.dtype_mismatch` + `v3.source.shape_mismatch` |

O buraco é real e estreito: exige um tensor `Opaque` cuja proveniência não declare `source_shape` e
um consumidor que não aplique o documento. **Obrigação para o loader:** nenhuma dimensão é confiável
sem (a) `expected_bytes == logical_nbytes` do formato, ou (b) `source_shape` da proveniência, ou
(c) o documento v3. Para `Opaque`, (b) ou (c) são obrigatórios.

Observação de diagnóstico adjacente: quando só `dimensions[0]` diverge, a mensagem de
`check_physical_layout` imprime o valor esperado e o `logical_nbytes` — que coincidem — e o texto
fica "needs 1609728 selector bytes but the container stores 1609728"
(`crates/hpsi-ops/src/orientation.rs:2066-2071`). A validação está correta; a mensagem não diz qual
das duas cláusulas falhou. Registrado para correção futura; não alterado nesta fase.

### 6.4 Limites de recurso: os existentes e os que o loader precisa

`ReaderLimits::default()` [M]: `max_file_size` 1 TiB, `max_metadata_bytes` 16 MiB, `max_tensors`
1 000 000, `max_blocks` 16 000 000, `max_total_directory_bytes` 2 GiB, `max_tensor_logical_bytes`
1 TiB, `max_payload_bytes_per_block` 64 MiB, `max_rank` 8, `max_json_depth` 32,
`max_json_string_bytes` 1 MiB, `max_json_container_items` 1 000 000, `max_tensor_name_bytes` 1024.

São limites de **formato** — altos de propósito. Um loader precisa de um perfil de **runtime**,
muito mais estreito, e independente do arquivo: `max_resident_bytes`, `max_block_bytes` (não
64 MiB), `max_rows_per_lookup`, `max_mask_rows`. Recusar por orçamento é uma decisão do loader e
não deve reescrever os limites do formato.

### 6.5 Rank 0, tipos, referências

`masked_bias` é rank 0 e o container o representa (`dims = []`), como B1 estabeleceu; o binding
compara rank 0 com forma vazia e nunca produz `shape_mismatch`
(`rank_zero_is_matched_against_an_empty_shape_and_never_a_mismatch`). Tipos: `U8`, `F16`, `F32`,
`Opaque` estão em uso (6 / 62 / 26 / 26 tensores físicos). Referências: `representation_ref` e
`auxiliary_ref` com sentinela `0xffff…`; o parser resolve e recusa alvos ausentes e ciclos.

### 6.6 Compressão

Todos os 120 tensores usam `codec = 1` (`RAW`) [M]. Não existe descompressão em v0.1, portanto
"bomba de descompressão" é hoje inaplicável — e continua sendo um portão obrigatório para qualquer
codec futuro, com a regra de que o tamanho descomprimido é validado **antes** da alocação.

### 6.7 Determinismo e rastreabilidade de erro

`exit 0` sucesso, `exit 1` recusa com diagnóstico (`violacao v3.<classe>.<nome>`), `exit 2` erro de
uso/entrada [M]. Toda recusa nomeia o tensor e a grandeza. O loader deve preservar essa forma e não
colapsar causas distintas num único erro genérico.

---

## 7. S5 — Viabilidade de execução: três cenários

### 7.1 Medições de base [M]

| Medida | Valor |
| --- | --- |
| arquivo | 29 844 284 B |
| payload | 29 660 268 B (28,3 MiB) |
| estruturas pequenas (header + metadata + diretórios + integridade) | **184 010 B** |
| codebooks (26 × 512 B) | 13 312 B |
| leitura sequencial completa, mediano | 20,5 ms (1 457 MB/s); melhor 16,8 ms (1 777 MB/s) |
| leitura de 1 MiB após `seek`, mediano | 645 µs |
| `hpsi inspect` | 33 ms, pico 4,4 MiB |
| `hpsi verify` (CRC) | 404 ms, pico 4,5 MiB |
| `hpsi manifest-verify` (CRC + 68 sha256 + 6 predicados) | 428 ms, pico 5,0 MiB |
| `sha256` de uma máscara de 4 MiB | 29,8 ms; seis máscaras 179 ms |
| carregar todos os payloads em processo (Python) | 41 ms, 28,3 MiB |

### 7.2 Comparação

| Eixo | A — carga integral em RAM | B — seletiva/streaming puro | C — híbrida |
| --- | --- | --- | --- |
| memória residente de pico | 28,3 MiB de payload + ~0,2 MiB de estruturas = **28,5 MiB** [E] | ~0,2 MiB + 1 bloco (4–64 KiB) [M por construção] | **~5 MiB medido** (verificação completa) + codebooks 13 KiB + 1 linha [M] |
| tempo de inicialização | 20,5 ms de leitura + 428 ms de verificação ≈ **0,45 s** [E] | 428 ms de verificação (lê tudo de qualquer modo) + latência por primeiro acesso [E] | idem A: **0,45 s** [E] |
| throughput de acesso | máximo: tudo em memória | limitado por I/O por bloco | alto: blocos quentes em cache, codebook residente |
| latência de primeiro acesso | zero | 645 µs a 65 KiB por bloco [M] | 645 µs por bloco, amortizado |
| custo de cópia | 28,3 MiB uma vez | nenhum | nenhum |
| complexidade | baixa | alta (cache, política de despejo, coerência) | média |
| superfície de ataque | baixa: valida tudo e materializa | maior: superfície de cache e de política | média: uma camada de cache |
| adequação a CPU sem GPU | boa | boa mas desnecessária neste porte | boa |
| veredito | viável | não se justifica | **recomendado** |

O ponto decisivo: **a verificação custa 428 ms e 5 MiB, porque lê o arquivo de qualquer forma.**
Depois dela, "integrar tudo" custa mais 20,5 ms e 23 MiB; "não integrar" custa complexidade de cache.
Para 29,8 MB, o cenário A seria defensável; o C entrega quase o mesmo tempo de inicialização com 5
MiB em vez de 28,5 MiB, e é o único que escala para o próximo tamanho de modelo sem reescrita.

### 7.3 Custo de decodificação de uma linha [E, a partir de M]

64 grupos × 1 gather de 8 `f32` + 512 escritas = ~576 operações de memória por linha. Com 32 B de
seletores lidos e um bloco de 4 KiB por 128 linhas, o custo dominante é o `memcpy` do centróide, não
a aritmética. Três ordens de grandeza abaixo do `matvec`.

### 7.4 O gargalo real: a cabeça de vocabulário [E]

`embed_out.weight` é `50 304 × 512` = **25 755 648 multiplicações-acumulações por token**, mais
`3 219 456` gathers na variante VQ. Não existe, neste repositório, benchmark de `matvec` no host:
`crates/*/benches/` não existe e os números de `docs/benchmark-vq.md` vieram de um runner de CI
diferente. Portanto: **não há medição de throughput de modelo neste host**, e B2 não pode prometer
taxa de tokens. [H] Para ordem de grandeza, a 0,5–2 GMAC/s por núcleo, a cabeça sozinha custaria
13–52 ms por token — o lookup seria irrelevante no orçamento total.

---

## 8. Matriz de segurança

Legenda de detecção: **F** formato/parser, **V** verificador v3, **L** loader (a construir),
**P** predicado de conteúdo. Todas as linhas marcadas [M] foram medidas nesta fase.

| # | Ameaça | Pré-condição | Impacto | Detecção | Mitigação | Teste negativo | Código |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | dimensões gigantes | diretório de tensor adulterado | alocação absurda, pânico por overflow | **F** [M] | `checked_mul` + comparação com `logical_nbytes` | `dims-overflow` (`2^40 × 2^40`) | `ArithmeticOverflow` |
| 2 | overflow da multiplicação de dimensões | `dtype ≠ Opaque` | idem | **F** [M] | `checked_mul` em elementos, bits e bytes | idem | `tensor element count` |
| 3 | rank 0 | `masked_bias` | confusão de forma | **F/V** [M] | rank 0 comparado com forma vazia | `rank_zero_is_matched_…` | — |
| 4 | índice fora do domínio (lookup) | token ≥ `vocab_size` | leitura de linha vizinha | **L** (inexistente) | validar contra forma lógica verificada | a criar em B2 | erro de runtime |
| 5 | offsets sobrepostos | diretório de blocos adulterado | leitura cruzada de payload | **F** [M] | `validate_payload_ranges` (inclusive aninhado) | `payload_range_validation_rejects_nested_overlap` | `InvalidBlock` |
| 6 | payload truncado | arquivo cortado | leitura parcial | **F** [M] | cobertura lógica + `rejects_truncated_file` | `a_truncated_container_is_refused_…` | `InvalidDirectory` |
| 7 | digest divergente | payload alterado | conteúdo errado com CRC válido | **V** [M] | `sha256` recomputado contra o documento | `mask-leak` | `v3.source.sha256_mismatch` |
| 8 | binding adulterado | documento trocado | arquitetura errada | **V** [M] | `fingerprint`, `manifest_sha`, `schema_version` | QN24/QN32 de B1 | `v3.binding.*` |
| 9 | classes conflitantes | duas entradas para o mesmo tensor | classificação ambígua | **V** [M] | `class_conflict`, `metadata_duplicate`, `metadata_orphan` | fixtures de P0-4R | `v3.binding.class_conflict` |
| 10 | constantes inconsistentes | `masked_bias` ≠ `0xfc00` | atenção errada sem erro | **P** [M] | predicado `negative_infinity_scalar` | a criar em B2 | `v3.content.predicate` |
| 11 | máscara semanticamente inválida | célula alterada, CRC recalculado | corrupção silenciosa de atenção | **P** [M] | `causal_mask_tril` com coordenada | `mask-leak`, `mask-domain`, `mask-diagonal` | `v3.content.predicate` |
| 12 | alocação excessiva | limites padrão generosos | OOM | **L** (a construir) | perfil de runtime estreito | a criar em B2 | erro de orçamento |
| 13 | bomba de descompressão | codec futuro | OOM antes de validar | hoje **N/A** (codec 1 = RAW) [M] | validar tamanho descomprimido antes de alocar | portão de codec | `v3.source.codec_unsupported` |
| 14 | não determinismo | paralelismo na soma de estágios | resultados irreprodutíveis | **L** (a construir) | ordem fixa de estágio; proibir reordenação | teste de reprodutibilidade | — |
| 15 | dimensão `Opaque` não verificada | proveniência sem `source_shape`, sem documento | dimensão arbitrária aceita | **F** não (por desenho); **V** sim | loader exige (b) ou (c) de §6.3 | `opaque-unpaired-noshape` [M] | — |

Duas linhas merecem destaque porque contradizem o que eu esperava encontrar: a 1 e a 2 **não** eram
lacunas — o formato já as fecha com `checked_mul` e comparação com `logical_nbytes`. E a 15 é a
única lacuna real encontrada em toda a matriz.

---

## 9. Portões de B2

Os seis portões herdados de P0-4P, reavaliados com a evidência desta fase.

### Portão 1 — B1 aceito

- **Estado:** fechado, com ressalva documentada. B1 fechou por P0-4R.1 com `B1_PASS`; a ressalva é
  que o alvo libFuzzer não executa neste host (`STATUS_DLL_NOT_FOUND`, falta
  `clang_rt.asan_dynamic-x86_64.dll`), e a cobertura foi obtida por campanha estrutural em processo
  (90 s, 65 462 execuções, 727/s, 23 dos 71 códigos).
- **Evidência exigida:** aceitação explícita do usuário; se o critério exigir especificamente o
  libFuzzer em execução, o veredito correspondente é `B1_PARTIAL`.
- **Critério objetivo de aprovação:** decisão registrada sobre a ressalva.
- **Dependências:** nenhuma.
- **Risco aberto:** o corpus de fuzz não cobre execução real do alvo instrumentado.

### Portão 2 — kernel de lookup

- **Estado:** aberto. Não existe (§5.1). O contrato está proposto (§5.3).
- **Evidência exigida:** kernel + testes diferenciais contra a referência Python, incluindo
  `codebook_count` 1..4, linhas repetidas, e negativos de índice.
- **Critério objetivo de aprovação:** bit-exatidão contra a referência em todos os casos do teste
  diferencial; nenhuma alocação `O(rows · cols)`.
- **Dependências:** nenhuma (pode começar já).
- **Risco:** a representação é lossy (§5.5). O portão prova o kernel, não o modelo — e o relatório de
  B2 não pode confundir os dois.

### Portão 3 — consumo de máscara

- **Estado:** aberto. A semântica está estabelecida (§3.2), o formato já suporta leitura por janela,
  mas não há consumidor.
- **Evidência exigida:** consumidor que leia a janela `[T, T]`, valide o predicado antes de usar,
  trate as seis identidades sem deduplicar, e prove com teste que uma máscara não triangular é
  recusada **antes** de afetar a atenção.
- **Critério:** nenhum caminho de código usa máscara sem `v3.content.predicate` aprovado; nenhuma
  cópia densa dos 4 MiB por camada.
- **Dependências:** portão 1 (precisa do verificador em produção) e portão 2 (só se o consumo for
  pelo caminho VQ; a máscara é `U8` puro).
- **Risco:** acoplar máscara e `masked_bias` sem validar o par produz erro silencioso.

### Portão 4 — consumo de constantes

- **Estado:** aberto. Inventário fechado (§4.1), recomputabilidade decidida (§4.3).
- **Evidência exigida:** loader que leia `masked_bias`/`inv_freq` dos 2/16 B gravados e valide os
  predicados; teste que prove que nenhuma das doze é exposta como treinável.
- **Critério:** zero derivação silenciosa; predicados exatos; `weight_orientation` não aplicado.
- **Dependências:** portão 1.
- **Risco:** derivar `inv_freq` em `f32` e não declarar a escolha.

### Portão 5 — decisão de dedup

- **Estado:** aberto e **deliberadamente separado**. Nenhuma deduplicação foi introduzida.
- **Fatos:** seis payloads idênticos ocupam 24,0 MiB (84,85% do payload); deduplicar economizaria
  20,0 MiB (70,27% do arquivo) [M, aritmética sobre tamanhos medidos].
- **Evidência exigida:** proposta própria, com semântica de identidade (tensor → blocos), impacto em
  `shared_group`, em contagem de registros de integridade, e em `verify`. Não pode ser um efeito
  colateral de B2.
- **Critério:** o artefato continua com seis identidades observáveis; `shared_group` continua
  verificável; nenhuma fixture dourada muda.
- **Dependências:** nenhuma, mas **não deve** ser pré-requisito de B2.
- **Risco:** 84,85% do payload é a tentação óbvia; ceder a ela dentro de B2 mistura uma mudança de
  formato com uma mudança de runtime.

### Portão 6 — forma do loader

- **Estado:** aberto, com a arquitetura recomendada (§6, §7.2: cenário C).
- **Evidência exigida:** loader que (a) abra e valide o container, (b) aplique o verificador v3
  quando houver documento, (c) imponha um perfil de runtime, (d) recuse `Opaque` sem
  `source_shape` e sem documento, (e) exponha erros determinísticos e rastreáveis.
- **Critério:** nenhuma leitura de payload antes da validação; pico de memória declarado e medido;
  nenhuma dependência nova de runtime.
- **Dependências:** portão 1, e idealmente 2/3/4 já com contrato fechado.
- **Risco:** o buraco de §6.3 ser herdado por omissão.

---

## 10. Plano de implementação posterior (proposto, não iniciado)

Seis fases pequenas e independentes. A ordem sugerida é a de dependência técnica; B2.1 e B2.2 podem
começar em paralelo, e B2.5 pode preceder B2.3.

### B2.1 — Contrato do kernel de lookup

- **Entrada:** §5.3 deste documento.
- **Saída:** assinatura pública, tipo de erro, documento de contrato com invariantes e domínio.
- **Critério de saída:** revisão aprovada; nenhum código de produto além de tipos e testes de
  contrato.

### B2.2 — Referência em CPU + testes diferenciais

- **Entrada:** B2.1.
- **Saída:** `lookup_rows` + espelho Python + suíte diferencial (bit a bit).
- **Critério de saída:** todos os casos de §5.4 passam; negativos recusam com erro tipado;
  determinismo provado por execução repetida.

### B2.3 — Semântica e validação de máscara

- **Entrada:** §3; portão 1.
- **Saída:** leitura por janela, verificação de predicado obrigatória, teste de recusa antes do uso.
- **Critério de saída:** máscara nunca consumida sem predicado aprovado; nenhuma cópia densa por
  camada.

### B2.4 — Constantes persistentes e derivadas

- **Entrada:** §4.
- **Saída:** leitura dos 2/16 B, validação de predicado, proibição de exposição como treinável.
- **Critério de saída:** teste que prova que as doze não entram em `weight_orientation` nem em
  qualquer lista de parâmetros.

### B2.5 — Loader seguro

- **Entrada:** §6; portão 1.
- **Saída:** cenário C implementado; perfil de runtime; recusa de `Opaque` sem forma verificada.
- **Critério de saída:** pico de memória medido e ≤ orçamento declarado; nenhuma leitura antes da
  validação; erros rastreáveis.

### B2.6 — Integração e testes de modelo

- **Entrada:** B2.2, B2.3, B2.4, B2.5.
- **Saída:** montagem do grafo de Pythia-70M, teste de forward determinístico, comparação contra
  referência **nos limites que a representação permite**.
- **Critério de saída:** determinismo bit a bit entre execuções; divergência contra o original
  documentada e dentro do envelope medido em §5.5; **nenhuma** afirmação de qualidade de linguagem.

---

## 11. Custos, riscos e limitações

### 11.1 Custos estimados

| Item | Estimativa | Base |
| --- | --- | --- |
| B2.1–B2.2 (kernel + referência) | pequeno: contrato + ~600 linhas + suíte | `VqMatrixView::new` já valida o layout |
| B2.3 (máscara) | pequeno/médio: leitura por janela + validação | predicado já existe |
| B2.4 (constantes) | pequeno | 12 tensores, 2 predicados |
| B2.5 (loader) | médio: cache, orçamento, política | cenário C |
| B2.6 (modelo) | **o maior**: atenção, RoPE, camadas, cabeça | não existe nada de runtime |

### 11.2 Riscos

1. **Representação lossy** (o maior): co-seno mediano 0,62 nas linhas de embedding. B2 entregará um
   executor correto de um modelo degradado. Precisa ser dito antes, não depois.
2. **Confundir kernel exato com modelo fiel.** A separação é a única defesa.
3. **Gargalo da cabeça de vocabulário**: 25,8 M MACs por token, sem medição neste host.
4. **Buraco `Opaque`** (§6.3) herdado por omissão.
5. **Tentação de dedup** dentro de B2 (84,85% do payload).
6. **`inv_freq` derivado em `f32`** sem declaração.
7. **Ausência de medição de throughput** — nenhum benchmark de `matvec` no repositório.

### 11.3 Limitações desta investigação

- Um modelo (`Pythia-70M`), um checkpoint, um host, um build release.
- Nenhum runtime medido: não existe código de execução para medir.
- Erro de reconstrução medido em 2 000 de 50 304 linhas por tabela (amostra determinística,
  semente 20261118), não no tensor inteiro.
- Sem medição de `matvec`, sem medição de atenção, sem medição de perplexidade.
- O alvo libFuzzer continua não executando neste host (ressalva de B1).

---

## 12. Testes executados e não executados

### Executados nesta fase

| Verificação | Resultado |
| --- | --- |
| `git rev-parse HEAD` / `git status --porcelain` | base intacta, índice vazio, 0 modificados |
| `cargo build --release -p hpsi-cli` | sucesso, 11 min 22 s |
| `hpsi inspect` sobre o container de B1 (execuções repetidas) | `exit 0`, 33 ms mediano |
| `hpsi verify` sobre o container de B1 (execuções repetidas) | `exit 0`, 404 ms mediano, 4,5 MiB pico |
| `hpsi manifest-verify` sobre documento + container (3 execuções) | `exit 0`, 428 ms mediano, 5,0 MiB pico |
| 3 containers com máscara semanticamente quebrada | `verify exit 0` nos três; `manifest-verify exit 1` com coordenada nos três |
| 2 containers com dims↔bytes divergentes (não `Opaque`) | `verify exit 1` nos dois, com código próprio |
| 3 containers com índices VQ `Opaque` adulterados | `verify exit 1` nos três |
| 1 container `Opaque` sem `source_shape` e sem documento | **`verify exit 0`** — buraco registrado |
| decodificação de 2 000 linhas × 2 tabelas contra o checkpoint | erro medido, §5.5 |
| `cargo test --workspace` | **exit 0** — 26 suítes, 406 passed, 0 failed, 1 ignored |
| `python -m pytest tests -q` | **exit 0** — 681 passed |
| `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` |

### Não executados

| Verificação | Por quê |
| --- | --- |
| Alvo libFuzzer instrumentado | ressalva conhecida de B1 (DLL ASan ausente) |
| Campanha de fuzz nova | nenhum código de produto mudou nesta fase |
| `clippy`/`fmt` | nenhum `.rs` alterado; sem sentido reexecutar |
| Benchmark de `matvec` | não existe bench no repositório |
| Inferência de modelo | nenhum runtime existe; fora de escopo |
| Perplexidade / avaliação de qualidade | fora de escopo e proibido sem runtime |
| Importação de qualquer modelo | proibido nesta fase |

### 12.1 Suíte de regressão

Nenhuma linha de produto mudou nesta fase; a suíte foi executada mesmo assim, para provar que a
árvore não regrediu e que as medidas foram tomadas sobre o mesmo estado que P0-4R.1 deixou.

| Suíte | Comando | Resultado |
| --- | --- | --- |
| Rust | `cargo test --workspace` | **exit 0** — 26 suítes, 406 passed, 0 failed, 1 ignored |
| Python | `python -m pytest tests -q` | **exit 0** — 681 passed em 238,10 s |
| Casos normativos | `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` |

Os três números são idênticos ao baseline de P0-4R.1 (406/0/1, 681 e 74/0), o que confirma que esta
fase não alterou comportamento. O `ignored` é a campanha de fuzz estrutural
(`manifest_v3_container_fuzz.rs`), que exige `HPSI_FUZZ_SECONDS` e não é executada por omissão.

Nota operacional: `python -m pytest` sem escopo **falha na coleta** neste diretório, porque um script
não rastreado preexistente na raiz (`prepare_gpt2_test.py`, preservado e não criado nesta fase)
importa `tokenizers`, módulo ausente. A coleta precisa ser limitada a `tests/`, como nas fases
anteriores. É uma condição do diretório de trabalho, não do repositório.

---

## 13. Veredito

### `B2_FEASIBLE_WITH_CONDITIONS`

**Por que não `B2_BLOCKED`:** a arquitetura é demonstrável com o que já existe. O container cobre
94/94 tensores; o formato prende dimensões a bytes; a verificação completa custa 428 ms e 5 MiB; a
decodificação de uma linha é uma função pura sobre 32 B de seletores e um codebook de 512 B; e o
buraco de integridade encontrado é único, estreito e fechável no loader. Nada no caminho exige
mudança de formato físico, nova dependência ou suporte declarado a GPT-NeoX.

**Por que não `B2_FEASIBLE` puro:** cinco dos seis portões continuam abertos, e um deles (dedup)
precisa continuar aberto por decisão, não por falta de tempo. O kernel não existe, o consumo de
máscara e de constante não está especificado em código, o loader não existe, e a qualidade da
representação VQ em tensor real — medida aqui pela primeira vez, `0,7863` de L2 relativo global nas
linhas de `embed_in` — significa que B2 entregará um executor cuja fidelidade ao modelo original é
limitada pela representação, não pela implementação.

**Condições para que B2 comece:**

1. Aceitação explícita do B1 e da ressalva do libFuzzer (portão 1).
2. Aprovação deste relatório, incluindo a decisão de manter dedup fora (portão 5).
3. Aceitação da regra de que B2 prova o kernel, não a qualidade do modelo, e que todo relatório de
   B2 declare a divergência medida contra o original.
4. Aceitação do cenário C como arquitetura de carga, com orçamento de memória declarado.
5. Compromisso de fechar o buraco `Opaque` no loader (§6.3) e de não introduzir perfil de runtime
   reescrevendo os limites do formato.

**Estado de B1:** fechado por P0-4R.1, com a ressalva de instrumento já registrada.
**Estado de GPT-NeoX:** `UNSUPPORTED`. Este documento não muda isso e não autoriza declará-lo.
**B2 não foi iniciado.**
