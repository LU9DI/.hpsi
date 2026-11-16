# HPSI — P0-4L: decisões arquiteturais e contrato do manifesto v3

**Data:** 2026-11-16
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base:** `2e895bc5a5d6a7b2884f34f484ab0c87b47c149f` (`2e895bc`, P0-4K) — HEAD real confirmado
**Natureza:** especificação normativa. Nenhum parser, nenhum suporte a GPT-NeoX, nenhuma alteração em v1/v2, nenhum byte do formato físico v0.1, nenhum download, nenhuma inferência.

**Critério de conclusão deste documento:** não resta ambiguidade que obrigue um implementador a inventar semântica. Nenhuma questão aberta (§17). Tudo o que o documento não fixa está declarado como fora de escopo, e não como "a decidir durante a implementação".

---

## 0. Convenções

| Marca | Significado |
|---|---|
| **MUST / MUST NOT** | obrigação normativa; violá-la torna o documento inválido ou a implementação não conforme |
| **SHOULD** | recomendação forte; desvio exige justificativa registrada |
| **MAY** | permissão |
| **[F]** | fato medido (P0-4J, P0-4K ou esta fase) |
| **[D]** | decisão, com justificativa e alternativas rejeitadas |
| **[R]** | recomendação não normativa |

Termos: **perfil** (*fingerprint profile*) é a tabela que deriva os slots esperados de um `config.json`; **slot** é uma posição estrutural nomeada; **documento** é o manifesto v3; **fonte** é o arquivo de pesos Safetensors.

---

## 1. Pré-check **[F]**

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `2e895bc5a5d6a7b2884f34f484ab0c87b47c149f` — igual à base |
| Árvore rastreada | limpa |
| Índice / staged | vazio |
| Não rastreados | 47 preservados (inclui `.tmp-phase4/phaseNeoX/` e `.tmp-phase4/phaseNeoXDesign/`) |
| Operações destrutivas | nenhuma |

---

## 2. Matriz das 12 decisões da P0-4K (+3 revisões desta fase)

### 2.1 As doze decisões herdadas

| # | Decisão | Resolução normativa | Justificativa | Alternativa rejeitada |
|---|---|---|---|---|
| **D1** | v3 em vez de estender v2 | v3 é um dialeto próprio, com o mesmo `format` e `version: 3`; v2 permanece byte a byte | a missão proíbe alterar contratos v1/v2; dourados de v2 existem e seriam quebrados | estender v2: mudaria o significado de documentos já emitidos |
| **D2** | Rank 0 | permitido **somente** em `constant` e `auxiliary`; qualquer outro rank 0 é erro `v3.schema.shape` | permite descrever `masked_bias` (`shape: []`) sem afrouxar matrizes | proibir rank 0 (Pythia fica indescritível) ou permitir em todas as classes (matriz escalar é absurda) |
| **D3** | QKV fundido | uma entrada física por payload, com descritor `fusion` (§6.1) | preserva "uma entrada = um intervalo de bytes = um SHA-256" | três entradas lógicas: exigiriam semântica de carga (fatiar), que o formato não tem |
| **D4** | Gravidade do predicado de máscara | predicado falho é **violação**, sempre | um arquivo cuja máscara não é máscara não é o que o documento afirma | achado: aceitaria arquivo forjado "com aviso" |
| **D5** | Exatidão dos valores derivados | comparação **byte a byte** contra vetores de referência congelados no perfil (§7) | elimina divergência de `pow`/libm entre Rust e Python | tolerância numérica: exigiria definir épsilon por dtype, política nova e não verificável |
| **D6** | Política de vieses | constante do perfil, não flag do config | o `config.json` do Pythia não tem `attention_bias`/`mlp_bias` e o arquivo tem 37 `.bias` **[F]** | flag do config: 37 tensores ficariam invisíveis |
| **D7** | Tensores que devem estar ausentes | array `absent` no documento (§3.2), com `reason` de enumeração fechada | torna a ausência uma afirmação verificável, não uma convenção implícita | só no perfil: o documento não declararia o que afirma |
| **D8** | Layout de máscara deduplicada | o perfil declara o layout esperado; outro layout é **outro perfil** | seis cópias é o que existe **[F]**; tolerar dois layouts no mesmo id apaga a diferença | aceitar ambos: ambiguidade sobre o que o id significa |
| **D9** | Descrever a máscara de 4 MiB | sim, seis entradas com `shared_group` | 15,16 % dos bytes do arquivo ficariam fora da identidade | ignorar: perde-se identidade sobre 25 MB |
| **D10** | Gravidade padrão | tudo é violação; só `rules` rebaixa, e só as duas condições de correspondência | mantém a doutrina da P0-4I-R1 e torna a semântica total e testável | gravidade por código, caso a caso: duas fontes de verdade |
| **D11** | Escopo de família | suportar apenas tamanhos validados contra artefato real | um artefato foi medido; extrapolar é o erro que a P0-4I proibiu | declarar 410m/1b por analogia |
| **D12** | Perfil Llama em v3 | **não** neste contrato; Llama continua v2 | este documento registra exatamente um perfil (§5.1); migrar Llama é decisão separada | registrar `hpsi-fp/llama/1` agora: exigiria especificar o perfil Llama, ampliando o escopo sem artefato novo |

### 2.2 Três revisões que esta fase faz sobre o esboço da P0-4K

Estas revisões existem porque o esboço deixava ambiguidade que o implementador teria de resolver sozinho. São parte desta especificação.

| # | O esboço da P0-4K tinha | O que fica normativo | Por quê |
|---|---|---|---|
| **D13** | dois campos paralelos, `parameter_class` **e** `kind`, que deviam concordar | **um** campo, `class`, com enumeração fechada de 8 valores (§4.1); "treinável" e "buffer" são derivados por tabela | dois campos que precisam concordar são duas fontes de verdade; o protótipo só precisou de uma regra de "kind divergente" porque o esboço tinha os dois. A união de classes permitidas é idêntica |
| **D14** | `tied_with` no embedding de entrada | campo **inexistente**; a atação é expressa por (a) `architecture.config.tie_word_embeddings`, (b) o conjunto de slots que o perfil espera, (c) uma entrada em `absent`, (d) a regra de payloads distintos (§6.4) | no caso atado há **um só payload**, então um campo que aponta para outro tensor não tem referente; integridade referencial sem uso é superfície inventada |
| **D15** | `architecture.config_sha256` calculado sobre uma re-serialização do objeto `config` | `architecture.config_file: {path, bytes, sha256}` — digest sobre os **bytes do arquivo** — mais comparação **tipada de valores parseados** para as chaves que o perfil consome (§3.3) | hash de objeto exige serializador canônico de floats idêntico em Rust e Python (`1e-05` vs `1e-5`), o que nenhum dos dois garante; parsing de `1e-05` produz o mesmo `f64` nos dois |

---

## 3. Estrutura normativa do documento v3

### 3.1 Objeto raiz

Um documento v3 é um objeto JSON com **exatamente** estas chaves, todas obrigatórias:

| Chave | Tipo | Regra |
|---|---|---|
| `format` | string | MUST ser exatamente `"hpsi-architecture-manifest"` (mesmo token de v1/v2) |
| `version` | integer | MUST ser exatamente `3` |
| `model` | object | §3.2 |
| `architecture` | object | §3.3 |
| `rules` | object | §3.4 |
| `provenance` | object | §3.5 |
| `absent` | array | §3.6; MAY ser vazio |
| `tensors` | array | §5; 1..=1 000 000 entradas |

Chave desconhecida em qualquer nível é erro `v3.schema.unknown_field`. Chave obrigatória ausente é `v3.schema.missing_field`. `null` não substitui campo obrigatório; em campos opcionais, `null` é equivalente a ausente (mesma regra do v2, para que produtores não precisem distinguir).

### 3.2 `model`

| Chave | Tipo | Regra |
|---|---|---|
| `id` | string | 1..=1024 bytes, não vazio |
| `revision` | string | exatamente 40 caracteres hexadecimais |
| `license` | string | 1..=1024 bytes |
| `files` | array | 1..=64 objetos `{path, bytes, sha256}`; `path` é caminho POSIX relativo (sem `/` inicial, sem `\`, sem componente vazio, `.` ou `..`), ≤512 bytes; `bytes` inteiro positivo; `sha256` 64 hex |

Idêntico ao v2. `files` descreve os arquivos de **peso**; a configuração tem identidade própria em `architecture.config_file`.

### 3.3 `architecture`

| Chave | Tipo | Regra |
|---|---|---|
| `class` | string | 1..=1024 bytes; MUST ser igual ao valor que o perfil exige |
| `model_type` | string | idem |
| `fingerprint` | string | gramática `hpsi-fp/<família>/<major>`: família casa `^[a-z][a-z0-9_]{0,31}$`, major casa `^[1-9][0-9]{0,3}$`; MUST estar registrado (§5.1) |
| `config` | object | o conteúdo parseado do `config.json`, embutido |
| `config_file` | object | `{path, bytes, sha256}` com as mesmas regras de `model.files[]` |

**Regra de identidade da configuração (D15):** o `sha256` de `config_file` identifica os bytes do arquivo; `config` é o conteúdo parseado desses bytes. Um verificador que receba o arquivo de configuração MUST comparar, para **cada chave que o perfil consome**, o valor embutido e o valor do arquivo como **valores parseados**: inteiros por igualdade exata; booleanos por igualdade; strings por igualdade de bytes; números fracionários por igualdade do padrão de bits IEEE-754 de 64 bits após o parsing. Comparação de texto re-serializado é **proibida** por esta especificação. Se o arquivo de configuração não for fornecido, a identidade declarada é **não verificada** e o relatório MUST emitir o achado fixo `v3.source.config_file_unverified` (§9.4).

**Chaves de configuração consumidas pelo perfil** são um conjunto fechado, declarado pelo próprio perfil (§5.1); chave consumida ausente do `config` é `v3.profile.config_key`; chave presente com tipo diferente é `v3.profile.config_key`.

### 3.4 `rules`

| Chave | Tipo | Regra |
|---|---|---|
| `unknown_tensors` | `"reject"` \| `"report"` | obrigatório |
| `require_sha256` | boolean | obrigatório |
| `require_all_source_tensors` | boolean | obrigatório |
| `require_predicates` | boolean | obrigatório e MUST ser `true`; qualquer outro valor é `v3.schema.rules` |

`require_predicates` existe para que um documento v3 nunca possa "desligar" a verificação de conteúdo, e para que a proibição seja explícita no arquivo em vez de implícita no leitor.

### 3.5 `provenance`

| Chave | Tipo | Regra |
|---|---|---|
| `generator` | string | 1..=1024 bytes |
| `derived_from` | array de strings | 1..=16 entradas não vazias |

### 3.6 `absent`

Cada entrada: `{name, reason}`.

| Chave | Tipo | Regra |
|---|---|---|
| `name` | string | regras de nome de §5.2 |
| `reason` | string | enumeração fechada: `tied_embedding` \| `runtime_derived` |

Regras: 1..=1024 entradas; `name` MUST NOT aparecer em `tensors`; `name` MUST NOT repetir em `absent`; o conjunto de nomes declarados em `absent` MUST ser exatamente o conjunto que o perfil espera para aquele `config` (`v3.profile.absent_required` se faltar, `v3.profile.absent_unexpected` se sobrar).

Semântica: `absent` é uma afirmação negativa — "este nome não existe no arquivo e não é descrito". A fonte que contiver o nome é `v3.source.absent_present`.

---

## 4. Enumerações fechadas

Toda enumeração é fechada: valor fora dela é erro de schema. Adicionar valor exige revisão desta especificação.

### 4.1 `class`

| Valor | Treinável? | Buffer? | Significado | Obrigações |
|---|---|---|---|---|
| `matrix` | sim | não | matriz de projeção rank-2 | shape/dtype do perfil; `orientation` conforme o perfil |
| `embedding_matrix` | sim | não | tabela de consulta rank-2 | `index_axis` obrigatório; papel `embedding_table` ou `output_embedding` |
| `norm` | sim | não | vetor de normalização rank-1 | `norm_component` obrigatório |
| `bias` | sim | não | vetor de viés rank-1 | shape derivada do slot dono |
| `mask` | **não** | **sim** | tensor de máscara estrutural | `predicate` obrigatório; `U8` |
| `constant` | **não** | **sim** | constante derivada do config | `predicate` obrigatório |
| `auxiliary` | **não** | **sim** | auxiliar preservado bruto | nada além de shape/dtype/identidade |
| `unknown` | — | — | **reservado** | proibido em v3 (`v3.schema.class`) |

Derivações normativas: **treinável** = `class ∈ {matrix, embedding_matrix, norm, bias}`; **buffer** = `class ∈ {mask, constant, auxiliary}`. Um buffer MUST NOT ser tratado como parâmetro treinável por nenhum consumidor; um `matrix` MUST NOT receber predicado de conteúdo.

### 4.2 `tensor_role`

`linear_projection`, `conv1d_projection`, `embedding_table`, `output_embedding`, `other`, `unknown`.

`output_embedding` é novo em v3: cabeça de saída materializada como payload próprio. `other` e `unknown` permanecem no vocabulário (v1/v2 os usam), mas um documento conforme a um perfil MUST NOT declará-los: o perfil fixa o conjunto de papéis de cada slot, e `other`/`unknown` não pertencem a nenhum (`v3.profile.role_mismatch`).

### 4.3 `orientation`

`linear_out_in`, `conv1d_in_out`. Permitido **somente** em `class: matrix`; em qualquer outra classe é `v3.schema.field_not_allowed`.

### 4.4 `norm_component`

`weight`, `bias`. Obrigatório em `class: norm`, proibido nas demais.

### 4.5 `dtype`

`F16`, `BF16`, `F32`, `U8`. A escolha válida por classe: `mask` MUST ser `U8`; `constant` MUST ser `F16`, `BF16` ou `F32`; as demais classes MUST ser `F16`, `BF16` ou `F32`. Combinação inválida é `v3.schema.dtype`.

### 4.6 `fusion.components`

`query`, `key`, `value`, `gate`, `up`, `down`, `input`, `output`. Ordem significativa; repetição proibida.

### 4.7 `predicate.kind`

`causal_mask_tril`, `negative_infinity_scalar`, `rope_inv_freq` (§7). Catálogo fechado; nenhum `none`.

### 4.8 `shared_group`

Rótulo textual: 1..=64 bytes, `^[a-z][a-z0-9_]*$`.

---

## 5. Gramática da entrada e obrigações por classe

### 5.1 Entrada

| Campo | Tipo | Presença | Regra |
|---|---|---|---|
| `name` | string | obrigatório | §5.2 |
| `aliases` | array de strings | opcional (default vazio) | 0..=64; cada uma 1..=1024 bytes; distintas entre si e do `name`; nenhuma colide com `name`/alias de outra entrada |
| `shape` | array de inteiros | obrigatório | 0..=8 dimensões; cada dimensão ≥1; 0 dimensões somente em `constant`/`auxiliary` |
| `dtype` | string | obrigatório | §4.5 |
| `sha256` | string (64 hex) ou `null` | condicional | obrigatório quando `rules.require_sha256` é `true` |
| `class` | string | obrigatório | §4.1 |
| `tensor_role` | array de strings | opcional (default vazio) | permitido só em `matrix` e `embedding_matrix`; 0..=8, distintos; a classe pode exigir exatamente 1 (§5.3) |
| `orientation` | string ou `null` | opcional | §4.3 |
| `index_axis` | `0` \| `1` ou `null` | condicional | obrigatório em `embedding_matrix`, proibido nas demais |
| `layer` | `{index, block}` ou `null` | opcional | `index` inteiro ≥0; `block` 1..=1024 bytes |
| `grouping` | object ou `null` | opcional | permitido só em `matrix`/`embedding_matrix`; esquema `hpsi_vq_v1` |
| `fusion` | object ou `null` | opcional | permitido só em `matrix`/`bias`; §6.1 |
| `norm_component` | string ou `null` | condicional | obrigatório em `norm`, proibido nas demais |
| `shared_group` | string ou `null` | opcional | permitido só em buffer (`mask`/`constant`/`auxiliary`) |
| `predicate` | object ou `null` | condicional | obrigatório em `mask`/`constant`, proibido nas demais |
| `role_evidence` | array de objetos | opcional | 0..=64; mesma forma do v2; informativo |

`name` é o identificador do tensor na fonte. Comparação de nomes é sempre **exata e sensível a bytes** — sem dobra de caixa, sem normalização Unicode, sem `trim`.

### 5.2 Nomes

1..=1024 bytes UTF-8, não vazio, sem caracteres de controle (`U+0000`–`U+001F`, `U+007F`). Violação é `v3.schema.name`.

### 5.3 Matriz classe × campo

"P" = proibido (`v3.schema.field_not_allowed`), "O" = obrigatório (`v3.schema.field_required`), "F" = facultativo.

| Campo | matrix | embedding | norm | bias | mask | constant | auxiliary |
|---|---|---|---|---|---|---|---|
| `tensor_role` | F | O (exatamente 1) | P | P | P | P | P |
| `orientation` | F | P | P | P | P | P | P |
| `index_axis` | P | O | P | P | P | P | P |
| `layer` | F | P | F | F | F | F | F |
| `grouping` | F | F | P | P | P | P | P |
| `fusion` | F | P | P | F | P | P | P |
| `norm_component` | P | P | O | P | P | P | P |
| `shared_group` | P | P | P | P | F | F | F |
| `predicate` | P | P | P | P | O | O | P |

A matriz é **sintática**: diz se o campo faz sentido para a classe. Qual é o valor certo é decisão do perfil (§6), e um perfil MUST NOT exigir campo que esta matriz proíba.

---

## 6. Semântica dos construtos compostos

### 6.1 `fusion`

```json
"fusion": {"kind": "fused_projection",
           "components": ["query", "key", "value"],
           "axis": 0,
           "splits": [512, 512, 512]}
```

| Campo | Regra |
|---|---|
| `kind` | MUST ser `"fused_projection"` (único valor em v3) |
| `components` | 2..=8 tokens de §4.6, distintos, na ordem física dos blocos no eixo |
| `axis` | inteiro em `0..rank-1` |
| `splits` | inteiros positivos; `len(splits) == len(components)`; `sum(splits) == shape[axis]` |

Semântica: o payload é a concatenação dos componentes ao longo de `axis`, na ordem declarada. O descritor é **puramente descritivo** — nenhuma operação de carga, fatiamento ou escrita é definida por esta especificação, e nenhum consumidor MAY tratar a entrada como mais de um tensor físico.

Para um viés fundido (rank-1), `axis` é `0` e `splits` são as contagens de linha de cada componente.

`fusion` e `grouping` são ortogonais: `fusion` descreve a decomposição lógica, `grouping` o arranjo físico dos bytes. Ambos podem coexistir numa mesma entrada.

### 6.2 `grouping`

Idêntico ao v2: `{scheme: "hpsi_vq_v1", group_size: 8, codebook_count: 1..=4, codebook_shape: [count, 16, 8], selectors, selector_layout: "nibble_low_first"}`, com `selectors == rows * (cols / 8) * codebook_count` e `cols` múltiplo de 8. Permitido só em `matrix` e `embedding_matrix`.

### 6.3 `shared_group`

Entradas com o mesmo rótulo formam um grupo. Regras:

1. o grupo MUST ter 2 ou mais membros (`v3.schema.shared_group`);
2. todos os membros MUST ter `class`, `shape`, `dtype`, `predicate` e `sha256` iguais;
3. o perfil declara quais slots pertencem a qual grupo; divergência é `v3.profile.shared_group_mismatch`;
4. na fonte, os payloads dos membros MUST ter o mesmo SHA-256 (`v3.source.shared_group_unequal`).

O grupo expressa "o mesmo conteúdo ocupa várias posições"; não expressa deduplicação física.

### 6.4 Atação de embeddings

Não existe campo de atação (D14). A política é derivada de `architecture.config.tie_word_embeddings`:

| Config | Slots esperados pelo perfil | Regras |
|---|---|---|
| `true` | exatamente um `embedding_matrix` com papel `embedding_table`; o slot da cabeça de saída MUST constar de `absent` com `reason: "tied_embedding"` | se a fonte contiver o nome da cabeça, `v3.source.absent_present` |
| `false` | dois `embedding_matrix`: `embedding_table` e `output_embedding`; `absent` MUST NOT conter a cabeça | os dois payloads MUST ter SHA-256 distintos (`v3.source.tied_payload_equal`) |

Divergência entre a política do config e os slots declarados é `v3.profile.tied_mismatch`.

### 6.5 `absent`

Afirmação negativa verificável. Regras normativas em §3.6. Um nome em `absent` que apareça em `tensors` é `v3.schema.absent`; que apareça na fonte é `v3.source.absent_present`.

---

## 7. Catálogo fechado de predicados

Um predicado é uma obrigação de **conteúdo** sobre o payload, independente do `sha256` declarado. Sua razão de existir é precisamente o `sha256` declarado: um documento forjado declara o digest do conteúdo forjado; o predicado não.

O catálogo tem três membros. Não há `none`, não há composição, e adicionar um predicado exige revisão desta especificação.

### 7.1 `causal_mask_tril`

| Item | Valor |
|---|---|
| Args | nenhum (objeto vazio obrigatório) |
| Classe | `mask`, `dtype` `U8` |
| Shape | rank 4, `[1, 1, R, R]`, `R = shape[2] = shape[3]` |
| Comprimento | exatamente `R * R` bytes |
| Valores | todo byte ∈ `{0, 1}` |
| Estrutura | para `0 ≤ r < R`, a linha `r` é exatamente `0x01` repetido `r+1` vezes seguido de `0x00` repetido `R-r-1` vezes |

Verificação estrutural completa; nenhuma amostragem. `[F]` no corpus: `R = 2048`, 4 194 304 bytes, 2048/2048 linhas conformes, 6 cópias com o mesmo digest `83dd5f1a…`.

### 7.2 `negative_infinity_scalar`

| Item | Valor |
|---|---|
| Args | nenhum (objeto vazio obrigatório) |
| Classe | `constant` |
| Shape | `[]` (rank 0) |
| Comprimento | exatamente `itemsize` bytes |
| Valor | bits exatos: `F16` `0xFC00`; `BF16` `0xFF80`; `F32` `0xFF800000` (little-endian na fonte) |

`[F]` no corpus: `F16`, bytes `00 fc`.

### 7.3 `rope_inv_freq`

| Item | Valor |
|---|---|
| Args | `base` número finito > 0 (default 10000), `dim` inteiro par ≥ 2 |
| Classe | `constant` |
| Shape | `[dim / 2]` |
| Comprimento | exatamente `(dim/2) * itemsize` bytes |
| Valor | vetor congelado no perfil (abaixo) |

**Forma fechada e congelamento (D5).** O elemento `i` é `1 / base^(2i/dim)` em aritmética real, arredondado ao dtype declarado. Para eliminar qualquer dependência de `pow`/libm — que Rust e Python não garantem idênticos — a verificação compara bytes contra o **vetor de referência congelado no perfil**, e o perfil MUST registrar a derivação que produziu esses bytes. O perfil `hpsi-fp/gpt_neox/1` congela:

```
base = 10000, dim = 16, dtype = F16
bytes  = 00 3c 0f 35 66 2e 0c 28 1f 21 7a 1a 19 14 2e 0d
sha256 = bc1eefad23c5747bfeb45b2b15d8fd8b2c9b1680d8bb36d6d7eebbf673b3f7d0
valores = 1.0, 0.316162109375, 0.0999755859375, 0.0316162109375,
          0.01000213623046875, 0.003162384033203125,
          0.0010004043579101562, 0.0003161430358886719
```

Conferido **[F]** valor a valor contra `fp16(1/10000^(2i/16))`. Um verificador MUST comparar bytes; MAY recomputar a forma fechada apenas para diagnóstico.

### 7.4 Obrigação de eco

`mask` e `constant` MUST declarar `predicate`, e o objeto declarado MUST ser exatamente o que o perfil exige para aquele slot — mesmo `kind` e mesmos args (`v3.profile.predicate_mismatch`). O predicado do perfil é a obrigação; a declaração no documento existe para que o revisor veja a obrigação sem consultar o perfil.

---

## 8. Limites e integridade

| Limite | Valor | Origem |
|---|---|---|
| Bytes totais do documento | 64 MiB (67 108 864) — `v3.schema.limit` | novo em v3; dimensiona memória antes do parse |
| Entradas em `tensors` | 1..=1 000 000 | v2 |
| Entradas em `absent` | 0..=1024 | novo em v3 |
| Aliases por entrada | 0..=64 | v2 |
| `role_evidence` por entrada | 0..=64 | v2 |
| `model.files` | 1..=64 | v2 |
| `provenance.derived_from` | 1..=16 | v2 |
| Texto (`id`, `license`, `block`, `generator`, …) | ≤1024 bytes | v2 |
| Nome de arquivo (`path`) | ≤512 bytes | v2 |
| `revision` | 40 hex | v2 |
| Dimensões de `shape` | 0..=8, cada ≥1 | v2, com a exceção de §4.1 |
| `num_hidden_layers` | 1..=512 | v2 |
| Tamanho do `config.json` lido pelo gerador | ≤1 MiB | v2 |

**Integridade de identidade.** Todo `sha256` é 64 dígitos hexadecimais, normalizados para minúsculas na comparação. Dois tensores com o mesmo `name` são `v3.schema.duplicate_name`. Dois payloads com o mesmo digest são permitidos quando o perfil os declara no mesmo `shared_group` e proibidos quando o perfil exige payloads distintos — cabeça de saída não atada (`v3.source.tied_payload_equal`) e membros de um grupo que divergem (`v3.source.shared_group_unequal`).

**Determinismo do produtor.** Um produtor conforme MUST emitir sempre os mesmos bytes para as mesmas entradas (§12).

---

## 9. Modelo de validação

### 9.1 Planos

A verificação é feita em quatro planos, nesta ordem, e cada código de §10 pertence a exatamente um:

| Plano | Pergunta | Fontes comparadas |
|---|---|---|
| 1 `schema` | o documento é bem formado? | documento |
| 2 `profile` | o documento corresponde ao perfil? | documento ↔ perfil(+config) |
| 3 `source` | o documento corresponde ao arquivo? | documento ↔ fonte |
| 4 `content` | o arquivo corresponde ao perfil? | fonte ↔ perfil |

O plano 4 é o único que sobrevive a um documento forjado internamente coerente.

### 9.2 Falha por plano

| Plano | Comportamento |
|---|---|
| 1 `schema` | **primeira falha**, em ordem canônica de percurso (§9.3); nenhum relatório de verificação é produzido |
| 2 `profile` | **primeira falha** (o perfil tem de ser determinado antes de comparar slots); exceto `v3.profile.unexpected_tensor` e `v3.profile.missing_slot`, que são acumulados após a cobertura ser calculada |
| 3 e 4 `source`/`content` | **todas** as ocorrências acumuladas |

Motivo: schema e perfil são pré-condições para que "correspondência" signifique algo; a partir daí, acumular é mais útil ao operador e não custa determinismo.

### 9.3 Ordem determinística

* Percurso de schema: chaves raiz na ordem de §3.1, `absent` em ordem de array, `tensors` em ordem de array, campos de entrada na ordem da tabela de §5.1.
* Relatório acumulado: ordenado por `(plano, código, bytes do nome, bytes do detalhe)`; números formatados em decimal sem separadores; nomes citados entre crases.
* Duas implementações conformes MUST produzir a **mesma sequência de linhas** para o mesmo par (documento, fonte).

### 9.4 Gravidade

| Gravidade | Efeito |
|---|---|
| `violation` | falha a verificação; código de saída 1 |
| `finding` | não falha; informa; nunca confirma nada |

Apenas **duas** condições podem ser `finding`, e apenas quando `rules` as rebaixa:

| Condição | Padrão | Rebaixada a finding por |
|---|---|---|
| `v3.profile.unexpected_tensor` | violação | `rules.unknown_tensors: "report"` |
| `v3.source.omitted` | violação | `rules.require_all_source_tensors: false` |

Há ainda **um** achado de gravidade fixa, que nenhuma regra cria ou remove: `v3.source.config_file_unverified`, emitido quando o verificador não recebe o arquivo de configuração e portanto não pode verificar a identidade declarada em `architecture.config_file` (§3.3). Ele é achado, e não violação, porque a ausência do arquivo é limitação da verificação e não defeito do documento.

Nenhuma outra condição é rebaixável. Um `finding` nunca altera o código de saída.

---

## 10. Catálogo fechado de códigos

Códigos são identificadores estáveis, em minúsculas, com pontos. Nenhum código fora desta tabela pode ser emitido; todo código desta tabela MUST ter teste (§14).

### 10.1 Plano `schema` — código de saída 2

| Código | Condição |
|---|---|
| `v3.schema.format` | `format` diferente de `hpsi-architecture-manifest` |
| `v3.schema.version` | `version` diferente de 3 |
| `v3.schema.unknown_field` | chave não prevista em qualquer nível |
| `v3.schema.missing_field` | chave obrigatória ausente |
| `v3.schema.type` | tipo JSON incompatível com a tabela |
| `v3.schema.limit` | qualquer limite de §8 excedido |
| `v3.schema.name` | nome vazio, com controle, ou >1024 bytes |
| `v3.schema.duplicate_name` | dois tensores com o mesmo `name` |
| `v3.schema.duplicate_alias` | alias colide com nome ou alias |
| `v3.schema.class` | `class` desconhecida ou reservada (`unknown`) |
| `v3.schema.field_not_allowed` | campo proibido para a classe (§5.3) |
| `v3.schema.field_required` | campo obrigatório para a classe (§5.3) |
| `v3.schema.shape` | rank fora de 0..=8, dimensão <1, ou rank 0 em classe que não admite |
| `v3.schema.dtype` | dtype fora de §4.5 ou incompatível com a classe |
| `v3.schema.sha256` | digest mal formado |
| `v3.schema.orientation` | token desconhecido |
| `v3.schema.index_axis` | valor fora de `{0,1}` |
| `v3.schema.layer` | `index` negativo ou `block` vazio/longo |
| `v3.schema.grouping` | esquema, tamanhos ou aritmética de seletores inválidos |
| `v3.schema.fusion` | `kind`, `components`, `axis` ou `splits` inválidos (§6.1) |
| `v3.schema.predicate` | `kind` desconhecido, args desconhecidos ou fora de faixa |
| `v3.schema.shared_group` | rótulo mal formado ou grupo com menos de 2 membros |
| `v3.schema.absent` | entrada de `absent` inválida, duplicada, ou colidindo com `tensors` |
| `v3.schema.fingerprint` | gramática de `hpsi-fp/<família>/<major>` violada |
| `v3.schema.config` | `architecture.config` não é objeto, ou `config_file` inválido |
| `v3.schema.model` | bloco `model` inválido |
| `v3.schema.provenance` | bloco `provenance` inválido |
| `v3.schema.rules` | bloco `rules` inválido, incluindo `require_predicates != true` |

### 10.2 Plano `profile` — código de saída 2 (perfil) / 1 (demais)

| Código | Gravidade | Condição | Saída |
|---|---|---|---|
| `v3.profile.not_registered` | violação | `fingerprint` não registrado (§5.1) | 2 |
| `v3.profile.architecture_mismatch` | violação | `class`/`model_type` divergem do perfil | 1 |
| `v3.profile.config_key` | violação | chave consumida ausente ou de tipo errado | 1 |
| `v3.profile.missing_slot` | violação | slot esperado não descrito | 1 |
| `v3.profile.unexpected_tensor` | violação/finding | entrada sem slot no perfil | 1 |
| `v3.profile.class_mismatch` | violação | `class` divergente do slot | 1 |
| `v3.profile.shape_mismatch` | violação | `shape` divergente | 1 |
| `v3.profile.dtype_mismatch` | violação | `dtype` divergente | 1 |
| `v3.profile.layer_mismatch` | violação | `layer` divergente | 1 |
| `v3.profile.role_mismatch` | violação | conjunto de `tensor_role` divergente | 1 |
| `v3.profile.index_axis_mismatch` | violação | `index_axis` divergente | 1 |
| `v3.profile.norm_component_mismatch` | violação | `norm_component` divergente | 1 |
| `v3.profile.fusion_mismatch` | violação | `fusion` divergente | 1 |
| `v3.profile.predicate_mismatch` | violação | `predicate` ausente ou divergente do exigido | 1 |
| `v3.profile.shared_group_mismatch` | violação | pertencimento ou rótulo divergente | 1 |
| `v3.profile.absent_required` | violação | nome que o perfil exige em `absent` não está lá | 1 |
| `v3.profile.absent_unexpected` | violação | nome em `absent` que o perfil não prevê | 1 |
| `v3.profile.tied_mismatch` | violação | política de atação do config × slots declarados | 1 |

### 10.3 Plano `source` — código de saída 1

| Código | Gravidade | Condição |
|---|---|---|
| `v3.source.missing` | violação | entrada descrita, ausente da fonte |
| `v3.source.shape_mismatch` | violação | shape da fonte difere do documento |
| `v3.source.dtype_mismatch` | violação | dtype da fonte difere do documento |
| `v3.source.sha256_mismatch` | violação | digest do payload difere do declarado |
| `v3.source.omitted` | violação/finding | tensor da fonte não descrito |
| `v3.source.absent_present` | violação | nome de `absent` presente na fonte |
| `v3.source.shared_group_unequal` | violação | payloads do grupo com digests diferentes |
| `v3.source.tied_payload_equal` | violação | config não atado com payloads iguais |
| `v3.source.config_file_unverified` | achado (fixo) | o arquivo de configuração não foi fornecido, logo a identidade de `config_file` não foi verificada |

### 10.4 Plano `content` — código de saída 1

| Código | Gravidade | Condição |
|---|---|---|
| `v3.content.predicate` | violação | o payload não satisfaz o predicado do slot (§7); o detalhe nomeia o predicado e o elemento ou linha divergente |

### 10.5 Não verificações explícitas

Estas **não** são verificadas por esta especificação e a ausência delas não é bug:

1. semântica de treino, ativação ou precisão numérica;
2. se um payload é "estatisticamente plausível" para o slot (só identidade e predicados);
3. se a fonte é internamente consistente além de `8 + header + max(offsets)` (o leitor de header continua sendo o do formato físico v0.1);
4. se o `config.json` é o que o autor do modelo usou (só identidade declarada, §3.3).

---

## 11. Códigos de saída e superfície da CLI

| Saída | Significado | Quando |
|---|---|---|
| `0` | verificado, nenhuma violação | todos os planos passaram; achados são permitidos |
| `1` | verificado e recusado | ≥1 violação dos planos `profile` (exceto `not_registered`), `source` ou `content` |
| `2` | não verificável | plano `schema`, `v3.profile.not_registered`, erro de I/O, ou documento ilegível |

Regras de superfície:

* o relatório MUST imprimir uma linha por violação/achado, no formato `violacao <codigo>: <detalhe>` / `achado <codigo>: <detalhe>`, na ordem de §9.3;
* o relatório MUST imprimir uma linha de resumo com contagens por gravidade e o `fingerprint`;
* `v2` mantém sua CLI e seus códigos de saída atuais; esta seção se aplica a documentos v3;
* um leitor v3 MUST recusar documento v2 com `v3.schema.version` e vice-versa, sem tentar interpretar.

---

## 12. Forma canônica do produtor

Normativo para quem **emite** v3; não obrigatório para quem lê.

1. JSON UTF-8, sem BOM, quebras de linha LF, **sem** newline final.
2. Escapes ASCII (`\uXXXX` para não-ASCII), `ensure_ascii` equivalente.
3. Indentação de um espaço por nível; separadores `", "` e `": "` (equivalente a `json.dumps(indent=1)`).
4. Ordem fixa de chaves: raiz `format, version, model, architecture, rules, provenance, absent, tensors`; em `model` `id, revision, license, files`; em `architecture` `class, model_type, fingerprint, config, config_file`; em cada entrada a ordem da tabela de §5.1.
5. `tensors` ordenado por `name` em ordem de bytes; `absent` ordenado por `name` em ordem de bytes.
6. A chave `config` preserva a ordem de chaves do objeto de origem (é um valor embutido, não reconstruído).
7. Duas execuções com as mesmas entradas MUST produzir bytes idênticos, em qualquer host.

Esta forma é a mesma que o gerador da P0-4H já usa; a diferença é que agora ela é normativa para v3.

---

## 13. Compatibilidade e migração

### 13.1 Matriz de versões

| Versão | `format` | Papel da arquitetura | Perfis | Situação |
|---|---|---|---|---|
| v1 | `hpsi-architecture-manifest` | afirmação de orientação/papel; **sem** verificação de arquitetura | não se aplica | congelado; comportamento preservado |
| v2 | idem | impressão digital Llama embutida no leitor | só `LlamaForCausalLM/llama` | congelado; byte a byte |
| v3 | idem | impressão digital **declarada** e resolvida por registro | `hpsi-fp/gpt_neox/1` (único registrado) | esta especificação |

### 13.2 Regras de compatibilidade

1. Um leitor v3 MUST NOT interpretar documento v1 ou v2, e vice-versa.
2. Nenhum campo de v3 altera o significado de um campo de v2 de mesmo nome; onde houve ambiguidade, v3 é **mais restritivo** e isso está listado em §13.4.
3. v2 continua exigindo `tie_word_embeddings: true`, `num_key_value_heads` e os 7+2 blocos; nada disso muda.
4. Um container físico v0.1 não muda; nenhum byte de formato físico é tocado.
5. Não há conversão automática entre versões. Não há caminho v2→v3 para Llama neste contrato (D12).
6. Um produtor que emite v3 MUST emitir também `config_file`, senão a identidade da configuração fica não verificada — permitido, mas declarado no relatório.

### 13.3 Migração de dados

* Documentos v3 não existem em produção: nada a migrar.
* O gerador da P0-4H passa a ter um modo v3 **novo**, sem alterar o modo v2 existente.
* Os 15 seeds de `fuzz/regressions/manifests/` (v1/v2) e o fixture SmolLM2 permanecem como estão e viram **veredito dourado**.

### 13.4 Onde v3 é mais restritivo que v2 (lista fechada)

| Item | v2 | v3 |
|---|---|---|
| `class` | `parameter_class`, 6 valores | `class`, 7 valores úteis + 1 reservado proibido |
| rank 0 | proibido | permitido só em `constant`/`auxiliary` |
| predicado de conteúdo | inexistente | obrigatório em `mask`/`constant` |
| nome | sem regra de caracteres de controle | controle proibido |
| `orientation` | proibida só em `norm`/`bias` | permitida só em `matrix` |
| `tensor_role` | proibido em `norm`/`bias`/`auxiliary` | proibido também em `mask`/`constant` |
| `fusion`, `shared_group`, `absent`, `config_file`, `fingerprint` | ausentes | presentes |
| bytes totais | sem limite | 64 MiB |

---

## 14. Matriz de testes

Requisitos normativos da suíte de v3:

1. **Cobertura de códigos:** cada um dos **56** códigos de §10 MUST ter ao menos um teste que o produza. Um teste mecânico de completude MUST varrer o catálogo e falhar se algum código não tiver teste associado por identificador.
2. **Paridade:** cada caso MUST rodar em Rust e Python e produzir a mesma sequência de linhas (§9.3).
3. **Determinismo:** cada caso de produtor MUST rodar duas vezes e comparar bytes.

### 14.1 Positivos

| ID | Cenário | Esperado |
|---|---|---|
| P1 | perfil derivado do config do Pythia × censo real | 94 slots, 94 tensores, 0 diferenças |
| P2 | documento v3 real (94 entradas) | saída 0, 0 violações, 0 achados |
| P3 | modelo sintético atado (1 payload de embedding) | saída 0; `absent` com 1 entrada |
| P4 | modelo sintético não atado (2 payloads distintos) | saída 0; `absent` vazio |
| P5 | documento com `unknown_tensors: report` e um tensor extra | saída 0, 1 achado |
| P6 | documento com `require_all_source_tensors: false` e um tensor omitido | saída 0, 1 achado |
| P7 | emissão canônica duas vezes | bytes idênticos |
| P8 | vetor congelado de `rope_inv_freq` do Pythia | predicado satisfeito |

### 14.2 Negativos — um representante por família, mais os obrigatórios

| ID | Cenário | Código |
|---|---|---|
| N1 | máscara declarada `matrix` | `v3.profile.class_mismatch` |
| N2 | máscara declarada `auxiliary` | `v3.profile.class_mismatch` |
| N3 | arquivo com bytes de peso no slot da máscara, documento coerente | `v3.content.predicate` |
| N4 | máscara com um byte alterado | `v3.content.predicate` |
| N5 | máscara com shape `[R,R]` | `v3.profile.shape_mismatch` |
| N6 | uma das cópias do grupo com digest diferente | `v3.source.shared_group_unequal` |
| N7 | máscara na camada errada | `v3.profile.layer_mismatch` |
| N8 | `predicate` ausente | `v3.schema.field_required` |
| N9 | `predicate.kind` desconhecido | `v3.schema.predicate` |
| N10 | `predicate` com args divergentes | `v3.profile.predicate_mismatch` |
| N11 | QKV com shape de `q_proj` | `v3.profile.shape_mismatch` |
| N12 | `fusion.splits` somam diferente do eixo | `v3.schema.fusion` |
| N13 | `fusion.components` fora da ordem | `v3.profile.fusion_mismatch` |
| N14 | `masked_bias` declarado `[1]` | `v3.profile.shape_mismatch` |
| N15 | `inv_freq` fora do vetor congelado | `v3.content.predicate` |
| N16 | `slot` obrigatório ausente | `v3.profile.missing_slot` |
| N17 | tensor extra com `reject` | `v3.profile.unexpected_tensor` |
| N18 | tensor da fonte não descrito com `require_all` | `v3.source.omitted` |
| N19 | config atado com cabeça materializada | `v3.source.absent_present` |
| N20 | config não atado com payloads iguais | `v3.source.tied_payload_equal` |
| N21 | `absent` faltando o nome exigido | `v3.profile.absent_required` |
| N22 | `absent` com nome não previsto | `v3.profile.absent_unexpected` |
| N23 | `absent` colidindo com `tensors` | `v3.schema.absent` |
| N24 | `fingerprint` não registrado | `v3.profile.not_registered` |
| N25 | `fingerprint` mal formado | `v3.schema.fingerprint` |
| N26 | `class`/`model_type` divergentes | `v3.profile.architecture_mismatch` |
| N27 | chave de config consumida ausente | `v3.profile.config_key` |
| N28 | digest de `config_file` divergente | `v3.source.sha256_mismatch` |
| N29 | `require_predicates: false` | `v3.schema.rules` |
| N30 | nome duplicado | `v3.schema.duplicate_name` |
| N31 | alias colidindo com nome | `v3.schema.duplicate_alias` |
| N32 | `class: unknown` | `v3.schema.class` |
| N33 | `grouping` em `norm` | `v3.schema.field_not_allowed` |
| N34 | `norm_component` ausente em `norm` | `v3.schema.field_required` |
| N35 | rank 0 em `matrix` | `v3.schema.shape` |
| N36 | `dtype: U8` em `matrix` | `v3.schema.dtype` |
| N37 | documento v2 lido por leitor v3 | `v3.schema.version` |
| N38 | documento acima de 64 MiB | `v3.schema.limit` |
| N39 | `sha256` mal formado | `v3.schema.sha256` |
| N40 | `shared_group` com um único membro | `v3.schema.shared_group` |
| N41 | `fusion` em `norm` | `v3.schema.field_not_allowed` |
| N42 | config file não fornecido | `v3.source.config_file_unverified` (achado), saída 0 |

Os códigos não listados nas tabelas acima MUST ser cobertos por casos derivados da mesma especificação: a lista é **piso**, não teto, e o teste de completude da alínea 1 é o que garante a cobertura total.

### 14.3 Regressivos

| ID | Cenário | Critério |
|---|---|---|
| G1 | fixture SmolLM2 v2 | 211 expectativas, todos os contadores iguais ao dourado |
| G2 | 15 seeds v1/v2 | vereditos idênticos ao dourado |
| G3 | 18 casos de `manifest_rules_cases.json` | idênticos |
| G4 | CLI v2 (`inspect`/`verify`) | saída e códigos de saída atuais |
| G5 | formato físico v0.1 | `crates/hpsi-format` sem diff |
| G6 | dependências | `cargo deny` inalterado, nenhum crate novo |
| G7 | fuzz v1/v2 | alvos existentes verdes |

---

## 15. Critérios objetivos para liberar a implementação

A implementação só começa quando **todos** forem verdadeiros:

1. Este documento aprovado, com **zero** questões abertas (§17).
2. D13, D14 e D15 aceitas explicitamente (são revisões sobre a P0-4K; sem elas o implementador teria de escolher).
3. O catálogo de predicados (§7) congelado: nenhum predicado novo durante a implementação.
4. O catálogo de códigos (§10) congelado: 56 códigos, nenhum renomeado durante a implementação.
5. Os dourados de G1–G3 capturados em arquivo antes da primeira linha de código de v3.
6. O protótipo de `.tmp-phase4/phaseNeoXDesign/` disponível como referência executável dos 25 controles.
7. Um artefato real disponível localmente com SHA-256 verificado (Pythia-70m, `3da38833…`).
8. Aprovação da mudança de código de saída `2` para `not_registered` (§11) e do limite de 64 MiB (§8).

---

## 16. Estimativas revisadas por componente **[H]**

Comparação com a P0-4K (23–34 dias). A redução vem das três revisões: um campo de classe em vez de dois (menos validação e menos testes), nenhum `tied_with` (integridade referencial eliminada), e predicados congelados em bytes (nenhuma aritmética de ponto flutuante na verificação, que era o maior risco de paridade).

| Componente | Tamanho | Dias | O que domina |
|---|---|---|---|
| Esquema v3 (parse + validação estrutural) | M | 3–4 | 28 códigos de schema, matriz classe × campo |
| Perfil + registro (`resolve`, tabela de slots) | M | 2–3 | derivação determinística, chaves de config tipadas |
| Perfil `gpt_neox/1` | S | 1 | tabela fechada, já verificada contra o artefato |
| Planos `source`/`content` + predicados | M | 3–4 | leitura por offset, 3 predicados, ordem de diagnóstico |
| Gerador v3 (modo novo, v2 intocado) | M | 3–4 | forma canônica, eco de predicados, `absent` |
| Espelho Python | M | 3–4 | paridade byte a byte das linhas de relatório |
| CLI + códigos de saída | S | 1–2 | formato de linha, resumo |
| Testes (56 códigos + 8 positivos + 7 regressivos) | L | 5–6 | **dominante**; um caso por código, em duas linguagens |
| Fuzz v3 + corpus | S | 1–2 | invariantes simples: nenhum pânico, nenhum veredito fora do catálogo |
| Dourados e documentação | S | 1–2 | captura e revisão |
| **Total** | | **23–32** | ~50 % verificação |

Escopo mínimo **[R]**: esquema + perfil + planos + testes de N1–N40, adiando CLI detalhada e fuzz v3 → 20–27 dias.

---

## 17. Questões abertas

**Nenhuma.** Este documento não deixa decisão para o implementador. Para tornar isso verificável, eis as escolhas que poderiam ter ficado ambíguas, com a resposta normativa:

| Pergunta que um implementador faria | Resposta neste documento |
|---|---|
| Dois campos (`class` e `kind`) ou um? | um, `class` (§4.1, D13) |
| Hash sobre o objeto de config ou sobre os bytes? | bytes do arquivo; valores comparados tipicamente (§3.3, D15) |
| Como expressar atação? | sem campo; config + slots + `absent` + distinção de payload (§6.4, D14) |
| `pow` divergente entre linguagens? | irrelevante: bytes congelados no perfil (§7.3) |
| Gravidade por código ou por regra? | por regra: só duas condições rebaixáveis (§9.4) |
| Acumular ou parar na primeira falha? | parar em schema/perfil, acumular em source/content (§9.2) |
| Ordem dos diagnósticos? | `(plano, código, nome, detalhe)`, nomes em bytes (§9.3) |
| `unknown` em v3? | proibido (§4.1) |
| `orientation` em embedding? | proibida (§4.3) |
| Máscara deduplicada? | é outro perfil (D8) |
| Predicado ausente no documento? | erro; o perfil manda, o documento ecoa (§7.4) |
| Código de saída de `not_registered`? | 2 (§11) |
| v3 pode descrever Llama? | não; só `hpsi-fp/gpt_neox/1` (§5.1, D12) |
| Limite de tamanho do documento? | 64 MiB (§8) |

---

## 18. Git **[F]**

| Item | Estado |
|---|---|
| Código de produto alterado | nenhum |
| Arquivos preparados | apenas `docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md` |
| Evidências | `.tmp-phase4/phaseNeoX/` e `.tmp-phase4/phaseNeoXDesign/`, não rastreadas |
| `git add -A` | não usado |
| Operações destrutivas | nenhuma |
| Branch nova | não criada |

---

## 19. Conclusão

**[F]** O contrato está fechado em quatro dimensões: gramática (§3, §5), enumerações (§4), semântica de construtos (§6) e catálogo de predicados (§7). A verificação tem quatro planos ordenados, falha de forma determinística (§9) e 56 códigos estáveis (§10) com códigos de saída totais (§11).

**[D]** As doze decisões da P0-4K estão resolvidas, e três foram revisadas porque o esboço deixava ao implementador escolhas que mudariam o significado do arquivo (D13–D15). As três revisões eliminam, respectivamente, uma redundância verificável, um campo sem referente possível e uma dependência de serializador de floats entre linguagens.

**[R]** Com §15 satisfeito, a implementação tem escopo fechado: 23–32 dias, dos quais cerca de metade é a suíte que prova os 56 códigos em duas linguagens. O produto continua sem suportar GPT-NeoX até que essa suíte exista e passe.
