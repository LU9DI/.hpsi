# HPSI — P0-4Q: contrato de integração do manifesto v3 com containers físicos v0.1 (alternativa B)

**Data:** 2026-11-16
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base:** `120630a7674e644b61111e99e687ca09276cfd2e` (P0-4P) — HEAD real confirmado
**Natureza:** especificação normativa. **Nenhum** parser, importador, CLI ou byte de formato foi alterado. Nenhum download, nenhuma inferência.
**Documentos que este contrato aplica:** `docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md` (o documento v3), `docs/audits/2026-11-16-hpsi-p04p-container-integration-design.md` (a viabilidade), `docs/format-v0.1.md` (o formato físico).

**Critério de conclusão:** D16–D22 fechadas; nenhuma ambiguidade que obrigue um implementador a inventar semântica; B1 e B2 especificados de forma que possam ser implementados e aceitos **independentemente**. Nenhuma questão aberta (§17).

---

## 0. Convenções

| Marca | Significado |
|---|---|
| **MUST / MUST NOT** | obrigação normativa; violá-la torna o artefato não conforme ou a implementação não conforme |
| **SHOULD** | recomendação forte; desvio exige justificativa registrada |
| **MAY** | permissão |
| **[F]** | fato medido (P0-4J, P0-4O, P0-4P ou esta fase) |
| **[D]** | decisão, com justificativa e alternativa rejeitada |
| **[R]** | recomendação não normativa |

Termos que este documento usa com sentido fixo:

* **documento** — um manifesto v3, no sentido da P0-4L;
* **fonte** — o arquivo de pesos Safetensors (modo Safetensors) **ou** o container HPSI v0.1 (modo container); o modo é sempre parte da entrada;
* **container** — um arquivo HPSI v0.1 (`major 0`, `minor 1`);
* **declaração** — o objeto `metadata.model.architecture` (§3);
* **alegação** — um valor que o produtor do container escreveu e que o verificador **não** pode recomputar;
* **recomputar** — calcular no presente, a partir dos bytes do container, sem confiar em nada que o container diga sobre si.

Princípio único que atravessa todo o documento, e que resolve a maioria dos casos sem regra adicional:

> **Ausência de alegação é achado; alegação que discorda dos bytes é violação.**
> Nada que o container diz sobre si é promovido a fato verificado por estar escrito nele.

---

## 1. Pré-check **[F]**

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD completo | `120630a7674e644b61111e99e687ca09276cfd2e` |
| HEAD é a base informada | sim |
| Árvore rastreada | limpa (`git diff --stat HEAD` vazio) |
| Índice | vazio |
| Não rastreados | 51 preservados (`.tmp-phase4/` e a linha de base de sempre) |
| Operações destrutivas | nenhuma |
| `git add -A` | não usado |
| Alterações de produto | nenhuma |
| Downloads / inferência | nenhum / nenhuma |

Evidência: `.tmp-phase4/phaseV3Q/00-base.txt`, `01-status-before.txt`.

---

## 2. Fechamento de D16–D22

### 2.1 A matriz

| # | Pergunta da P0-4P | Resolução normativa | Onde | Alternativa rejeitada |
|---|---|---|---|---|
| **D16** | onde vive o vínculo manifesto ↔ container | objeto `metadata.model.architecture` com **exatamente 4** chaves: `fingerprint`, `schema_version`, `manifest_bytes`, `manifest_sha256` | §3 | chave nova no topo do metadata (as 6 chaves de topo são fechadas por `metadata.rs:22`); campo novo na raiz do documento v3 (§3.1 de P0-4L fixa 8 chaves e os 16 documentos dourados quebrariam); arquivo lateral (não é self-describing) |
| **D17** | classe no container: normativa ou descritiva | **descritiva**, campo `class` em `user.source_tensors[]`, com vocabulário idêntico ao §4.1 de P0-4L menos `unknown`; a *assurance* é **calculada em cada execução** e **MUST NOT** ser gravada | §4 | gravar a assurance: transformaria uma verificação passada em afirmação presente — exatamente a lavagem que a restrição de segurança proíbe |
| **D18** | `source_sha256` de tensores quantizados | **revisada**: MUST ser gravado **se e somente se** `disposition == quantize_vq`; MUST NOT ser gravado em `preserve_raw` | §5.3 | a formulação original da P0-4P ("gravar só em `preserve_raw`") guardava a metade inútil (recomputável, logo redundante) e omitia a única útil (não recomputável, logo a única forma de comparar com o manifesto) |
| **D19** | deduplicação de payload idêntico | **adiada e proibida implicitamente**: nenhuma dedup, nenhuma referência reinterpretada; um container com 6 máscaras idênticas tem 6 payloads e é conforme | §12.4 | usar `representation_ref` como "payload compartilhado": o campo existe (`docs/format-v0.1.md:136`) mas não tem semântica especificada; atribuir-lhe uma é a reinterpretação silenciosa que a P0-4N recusou uma vez |
| **D20** | rank 0 no planejador | **aceitar** em planejador **e** escritor, com as quatro obrigações de §6 | §6 | proibir: o formato e o leitor já aceitam (E7 da P0-4P), e a proibição não tem justificativa de contrato |
| **D21** | `weight_orientation` em rank ≠ 2 | escritor MUST emitir **apenas** em rank 2; leitor MUST ignorar fora de rank 2; containers legados com o campo em rank ≠ 2 continuam conformes | §7 | exigir a remoção retroativa: invalidaria artefatos v0.1 existentes sem ganho |
| **D22** | conflito de classe | **erro bloqueante** `v3.binding.class_conflict`, antes de qualquer comparação de perfil | §4.4 | precedência do manifesto sobre o container: escolheria um dos dois lados sem base, e o lado escolhido passaria a parecer verificado |

### 2.2 Duas decisões novas que o fechamento exige

| # | Decisão | Resolução | Justificativa |
|---|---|---|---|
| **D23** | o que acontece quando o container não declara nada | dois modos explícitos de execução: `--binding optional` (default) emite o **achado** `v3.binding.undeclared`; `--binding required` emite a **violação** `v3.binding.required`. Os dois códigos são mutuamente exclusivos por modo, e o modo faz parte da entrada | uma só política teria de escolher entre recusar todo container legado e aceitar todo container anônimo como se fosse vinculado; o modo é observável no relatório (§9.4) e determinístico |
| **D24** | codec de bloco no modo container | todo tensor comparado MUST usar codec `RAW` (1); outro codec é `v3.source.codec_unsupported` | §6 de P0-4L fixa codec 2–6 como identificadores **sem decodificador**; um payload que o verificador não decodifica não pode ser hasheado nem submetido a predicado |
| **D25** | quando a declaração é escrita | **somente** quando o import recebe um documento **v3**. Com manifesto v1/v2, `model.architecture` MUST NOT ser gravado | o caminho v1/v2 existe hoje e os dourados byte a byte do SmolLM2 dependem de o artefato emitido não mudar (§11.2); nenhum container existente passa a ter a chave |

---

## 3. Semântica de `metadata.model` (D16)

### 3.1 O que `model` já é

`metadata.model` é um **objeto de conteúdo livre** (P0-4P §3.4, `crates/hpsi-format/src/metadata.rs:34-42` valida apenas que é objeto). O importador grava hoje exatamente `{"source_format": "safetensors"}` (`model_import_writer.rs:832`). Nada neste contrato altera esse campo: `source_format` MUST continuar presente e inalterado, e um leitor que não conheça `architecture` MUST ignorá-lo — o que já é o comportamento de todo leitor v0.1, porque a validação de `model` é "é objeto".

### 3.2 O objeto `architecture`

Presente ou **ausente** — nunca `null`, nunca vazio. Quando presente, tem **exatamente** estas chaves, todas obrigatórias:

| Chave | Tipo | Regra |
|---|---|---|
| `fingerprint` | string | gramática `hpsi-fp/<família>/<major>` de P0-4L §3.3; MUST ser o `architecture.fingerprint` do documento usado no import |
| `schema_version` | integer | MUST ser `3` |
| `manifest_bytes` | integer | ≥1 e ≤ 67 108 864; MUST ser o tamanho em bytes do arquivo do documento |
| `manifest_sha256` | string | 64 hexadecimais minúsculos; MUST ser o SHA-256 dos **bytes do arquivo** do documento, não de uma re-serialização (mesma doutrina de D15) |

Chave desconhecida, tipo errado, chave faltante, `null`, hex mal formado, maiúsculas, ou `schema_version` que não seja inteiro `3` são **`v3.binding.declaration`** (§8.1, linha 3).

### 3.3 Semântica, e o que a declaração **não** é

A declaração **afirma** uma única coisa:

> este container foi produzido, pelo importador desta implementação, a partir do documento cujo SHA-256 é `manifest_sha256`.

Ela **não** afirma, e não pode ser lida como:

1. que a verificação contra esse documento passou — o import pode ter aplicado papéis e gravado a declaração, e a verificação é um evento posterior e independente;
2. que a classe de qualquer tensor está correta;
3. que o container é o modelo — só que ele declara ter sido importado a partir daquele documento;
4. que o container é íntegro — integridade é CRC32C + verificação de payload, feitas em outro plano.

Por isso a declaração **MUST NOT** conter: caminho de arquivo, instante, host, usuário, versão de ferramenta (já existe `metadata.producer` para isso), resultado de verificação, assurance, ou qualquer texto livre. Esses campos seriam fatos do ambiente, não do artefato, e quebrariam o determinismo byte a byte que a P0-4P mediu (`0c389d1d…` em duas execuções).

### 3.4 Determinismo e tamanho

Duas importações do mesmo par (fonte, documento) MUST produzir bytes idênticos. Como o objeto tem quatro campos derivados apenas das entradas, isso vale por construção; um produtor que acrescente qualquer campo variável viola §3.3.

Contribuição de tamanho: 4 chaves fixas, ~200 bytes por container, independente do número de tensores. Não interage com `max_metadata_bytes` (16 MiB) de forma relevante.

---

## 4. `class` no container e `class_assurance` (D17)

### 4.1 Campo

`user.source_tensors[]` ganha a chave opcional `class`, com **exatamente** o vocabulário de P0-4L §4.1 menos `unknown`:

`matrix`, `embedding_matrix`, `norm`, `bias`, `mask`, `constant`, `auxiliary`

| Regra | Valor |
|---|---|
| Presença | opcional; ausente significa "o produtor não classificou" |
| Valor fora do vocabulário | `v3.binding.declaration` |
| `unknown` | **proibido** (é o valor que a P0-4L reserva e proíbe; usá-lo aqui reintroduziria o curinga que a P0-4G eliminou) |
| Relação com `disposition` | classe não-matricial (`norm`, `bias`, `mask`, `constant`, `auxiliary`) exige `preserve_raw`; `quantize_vq` nelas é `v3.source.disposition_incompatible` (§8.1, linha 16) |
| Relação com rank | `matrix`/`embedding_matrix` ⇒ rank 2; `norm`/`bias` ⇒ rank 1; `mask` ⇒ rank 1..=8; `constant`/`auxiliary` ⇒ rank 0..=8. Divergência é `v3.binding.class_rank` (§8.1, linha 11) |
| Relação com `weight_orientation` | `matrix`/`embedding_matrix` ⇒ presente; `mask`/`constant`/`auxiliary` ⇒ **ausente**, mesmo em rank 2 (§7.1) |
| Relação com `tensor_role` | inalterada: continua valendo a tabela de P0-4L §5.3 e o validador de layout da v0.1 (`role_layout_is_consistent`) |

O campo é **descritivo**. Não é um fato do formato, não é verificado por CRC32C, não entra no diretório de tensores, e um leitor v0.1 que o ignore continua lendo o container corretamente.

### 4.2 Assurance: estados

`class_assurance` é uma função de (container, documento) calculada na execução. Estados, e **somente** estes:

| Estado | Significado exato | Alcançado quando |
|---|---|---|
| `none` | nenhuma das duas partes declarou classe | container sem `class` e documento sem entrada |
| `container_declared` | só o container declarou; é alegação do produtor | container com `class` e documento que não descreve o tensor |
| `manifest_declared` | só o documento declarou; é alegação do documento | container sem `class`, documento descreve o tensor |
| `confirmed` | container **e** documento declaram a **mesma** classe **e** a identidade do tensor foi verificada neste run (plano `source` sem violação para ele) | os três fatos juntos |

`confirmed` exige a declaração do container porque **é o container que está sendo confirmado**: um documento não confirma a si mesmo. Consequência normativa, e não acidente: um container legado, sem `class`, nunca passa de `manifest_declared`, por mais que a verificação esteja verde. Para obter `confirmed` é preciso reimportar com um documento v3.

`container_declared` merece uma nota: um produtor conforme escreve `class` e a declaração **juntas** (B1.7), então esse estado não é produzido por B1 — ele existe porque o metadata é entrada não confiável. Um container construído à mão ou editado pode alegar classe sem alegar manifesto, e o verificador precisa ter um nome para esse caso em vez de tratá-lo como metade de `confirmed`. A fixture de Q8 é exatamente isso.

### 4.3 Transições permitidas

Transições são entre estados **dentro de uma execução** e entre execuções. A tabela é fechada; qualquer outra transição é defeito de implementação.

| De | Para | Permitida? | Condição |
|---|---|---|---|
| `none` | `container_declared` | sim | import com documento v3 (D25) |
| `none` | `manifest_declared` | sim | verificação de container legado com documento |
| `manifest_declared` | `confirmed` | **não** | exigiria o container declarar; só uma reimportação cria a declaração, e isso é outra execução, com outro artefato |
| `container_declared` | `confirmed` | sim | documento concorda e identidade verificada |
| `container_declared` | `manifest_declared` | **não** | seria apagar a alegação do container para enfraquecer o que se sabe; uma execução nunca rebaixa |
| `confirmed` | qualquer | **não** | dentro de uma execução, `confirmed` é terminal |
| `confirmed` (gravada) | qualquer | **não existe** | `confirmed` **MUST NOT** ser gravada no container, em nenhum campo, por nenhum produtor |
| qualquer | `none` | **não** | ausência não é resultado de uma verificação |

Regra de ouro, normativa e testável: **`class_assurance` MUST NOT aparecer em nenhum byte de nenhum artefato.** Ela existe apenas na memória de uma execução e no relatório. Um container que contenha a string `class_assurance` em qualquer nível de `user` ou `model` é não conforme (e o verificador SHOULD emitir `v3.binding.declaration` ao encontrá-la dentro de `model.architecture`).

### 4.4 Conflito (D22)

Se o container declara `class: C1`, o documento declara `class: C2`, e `C1 != C2`, então:

* é **violação bloqueante** `v3.binding.class_conflict`;
* nenhuma assurance é atribuída a esse tensor;
* a execução **para** depois do plano `binding` (§9.2), sem rodar `profile`, `source` ou `content`;
* o detalhe MUST citar as duas classes e o nome do tensor.

Nunca há precedência. A razão é a mesma da P0-4G: escolher um lado faria o lado escolhido parecer verificado pelo simples fato de ter sido escolhido.

Se o documento não descreve o tensor, não há conflito: a classe do container fica `container_declared` e o tensor cai em `v3.source.omitted` se `rules.require_all_source_tensors` for `true`.

---

## 5. Identidade: três grandezas que não podem ser confundidas

Este é o núcleo de segurança do contrato. Existem três coisas diferentes, e o relatório precisa dizer qual está usando em cada linha.

### 5.1 `payload_sha256` — sempre recomputável

> SHA-256 da concatenação dos payloads dos blocos do tensor, em ordem crescente de `block_id`.

Propriedades:

* **recomputável para todo tensor**, qualquer dtype, qualquer disposição, codec `RAW` (D24);
* é a identidade **do que está no container**, e nada mais;
* não tem contrapartida no documento v3: nenhum campo de `tensors[]` descreve bytes armazenados, eles descrevem bytes de origem;
* para `preserve_raw` com codec `RAW`, `payload_sha256` **é** o digest da origem, porque os bytes são copiados verbatim (`model_import_writer.rs:869-878`, medido na P0-4P: `83dd5f1a…` no container e na fonte).

**Invariante de escritor (normativa e testável):** `disposition == preserve_raw` ∧ codec `RAW` ⇒ `payload_sha256(container) == source_sha256`. Um escritor que a viole é não conforme; um verificador que a encontre emitindo diferença emite `v3.source.sha256_mismatch`.

### 5.2 `source_sha256` — recomputável **somente** em `preserve_raw`

> SHA-256 do payload do tensor **no arquivo de origem**, ou seja, o valor que `tensors[].sha256` do documento declara (P0-4L §5.1).

* recomputável a partir do container **se e somente se** `disposition == preserve_raw` e codec `RAW`;
* **nunca** recomputável para `quantize_vq`: a quantização é lossy por definição, os bytes de origem não existem mais, e nenhum algoritmo do mundo os recupera do codebook e dos seletores;
* um verificador MUST NOT apresentar `payload_sha256` de um tensor `quantize_vq` como se fosse `source_sha256`, nem como evidência de que o payload de origem era o que o documento diz.

Esta proibição é a segunda restrição de segurança da fase, e ela é mecânica: o relatório MUST distinguir, em toda linha que compara digest, qual das duas grandezas usou (§9.4).

### 5.3 `declared_source_sha256` — a alegação, e sua regra de presença (D18 revisada)

Campo novo em `user.source_tensors[]`: `source_sha256`, 64 hex minúsculos.

**Regra de presença, nos dois sentidos:**

| `disposition` | `source_sha256` no container | Por quê |
|---|---|---|
| `preserve_raw` | **MUST NOT** existir | é recomputável, então gravar seria redundante; e um verificador que comparasse a alegação em vez de recomputar aceitaria uma forja de 64 bytes. A redundância não é neutra: é uma armadilha para o próximo implementador |
| `quantize_vq` | **MUST** existir em artefato de escritor conforme | é a **única** forma de o documento ser comparável a alguma coisa; sem ela, a identidade de origem do tensor é indisponível, e isso tem de ser declarado, não presumido. Um container sem o campo é tratado como anterior a B1 e verificado com o achado de `unavailable` (§8.1, linha 17), nunca recusado por isso |

Presença indevida é `v3.binding.declaration` (raw com o campo) — não há tolerância legada porque o campo é novo e nenhum container existente o possui. Ausência em tensor quantizado é achado (`v3.source.sha256_unverifiable`), porque tolerar o legado é obrigatório (§11.3) e a obrigação do escritor é cobrada nos testes de B1, não na verificação do artefato.

**O que a alegação vale, e o que ela não vale.** Ela é comparável, não verificável. O verificador MUST compará-la ao `tensors[].sha256` do documento e MUST rotular a comparação como `declared` (§5.4).

A distinção não é sutil, é a diferença entre duas frases:

* *"o payload de origem deste tensor era o que o documento descreve"* — **não** é o que a comparação prova. Um produtor pode gravar exatamente o digest que o documento declara, e o verificador não tem como contradizê-lo: o payload que existe no container é o quantizado, e o digest declarado descreve um payload que não está lá;
* *"este container é coerente com este documento"* — é o que a comparação prova, e é exatamente o que a associação afirma.

A prova de origem continua sendo o arquivo `.safetensors`, quando existir; o container sozinho não a fornece, e nenhuma implementação deste contrato pode alegar o contrário.

### 5.4 `identity_assurance` — os três valores e a obrigação de rótulo

| Valor | Significado | Quando |
|---|---|---|
| `recomputed` | o digest foi **calculado neste run** a partir dos bytes do container e comparado ao documento | `preserve_raw` |
| `declared` | o digest **declarado pelo container** foi comparado ao documento; o payload não foi e não pode ser comparado | `quantize_vq` com `source_sha256` |
| `unavailable` | o documento declara digest e não há como comparar | `quantize_vq` sem `source_sha256` |

Regras de rótulo, normativas:

1. toda linha de relatório que compara digest MUST conter, no detalhe, o token `assurance=recomputed`, `assurance=declared` ou `assurance=unavailable`;
2. `assurance=recomputed` MUST NOT ser impresso para tensor com `disposition == quantize_vq`;
3. `assurance=declared` MUST NOT ser impresso para tensor com `disposition == preserve_raw`;
4. `assurance=unavailable` é sempre **achado**, nunca violação, e nunca conta como verificação satisfeita;
5. um resumo (§9.4) MUST separar as três contagens.

Um verificador que imprima o mesmo texto para `recomputed` e `declared` é não conforme, mesmo que os números estejam certos.

---

## 6. Rank 0 nas quatro camadas (D20)

`masked_bias` do Pythia é `F16 []` **[F]**, e a P0-4L §4.1 permite rank 0 em `constant` e `auxiliary`. As obrigações por camada:

### 6.1 Planejador (`ModelImportPlan`)

* MUST aceitar `shape == []`;
* MUST atribuir `disposition = preserve_raw` — rank 0 nunca é quantizável, e a razão não é prática: não há eixo para agrupar;
* MUST NOT exigir nem emitir `weight_orientation`, `logical_shape` ou `index_axis`;
* MUST NOT inferir `class` de nome, forma ou dtype; a classe só entra no plano vinda do documento, e um tensor sem documento fica sem classe;
* MUST recusar o plano quando o documento associado declarar classe incompatível com rank 0 (por exemplo `matrix`), com a mensagem apontando o documento — a recusa é do documento, não do tensor.

### 6.2 Escritor (`hpsi-format`)

* MUST aceitar `dimensions.is_empty()`;
* MUST exigir exatamente um elemento lógico: `logical_nbytes == itemsize(dtype)`, onde `itemsize` é 1 para `U8`/`I8`, 2 para `F16`/`Bf16`/`I16`, 4 para `F32`/`I32`, 8 para `F64`/`I64`;
* MUST emitir `rank = 0`, as oito dimensões zero, `block_count ≥ 1` e um intervalo lógico que cubra exatamente `logical_nbytes`;
* MUST NOT emitir `weight_orientation` para esse tensor (§7);
* MUST recusar `Opaque` e os dtypes empacotados (`PackedU4`, `PackedI4`, `PackedU2`, `PackedI2`, `PackedU1`, `PackedI1`) em rank 0: `Opaque` não tem tamanho derivado de dimensão, e um elemento empacotado ocuparia menos de um byte, o que tornaria `logical_nbytes == itemsize` falso por construção. A recusa é do escritor, com a mensagem de dtype incompatível; §6.4 explica por que o verificador não precisa de código para isso.

O leitor já aceita rank 0 e calcula `logical_nbytes` corretamente (`tensor.rs:120-146`); o formato documenta o escalar (`docs/format-v0.1.md:169`); e um container de 496 bytes com um `F16 []` foi lido, inspecionado e verificado com exit 0 **[F]** (P0-4P, E7). O que falta é apenas a guarda de escrita.

### 6.3 Leitor e `inspect`

* MUST continuar aceitando rank 0;
* `inspect` MUST renderizar rank 0 como `shape=[]`. Hoje imprime `shape=` **[F]**, que é ambíguo com "campo ausente". A mudança não afeta nenhum artefato existente, porque nenhum escritor v0.1 emitia rank 0 (§6.2);
* o resumo de orientação MUST NOT contar rank 0 em `rank2_tensors` (já é o caso).

### 6.4 Verificador v3

* `shape: []` do documento corresponde a `rank == 0` no container; qualquer outro rank é `v3.source.shape_mismatch` (é o caso de um container com `[1]` para um `masked_bias` que o documento declara `[]` — §14.3, QN32);
* `logical_nbytes` **não** precisa de código próprio: o leitor v0.1 já recusa um container cujo `logical_nbytes` discorde de dtype × dimensões (`tensor.rs:120-146`), então o verificador nunca observa um escalar de 4 bytes declarado `F16` — o arquivo não abre, e o resultado é saída 2 por artefato ilegível. A obrigação do escritor (§6.2) é o que impede produzi-lo;
* dtype `Opaque` ou empacotado em rank 0 também é inalcançável pelo lado do documento: P0-4L §4.5 admite apenas `F16`, `BF16`, `F32` e `U8`. Um container com outro dtype cai em `v3.source.dtype_mismatch`, e um container com dtype **ilegal para a classe** (por exemplo `U8` num `constant`) já é recusado pelo documento em `v3.schema.dtype`;
* o predicado `negative_infinity_scalar` (P0-4L §7.2) é avaliado sobre exatamente esses bytes — `00 fc` em `F16` **[F]**;
* o digest do rank 0 é `recomputed` (é `preserve_raw`), e a invariante de §5.1 vale.

---

## 7. Orientação apenas em rank 2 (D21)

### 7.1 Escritor

A regra tem duas condições, e as duas precisam ser ditas, porque rank 2 não basta:

| Tensor | `weight_orientation` |
|---|---|
| rank 2, `class` ∈ {`matrix`, `embedding_matrix`} | MUST existir; valor em `linear_out_in`, `conv1d_in_out` |
| rank 2, `class` ∈ {`mask`, `constant`, `auxiliary`} | **MUST NOT** existir — é rank 2 e não é matriz |
| rank 2, sem `class` | MUST existir (preserva o comportamento atual e os dourados byte a byte do caminho v1/v2) |
| rank 0, 1, 3..8, com ou sem `class` | **MUST NOT** existir |

A segunda linha é o que impede a contaminação que a P0-4P mediu: um tensor `[1, 1, 2048, 2048]` de rank 4 já não é matriz, mas um `mask` de rank 2 (`[R, R]`) também não é, e emitir `linear_out_in` para ele faria o auditor de orientação tratá-lo como matriz quadrada e sugerir um papel de projeção numa máscara.

Hoje o importador emite o campo para **todos** os 88 tensores de origem do Pythia, inclusive 56 de rank 1 e 6 de rank 4 **[F]**. Não é um erro que quebre leitura — o auditor só examina rank 2 —, mas é uma alegação sem referente, e uma alegação sem referente é matéria-prima para um leitor futuro ler o que não existe.

`logical_shape` segue a mesma regra: só em rank 2 (já é o comportamento).

### 7.2 Leitor e auditoria

* um leitor de container MUST ignorar `weight_orientation` em tensor de rank ≠ 2;
* o auditor de orientação MUST NOT contar, avaliar ou reportar tensores de rank ≠ 2 (é o comportamento atual: `rank2_tensors` só olha rank 2);
* quando um verificador tiver o documento em mãos, MUST NOT contar em `rank2_tensors` um tensor cuja `class` declarada seja buffer (`mask`, `constant`, `auxiliary`), mesmo em rank 2. O `inspect` sozinho, sem documento, continua contando todo rank 2 — e um `mask` de rank 2 legado aparece como `legacy_undeclared`, que é a leitura honesta de um artefato sem classe;
* containers legados que tenham o campo em rank ≠ 2 continuam **conformes** — conformidade não é retroativa, e §11.3 fixa a tolerância.

### 7.3 Comparação com o documento

* o campo `orientation` do documento v3 só existe em `class: matrix` (P0-4L §4.3), e `matrix` é rank 2 por definição (§4.1 deste documento);
* o verificador MUST NOT comparar `weight_orientation` do container com `orientation` do documento para tensor de rank ≠ 2 — não há o que comparar;
* para rank 2, a comparação é a que a v0.1 já faz (`OrientationAudit`) e a que o v3 faz no plano `profile`; este contrato não cria uma terceira.

---

## 8. Conflito, ausência, duplicidade e associação inválida

### 8.1 Tabela normativa

Cada linha é um caso decidido. "Achado" = não falha; "violação" = falha com saída 1, salvo indicação.

| # | Situação | Código | Gravidade | Saída |
|---|---|---|---|---|
| 1 | container sem `model.architecture`, modo `optional` | `v3.binding.undeclared` | achado (fixo) | 0 |
| 2 | container sem `model.architecture`, modo `required` | `v3.binding.required` | violação | 1 |
| 3 | `model.architecture` malformado (§3.2) | `v3.binding.declaration` | violação | 1 |
| 4 | `manifest_bytes` ≠ tamanho real do documento | `v3.binding.manifest_bytes` | violação | 1 |
| 5 | `manifest_sha256` ≠ SHA-256 do arquivo do documento | `v3.binding.manifest_sha256` | violação | 1 |
| 6 | `fingerprint` da declaração ≠ do documento | `v3.binding.fingerprint` | violação | 1 |
| 7 | `schema_version` ≠ 3 | `v3.binding.schema_version` | violação | 1 |
| 8 | duas entradas de `user.source_tensors` com o mesmo `name` | `v3.binding.metadata_duplicate` | violação | 1 |
| 9 | entrada de `user.source_tensors` para nome que não está em `tensor_names` | `v3.binding.metadata_orphan` | violação | 1 |
| 10 | `class` do container fora do vocabulário, ou `unknown` | `v3.binding.declaration` | violação | 1 |
| 11 | `class` do container incompatível com o rank | `v3.binding.class_rank` | violação | 1 |
| 12 | `class` do container ≠ `class` do documento | `v3.binding.class_conflict` | violação | 1 |
| 13 | `tensor_role` do container ≠ do documento, ambos explícitos e nenhum `unknown` | `v3.binding.role_conflict` | violação | 1 |
| 14 | `source_sha256` presente em tensor `preserve_raw` (proibido por §5.3) | `v3.binding.declaration` | violação | 1 |
| 15 | tensor com codec ≠ `RAW` | `v3.source.codec_unsupported` | violação | 1 |
| 16 | classe não-matricial com `quantize_vq` | `v3.source.disposition_incompatible` | violação | 1 |
| 17 | `quantize_vq` sem `source_sha256`, documento declara digest | `v3.source.sha256_unverifiable` | achado (fixo) | 0 |
| 18 | digest divergente, recomputado ou declarado | `v3.source.sha256_mismatch` | violação | 1 |
| 19 | tensor descrito ausente do container | `v3.source.missing` | violação | 1 |
| 20 | tensor do container não descrito | `v3.source.omitted` | violação/achado (`rules`) | 1/0 |
| 21 | nome de `absent` presente no container | `v3.source.absent_present` | violação | 1 |
| 22 | membros de `shared_group` com digests diferentes | `v3.source.shared_group_unequal` | violação | 1 |
| 23 | config não atado, payloads de origem iguais | `v3.source.tied_payload_equal` | violação | 1 |
| 24 | predicado de conteúdo violado | `v3.content.predicate` | violação | 1 |
| 25 | `--config` não fornecido | `v3.source.config_file_unverified` | achado (fixo) | 0 |

As linhas 18–25 reutilizam códigos já congelados pela P0-4L; **nenhum deles muda de significado**. As linhas 1–17 são as novas.

Uma assimetria da tabela é deliberada e vale explicitar: a **presença** de `source_sha256` em tensor cru é violação (linha 14), mas a **ausência** em tensor quantizado é achado (linha 17). A regra de §5.3 obriga o escritor a gravar o campo nos tensores quantizados; ela não autoriza o verificador a recusar um container que não o grave, porque um container assim é indistinguível de um artefato anterior a B1, e recusá-lo invalidaria todos os containers existentes. A obrigação do escritor é verificada pelos critérios de aceitação de B1 (§12.3, item 8), onde a contagem `declarada=26` falha se o produtor esquecer o campo — o verificador não é o lugar de testar o produtor.

### 8.2 Ausência

A ausência tem três formas, e nenhuma delas é violação:

| Ausência | Tratamento |
|---|---|
| o container não declara manifesto | achado `v3.binding.undeclared` (ou violação em modo `required`) — §8.1 linha 1–2 |
| o container não declara classe | `class_assurance` = `manifest_declared` (ou `none`) — §4.2 |
| o container não declara `source_sha256` de tensor quantizado | achado `v3.source.sha256_unverifiable`, e `identity_assurance = unavailable` — §5.4 |

A assimetria é deliberada: ausência é uma **lacuna de informação**, e o relatório a nomeia; discordância é um **fato sobre os bytes**, e o relatório a recusa.

### 8.3 Duplicidade

Duplicidade de **nome de tensor** é impossível de observar: o leitor v0.1 rejeita `tensor_names` duplicado antes de a verificação começar (`metadata.rs`, "duplicate tensor name"), e o arquivo não abre — o resultado é saída 2 por artefato ilegível, não um código de v3.

Duplicidade de **entrada de metadata** é possível (o objeto é livre) e é `v3.binding.metadata_duplicate`. O verificador MUST NOT escolher uma das duas entradas: escolher por ordem de array, por posição ou por qualquer outro critério faria o resultado depender de um detalhe de serialização do produtor, e duas entradas com o mesmo nome podem declarar classes diferentes. Havendo duplicidade, a execução para no plano `binding`.

Duplicidade de **conteúdo** (dois payloads iguais) **não é erro** e **não é deduplicada** (D19). As 6 máscaras idênticas do Pythia são conformes e ocupam 6 × 4 MiB **[F]**.

### 8.4 Associação inválida

Quatro formas. A primeira é de `schema` e sai com 2; as outras três são violações de `binding` e saem com 1:

1. o documento não é v3 → `v3.schema.version`, saída 2 (não se chega ao `binding`);
2. o digest não corresponde → `v3.binding.manifest_sha256`;
3. o fingerprint não corresponde → `v3.binding.fingerprint`;
4. a declaração existe mas está malformada → `v3.binding.declaration`.

Não existe quinta forma: "container plausível" não é um estado, porque plausibilidade não é verificável e a P0-4L §10.5 já proíbe julgá-la.

---

## 9. Modelo de validação no modo container

### 9.1 O plano `binding`

O modo container insere **um** plano, identificado pelo prefixo `v3.binding.`, entre `schema` e `profile`:

| Ordem | Plano | Pergunta | Fontes |
|---:|---|---|---|
| 1 | `schema` | o documento é bem formado? | documento |
| **1.5** | **`binding`** | **este documento descreve este container?** | declaração ↔ documento |
| 2 | `profile` | o documento corresponde ao perfil? | documento ↔ perfil(+config) |
| 3 | `source` | o documento corresponde aos bytes? | documento ↔ container |
| 4 | `content` | os bytes correspondem ao perfil? | container ↔ perfil |

A numeração de P0-4L §9.1 permanece válida para o modo Safetensors; `binding` não recebe número, e é sempre citado pelo prefixo. O modo Safetensors não muda em nada: **as 74 linhas douradas do P0-4O MUST continuar idênticas** (§14.3).

### 9.2 Falha por plano

| Plano | Comportamento |
|---|---|
| `schema` | primeira falha; saída 2; sem relatório de verificação |
| `binding` | **todas** as ocorrências acumuladas; **se houver ao menos uma violação, a execução para aqui**, saída 1 |
| `profile` | primeira falha (`not_registered` → 2; demais → 1) |
| `source`, `content` | todas as ocorrências acumuladas |

Parar depois do `binding` é o que evita o ruído de 94 linhas de `v3.source.missing` quando o documento simplesmente não é o daquele container. Um achado no `binding` **não** para a execução: `undeclared` segue para os planos seguintes.

### 9.3 Ordem determinística

Vale P0-4L §9.3, com `binding` inserido no lugar da tabela acima. Um detalhe novo e normativo: no plano `binding`, as linhas são ordenadas por `(código, bytes do nome do tensor)` — o nome é vazio nas linhas que falam do par inteiro (`manifest_bytes`, `manifest_sha256`, `fingerprint`, `schema_version`, `undeclared`, `required`), que por isso vêm antes das linhas por tensor com o mesmo código.

### 9.4 Relatório

O relatório mantém o formato de P0-4L §11 (`violacao`/`achado` + `resumo:`) e acrescenta, **apenas no modo container**, duas linhas de resumo, nesta ordem, depois do `resumo:`:

```
vinculo: modo=<optional|required> declarado=<sim|nao> fingerprint=<token> manifesto=<sha256|->
identidade: recomputada=<N> declarada=<M> indisponivel=<K> classes: confirmadas=<A> so_container=<B> so_manifesto=<C> ausentes=<D>
```

Regras: contagens decimais sem separadores; `-` quando não há valor; o modo MUST ser o da invocação; `declarado=nao` implica `manifesto=-` e `fingerprint=-`; `A+B+C+D` MUST ser igual ao número de tensores comparados (união de `tensors[]` do documento e dos tensores do container, contados uma vez); as quatro contagens de classe correspondem, uma a uma, aos quatro estados de §4.2. As duas linhas existem para que as distinções de §4.2 e §5.4 sejam visíveis **agregadas**, e não só linha a linha.

### 9.5 Gravidade e saída

| Situação | Saída |
|---|---|
| nenhuma violação (achados permitidos) | 0 |
| ≥1 violação em `binding`, `profile`, `source` ou `content` | 1 |
| `schema` falhou, `not_registered`, artefato ilegível, ou documento ausente | 2 |

`v3.binding.*` **nunca** produz 2: uma associação que não confere é uma recusa, não uma impossibilidade de verificar. As duas exceções reais — documento ilegível e documento acima de 64 MiB — são de `schema` e já são 2.

---

## 10. Catálogo fechado de códigos novos

Quinze códigos, e nenhum outro. Os 56 de P0-4L §10 permanecem congelados, com os mesmos significados, e um verificador em modo Safetensors MUST NOT emitir nenhum dos quinze.

### 10.1 `v3.binding.*` — doze

| Código | Gravidade | Condição | Saída |
|---|---|---|---|
| `v3.binding.undeclared` | achado (fixo) | container sem declaração, modo `optional` | 0 |
| `v3.binding.required` | violação | container sem declaração, modo `required` | 1 |
| `v3.binding.declaration` | violação | declaração malformada, `class` inválida, ou `source_sha256` em posição proibida | 1 |
| `v3.binding.manifest_bytes` | violação | `manifest_bytes` diverge do tamanho real | 1 |
| `v3.binding.manifest_sha256` | violação | `manifest_sha256` diverge do digest real | 1 |
| `v3.binding.fingerprint` | violação | `fingerprint` diverge do documento | 1 |
| `v3.binding.schema_version` | violação | `schema_version` ≠ 3 | 1 |
| `v3.binding.metadata_duplicate` | violação | duas entradas de provenance com o mesmo nome | 1 |
| `v3.binding.metadata_orphan` | violação | entrada de provenance para nome inexistente | 1 |
| `v3.binding.class_rank` | violação | classe incompatível com o rank | 1 |
| `v3.binding.class_conflict` | violação | classes declaradas divergentes | 1 |
| `v3.binding.role_conflict` | violação | papéis declarados divergentes, ambos explícitos | 1 |

(São **doze** códigos em doze linhas. `v3.binding.declaration` é **um** código com quatro gatilhos — declaração malformada, `class` fora do vocabulário, `class: unknown`, e `source_sha256` em posição proibida —, e o detalhe MUST nomear qual dos quatro, porque um diagnóstico que não distingue os gatilhos obriga o operador a adivinhar.)

### 10.2 `v3.source.*` — três

| Código | Gravidade | Condição | Saída |
|---|---|---|---|
| `v3.source.codec_unsupported` | violação | tensor com codec ≠ `RAW` | 1 |
| `v3.source.disposition_incompatible` | violação | classe não-matricial com `quantize_vq` | 1 |
| `v3.source.sha256_unverifiable` | achado (fixo) | `quantize_vq` sem `source_sha256`, documento declara digest | 0 |

(São **três** códigos novos. A quarta condição deste plano — digest divergente — reutiliza `v3.source.sha256_mismatch`, já congelado pela P0-4L, e por isso não aparece como código novo: dois nomes para a mesma discordância seriam duas fontes de verdade.)

### 10.3 Contagem e completude

Catálogo total em modo container: **56 + 12 + 3 = 71** códigos, congelados. Regra de completude, mecânica como em P0-4L §14: cada um dos 15 novos MUST ter ao menos um caso que o produza, e cada um dos 56 antigos MUST continuar produzindo os mesmos códigos nos mesmos casos (é o que os 74 dourados do P0-4O garantem para os planos 1–4, que são independentes do tipo de fonte).

---

## 11. Compatibilidade com containers v0.1 existentes

### 11.1 O que muda para um container já existente

**Nada.** Nenhum container v0.1 em disco ganha, perde ou altera um byte: a declaração só é escrita quando o import recebe um documento v3 (D25), e nenhum import v3 existe ainda. As três leituras novas são todas tolerantes:

| Campo novo | Container antigo | Efeito |
|---|---|---|
| `model.architecture` | ausente | achado `undeclared` (ou violação em modo `required`); nada mais |
| `user.source_tensors[].class` | ausente | `class_assurance = manifest_declared` ou `none` |
| `user.source_tensors[].source_sha256` | ausente | `identity_assurance = unavailable` em tensores VQ, achado; `recomputed` em raw, sem necessidade do campo |

### 11.2 O que **não** pode mudar

| Item | Critério |
|---|---|
| Formato físico v0.1 | `crates/hpsi-format` sem diff de bytes de formato; `docs/format-v0.1.md` intocado |
| Container do SmolLM2 | **byte a byte idêntico**: o caminho v1/v2 não grava nada de novo (D25), e o golden de importação continua com o mesmo SHA-256 |
| Garantias douradas v1/v2 | 211 expectativas do SmolLM2, 15 seeds, 18 casos de regras — inalterados |
| 74 linhas douradas do v3 em modo Safetensors | inalteradas; o modo container é aditivo |
| Leitor v0.1 | continua aceitando qualquer container que aceitava; nenhuma regra nova de rejeição no leitor |

### 11.3 Tolerância legada, explicitada

Três comportamentos antigos que este contrato **mantém** e que um implementador poderia ser tentado a "corrigir":

1. `weight_orientation` presente em tensor de rank ≠ 2: tolerado e ignorado (§7.2);
2. ausência de `class` em todos os tensores: normal, não é erro;
3. `user.source_tensors` com campos extras desconhecidos: ignorados, como sempre foram (o objeto é livre).

### 11.4 Um container novo contra um leitor antigo

`model.architecture` dentro de `model` é invisível para o leitor v0.1, que só valida `model` como objeto. `class` e `source_sha256` dentro de `user.source_tensors[i]` idem. Portanto um container produzido por B1 MUST ser legível por qualquer leitor v0.1 — e isso MUST ser testado (§14.4, QR1).

---

## 12. B1 — verificação, especificação de implementação

### 12.1 Escopo de B1

B1 entrega **verificação**. Não entrega carga, não entrega kernel, não entrega inferência.

| # | Entrega | Arquivo/camada |
|---|---|---|
| B1.1 | abstração de fonte no verificador v3: trait ou enum com duas implementações (Safetensors, container) | `crates/hpsi-ops/src/orientation/manifest_v3/planes.rs` |
| B1.2 | leitura da declaração e da provenance do container, com as validações de §3, §4, §5.3 | idem |
| B1.3 | plano `binding` com os doze códigos de §10.1 | idem + `mod.rs` |
| B1.4 | regras de identidade e rótulos de §5.4 | idem |
| B1.5 | rank 0 no planejador e no escritor (§6.1, §6.2), `shape=[]` no `inspect` (§6.3) | `model_import.rs`, `model_import_writer.rs`, `hpsi-format/src/writer.rs`, `apps/hpsi-cli/src/main.rs` |
| B1.6 | `weight_orientation` só em rank 2 matricial (§7.1) | `model_import_writer.rs` |
| B1.7 | import grava `model.architecture`, `class`, `source_sha256` (VQ) quando recebe documento v3 (D25) | `model_import_writer.rs` |
| B1.8 | CLI `manifest-verify --container` com `--binding` e `--config` (§13) | `apps/hpsi-cli` |
| B1.9 | espelho Python das regras acima e paridade linha a linha | `tools/manifest_v3.py` |
| B1.10 | suíte de casos de container (§14) e dourados | `tests/fixtures/manifest_v3/container/` |

### 12.2 Fora de escopo de B1

Deduplicação (D19), kernel de embedding, consumo de máscara, avaliação de RoPE, qualquer forma de carga, qualquer mudança de formato, qualquer mudança em `crates/hpsi-format` além das duas guardas de §6.2, e qualquer alteração em v1/v2.

### 12.3 Critérios objetivos de aceitação de B1

Todos verificáveis por comando, nenhum por inspeção subjetiva:

1. `cargo fmt --all -- --check` = 0; `cargo clippy --workspace --all-targets -- -D warnings` = 0.
2. `cargo test --workspace` verde, com **≥ 40** testes novos contando os de §14.
3. `pytest tests/` verde, incluindo a paridade Rust ↔ Python de **todo** caso de container.
4. Os **74** casos dourados do v3 em modo Safetensors produzem as mesmas linhas de antes: `tools/manifest_v3_suite.py --check` = `casos: 74; falhas: 0`.
5. Um container com os **94** tensores, importado por B1 com o documento real, verifica contra `real-pythia70m/manifest-v3.json` com **0 violações**, `vinculo: declarado=sim` e saída 0. O container de E5 da P0-4P (`2b4e2240…`, 88 tensores de origem, sem escalares) produz **exatamente 6** `v3.source.missing` e saída 1 — a regressão que prova que ausência de tensor continua sendo violação.
6. Um container importado **com** o documento v3, verificado com `--binding required`, produz `vinculo: declarado=sim` e `manifesto=<sha256>` iguais aos do arquivo do documento, saída 0.
7. Trocado o documento por outro de mesmo tamanho, a execução produz `v3.binding.manifest_sha256` e saída 1 (nenhuma outra violação é emitida: a execução para no `binding`).
8. `identidade:` mostra `recomputada=68 declarada=26 indisponivel=0` para o Pythia completo com declarações; `recomputada=68 declarada=0 indisponivel=26` para o mesmo container sem `source_sha256`. A soma `N+M+K` MUST ser 94 nas duas execuções.
9. Nenhuma linha de relatório imprime `assurance=recomputed` para `quantize_vq` nem `assurance=declared` para `preserve_raw` (teste que varre o relatório inteiro).
10. `class_assurance` não aparece em bytes de nenhum container produzido (teste que varre o arquivo).
11. Container do SmolLM2 importado pelo caminho v1/v2: SHA-256 idêntico ao dourado.
12. `hpsi-format` com diff apenas nas guardas de rank 0 (§6.2) — nenhum byte de formato alterado; `docs/format-v0.1.md` sem diff.
13. `cargo deny check` = 0, nenhum crate novo.
14. Fuzz: alvo de container verde por ≥ 60 s, sem pânico, sem código fora do catálogo de 71, relatório determinístico.

---

## 13. Superfície da CLI (B1)

```
hpsi manifest-verify <manifest.json> --source <model.safetensors> [--config <config.json>]
hpsi manifest-verify <manifest.json> --container <model.hpsi> [--config <config.json>] [--binding optional|required]
```

Regras:

* `--source` e `--container` são mutuamente exclusivos e exatamente um é obrigatório; nenhum, ou ambos, é erro de uso (saída 2), sem relatório;
* `--binding` só é aceito com `--container`; com `--source` é erro de uso (uma fonte Safetensors não tem declaração a exigir, e aceitar a flag em silêncio sugeriria que ela fez algo);
* `--binding` ausente equivale a `optional`;
* o modo faz parte da entrada e MUST aparecer na linha `vinculo:` (§9.4);
* os comandos existentes (`inspect`, `verify`, `calibrate`, `safetensors-inspect`, `safetensors-import`) não mudam de comportamento, exceto o `shape=[]` de §6.3 e a gravação de metadata de B1.7 quando um documento v3 é passado ao import;
* `inspect`/`verify` continuam **sem** aceitar documento v3 (é o projeto de uma fase posterior, se houver): a verificação v3 é a superfície `manifest-verify`.

---

## 14. Matriz de testes

### 14.1 Convenção

Casos `Q*` executam nas duas linguagens e comparam a sequência de linhas, como em P0-4L §14.2. Cada caso declara `(documento, container, flags)` e o resultado esperado: código de saída, conjunto de códigos e as duas linhas de resumo.

Base materializada: containers derivados de `tests/fixtures/manifest_v3/corpus/` (os mesmos 4 Safetensors sintéticos: atado, não atado, máscara forjada, `inv_freq` adulterado); três containers novos — um importado com o documento (com classe e `source_sha256`), um sem `source_sha256`, um com `class` e sem declaração, construído à mão; e o container real do Pythia quando o modelo fixado estiver presente. Todo container de fixture que não seja produzido pelo binário MUST ser gerado por script versionado, como os da P0-4N, para que a suíte seja reproduzível.

### 14.2 Positivos

| ID | Cenário | Esperado |
|---|---|---|
| Q1 | container real do Pythia com 94 tensores, importado com o documento v3, verificado com `--binding required` | saída 0; `vinculo: declarado=sim`; `recomputada=68 declarada=26 indisponivel=0`; `classes: confirmadas=94 so_container=0 so_manifesto=0 ausentes=0` |
| Q2 | mesmo container, `--binding optional` | saída 0, linhas idênticas a Q1 |
| Q3 | container legado (sem declaração, sem classe), `--binding optional` | saída 0; achado `v3.binding.undeclared`; `classes: confirmadas=0 so_container=0 so_manifesto=94 ausentes=0`; `recomputada=68 declarada=0 indisponivel=26` |
| Q4 | container legado, `--binding required` | saída 1; `v3.binding.required` e mais nada |
| Q5 | o mesmo container de Q1, conferindo as seis linhas de `masked_bias` (rank 0, `shape: []`) | cada uma com `negative_infinity_scalar` satisfeito e `assurance=recomputed`; nenhuma com `shape_mismatch` |
| Q6 | container com 6 máscaras idênticas, documento com `shared_group` | saída 0; `shared_group` verificado por digest recomputado |
| Q7 | container **declarado** mas com os 26 tensores VQ sem `source_sha256` | saída 0; 26 achados `v3.source.sha256_unverifiable`; `recomputada=68 declarada=0 indisponivel=26`; `classes: confirmadas=94` |
| Q8 | container sintético (fixture construída à mão) com `class` em todos os tensores e **sem** declaração, verificado com o documento | saída 0; achado `undeclared`; `classes: confirmadas=0 so_container=94 so_manifesto=0 ausentes=0` |

### 14.3 Negativos — um por código novo, mais os obrigatórios

| ID | Cenário | Código esperado |
|---|---|---|
| QN1 | `manifest_sha256` alterado | `v3.binding.manifest_sha256` |
| QN2 | `manifest_bytes` alterado | `v3.binding.manifest_bytes` |
| QN3 | `fingerprint` alterado | `v3.binding.fingerprint` |
| QN4 | `schema_version: 2` | `v3.binding.schema_version` |
| QN5 | declaração com chave extra | `v3.binding.declaration` |
| QN6 | declaração com `manifest_sha256` maiúsculo | `v3.binding.declaration` |
| QN7 | `class` fora do vocabulário | `v3.binding.declaration` |
| QN8 | `class: unknown` | `v3.binding.declaration` |
| QN9 | `source_sha256` presente em tensor `preserve_raw` | `v3.binding.declaration` |
| QN10 | `source_sha256` ausente em tensor `quantize_vq`, documento com `require_sha256: true` | nada no `binding`; achado `v3.source.sha256_unverifiable`, saída 0 (§8.1 linha 17: ausência não é violação) |
| QN11 | duas entradas de provenance com o mesmo nome | `v3.binding.metadata_duplicate` |
| QN12 | entrada de provenance para nome inexistente | `v3.binding.metadata_orphan` |
| QN13 | `class: norm` em tensor de rank 2 | `v3.binding.class_rank` |
| QN14 | `class: matrix` em tensor de rank 1 | `v3.binding.class_rank` |
| QN15 | container diz `mask`, documento diz `matrix` | `v3.binding.class_conflict` |
| QN16 | container diz `linear_projection`, documento diz `embedding_table` | `v3.binding.role_conflict` |
| QN17 | tensor com codec 2 | `v3.source.codec_unsupported` |
| QN18 | `class: mask` com `quantize_vq` | `v3.source.disposition_incompatible` |
| QN19 | `class: norm` com `quantize_vq` | `v3.source.disposition_incompatible` |
| QN20 | uma máscara com um byte alterado | `v3.content.predicate` |
| QN21 | `payload_sha256` de máscara divergente do documento | `v3.source.sha256_mismatch` com `assurance=recomputed` |
| QN22 | `source_sha256` declarado divergente do documento | `v3.source.sha256_mismatch` com `assurance=declared` |
| QN23 | tensor descrito ausente do container | `v3.source.missing` |
| QN24 | tensor do container não descrito, `reject` | `v3.source.omitted` |
| QN25 | nome de `absent` presente | `v3.source.absent_present` |
| QN26 | membros de `shared_group` com digests diferentes | `v3.source.shared_group_unequal` |
| QN27 | documento v2 com `--container` | `v3.schema.version`, saída 2 |
| QN28 | documento acima de 64 MiB com `--container` | `v3.schema.limit`, saída 2 |
| QN29 | `--source` e `--container` juntos | erro de uso, saída 2, sem relatório |
| QN30 | `--binding required` com `--source` | erro de uso, saída 2, sem relatório |
| QN31 | container legado com `weight_orientation` em rank 1 | **nada**: tolerado (§11.3) |
| QN32 | container com rank 0 e documento declarando `[1]` | `v3.source.shape_mismatch` |

Cobertura mínima: 15 códigos novos + 10 códigos de `source`/`content` reutilizados + os dois erros de uso = 27 asserções de código distintas. O teste de completude (§10.3) varre o catálogo e falha se algum dos 71 não tiver caso.

### 14.4 Regressivos

| ID | Cenário | Critério |
|---|---|---|
| QR1 | container novo (com `model.architecture`) lido por leitor v0.1 | abre, `inspect` e `verify` exit 0, mesmos números de tensor/bloco |
| QR2 | container SmolLM2 importado pelo caminho v1/v2 | SHA-256 idêntico ao dourado |
| QR3 | 211 expectativas SmolLM2, 15 seeds, 18 regras | idênticos |
| QR4 | 74 casos dourados v3, modo Safetensors | `casos: 74; falhas: 0`, linhas idênticas |
| QR5 | formato físico v0.1 | `git diff --stat` em `crates/hpsi-format` limitado às guardas de §6.2; `docs/format-v0.1.md` sem diff |
| QR6 | dependências | `cargo deny check` = 0, nenhum crate novo |
| QR7 | fuzz | alvos existentes verdes; alvo de container ≥ 60 s sem pânico |

### 14.5 Propriedades que a suíte MUST provar, além dos casos

1. **Nenhuma lavagem.** Em nenhum relatório de nenhum caso aparece `assurance=recomputed` para `quantize_vq` ou `assurance=declared` para `preserve_raw`.
2. **Nenhuma assurance persistida.** Nenhum byte de nenhum container produzido contém `class_assurance` nem `confirmed`.
3. **Determinismo.** Todo caso roda duas vezes; bytes e linhas idênticos.
4. **Parada no binding.** Em todo caso com violação de `binding`, o relatório contém apenas linhas `v3.binding.*`, além do `resumo:` e das duas linhas de resumo de §9.4 — nenhuma linha de `profile`, `source` ou `content`.
5. **Fronteira de modo.** Todo caso roda também em modo Safetensors quando aplicável, e nenhum código `v3.binding.*` é emitido lá.

---

## 15. Critérios objetivos para liberar B1

B1 só começa quando **todos** forem verdadeiros:

1. Este contrato aprovado, com zero questões abertas (§17).
2. D16–D22 fechadas como em §2, com a revisão de D18 explicitamente aceita (é uma reversão da formulação da P0-4P, e precisa de aceite, não de silêncio).
3. D23, D24 e D25 aceitas.
4. Os quinze códigos de §10 congelados: nenhum renomeado nem removido durante a implementação.
5. Os 74 dourados do P0-4O preservados como piso de regressão (QR4), capturados antes da primeira linha de código.
6. Um container real de referência disponível localmente (o de E5 da P0-4P, `2b4e2240…`, ou um novo) com SHA-256 registrado.
7. Decisão registrada sobre **quem** conta como produtor do container de referência (o mesmo binário, para que a declaração seja produzida por B1.7 e não à mão).

---

## 16. B2 — serving, especificação e portões

### 16.1 O que B2 é

B2 é a **carga e o uso** de um container GPT-NeoX com o documento v3 como autoridade arquitetural. B2 não é continuação natural de B1: é um contrato separado, com portões próprios, e **MUST NOT** ser iniciado antes de B1 aceito.

### 16.2 Portões de entrada de B2

Todos obrigatórios:

| # | Portão | Por que |
|---|---|---|
| PB1 | B1 aceito em todos os critérios de §12.3 | sem verificação, servir seria executar bytes não verificados |
| PB2 | kernel de consulta para `embedding_table` | hoje o executor de projeção **recusa** tabelas por contrato, e nenhum kernel de lookup existe **[F]** |
| PB3 | caminho de consumo para `mask` | a máscara é entrada de atenção, não peso; nenhum consumidor existe, e o formato é descritivo |
| PB4 | caminho de consumo para `constant` (`rope_inv_freq`, `negative_infinity_scalar`) | a doutrina de bytes congelados (P0-4L §7.3) proíbe recalcular com `pow`; o runtime MUST decodificar dos bytes armazenados ou comparar |
| PB5 | decisão sobre deduplicação (D19) se houver orçamento de tamanho | 24 MiB de máscara em 70M, ~84,85 % do payload **[F]**; dedup exige contrato novo |
| PB6 | decisão sobre como o carregador recebe o documento | proposta: `(container, documento)` sempre juntos, com verificação obrigatória em modo `required` |

### 16.3 Regras de B2 que já podem ser fixadas agora

1. O carregador MUST recusar-se a operar sem verificação B1 em modo `--binding required` aprovada no mesmo par (container, documento). Servir a partir de um `undeclared` é proibido.
2. O carregador MUST tomar a classe de cada tensor **do documento**, nunca do container. A classe do container serve para conflito (§4.4), não para decisão.
3. O carregador MUST NOT deduplicar payloads implicitamente, em nenhuma circunstância: duas máscaras idênticas são dois tensores, e tratá-las como um é uma transformação não declarada.
4. O carregador MUST NOT reconstruir `source_sha256` de tensor quantizado, nem apresentar peso reconstruído como "o peso de origem"; a reconstrução é uma aproximação com erro mensurável (`docs/benchmark-vq.md`), e o nome do tensor no runtime MUST distinguir o que é reconstruído.
5. O carregador MUST NOT usar `masked_bias` como viés de atenção: é constante `-inf` de máscara, classe `constant`, e a P0-4L §4.1 proíbe tratar buffer como parâmetro.

### 16.4 Critérios de aceitação de B2 (esboço, não exaustivo)

1. Um forward de uma camada do Pythia-70M produz números finitos e determinísticos a partir do container, com a máscara vinda do container e o `inv_freq` decodificado dos bytes.
2. A máscara é aplicada tal como está: um teste com a máscara substituída por zeros muda a saída de forma previsível.
3. Nenhum caminho de B2 aceita um container sem verificação `required` aprovada.
4. Um container com classe conflitante é recusado antes de qualquer alocação de peso.
5. A saída numérica de um tensor `preserve_raw` é bit-idêntica ao valor de origem; a de um tensor VQ é documentada com o erro medido.

B2 não tem data, não tem estimativa comprometida aqui, e não é pré-requisito de nada deste documento.

---

## 17. Questões abertas

**Nenhuma.** Para tornar isso verificável, eis as perguntas que um implementador faria e a resposta normativa:

| Pergunta | Resposta |
|---|---|
| Onde fica o vínculo com o manifesto? | `metadata.model.architecture`, 4 chaves (§3.2, D16) |
| E se o container não declarar nada? | achado `undeclared` em `optional`, violação `required` em modo estrito (§8.1, D23) |
| A declaração prova que o container é o modelo? | não; prova que ele declara ter sido importado daquele documento (§3.3) |
| A assurance de classe é gravada? | nunca; é calculada por execução (§4.3) |
| Container legado sem classe pode chegar a `confirmed`? | não; no máximo `manifest_declared` (§4.2) |
| Container e documento discordam da classe? | violação bloqueante, sem precedência, execução para no `binding` (§4.4) |
| `source_sha256` é gravado para tensor cru? | não; proibido, e a presença é violação (§5.3, D18 revisada) |
| Posso recomputar o digest de origem de um tensor quantizado? | não, nunca; a alegação é comparada e rotulada `declared` (§5.2, §5.4) |
| Como o relatório distingue? | token `assurance=` em toda linha de digest, mais duas linhas de resumo (§5.4, §9.4) |
| Rank 0 funciona? | sim, nas quatro camadas, com `logical_nbytes == itemsize` (§6) |
| E `weight_orientation` em rank 1? | tolerado em legado, ignorado, e proibido em artefato novo (§7) |
| Duas máscaras idênticas são deduplicadas? | não, em nenhuma hipótese (§8.3, D19) |
| Nome duplicado no container? | o leitor recusa o arquivo antes; saída 2 (§8.3) |
| Entrada de provenance duplicada? | `v3.binding.metadata_duplicate`, execução para (§8.3) |
| O container antigo muda? | nenhum byte (§11.1) |
| O dourado do SmolLM2 muda? | não (§11.2) |
| Onde `binding` entra na ordem? | entre `schema` e `profile`, só no modo container (§9.1) |
| Um erro de vínculo pode dar saída 2? | não; vínculo que não confere é recusa (1) (§9.5) |
| B2 pode começar antes de B1? | não (§16.2) |
| Preciso de formato v0.2? | não (§11, D19) |

---

## 18. Estimativas **[H]**

Faixa por componente, não compromisso. Base: as estimativas da P0-4P (B1 12–17 dias), refinadas pelo escopo fechado deste contrato.

| Componente | Dias | O que domina |
|---|---|---|
| B1.1 abstração de fonte (trait/enum + 2 implementações) | 2–3 | manter as 74 linhas douradas idênticas |
| B1.2 leitura da declaração e provenance | 1–2 | validação de forma e de presença condicional |
| B1.3 plano `binding` (12 códigos) | 2–3 | ordem, parada, detalhes |
| B1.4 regras de identidade e rótulos | 1–2 | as cinco regras de rótulo de §5.4 |
| B1.5 rank 0 (planejador, escritor, `inspect`) | 1–2 | duas guardas + `shape=[]` |
| B1.6/B1.7 metadata do import | 2–3 | escrever só com v3 (D25), sem mexer no caminho v1/v2 |
| B1.8 CLI | 1 | dois modos, dois erros de uso |
| B1.9 espelho Python + paridade | 2–3 | mesma sequência de linhas |
| B1.10 suíte (47 casos: 8 positivos, 32 negativos, 7 regressivos; 15 códigos novos) | 3–5 | **dominante** |
| Documentação e dourados | 1–2 | captura e revisão |
| **Total B1** | **16–26** | ~60 % é teste e paridade |

B2: **não estimado** por decisão. As três peças que faltam (lookup, máscara, RoPE) não têm projeto, e estimar um projeto inexistente é o tipo de número que a P0-4I ensinou a não produzir.

---

## 19. Git **[F]**

| Item | Estado |
|---|---|
| Código de produto alterado | nenhum |
| Arquivos preparados | apenas `docs/audits/2026-11-16-hpsi-p04q-container-integration-contract.md` |
| Evidência | `.tmp-phase4/phaseV3Q/`, não rastreada |
| Não rastreados | 51 preservados, nenhum tocado |
| `git add -A` | não usado |
| Operações destrutivas | nenhuma |
| Push / merge / tag / release / deploy | nenhum |

---

## 20. Conclusão

Este contrato fecha D16–D22 e acrescenta D23–D25, com quinze códigos novos, dois modos explícitos e uma regra que resolve quase tudo sozinha: **ausência é achado, discordância é violação, e nada que o container diz sobre si vira fato por estar escrito nele.**

O que ele preserva é o que a P0-4P mediu: nenhum byte do formato v0.1 muda, nenhum container existente muda, o dourado do SmolLM2 continua byte a byte, e os 74 casos dourados do v3 em modo Safetensors continuam idênticos. O que ele acrescenta cabe num objeto de metadata de conteúdo livre, em dois campos por tensor de provenance, e num plano que só existe quando a fonte é um container.

O que ele **não** faz: declarar GPT-NeoX SUPPORTED. B1 entrega verificação de container; B2, que seria o uso, tem seis portões e três peças de runtime que não existem. O critério 2 do §13 da P0-4K — "container real + manifesto real: verify exit 0, 0 violações, 0 achados" — passa a ser alcançável com B1, mas a declaração de suporte continua exigindo o critério 9 (tamanhos validados) e o uso real que B2 daria. Enquanto isso, o veredito é UNSUPPORTED, e agora com um caminho fechado para mudá-lo.
