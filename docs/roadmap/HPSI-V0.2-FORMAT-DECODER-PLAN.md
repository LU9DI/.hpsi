# HPSI Toolkit v0.2 — plano de formato e decoders

**Data:** 2026-11-10 (America/Sao_Paulo, UTC−03)
**Repositório:** `C:\Users\lucas\HPSI`
**Baseline:** `feat/hpsi-core-container` em `80913dd72ce3f1681804266edc3cae073426f6ab`
**Branch de planejamento:** `feat/hpsi-v0.2-planning`
**Natureza:** planejamento. **Nenhum decoder foi implementado** nesta missão. `RAW` (codec 1) permanece a referência de compatibilidade e o único caminho de decodificação existente.

**Legenda:** **[F]** fato verificado · **[H]** hipótese · **[D]** decisão pendente · **[R]** recomendação.

---

## 1. Fatos do container que condicionam qualquer decoder

Estes fatos foram verificados no código e são o alicerce do plano:

1. **[F] O container é agnóstico de codec.** `validate_directories` só exige `payload_length == logical_length` quando o codec efetivo é `1` (`crates/hpsi-format/src/reader.rs:509`). Um bloco com codec 2–6 e `payload_length != logical_length` é estruturalmente aceito hoje.
2. **[F] `logical_length` é o tamanho decodificado.** A soma dos `logical_length` dos blocos deve igualar `tensor.logical_nbytes` (`reader.rs:520-524`). Portanto o tamanho de saída de cada bloco é conhecido **antes** de decodificar.
3. **[F] Blocos são unidades independentes e contíguas.** Offsets lógicos contíguos, payloads contíguos e sem sobreposição (`reader.rs:409-530`, `:532-558`).
4. **[F] Limites atuais.** `max_payload_bytes_per_block` = 64 MiB, `max_tensor_logical_bytes` = 1 TiB, `max_file_size` = 1 TiB (`crates/hpsi-format/src/limits.rs:22-35`). Não existe limite de saída decodificada por bloco.
5. **[F] Não há descompressão na v0.1.** Nenhum caminho chama biblioteca de compressão; `ZSTD_FRAME` e os codecs 3–6 são apenas identificadores (`docs/format-v0.1.md` §7).
6. **[F] O container não transporta configuração por bloco.** O `BlockDescriptor` tem 64 bytes fixos e não existe campo de parâmetros de codec. Qualquer parâmetro precisa estar **dentro do payload** ou ser fixado pela especificação do codec.
7. **[F] Existem referências auxiliares entre blocos**, validadas contra ciclos (`reader.rs:611-780`). Nenhum codec 3–6 tem semântica definida para essas referências.
8. **[F] A representação VQ existente não é codec 3.** Ela é armazenada como **dois tensores RAW**: um codebook rank-3 F32 e um índice rank-1 `Opaque`, com `GROUP_SIZE = 8`, `CODEBOOK_SIZE = 16`, 1–4 codebooks aditivos e seletores empacotados em nibbles (`crates/hpsi-ops/src/vq.rs:87-102`, `ProjectionExecutor`).
9. **[F] Leitura é em fluxo por bloco.** `read_block` devolve os bytes exatos do bloco; `verify_all` usa buffers de 64 KiB (`reader.rs:205-264`).

**Consequência central [R]:** habilitar decoders para os identificadores já reservados **não exige mudar a versão do container**. O container continua 0.1 e a v0.1 continua capaz de inspecionar e verificar um artefato v0.2 — ela apenas não o decodifica. O que muda é a **especificação do payload de cada codec**, não o enquadramento.

---

## 2. Estrutura comum de decoder proposta

```text
decode_block(block_bytes, expected_logical_len, limits) -> Result<DecodedChunk>
```

Invariantes obrigatórias para todos os codecs:

1. Saída exata de `expected_logical_len` bytes; nunca mais, nunca menos.
2. Alocação de saída reservada antes da decodificação com `try_reserve_exact` a partir de um valor **já limitado**, nunca de um campo do payload.
3. Um bloco é decodificado isoladamente; nenhum estado atravessa blocos.
4. Nenhuma leitura fora do buffer do bloco.
5. Bytes residuais no fim do bloco são erro (sem tolerância a "trailing data").
6. Profundidade de representação limitada (um bloco de representação não pode exigir decodificar outro bloco recursivamente além de um teto fixo).
7. Erro tipado por classe: `UnsupportedCodec`, `InvalidPayload`, `OutputLimitExceeded`, `LengthMismatch`, `DependencyUnavailable`.
8. Nenhum codec é carregado como código executável do artefato.

**[D]** Definir se `HpsiDecoder` será um trait público em `hpsi-format` ou uma função em `hpsi-ops`. Recomendação: decodificador em `hpsi-ops` (dependências de terceiros ficam fora do crate de formato, que hoje só depende de `serde_json`), com um trait de despacho no formato.

**[D]** Definir o teto de saída decodificada por bloco. Recomendação: novo `max_decoded_bytes_per_block` (por exemplo 256 MiB), independente de `max_payload_bytes_per_block`, aplicado **antes** de alocar.

---

## 3. Codec 2 — `ZSTD_FRAME`

### 3.1 Especificação disponível

**[F]** `docs/format-v0.1.md` §7 define apenas: "um frame Zstandard independentemente decodificável por bloco; o decodificador deve impor limites de saída; a saída descomprimida deve igualar `logical_length`". Não há formato de payload adicional: o payload **é** o frame.

### 3.2 Campos e invariantes

| Campo | Origem | Invariante |
|---|---|---|
| frame bytes | `payload[0..payload_length]` | frame único, válido, sem bytes após o fim do frame |
| `logical_length` | descritor do bloco | saída descomprimida exatamente igual |
| frame content size | cabeçalho Zstandard (se presente) | se declarado, deve coincidir com `logical_length` |
| janela (`window_size`) | cabeçalho Zstandard | limitada por um teto do decodificador |

### 3.3 Dependências

- **[F]** Nenhuma dependência de compressão existe hoje; `crates/hpsi-format` depende só de `serde_json` e `crates/hpsi-ops` de `serde`/`serde_json`.
- **[D]** Escolha entre:
  - `zstd` (bindings para libzstd, licença MIT/Apache-2.0; adiciona `zstd-sys` com código C e `cc` no build);
  - `ruzstd` (puro Rust, MIT; sem toolchain C).
- **[R]** Avaliar as duas com os mesmos critérios de licença, `cargo deny`, matriz de build e desempenho medido. Nenhuma superioridade deve ser afirmada sem medição. A escolha pura em Rust reduz risco de build; a escolha com libzstd tende a maior compatibilidade de frames — ambas são hipóteses até a medição.

### 3.4 Estratégia de parsing

1. Verificar que `payload_length` está dentro do limite do bloco.
2. Ler o cabeçalho do frame apenas o necessário para obter `window_size` e `content_size` declarado.
3. Recusar `content_size` declarado diferente de `logical_length`.
4. Reservar exatamente `logical_length` bytes.
5. Descomprimir em fluxo para o buffer reservado, abortando se qualquer escrita exceder o restante.
6. Exigir que o frame termine exatamente no fim do payload.

### 3.5 Estratégia de validação

- Nível de frame: magic, versão, checksum opcional do próprio Zstandard.
- Nível de container: `logical_length` já validado pela cobertura total do tensor.
- Pós-condição: bytes produzidos == `logical_length`; nenhum byte de payload não consumido.
- Se o frame contiver checksum, o decodificador deve verificá-lo; se não contiver, a integridade continua sendo a do CRC32C do bloco.

### 3.6 Limites de segurança

| Limite | Valor proposto | Motivo |
|---|---|---|
| `max_decoded_bytes_per_block` | 256 MiB (proposta) | impede 64 MiB → 1 TiB |
| `window_size` máximo | 8 MiB (proposta) | evita alocação de janela desproporcional |
| profundidade/estrutura do frame | delegada à biblioteca | bibliotecas maduras já impõem limites |
| saída cumulativa da decodificação de um tensor | `max_tensor_logical_bytes` | mantém o orçamento global |

**[H]** Sem teto de saída por bloco, um payload de 64 MiB pode expandir-se até o limite lógico do tensor (1 TiB por padrão). Esse é o principal risco de bomba de descompressão da v0.2 e deve ser fechado antes de habilitar o codec.

### 3.7 Comportamento com dados inválidos

- Frame truncado, magic inválido, dicionário ausente ou parâmetro não suportado → `InvalidPayload` (nunca pânico).
- Saída maior que `logical_length` → `OutputLimitExceeded`, aborta imediatamente.
- Saída menor que `logical_length` ao fim do frame → `LengthMismatch`.
- Bytes após o fim do frame → `InvalidPayload`.
- Codec não habilitado na build → `UnsupportedCodec` (comportamento atual preservado).

### 3.8 Testes necessários

1. Frame válido de bloco vazio (`logical_length = 0` é impossível na v0.1 — bloco exige comprimento não nulo; verificar a regra antes de aceitar).
2. Frame válido com `content_size` correto, ausente e divergente.
3. Frame truncado em cada ponto do cabeçalho.
4. Frame com janela acima do teto.
5. Frame que expande para `logical_length + 1` (deve abortar antes de escrever além).
6. Payload com dois frames concatenados (deve falhar).
7. Payload com bytes após o frame.
8. Round-trip: escrever com RAW, comprimir externamente, substituir o payload e verificar `logical` idêntico.
9. Teste de propriedade: para qualquer entrada, saída tem exatamente `logical_length` ou erro.
10. Caso de regressão com corpus de fuzz dedicado.

### 3.9 Compatibilidade com a v0.1

- **[F]** A v0.1 já aceita um artefato com codec 2 estruturalmente, mas não o decodifica.
- **[R]** Manter `metadata_version = 1` e versão de container 0.1; apenas habilitar decodificação na v0.2. A v0.1 continua podendo inspecionar e verificar o arquivo.
- **[D]** Decidir se `verify` passa a decodificar por padrão. Recomendação: **não**; oferecer comando explícito (`decode-check`), porque decodificar altera o custo de verificação e a superfície de ataque.

### 3.10 Complexidade estimada

- Adaptador de decoder + limites: **4–6 dias-engenheiro** (estimativa, não medição).
- Testes e corpus: **3–4 dias**.
- Integração de CLI e documentação: **2–3 dias**.
- Total indicativo: **9–13 dias** para um codec, incluindo revisão de dependência.

---

## 4. Codec 3 — `HPSI_CODEBOOK_V1`

### 4.1 Especificação disponível

**[F]** Nenhuma. O identificador existe e o nome sugere representação por codebook; a v0.1 só reserva o ID. A representação VQ **real e implementada** hoje é outra: dois tensores RAW (fato 8 da §1).

### 4.2 Campos e invariantes (a especificar)

Se o codec 3 for definido como payload autocontido, ele precisará declarar, no mínimo:

| Campo | Tipo | Invariante |
|---|---|---|
| versão do payload | u16 | deve ser 1 |
| `group_size` | u16 | divisor de `cols`; valor fixo da spec |
| `codebook_count` | u8 | 1–4 |
| `codebook_size` | u16 | 16 na versão 1 |
| dimensões lógicas | u32 × 2 | devem coincidir com o shape do tensor |
| codebook | f32 × count × size × group | finito |
| seletores | nibbles empacotados | nibble não usado = 0 |

### 4.3 Dependências

- Apenas aritmética e leitura de bytes; nenhuma dependência externa.
- Reaproveitamento do código de `ProjectionExecutor` como referência, **sem** alterá-lo na v0.1.

### 4.4 Estratégia de parsing

1. Ler cabeçalho do payload com limites mínimos de tamanho.
2. Validar `group_size`, `codebook_count`, `codebook_size` contra a especificação (não aceitar valores arbitrários).
3. Calcular número de seletores com aritmética checada: `linhas × (colunas/group_size) × codebook_count`.
4. Calcular bytes de codebook e bytes de índices com verificação de overflow.
5. Exigir que a soma dos tamanhos seja exatamente `payload_length`.

### 4.5 Estratégia de validação

- Dimensões do payload iguais ao shape do tensor (e ao `logical_length` esperado).
- Codebook finito, sem `NaN`/`Inf`.
- Nibble não utilizado do último byte zero.
- Índices dentro de `0..codebook_size` **por construção** (nibble de 4 bits endereça 0–15).
- Nenhum byte sobrando.

### 4.6 Limites de segurança

| Limite | Proposta |
|---|---|
| `codebook_count` | 1–4 |
| `group_size` | 8 |
| `codebook_size` | 16 |
| saída decodificada | `logical_length`, com teto por bloco |
| linhas × grupos | produto com overflow checado |

### 4.7 Comportamento com dados inválidos

`InvalidPayload` para cabeçalho inconsistente, `LengthMismatch` para tamanho divergente, `OutputLimitExceeded` quando a expansão excede o teto, `UnsupportedCodec` quando a versão do payload não é suportada.

### 4.8 Testes necessários

1. Payload de 1×8 com um codebook.
2. Payload multi-linha com 1–4 codebooks.
3. Divisão exata e inexata de colunas por `group_size` (a inexata deve falhar).
4. Codebook com `NaN`, com `Inf`, com tamanho errado.
5. Nibble residual diferente de zero.
6. Bytes extras no payload.
7. Paridade bit a bit entre o decoder novo e o caminho `ProjectionExecutor` sobre a representação RAW de dois tensores.
8. Teste de propriedade de erro (nunca pânico).

### 4.9 Compatibilidade com a v0.1

**[R]** A decisão mais importante deste documento: **não promover a representação de dois tensores RAW a codec 3 na v0.2**. Em vez disso:

- **Opção A (recomendada):** documentar normativamente, na spec v0.2, o "par de tensores VQ" que já existe (codebook rank-3 + índices rank-1), mantendo-o como RAW. Codec 3 permanece reservado.
- **Opção B:** definir codec 3 como payload autocontido e decodificador; útil para artefatos de tensor único, mas cria duas representações concorrentes e um caminho de migração.

A opção A não quebra nada, não exige migração e preserva a compatibilidade. A opção B deve ser considerada apenas depois da validação com modelos reais (documento de validação) e com critérios de tamanho/desempenho medidos.

### 4.10 Complexidade estimada

- Especificação do payload: **3–5 dias**.
- Decoder + validação: **8–12 dias**.
- Testes de paridade e corpus: **4–6 dias**.
- Total: **15–23 dias**, excluindo a decisão de migração.

---

## 5. Codec 4 — `HPSI_LOW_RANK_V1`

### 5.1 Especificação disponível

**[F]** Nenhuma. Identificador reservado. Não há fatoração implementada no repositório.

### 5.2 Campos e invariantes (a especificar)

Fatores `A` (linhas × rank) e `B` (rank × colunas), rank declarado, dtype dos fatores, ordem de multiplicação, e se há termo de bias.

### 5.3 Dependências

Nenhuma além de aritmética; a reconstrução é multiplicação de matrizes. Nenhum kernel otimizado deve ser exigido na especificação — apenas o resultado numérico.

### 5.4 Estratégia de parsing

1. Cabeçalho fixo com rank e dtype.
2. Validar `rank ≤ min(linhas, colunas)` e um teto de rank.
3. Calcular bytes de `A` e `B` com overflow checado.
4. Reconstruir linha a linha em buffer reutilizável.

### 5.5 Estratégia de validação

- Finitude dos fatores.
- `rank` dentro do teto.
- Soma dos tamanhos igual a `payload_length`.
- Resultado reconstruído com o tamanho exato.

### 5.6 Limites de segurança

- `rank` máximo (proposta: 256).
- Teto de saída por bloco.
- Complexidade de reconstrução `O(linhas × colunas × rank)` precisa de orçamento: um bloco máximo com rank 256 pode ser muito caro.

**[H]** O custo de CPU pode ser o risco dominante neste codec, não a memória. Nenhum número é afirmado sem medição.

### 5.7 Comportamento com dados inválidos

Igual ao padrão da §2; adicionalmente, rank 0 ou acima do teto é `InvalidPayload`.

### 5.8 Testes necessários

1. Rank 1, 2 e no teto.
2. Rank acima do teto.
3. Dimensões incompatíveis entre `A`, `B` e shape.
4. Fatores não finitos.
5. Reconstrução comparada a uma referência densa (tolerância definida pela precisão dos fatores).
6. Teste de custo: entrada no limite superior termina dentro do orçamento.

### 5.9 Compatibilidade com a v0.1

Mesmo enquadramento: container 0.1, codec declarado, decodificador novo. Nenhuma migração.

### 5.10 Complexidade estimada

Especificação 3 dias; decoder 6–9 dias; testes 3–4 dias. **12–16 dias**, antes de qualquer otimização.

---

## 6. Codec 5 — `HPSI_LOOKUP_V1`

### 6.1 Especificação disponível

**[F]** Nenhuma. O nome sugere representação assistida por tabela; não há implementação nem documento de desenho no repositório.

### 6.2 Campos e invariantes (a especificar)

Perguntas abertas: a tabela é por tensor ou por bloco? os índices são por linha ou por grupo? existe dicionário compartilhado por referência auxiliar? qual a cardinalidade máxima da tabela?

### 6.3 Dependências

Nenhuma prevista; risco de virar um formato de propósito geral se a tabela puder referenciar outros blocos — o que exigiria limites de profundidade.

### 6.4 Estratégia de parsing

Somente definível depois da §6.2. **[D]** Enquanto não houver caso de uso aprovado, não especificar.

### 6.5 Estratégia de validação

Idem: depende de campos que ainda não existem.

### 6.6 Limites de segurança

Tabela com cardinalidade limitada; índices dentro da tabela; proibição de referência a blocos externos na versão 1.

### 6.7 Comportamento com dados inválidos

Padrão da §2.

### 6.8 Testes necessários

Só podem ser definidos após a especificação. Um teste obrigatório desde já: rejeitar payload não vazio quando o codec não está habilitado.

### 6.9 Compatibilidade com a v0.1

Nenhuma implementação hoje; nenhum risco de quebra. O maior risco é especificar cedo demais e congelar uma decisão ruim.

### 6.10 Complexidade estimada

**[R]** Não estimável com responsabilidade antes de um caso de uso. Tratar como pesquisa, não como entrega da v0.2.

---

## 7. Codec 6 — `HPSI_RESIDUAL_V1`

### 7.1 Especificação disponível

**[F]** Nenhuma. Observação relevante: o encoder VQ atual já produz **codebooks aditivos residuais** (1–4 estágios, cada um treinado sobre o resíduo anterior, com centroide zero reservado — `vq.rs` e `docs/benchmark-vq.md`). Isso é resíduo **dentro** da representação de codebook, não um codec separado.

### 7.2 Campos e invariantes (a especificar)

Se o codec 6 for "base + resíduo esparso", precisará definir: representação da base (qual codec), representação do resíduo, e se o resíduo é esparso (pares índice/valor) ou denso.

### 7.3 Dependências

Pode depender de outro codec como base, o que introduz **profundidade de representação** — hoje o container permite referências auxiliares, mas nenhum codec as usa.

**[D]** Se o codec 6 usar base de outro codec, a profundidade precisa ser limitada a 1 ou 2 na versão 1; caso contrário, o custo de decodificação deixa de ser previsível.

### 7.4 Estratégia de parsing

Definir o cabeçalho do payload, a ordem base→resíduo e a soma dos tamanhos.

### 7.5 Estratégia de validação

Soma dos tamanhos exata; profundidade dentro do teto; finitude dos valores; reconstrução exata de `logical_length`.

### 7.6 Limites de segurança

Profundidade máxima, número máximo de termos residuais, teto de saída por bloco.

### 7.7 Comportamento com dados inválidos

`InvalidPayload` para profundidade acima do teto; `UnsupportedCodec` se a base usar um codec não habilitado — nunca cair para um caminho alternativo silencioso.

### 7.8 Testes necessários

Base sem resíduo; resíduo esparso vazio; resíduo com índices fora de faixa; profundidade acima do teto; custo no limite.

### 7.9 Compatibilidade com a v0.1

Nenhuma implementação hoje. O risco é o mesmo do codec 5: especificação prematura.

### 7.10 Complexidade estimada

Não estimável antes de decisão de desenho. Pesquisa, não entrega de v0.2.

---

## 8. Compatibilidade e evolução do formato (§5 da missão)

### 8.1 O que **não** muda na v0.2

| Elemento | Estado |
|---|---|
| Cabeçalho de 128 B, versão 0.1, flags zero | inalterado |
| Entradas de tensor (128 B), bloco (64 B), integridade (32 B) | inalterado |
| Chaves obrigatórias de metadados e conjunto fechado de chaves de topo | inalterado |
| `metadata_version = 1` | inalterado, a menos que se adicionem chaves |
| Contrato de orientação (`source_shape`, `orientation`, `tensor_role`, `index_axis`) | inalterado |
| Calibração (`hpsi-activation-calibration` v1) | inalterado |
| Semântica do codec 1 (RAW) | inalterado e continua sendo a referência |
| Leitura de codecs desconhecidos como `UnsupportedCodec` | inalterado |

### 8.2 O que muda sem exigir nova versão de container

1. **[F/R]** Habilitar decodificação de codecs já reservados no enquadramento atual (2–6). O leitor v0.1 continua aceitando esses arquivos estruturalmente.
2. **[R]** Documentar normativamente o par de tensores VQ em RAW (codec 3 não é necessário para isso).
3. **[R]** Adicionar comandos de CLI que decodificam sob demanda.

### 8.3 O que **exige** nova versão de formato (0.2)

Qualquer um destes itens muda o contrato de leitura e obriga uma versão explícita, com leitor v0.1 rejeitando o arquivo por versão:

1. Nova chave de topo em metadados (o conjunto é fechado em `format|metadata_version|tensor_names|model|producer|user`).
2. Novo campo no cabeçalho, no descritor de tensor, de bloco ou de integridade.
3. Novo `dtype` ou mudança de semântica de um `dtype` existente.
4. Mudança na regra `codec 1 ⇒ payload == logical` ou na cobertura lógica total.
5. Novo algoritmo de integridade ou hash criptográfico.
6. Novo valor no enum de papel de tensor ou no token de orientação.
7. Rejeição de chaves JSON duplicadas em metadados (F-07 do plano de segurança) — é mudança de aceitação, mesmo sem mudar bytes.
8. Novas chaves em `user.*` com semântica obrigatória para o leitor.

### 8.4 Versão de `metadata_version`

**[F]** Hoje `metadata_version` é exatamente `1` e é verificado. **[D]** Adicionar qualquer chave obrigatória exige incrementar para `2` e manter leitura de `1`. Recomendação: manter `1` na v0.2 e não adicionar chaves obrigatórias.

### 8.5 Metadados

- O vetor `tensor_names` é indexado por `name_ref`; renomear sem reescrever o arquivo não é possível. Deve permanecer assim.
- `user.source_tensors` é proveniência, não configuração de decoder. A v0.2 não deve colocar parâmetros de decodificação ali.
- **[D] `user.tensor_roles` não será implementado nesta missão** e não faz parte da v0.2; o papel singular (`tensor_role`) permanece o contrato.

### 8.6 Orientação, identidade, calibração e layout

| Tema | Regra para a v0.2 |
|---|---|
| Orientação | Nenhum token novo; matriz quadrada continua exigindo confirmação externa (manifesto) |
| Identidade de tensor | Nomes inalterados; aliases continuam fora do container |
| Calibração | Formato v1 inalterado; novas estatísticas exigiriam v2 |
| Layout de blocos | `layout = 0` continua o único aceito |
| Diretórios | Ordenação e numeração estritas preservadas |

### 8.7 Critérios de compatibilidade para aceitar um decoder

1. Um leitor v0.2 lê todo artefato v0.1 sem mudança de comportamento para codec 1.
2. Um leitor v0.1 continua **inspecionando e verificando** artefatos v0.2 que usem apenas codecs reservados.
3. Nenhum artefato v0.2 depende de decodificação implícita em `inspect`/`verify`.
4. Nenhuma migração de artefato existente é necessária.
5. Todo artefato novo tem teste de ida e volta com o leitor da versão anterior.

---

## 9. Ordem recomendada de implementação

1. **`ZSTD_FRAME` (P1):** é o único codec com especificação já escrita; menor ambiguidade; exercita toda a infraestrutura de limites e erro.
2. **Infraestrutura comum:** trait, teto de saída, erros, comando de CLI. Deve vir antes do primeiro decoder, não depois.
3. **`HPSI_CODEBOOK_V1` (P2):** só depois de decidir entre opções A e B e de a validação com modelos reais indicar que a representação de dois tensores é insuficiente.
4. **`HPSI_LOW_RANK_V1` (P2/P3):** depois de haver medição de custo de reconstrução.
5. **`HPSI_LOOKUP_V1`, `HPSI_RESIDUAL_V1`:** pesquisa; sem compromisso na v0.2.

---

## 10. Decisões pendentes

1. **[D] Biblioteca do Zstandard:** bindings C (`zstd`) ou pura Rust (`ruzstd`), com justificativa registrada.
2. **[D] Teto de saída decodificada por bloco** e teto de janela.
3. **[D] `verify` deve decodificar?** Recomendação: não; comando separado.
4. **[D] Opção A ou B para o codec 3** (par RAW documentado vs. payload autocontido).
5. **[D] Profundidade máxima de representação** para codecs que referenciem outros blocos.
6. **[D] Escopo real da v0.2:** implementar apenas `ZSTD_FRAME` ou também `HPSI_CODEBOOK_V1`.
7. **[D] Publicação da spec de payload dos codecs 3–6** como documento normativo separado ou anexo de `docs/format-v0.1.md` (recomendação: novo documento `docs/format-v0.2-codecs.md`, sem alterar o texto da v0.1).
