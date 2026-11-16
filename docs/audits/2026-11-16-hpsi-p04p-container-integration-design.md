# P0-4P — Viabilidade da integração do container GPT-NeoX (auditoria e projeto)

**Data:** 2026-11-16
**Base:** `6df6833cc8a346299af45cfddf193c4bdbec7e4c` (HEAD após o P0-4O)
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Fase:** auditoria e projeto. **Nenhuma linha de código de produto foi alterada.**
**Contrato aplicado:** `docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md`
**Formato aplicado:** `docs/format-v0.1.md`

**Veredito: a integração é viável, e é viável de forma aditiva — mas GPT-NeoX permanece
UNSUPPORTED, e o que falta não é formato, é contrato de classificação e um binding de
identidade.**

A auditoria responde a pergunta central com uma medição, não com uma estimativa: **o container
v0.1 representa 94 de 94 tensores do Pythia-70M sem perda de identidade, forma, dtype ou
payload**, e o importador atual importa **88 de 94** — recusa exatamente os 6 escalares
`masked_bias` por duas guardas de política (planejador e escritor), não pelo formato: um container
de 496 bytes com o mesmo escalar em rank 0 é lido e verificado com exit 0. Um container real foi produzido
durante esta fase (29 842 600 B, 114 tensores, 1 468 blocos, `verify` verde) e três propriedades
foram medidas nele: determinismo byte a byte, igualdade de SHA-256 do payload da máscara com a
fonte, e ausência total de deduplicação entre as 6 máscaras idênticas — que ocupam **84,85 %**
do payload do container.

A integração **não exige formato físico v0.2**. O que ela exige é: (a) uma abstração de fonte
no verificador v3, hoje concreto sobre Safetensors; (b) um binding de identidade manifesto ↔
container, que cabe num objeto `model` do metadata sem tocar no esquema; (c) uma decisão de
vocabulário de classe para o container, que hoje não tem palavra para "máscara" nem para
"constante"; e (d) uma decisão sobre as 6 máscaras idênticas, que o formato pode referenciar mas
cuja semântica de referência não está especificada. A recomendação é a alternativa **B**
(extensão aditiva), com a alternativa **A** como piso se o metadata for considerado intocável e
a **C** reservada para o dia em que a deduplicação for obrigatória por tamanho.

---

## 1. Pré-check

| Verificação | Resultado |
|---|---|
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD completo | `6df6833cc8a346299af45cfddf193c4bdbec7e4c` |
| HEAD é o SHA informado | sim |
| Árvore de trabalho | limpa contra HEAD (`git diff --stat HEAD` vazio) |
| Arquivos não rastreados | 50, todos preservados (`.tmp-phase4/` e a linha de base de sempre) |
| Operações Git destrutivas | nenhuma |
| Alterações de produto | nenhuma |
| Downloads | nenhum |
| Inferência | nenhuma |

Evidência: `.tmp-phase4/phaseV3P/00-base.txt`, `01-status-before.txt`.

---

## 2. Método

A auditoria tem duas metades, e a segunda é o que a distingue de uma leitura de código.

**Leitura de código**, com `file:line` para cada afirmação. Ela estabelece o que o formato
permite e o que o produto faz.

**Medição sobre o artefato fixado**, com o binário que já existe (`target/debug/hpsi.exe`) e um
leitor de container de 90 linhas em Python escrito para esta fase
(`.tmp-phase4/phaseV3P/30-metadata.py`, `50-roundtrip.py`). Ela estabelece o que acontece de
fato, e não o que o código sugere que aconteceria. Nenhum arquivo do repositório foi tocado: os
containers e os Safetensors sintéticos vivem em `.tmp-phase4/phaseV3P/`, que não é rastreado.

Seis experimentos, todos reproduzíveis a partir do §11:

| # | Experimento | Resultado |
|---|---|---|
| E1 | importar o Pythia-70M inteiro | **recusado**: `source tensor rank or dimensions are incompatible with HPSI` |
| E2 | importar uma máscara real isolada | **aceito**: 1 tensor, 64 blocos, 4 201 184 B, `verify` verde |
| E3 | importar 6 cópias da mesma máscara | **aceito**: 25 204 992 B, razão 6,009 sobre o payload único |
| E4 | importar um escalar `F16 []` isolado | **recusado** com a mesma mensagem de E1 |
| E5 | importar o Pythia-70M sem os 6 escalares | **aceito**: 114 tensores, 1 468 blocos, 29 842 600 B |
| E6 | `inspect --architecture` com o manifesto v3 no container de E5 | **recusado**: `unsupported architecture manifest version, expected 1` |
| E7 | ler um container v0.1 com um tensor de rank 0, montado à mão pelo documento | **aceito**: `inspect` e `verify` exit 0, `shape=`, 2 registros CRC32C |

E1 e E4 juntos isolam a causa: a recusa não é do formato nem do artefato, é de uma condição do
planejador (`crates/hpsi-ops/src/model_import.rs:159`: `tensor.shape.is_empty()`), e E5 mostra
que, removida essa condição do caminho, todo o resto do modelo entra. E7 separa as duas camadas
que faltam: o formato e o leitor **aceitam** um escalar de rank 0 — o container de 496 bytes é
lido, inspecionado e verificado com exit 0 —, então o que impede o `masked_bias` de entrar são
duas linhas de política, uma no planejador e outra no escritor (`writer.rs:203`, `:501`).

---

## 3. O que o formato v0.1 oferece (auditoria de `hpsi-format`)

### 3.1 Cabeçalho

| Fato | Evidência |
|---|---|
| `magic` = `HPSI`, `major` 0, `minor` 1 — qualquer outro par é `UnsupportedVersion` | `crates/hpsi-format/src/header.rs:41-45` |
| `flags` deve ser 0; qualquer bit é `UnsupportedFeature` | `header.rs:53-56`, `docs/format-v0.1.md:67` |
| bytes reservados `120..128` devem ser zero | `header.rs:121-125` |
| `artifact_id` (16 bytes) existe, mas o escritor **nunca o preenche**: fica zero | `writer.rs:373-388` (nenhum `put` em 104) |
| `tensor_count` e `block_count` devem ser ≥ 1 | `header.rs:128-131` |

Não há espaço reservado aproveitável. Um v0.2 físico mudaria `minor`, e todo leitor v0.1
recusaria — o que é o comportamento correto e, ao mesmo tempo, a razão de a alternativa C ser
caríssima.

### 3.2 Tensor

| Fato | Evidência |
|---|---|
| `rank` 0..8 | `tensor.rs:84-86` |
| `DType` inclui `U8`, `I8`, `F16`, `Bf16`, `F32`, `F64`, `I16/I32/I64`, empacotados, `Opaque` | `tensor.rs:5-31` |
| rank 0 = escalar com um elemento (§5.1) | `docs/format-v0.1.md:169` |
| `logical_nbytes` derivado de dims × dtype, com aritmética checada | `tensor.rs:120-146` |
| `flags` e `reserved` devem ser zero | `tensor.rs:105-110` |
| `representation_ref` existe e é `0xffffffffffffffff` quando ausente | `tensor.rs:74`, `writer.rs:347` |
| o escritor **sempre** emite `representation_ref = NONE` | `writer.rs:347`, `writer.rs:636` |
| o escritor **recusa** `dimensions.is_empty()`, ou seja, rank 0 | `writer.rs:203`, `writer.rs:501` |

Ou seja: rank 0, rank 4, `U8` e `F16` são todos representáveis, e escalares são explicitamente
legais. O leitor aceita rank 0 (E7); o escritor recusa por política. A recusa de E1/E4 não vem do
formato.

### 3.3 Bloco e integridade

| Fato | Evidência |
|---|---|
| codec 1 = `RAW`, onde `payload_length == logical_length` | `docs/format-v0.1.md:236-238` |
| limites por bloco: 64 MiB (`ReaderLimits`), 64 MiB (`MAX_IMPORT_BLOCK_BYTES`) | `limits.rs:23`, `model_import_writer.rs:27` |
| integridade = CRC32C por região de metadata e por payload de bloco | `integrity.rs:5-8` |
| CRC32C detecta corrupção acidental, não autentica | `docs/format-v0.1.md:262` |
| não existe SHA-256 em nenhum lugar do container | `integrity.rs` (algoritmo 1 é o único aceito) |

### 3.4 Metadata

| Fato | Evidência |
|---|---|
| chaves de topo são **fechadas**: `format`, `metadata_version`, `tensor_names`, `model`, `producer`, `user` | `metadata.rs:22-32` |
| `metadata_version` deve ser exatamente 1 | `metadata.rs:48-52` |
| `model`, `producer`, `user` devem ser objetos, **mas o conteúdo é livre** | `metadata.rs:34-42` |
| profundidade, itens por container, bytes por string têm limites (32 / 10^6 / 1 MiB) | `limits.rs:20-27` |
| o import escreve `model: {"source_format": "safetensors"}` e `producer: {name, version}` | `model_import_writer.rs:831-833` |
| `producer`, `model` e `user` **não** são removidos antes de entregar ao escritor | `model_import_writer.rs:845-848` |

Este é o único ponto de extensão aditiva do formato: um objeto livre, versionado pela própria
presença, que leitores antigos ignoram e cujo conteúdo eles preservam. **A alternativa B inteira
depende deste parágrafo** e de mais nada.

### 3.5 O que o import persiste por tensor

`user.source_tensors[]`, medido no container de E5 (§6.4), tem exatamente oito campos:

```
name, source_dtype, source_shape, weight_orientation, orientation_source,
tensor_role, disposition [, index_axis] [, logical_shape] [, calibration]
```

Não há `sha256`, não há `class`, não há `predicate`, não há digest de configuração, não há
identidade de manifesto. E `weight_orientation` é emitido para **todos** os tensores, inclusive
os 56 de rank 1 e os 6 de rank 4, onde não significa nada (`model_import_writer.rs:777`).

---

## 4. O que o artefato GPT-NeoX é (medido)

Pythia-70M, `model.safetensors` = 166 029 852 B, 94 tensores. Contagem exata, por grupo:

| Grupo | n | dtype | shape | bytes/tensor | digests distintos |
|---|---:|---|---|---:|---:|
| embeddings | 2 | F16 | `[50304, 512]` | 51 511 296 | 2 |
| matrizes (qkv, dense, mlp) | 24 | F16 | `[1536,512]`, `[512,512]`, `[2048,512]`, `[512,2048]` | 524 288–2 097 152 | 24 |
| normas (peso) | 13 | F16 | `[512]` | 1 024 | 13 |
| vieses (lineares + de norma) | 37 | F16 | `[512]`, `[1536]`, `[2048]` | 1 024–4 096 | 31 |
| **máscaras causais** | 6 | **U8** | **`[1, 1, 2048, 2048]`** | **4 194 304** | **1** |
| `masked_bias` | 6 | F16 | **`[]`** | 2 | 1 |
| `rotary_emb.inv_freq` | 6 | F16 | `[8]` | 16 | 1 |

Três correções a descrições anteriores, todas medidas agora:

1. **As máscaras são rank 4, não rank 2** (`[1, 1, 2048, 2048]`), e isso é uma boa notícia: elas
   não entram no espaço rank-2 que o contrato de orientação audita, então não podem ser
   confundidas com matrizes de peso *pelo auditor*. A conclusão do P0-4K continua válida para o
   manifesto v3 (que as declara `class: mask` com predicado), não para o container.
2. **`masked_bias` é rank 0** — um escalar `-inf`, e é a única coisa que o importador recusa.
3. A divisão "26 normas + 24 vieses" do P0-4N era aproximada; a exata é 13 pesos de norma +
   37 vieses (24 lineares + 13 de norma).

Os 6 `masked_bias` são `00fc` (`-inf` em F16, sha256 `67587acc…`); as 6 máscaras têm todas
sha256 `83dd5f1a5a07912d2e7dbb73b75edeb2ce4c1f1d6ec48144a887bd4a4f72325b`; os 6 `inv_freq` têm
`bc1eefad…`. Três tensores distintos, dezoito cópias.

---

## 5. As seis determinações

### 5.1 Quais tensores GPT-NeoX podem ser representados hoje

**94 de 94, e isso foi medido nas duas pontas.** Rank 0 (escalares), 1, 2 e 4 são legais;
`U8` e `F16` são dtypes nativos; `RAW` preserva payload byte a byte. O container de E2 mostra
rank 4, e o de E7 mostra rank 0: um arquivo de 496 bytes com um `F16 []` que `inspect` imprime
como `shape=` e `verify` confirma com 2 registros CRC32C, exit 0 em ambos.

O **importador** representa 88 de 94: recusa os 6 escalares em `model_import.rs:159` por
`tensor.shape.is_empty()`. E o **escritor** recusa a mesma coisa em `writer.rs:203` e `:501`
(`dimensions.is_empty()`). São duas restrições de política, nas duas camadas de escrita, sobre
uma construção que o documento do formato declara legal (`docs/format-v0.1.md:169`) e que o
leitor aceita. Ou seja: o `masked_bias` não falta por impossibilidade — falta porque ninguém
pediu, e o custo de destravar é o de remover duas guardas e o de decidir como um escalar se
comporta nas camadas acima.

### 5.2 Quais buffers e constantes são descartados ou transformados

Nenhum é descartado. Todos os 18 buffers/constantes viram `preserve_raw` (E5: 62 dos 88 tensores
de origem preservados; 26 quantizados). O que se perde não é o dado, é a **classificação**:

- as 6 máscaras entram como `tensor_role: unknown` e `weight_orientation: linear_out_in`
  (esta última sem sentido em rank 4);
- os 6 `inv_freq` e as 56 normas/vieses idem;
- as 2 embeddings entram como `quantize_vq` com papel desconhecido, porque nenhum manifesto v2
  pode ser aplicado (v3 não é carregável, §5.6), e uma tabela quantizada como projeção é
  exatamente o caso que o contrato de papéis existe para recusar.

### 5.3 Se o container preserva identidade, forma, dtype e payload

| Propriedade | Preservada? | Evidência |
|---|---|---|
| nome | sim, exato | `metadata.tensor_names`; E5 114 nomes |
| dtype | sim | `U8` → `DType::U8`; `F16` → `DType::F16` (`model_import_writer.rs:153-168`) |
| forma | sim, incluindo rank 0 e rank 4 | `dims=[1,1,2048,2048]` medido; §5.1 |
| payload **de tensores preservados** | **sim, byte a byte** | sha256 do payload reconstruído do container = `83dd5f1a…` = fonte |
| payload **de tensores quantizados** | **não, por definição** | VQ é lossy; o container não guarda o digest de origem |
| identidade do arquivo | determinística: duas execuções → mesmo SHA-256 | `0c389d1d…` em duas execuções de E2 |

A distinção da quarta e da quinta linha é a mais importante do relatório: **para um tensor
`preserve_raw`, a identidade v3 é recomputável dentro do container. Para um tensor
`quantize_vq`, ela não é** — o payload de origem não existe mais. O `sha256` do manifesto v3
descreve o tensor de origem, então um verificador baseado em container só pode, para tensores
quantizados, comparar uma alegação gravada no metadata, nunca recomputá-la.

### 5.4 Se máscaras compartilhadas podem ser representadas sem perda

**Sem perda, sim; sem duplicação, não.** Medido em E3/E6:

- cada uma das 6 máscaras é um tensor próprio com 64 blocos próprios (`first_block` = 0, 64, 128,
  192, 256, 320), payload idêntico, 24 MiB no total;
- no container de E5 as máscaras ocupam 25 165 824 B de um payload de 29 660 256 B: **84,85 %**;
- deduplicar as 5 cópias redundantes economizaria 20 971 520 B, **70,27 % do arquivo**.

O formato tem dois campos de referência entre tensores — `representation_ref` (tensor) e
`auxiliary_ref` (bloco) — mas **nenhum dos dois tem semântica especificada** além de "referencia
um `tensor_id`" (`docs/format-v0.1.md:136`, `:205`), e o escritor nunca os usa. Usá-los para
significar "payload idêntico" seria interpretar silenciosamente um campo reservado: exatamente o
que as restrições desta fase proíbem. A deduplicação é uma decisão de contrato, não um detalhe
de implementação.

### 5.5 Se o manifesto externo pode ser associado ao container por hash

**Pode, e de duas formas, ambas aditivas:**

1. **Manifesto → container**: `sha256` do arquivo de container gravado no manifesto (ou ao lado
   dele). Não exige mudança nenhuma; é o que já se faz com o `.safetensors` no P0-4O. Custo
   zero, mas o vínculo é externo: quem tem só o container não sabe qual manifesto o descreve.
2. **Container → manifesto**: um objeto em `metadata.model`, por exemplo
   `model.architecture = {fingerprint, schema_version, bytes, sha256}`, dentro de um objeto cujo
   conteúdo é livre e cujas chaves de topo continuam fechadas. Profundidade 3, muito abaixo do
   limite 32. Leitores antigos ignoram; leitores novos verificam. **Nenhum byte do formato muda.**

O que **não** existe hoje: o container não tem hash de conteúdo (`artifact_id` fica zero), o
metadata não grava o digest do manifesto usado, e o `--architecture` do import afeta apenas o
plano, nunca o artefato. Depois de importar, não há como saber qual manifesto foi aplicado.

### 5.6 Se é necessário um formato físico v0.2

**Não.** Tudo o que a integração precisa cabe em `metadata.model` e em `user.source_tensors`, e
o formato já aceita os ranks e dtypes do GPT-NeoX. Um v0.2 físico só se justifica por três
coisas, e nenhuma delas é necessária para verificar: (a) deduplicação **obrigatória** de payload,
(b) digest normativo por tensor, (c) campos normativos de classe/predicado em vez de descritivos.
As três são desejáveis; nenhuma é pré-requisito para responder "este container é o modelo que
este manifesto descreve?", desde que o container carregue o que não pode recomputar.

### 5.7 O que hoje separa os dois mundos

Três separações, todas medidas:

| Separação | Evidência |
|---|---|
| O verificador v3 lê **só** Safetensors: `Source` é uma struct concreta sobre `Arc<FileSource>` + `SafeTensorFile`, não um trait | `manifest_v3/planes.rs:26-70` |
| `inspect`/`verify --architecture` carregam **só** manifesto v1/v2; um v3 é recusado antes de qualquer análise | E6: `unsupported architecture manifest version, expected 1`; `apps/hpsi-cli/src/main.rs:284-297` |
| O manifesto v2 **não descreve GPT-NeoX**: exige um dtype único (`entry.dtype != config.dtype`), nomes de bloco Llama (`self_attn.q_proj`, `mlp.gate_proj`) e forma de embedding `[vocab, hidden]` | `manifest_v2.rs:777-782`, `:759-767`, `:784-800` |

A terceira linha é a que fecha a porta do atalho "basta usar o manifesto v2 no Pythia": o
documento v2 é um documento da família Llama com um esquema genérico por fora. Isso não é um
defeito — é a razão de o v3 existir — mas significa que qualquer integração real passa pelo v3.

---

## 6. Matriz de representação

Colunas: **atual** (o que o container grava hoje, medido em E5), **necessária** (o que a
verificação v3 precisa), **perda**, **compatibilidade** com v0.1, **risco de segurança**.

| Tensores | atual | necessária | perda | compatibilidade | risco |
|---|---|---|---|---|---|
| 2 embeddings `[50304,512]` | `quantize_vq`, `tensor_role=unknown`, `logical_shape` presente | classe `matrix`, papel `embedding_table`, `index_axis 0`, disposição explícita | payload (VQ); papel e classe ausentes ⇒ a tabela é tratada como projeção | aditiva: campos novos em `user.source_tensors` | **alto**: uma tabela servida como matmul é erro silencioso; hoje só o manifesto v3 externo o impede, e ele não é aplicável ao container |
| 24 matrizes | `quantize_vq`, `tensor_role=unknown`, `logical_shape` | classe `matrix`, papel `linear_projection`, `sha256` de origem | payload (esperado); `sha256` de origem ausente ⇒ identidade não verificável pós-import | aditiva | médio: `square_not_verifiable` já é reportado para as 6 `[512,512]` |
| 13 pesos de norma | `preserve_raw`, orientação inútil | classe `norm` | classificação; payload íntegro | aditiva | baixo |
| 37 vieses | `preserve_raw`, orientação inútil | classe `bias` | classificação; payload íntegro | aditiva | baixo |
| **6 máscaras** | `preserve_raw`, `tensor_role=unknown`, `weight_orientation=linear_out_in` em rank 4, 6 cópias | classe `mask`, predicado `causal_mask_tril`, `shared_group`, **um** payload + 5 referências | classificação; **duplicação de 24 MiB** | aditiva para classe; **não-aditiva** para dedup (precisa de semântica de referência) | **alto**: 84,85 % do container é a mesma máscara 6×; um leitor futuro que ignore rank ≠ 2 pode ler o `weight_orientation` como alegação |
| 6 `inv_freq` | `preserve_raw` | classe `constant`, predicado `rope_inv_freq` | classificação; payload íntegro (16 B) | aditiva | baixo |
| 6 `masked_bias` | **ausentes** (planejador e escritor recusam rank 0) | classe `constant`, predicado `negative_infinity_scalar`, rank 0 | **nenhuma** — formato e leitor aceitam (E7), a escrita não | aditiva (duas guardas a remover) | **alto**: a recusa é total; nenhum GPT-NeoX entra enquanto ela existir |

Duas linhas de risco alto merecem ser ditas sem rodeio: a primeira é de **produto** (o modelo não
entra), a segunda é de **proporção** (quase todo o arquivo é uma máscara repetida). Nenhuma das
duas é um risco de segurança no sentido de memória ou de execução — o verificador v3 continua
limitado por documento (64 MiB) e o leitor por bloco (64 MiB); são riscos de correção e de custo.

**Riscos transversais, independentes de alternativa:**

| Risco | Onde | Mitigação |
|---|---|---|
| Alegação de orientação em tensor não-matricial (rank 1 e rank 4) | `model_import_writer.rs:777` | o auditor só audita rank 2 hoje; um campo por rank evitaria a leitura futura errada |
| Manifesto v3 descreve payload de origem que o container não tem | §5.3 | gravar `source_sha256` no metadata e **marcar** que é alegação do produtor, não prova |
| Manifesto declara tensor que o container omitiu (ou o contrário) | `v3.profile.missing_slot` / `unexpected_tensor` | já existe no plano 2 do v3; precisa de fonte-container para rodar |
| Container forjado com 6 máscaras diferentes, todas declaradas no mesmo `shared_group` | `v3.source.shared_group_unequal` | já existe e é violação, não achado |
| Metadata como vetor de ampliação | `limits.rs` | profundidade 32, 10^6 itens, 1 MiB por string, 16 MiB por metadata |
| `representation_ref` reinterpretado como dedup sem contrato | `docs/format-v0.1.md:136` | **não fazer**; é a decisão D19 abaixo |

---

## 7. Desenho de testes

Oito grupos. A coluna "hoje" diz se já existe algo que os cubra.

### T-A — Importação

| Teste | O que prova | Hoje |
|---|---|---|
| `gpt_neox_import_accepts_rank0_scalars` | um `masked_bias` `F16 []` entra como tensor de 2 bytes e é lido de volta | **não** (E4; o leitor já aceita, E7) |
| `gpt_neox_import_covers_every_source_tensor` | 94 de origem → 94 entradas em `user.source_tensors`, nenhuma omitida | base em `model_import_writer.rs:529` |
| `gpt_neox_import_records_class_and_disposition` | máscara→`mask`, `inv_freq`→`constant`, matriz→`matrix` | **não** |
| `gpt_neox_import_refuses_unknown_policy_combination` | uma classe nova sem regra de disposição falha em vez de adivinhar | padrão existente em `model_import.rs` |

### T-B — `inspect`

| Teste | O que prova | Hoje |
|---|---|---|
| `inspect_reports_masks_as_non_matrix` | linha de máscara não aparece como rank 2, nem conta em `rank2_tensors` | E2 mediu: correto por acidente de rank |
| `inspect_passes_v3_manifest_to_container` | `--architecture` aceita v3 e reporta por classe | **não** (E6) |
| `inspect_reads_zero_payload_bytes` | o comando continua não lendo payload | `payload_bytes_read_during_inspect: 0` ✓ |

### T-C — `verify`

| Teste | O que prova | Hoje |
|---|---|---|
| `verify_container_matches_v3_manifest` | exit 0, 0 violações, 0 achados contra o artefato real | **não** |
| `verify_fails_when_payload_digest_differs` | um byte trocado numa máscara `preserve_raw` ⇒ violação de sha256, exit 1 | **não** |
| `verify_reports_quantized_digest_as_claim_not_proof` | tensor VQ com `source_sha256` divergente ⇒ código distinto de "recomputado" | **não** |
| `verify_keeps_crc32c_and_sha256_separate` | CRC32C verde + sha256 vermelho ⇒ falha (não sucesso parcial) | princípio em `main.rs:145-152` |
| `verify_rejects_shared_group_with_different_payloads` | 6 máscaras, uma diferente ⇒ `v3.source.shared_group_unequal` | regra existe no v3; falta a fonte-container |

### T-D — Round-trip

| Teste | O que prova | Hoje |
|---|---|---|
| `roundtrip_preserves_every_raw_payload` | sha256 do payload reconstruído == fonte, para os 62 tensores `preserve_raw` | padrão em `reconstruction_regression.rs:476` |
| `roundtrip_preserves_shape_dtype_name` | rank 0, rank 1, rank 2, rank 4 sobrevivem exatamente | parcial |
| `roundtrip_is_deterministic` | duas importações ⇒ mesmo SHA-256 de arquivo | medido em E2 (`0c389d1d…`); falta teste |
| `roundtrip_reconstructs_weights_within_tolerance` | matrizes VQ reconstroem com erro medido contra o original | `reconstruction_regression.rs` |

### T-E — Integridade dos payloads

| Teste | O que prova | Hoje |
|---|---|---|
| `payload_digest_matches_source_for_raw_tensors` | digest do container == digest do `.safetensors` | medido em E2 |
| `payload_digest_is_absent_for_quantized_tensors` | o teste falha se alguém inventar um digest para VQ | **não** |
| `payload_reads_are_bounded` | um payload de 4 MiB é lido em blocos de 64 KiB, sem alocação total | `verify` lê 1 468 blocos |

### T-F — Compatibilidade v0.1

| Teste | O que prova | Hoje |
|---|---|---|
| `v01_reader_accepts_gpt_neox_container` | um container v0.1 legítimo não vira v0.2 por acidente | ✓ (E2, E5) |
| `v01_container_without_new_metadata_is_unchanged` | container do 4.x continua lendo e auditando igual | `orientation_contract.rs` |
| `v01_goldens_unchanged` | 211 SmolLM2, 15 seeds, 18 regras, 16 corpus | ✓ |
| `v02_writer_is_not_reachable` | nenhum caminho emite versão ≠ 0.1 | `header.rs:41` |

### T-G — Regressão SmolLM2

| Teste | O que prova | Hoje |
|---|---|---|
| `smollm2_import_byte_identical` | o container do SmolLM2 continua com o mesmo SHA-256 | 211 dourados |
| `smollm2_audit_unchanged` | linhas de `inspect`/`verify` idênticas às douradas | ✓ |

### T-H — GPT-NeoX real

| Teste | O que prova | Hoje |
|---|---|---|
| `pythia70m_container_verifies_against_v3_manifest` | 94/94 tensores, 0 violações, 0 achados | **não** |
| `pythia70m_masks_are_one_payload_or_six_documented_copies` | a decisão de dedup é observável e testada | **não** |
| `pythia70m_scalars_survive_as_constants` | `masked_bias` presente, `-inf`, predicado verde | **não** |
| `pythia70m_config_is_bound` | `config_file` do manifesto confere com o que o container gravou | **não** |

O teste de T-H é o que faltava para o critério 2 do §13 do P0-4K ("container real + manifesto
real"). Ele só pode existir depois de T-A e T-C.

---

## 8. Alternativas

### A — Integração externa, sem alteração física

O manifesto v3 fica ao lado do container; a verificação contra o container é feita por um
`hpsi manifest-verify --container` que lê os tensores pelo `ModelReader` em vez do Safetensors.
Nada muda no formato nem no metadata.

| Dimensão | Avaliação |
|---|---|
| Mudança no formato | nenhuma |
| Mudança no código | abstrair `Source` para um trait ou enum (`planes.rs:26`), um adaptador sobre `ModelReader`, roteamento no CLI, e a decisão de papel/classe lida do manifesto (não do container) |
| Informação que fica só no manifesto | classe, predicado, `shared_group`, digest de origem, identidade do manifesto |
| O que o container não consegue responder | "qual manifesto me descreve?" — a resposta é sempre externa |
| Dedup de máscaras | não resolve: 24 MiB continuam |
| Risco de segurança | baixo: o container nunca é autoridade sobre a própria classificação; o manifesto é |
| Custo estimado | 6–9 dias (abstração de fonte 2–3, adaptador 2, CLI 1, testes 2–3) |
| Compatibilidade | total; v0.1 intocado |
| Veredito | **viável e suficiente para verificar**, insuficiente para um artefato autodescritivo |

### B — Extensão aditiva compatível (recomendada)

A + dois objetos de metadata, nenhum byte do formato tocado:

```json
"model": {
  "source_format": "safetensors",
  "architecture": {
    "fingerprint": "hpsi-fp/gpt_neox/1",
    "schema_version": 3,
    "bytes": 34392,
    "sha256": "<digest do manifesto aplicado>"
  }
}
```

e, por tensor em `user.source_tensors[]`: `class` (vocabulário v3), `source_sha256` **apenas**
para `preserve_raw`, e `class_assurance: "declared_by_manifest"` para que ninguém confunda o que
foi verificado com o que foi declarado.

| Dimensão | Avaliação |
|---|---|
| Mudança no formato | **nenhuma**; chaves de topo continuam fechadas, `metadata_version` continua 1 |
| Mudança no código | tudo de A, mais: escrita dos dois objetos no import, leitura no `inspect`/`verify`, e a regra "`source_sha256` só para `preserve_raw`" |
| Container autodescritivo | sim para o vínculo (qual manifesto), não para a prova (o digest é alegação do produtor) |
| Dedup de máscaras | **não resolve**; continua decisão D19 |
| Risco de segurança | médio-baixo: um container forjado pode alegar um manifesto; a defesa é que a verificação **recomputa** o que pode e **marca** o que não pode |
| Custo estimado | 12–17 dias (A + 2–3 escrita, 2–3 leitura, 2 testes de compatibilidade para trás, 2 documentação) |
| Compatibilidade | total: leitores v0.1 ignoram objetos desconhecidos dentro de `model`/`user`; artefatos antigos não mudam de significado |
| Veredito | **recomendada** |

O ponto que faz B ser segura é o mesmo que faz o P0-4N descartar o protótipo: um campo só entra
se o seu significado não depender de quem o lê. `model.architecture` é ignorável por definição —
quem não sabe, não usa — e a verificação continua obrigatoriamente apoiada no manifesto e nos
bytes, nunca no metadata.

### C — Novo formato físico versionado (v0.2)

`minor = 2`; campos normativos novos: `class` e `predicate` no tensor, digest por tensor,
referência de grupo compartilhado, dedup obrigatório, e `artifact_id` como hash de conteúdo.

| Dimensão | Avaliação |
|---|---|
| Mudança no formato | sim; todo leitor v0.1 recusa (`header.rs:41`) |
| Mudança no código | escritor, leitor, diretórios, validador de referências, `docs/format-v0.2.md`, os 1 468 blocos de limite por artefato, e a matriz de testes inteira duplicada |
| Ganho real | dedup obrigatório (70 % do arquivo do Pythia-70M), digest normativo, classe verificada em vez de declarada |
| Risco | alto: dois formatos vivos, dois conjuntos de dourados, e um caminho de migração que ninguém pediu |
| Custo estimado | 40–60 dias (especificação 8–12, escritor/leitor 15–20, validação 10–15, migração e documentação 7–13) |
| Compatibilidade | quebra por definição; exigiria conversor v0.1→v0.2 |
| Veredito | **não justificada agora**; só se a deduplicação virar requisito de produto |

### Comparação direta

| | A | B | C |
|---|---|---|---|
| Verifica container contra manifesto v3 | sim | sim | sim, nativamente |
| Container diz qual manifesto o descreve | não | **sim** | sim |
| Distingue digest recomputado de digest alegado | sim (só raw) | **sim, com marca** | sim |
| Elimina 24 MiB de máscara duplicada | não | não | **sim** |
| Toca o formato v0.1 | não | **não** | sim |
| Exige conversor | não | não | **sim** |
| Custo (dias) | 6–9 | 12–17 | 40–60 |
| Risco de declaração errada de suporte | baixo | **baixo** | médio (superfície nova) |

---

## 9. Recomendação

**Alternativa B**, em duas fases e nesta ordem, porque a ordem é o que impede declarar suporte
antes da prova:

1. **B1 — o que falta para verificar (12–17 dias).** Abstrair a fonte do verificador v3, corrigir
   o planejador para aceitar rank 0, gravar `model.architecture` e `class`/`source_sha256` no
   import, e rodar T-A, T-C, T-D, T-E, T-H. Ao fim de B1 existe um container GPT-NeoX que
   `verify` aceita com 0 violações contra o manifesto v3 real — que é o critério 2 do §13 do
   P0-4K, hoje o único em aberto junto do critério 9.
2. **B2 — o que falta para servir (não autorizado nesta fase).** Deduplicação de máscaras (D19) e
   o carregador. B2 não é pré-requisito da verificação, mas é pré-requisito de qualquer uso do
   artefato, e a deduplicação é a decisão que pode, mais tarde, forçar a alternativa C.

Enquanto B1 não estiver concluída e os dez critérios do §13 do P0-4K não estiverem todos verdes,
**GPT-NeoX permanece UNSUPPORTED**, e é assim que este relatório se encerra.

---

## 10. Decisões pendentes propostas

Numeradas a partir de D16, para não colidir com o P0-4K (D1–D12) nem com o P0-4L (D13–D15).

| ID | Decisão | Proposta | Por quê |
|---|---|---|---|
| D16 | Onde o vínculo manifesto ↔ container vive | `metadata.model.architecture`, com `sha256` do documento | único objeto livre com chaves de topo fechadas; aditivo |
| D17 | Classe de tensor no container: normativa ou descritiva | **descritiva**, com `class_assurance` explícita | o metadata é do produtor; normativo exigiria v0.2 |
| D18 | `source_sha256` para tensores quantizados | **não gravar**; gravar apenas para `preserve_raw` | um digest do que não se tem é uma alegação que se parece com prova |
| D19 | Deduplicação de payload idêntico | **adiar**; se um dia existir, exige campo com semântica especificada, não `representation_ref` reinterpretado | reinterpretar campo reservado é a violação que o P0-4N já recusou uma vez |
| D20 | Rank 0 no planejador **e** no escritor | **aceitar**, mapeando para `DType` nativo com 1 elemento e `logical_nbytes` = largura do dtype | o formato e o leitor já aceitam (E7); as duas guardas restantes são política sem justificativa de contrato |
| D21 | `weight_orientation` em tensor de rank ≠ 2 | **omitir** do metadata | hoje é ruído que pode ser lido como alegação por um auditor futuro |
| D22 | Autoridade de classe em conflito (manifesto diz `mask`, container diz `matrix`) | **diagnóstico e recusa**, nunca precedência | mesmo princípio do P0-4G |

---

## 11. O que este relatório não afirma

- **Não declara GPT-NeoX SUPPORTED.** Nenhum código foi alterado; a integração é um projeto.
- **Não afirma que o container preserva o modelo.** Preserva bytes do que foi preservado,
  classificação não, e pesos quantizados não são os pesos de origem.
- **Não afirma que a deduplicação é segura.** Afirma que é possível economizar 70,27 % do arquivo
  e que fazê-lo sem contrato seria errado.
- **Não afirma que o v3 já verifica containers.** Ele verifica Safetensors; E6 mostra a recusa.
- **Não propõe alterar `docs/format-v0.1.md`.** Nenhuma das recomendações exige.

Testes **não** executados nesta fase: nenhum teste de produto foi escrito ou rodado (a fase é de
auditoria); os experimentos E1–E6 usaram somente o binário existente; não houve `cargo test`,
`pytest`, fuzz ou campanha de importação além dos seis artefatos citados; e nenhuma variante
maior do Pythia foi baixada ou medida.

---

## 12. Reprodução

```sh
# estado
git rev-parse HEAD            # 6df6833cc8a346299af45cfddf193c4bdbec7e4c
git status --porcelain | wc -l # 50 não rastreados, todos preservados

# E1 — o modelo inteiro é recusado
./target/debug/hpsi.exe safetensors-import "$PYTHIA/model.safetensors" out.hpsi

# E2..E5 — máscara, seis cópias, escalar, modelo sem escalares
python .tmp-phase4/phaseV3P/20-experiments.py

# metadata exata do container de E5
python .tmp-phase4/phaseV3P/30-metadata.py .tmp-phase4/phaseV3P/e5.hpsi

# determinismo e round-trip de payload
python .tmp-phase4/phaseV3P/50-roundtrip.py

# E7 — escalar de rank 0 montado à mão
python .tmp-phase4/phaseV3P/70-rank-zero.py

# E6 — o manifesto v3 não entra no inspect
./target/debug/hpsi.exe inspect .tmp-phase4/phaseV3P/e5.hpsi \
  --architecture tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json
```

Evidência em `.tmp-phase4/phaseV3P/`: `00-base.txt`, `01-status-before.txt`,
`10-import.txt`, `20-experiments.py`, `21-experiments.txt`, `30-metadata.py`, `31-metadata.txt`,
`40-cross-manifest.txt`, `50-roundtrip.py`, `51-roundtrip.txt`, `60-container-digests.txt`,
`70-rank-zero.py`, `71-rank-zero.txt`, `e2-mask.hpsi`, `e3-six.hpsi`, `e5.hpsi`,
`e5-inspect.txt`, `e5-verify.txt`, `e7-scalar-rank0.hpsi`.

Números citados, todos medidos: fonte 166 029 852 B; container de E5 29 842 600 B (17,97 % da
fonte); payload 29 660 256 B; máscaras 25 165 824 B (84,85 % do payload, 70,27 % do arquivo
deduplicável); 114 tensores e 1 468 blocos no container contra 88 tensores de origem e 94 no
`.safetensors`; 6 máscaras com `first_block` 0/64/128/192/256/320 e um único digest
`83dd5f1a…`; escalar `67587acc…`; `inv_freq` `bc1eefad…`.
