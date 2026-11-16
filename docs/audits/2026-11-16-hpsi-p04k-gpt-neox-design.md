# HPSI — P0-4K: projeto de suporte a GPT-NeoX

**Data:** 2026-11-16
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base:** `e52dbc6360e1f015b71a4d54646e046a3fbbb0b8` (`e52dbc6`, P0-4J) — HEAD real, confirmado
**Corpus de referência:** `EleutherAI/pythia-70m-deduped` @ `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, `model.safetensors` = `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` (artefato da P0-4J, não baixado de novo)
**Natureza:** projeto. Nenhuma linha de código de produto foi alterada; nenhum modelo baixado; nenhuma inferência executada; formato físico v0.1 e contratos v1/v2 intocados. Sem push, merge, tag, release ou deploy.

**Veredito: projeto concluído — SUPPORTED ao nível de projeto, UNSUPPORTED ao nível de produto.** Existe agora uma proposta técnica verificável (perfil derivado do `config.json`, documento proposto, verificador de referência e 25 controles negativos, todos executados contra o artefato real e contra um modelo sintético). O HPSI continua sem suportar GPT-NeoX: o parser atual recusa o documento proposto com `unsupported architecture manifest version 3`, e deve continuar recusando até a implementação e a validação descritas aqui existirem.

---

## 0. Convenções

| Marca | Significado |
|---|---|
| **[F]** | fato medido nesta fase ou na P0-4J, com comando/saída preservados |
| **[H]** | hipótese ou estimativa, explicitamente não verificada |
| **[D]** | decisão pendente, exige aprovação humana |
| **[R]** | recomendação |

Evidências desta fase em `.tmp-phase4/phaseNeoXDesign/`; as da P0-4J em `.tmp-phase4/phaseNeoX/`.

---

## 1. Pré-check **[F]**

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `e52dbc6360e1f015b71a4d54646e046a3fbbb0b8` — igual à base esperada `e52dbc6` |
| Árvore rastreada | limpa |
| Índice / staged | vazio |
| Não rastreados | 46 preservados (os 45 anteriores + `.tmp-phase4/phaseNeoX/` da P0-4J) |
| Artefato P0-4J | `%TEMP%\hpsi-p04j-pythia70m\{config.json, model.safetensors}` presentes, SHA-256 do modelo reconferido |
| `reset`/`clean`/`checkout`/`restore`/`rebase` | nenhum executado |
| Branch nova | não criada: a estratégia existente é uma branch por fase e esta fase entrega apenas um relatório |

Nenhuma divergência inesperada.

---

## 2. Ponto de partida: onde a suposição "Llama" mora **[F]**

O que existe hoje, e que este projeto tem de contornar sem alterar:

| Local | Símbolo | O que fixa |
|---|---|---|
| `crates/hpsi-ops/src/orientation/manifest_v2.rs:138` | `ParameterClass` | `matrix`, `embedding_matrix`, `norm`, `bias`, `auxiliary`, `unknown` |
| `…:173` | `LayerSlot` | `{index, block}` — `block` é texto livre, validado contra a tabela |
| `…:179` | `Grouping` | agrupamento VQ `hpsi_vq_v1` |
| `…:189` | `Entry` | o esquema de uma entrada |
| `…:204` | `parse_shape` | 1..=8 dimensões, todas positivas ⇒ **rank 0 impossível** |
| `…:505` | `validate_identity` | SHA-256 obrigatório quando a regra pede |
| `…:571` | `validate_groupings` | aritmética de seletores |
| `…:648` | `llama_config` | `class == LlamaForCausalLM`, `model_type == "llama"`, `num_key_value_heads` obrigatório, `tie_word_embeddings` obrigatório e **deve ser `true`** |
| `…:748` | `MATRIX_BLOCKS` | exatamente 7 blocos por camada |
| `…:757` | `NORM_BLOCKS` | exatamente 2 blocos por camada |
| `…:759` | `expected_matrix_shape` | shapes de Llama, a partir de `hidden`/`intermediate`/`kv_dim` |
| `…:769` | `validate_llama_fingerprint` | cobertura completa de slots; `bias`/`auxiliary`/`unknown` recusados; um embedding; uma norma final |
| `crates/hpsi-ops/src/orientation.rs:93` | `TensorRole` | 5 papéis, sem papel de cabeça de saída |
| `…:551` | duplicata de payload | recusa **por slot estrutural**, não globalmente |
| `tools/architecture_manifest_from_safetensors.py:92-105` | `EMBEDDING_NAME`, `FINAL_NORM_NAME`, `LAYER_MATRIX_BLOCKS`, `LAYER_NORM_BLOCKS`, `LAYER_NAME` | mapa nome→slot é uma constante de Llama |
| `tools/architecture_manifest_from_safetensors.py:202` | `_classify` | idem, no gerador |
| `tools/audit_hpsi_container.py:78` | `TENSOR_ROLES` | espelho Python dos 5 papéis |
| `tools/audit_hpsi_container.py:470` | `ArchitectureOracle` | espelho Python do parser v2 |

**O que já é genérico e serve ao NeoX sem mudança [F]:** o esquema `Entry` (superconjunto), `Grouping`, `LayerSlot`, `ManifestRules` e `check_manifest_rules` (P0-4I-R1), `resolve_role` (P0-4G), o serializador canônico do gerador, a separação oracle/auditoria, o arnês de fuzz. Nada disso menciona Llama.

**O que é específico de família [F]:** o vocabulário de slots, as fórmulas de shape, a política de vieses, a política de embeddings, o requisito de atar, e os predicados de buffer. Isto não é acidente: é exatamente onde as famílias diferem.

---

## 3. Taxonomia proposta **[D1]**

A taxonomia é o eixo do projeto: **a classe determina as obrigações de verificação**, nunca o nome. Seis categorias, com as três sub-classes de buffer que o corpus real obriga:

| `kind` | Definição | Derivável do config? | Persistido? | Obrigação de verificação |
|---|---|---|---|---|
| `parameter` | parâmetro treinável | não | sim | shape/dtype do perfil; identidade por SHA-256; papel declarado |
| `persistent_buffer` | buffer persistido no arquivo, não treinado | sim | sim | shape/dtype do perfil; identidade; **predicado de conteúdo** |
| ↳ `mask` | buffer com estrutura binária verificável (máscara causal) | sim (`max_position_embeddings`) | sim (neste corpus) | predicado estrutural obrigatório + grupo de compartilhamento |
| ↳ `derived_constant` | constante com forma fechada a partir do config | sim | sim | predicado de valor exato (fp16) |
| `derived_absent` | tensor que **deve estar ausente** | sim | **não** | a presença é violação |
| `auxiliary` | auxiliar não derivável, preservado bruto | não | sim | shape/dtype declarados; identidade; nunca confirmado como peso |
| `unknown` | fora do perfil | não | talvez | recusa por omissão; só `unknown_tensors: report` o rebaixa a achado |

Mapeamento medido no corpus P0-4J **[F]**: 76 `parameter` (24 matrizes + 24 vieses + 26 normas + 2 embeddings), 6 `mask`, 12 `derived_constant` (6 escalares −∞ + 6 `inv_freq`), 0 `derived_absent`, 0 `auxiliary`, 0 `unknown` — 76 + 18 = 94.

Três decisões embutidas nesta tabela, todas defensáveis por si:

1. **`mask` e `derived_constant` não são `parameter`.** A P0-4J mediu que `attention.bias` é uma máscara 0/1 triangular e que `masked_bias` é −∞. Chamá-los de parâmetros seria falso, e "classificar buffers como parâmetros treináveis" está proibido na missão.
2. **`derived_absent` existe mesmo sem uso neste corpus.** É o inverso da cobertura: um perfil precisa poder dizer "este tensor **não** deve existir" (por exemplo, um checkpoint que materializa a máscara e outro que a calcula em tempo de execução). Sem esse `kind`, o perfil só sabe exigir presença.
3. **`unknown` nunca é curinga.** A regra da P0-4I continua: `unknown` é ausência de afirmação, não permissão.

---

## 4. Representações propostas **[D2–D9]**

Cada item abaixo traz a forma no documento, a regra de validação e a razão. O documento completo (94 entradas, 39 296 bytes, 29 051 bytes canônicos) foi emitido pelo protótipo e está em `.tmp-phase4/phaseNeoXDesign/20-proposed-v3.json`.

### 4.1 QKV fundido

```json
{
 "name": "gpt_neox.layers.0.attention.query_key_value.weight",
 "parameter_class": "matrix", "kind": "parameter",
 "shape": [1536, 512],
 "layer": {"index": 0, "block": "self_attn.qkv"},
 "fusion": {"kind": "fused_projection",
            "components": ["query", "key", "value"],
            "axis": 0, "splits": [512, 512, 512]}
}
```

Regras: `splits` somam exatamente a extensão do eixo; `components` na ordem declarada pelo perfil; `fusion` só em `matrix`/`bias`; o viés fundido usa o mesmo descritor sobre o eixo 0 de um tensor rank-1.

**Uma entrada por payload físico, não três.** Três entradas lógicas exigiriam declarar uma *transformação* (fatiar), e o formato não tem semântica de carga — só de identidade. Além disso quebraria o invariante mais forte do formato atual: **uma entrada = um intervalo de bytes = um SHA-256**. O `fusion` é o mínimo necessário para que um leitor saiba o que há dentro sem que o manifesto passe a operar.

### 4.2 Embeddings de entrada e saída independentes

- papel novo `output_embedding` em `TensorRole`;
- `index_axis: 0` nos dois (medido: ambos `[50304, 512]`, indexação por vocabulário);
- `tied_with` no embedding de entrada quando o config ata os dois.

Regras: `tie_word_embeddings: true` ⇒ **um** payload de embedding e ausência do cabeçalho; `false` ⇒ dois payloads com SHA-256 **diferentes** (payloads iguais com config não atado é violação, não coincidência). Medido **[F]**: `15f587c4…` × `06f88466…`, e os dois somam 73,14 % dos parâmetros — não é um detalhe de borda.

### 4.3 Vieses de atenção e MLP

`parameter_class: "bias"`, shape derivada do slot dono: `[3*hidden]` para o QKV fundido (com `fusion`), `[hidden]` para `o_proj`, `[intermediate]` para `up_proj`, `[hidden]` para `down_proj`.

A classe `bias` já existe no esquema v2 e hoje é recusada pela impressão digital. Ela passa a ser aceita **porque o perfil declara que esta família tem vieses**, não porque o arquivo os tenha: a expectativa vem do perfil, a evidência vem do arquivo.

**Por que o perfil e não uma flag do config [F]:** o `config.json` do Pythia **não tem** `attention_bias` nem `mlp_bias` (transformers 4.24.0) e o arquivo tem 37 tensores `.bias`. Um verificador que decidisse por flags não veria nada. A política de vieses é, portanto, uma constante de família versionada — e um checkpoint da mesma família com outra política exige um perfil novo, o que é o comportamento fail-closed desejado.

### 4.4 LayerNorm com weight e bias

```json
{"name": "…layers.0.input_layernorm.bias", "parameter_class": "norm",
 "kind": "parameter", "norm_component": "bias",
 "layer": {"index": 0, "block": "input_layernorm"}, "shape": [512]}
```

Duas entradas por norma, discriminadas por `norm_component`, ambas no **mesmo slot** `{index, block}`. Isso preserva "uma entrada = um payload" sem inventar um tensor composto, e mantém a regra de que `norm` é rank-1 sem orientação. A contagem de slots não muda: um slot de norma admite exatamente um `weight` e, quando o perfil exige, um `bias` — presença obrigatória nos dois casos verificada por cobertura.

### 4.5 Camadas com dimensões distintas

O perfil calcula a expectativa como função de `(config, index)`, não como constante: `slots = { (index, block) → shape }` para `index ∈ 0..num_hidden_layers`. Uniformidade é o caso degenerado. Regras: todo índice de `0..N-1` coberto exatamente uma vez por slot obrigatório; `layer.index ≥ N` é violação; `layer.block` fora da tabela do perfil é violação. Um perfil futuro pode declarar `hidden_size` por camada sem mudar o verificador.

### 4.6 Tensores escalares

`masked_bias` tem shape `[]` — rank 0. Hoje `parse_shape` recusa qualquer shape vazia, e portanto o formato **não consegue descrever** este tensor.

Proposta: em v3, `shape: []` é permitido **apenas** para `kind ∈ {derived_constant, auxiliary}`, com a obrigação de o predicado explicar o valor. Alternativa considerada e rejeitada: declará-lo `derived_absent` e ignorá-lo — os 2 bytes são o valor −∞, e ignorá-los abriria a porta para um arquivo com qualquer coisa nesse slot.

### 4.7 Buffers compartilhados entre camadas

Medido **[F]**: as 6 máscaras têm **o mesmo SHA-256** (`83dd5f1a…`), ou seja, seis cópias idênticas de 4 MiB.

```json
{"name": "gpt_neox.layers.3.attention.bias", "kind": "mask",
 "shape": [1,1,2048,2048], "dtype": "U8", "shared_group": "causal_mask",
 "predicate": {"kind": "causal_mask_tril"}}
```

Seis entradas físicas, um rótulo de grupo. Regra: todos os membros do grupo têm SHA-256, shape e dtype iguais; uma cópia divergente é violação (`shared_group`). Alternativa rejeitada: uma entrada única com lista de slots — quebraria a correspondência um-para-um entre entrada e intervalo de bytes.

---

## 5. Análise dos tensores específicos do corpus **[F]**

| Tensor | Medição (P0-4J) | Tratamento proposto |
|---|---|---|
| `attention.bias` `[1,1,2048,2048]` `U8` | apenas valores {0,1}; 2048/2048 linhas exatamente `1…1 0…0`; 6 cópias com o mesmo SHA-256 | `kind: mask`, predicado `causal_mask_tril`, `shared_group`, dtype `U8` declarado e verificado |
| `attention.masked_bias` `[]` `F16` | 2 bytes `0xfc00` = −∞ | `kind: derived_constant`, predicado `fp16_negative_infinity`, rank 0 permitido |
| `attention.rotary_emb.inv_freq` `[8]` `F16` | cada valor **exatamente** `fp16(1/10000^(2i/16))`; igual nas 6 camadas | `kind: derived_constant`, predicado `rope_inv_freq{base, dim}`, derivado de `rotary_pct` e `head_dim` |
| `query_key_value` `[1536,512]` | `1536 = 3 × 512`; viés `[1536]` | slot `self_attn.qkv` com `fusion` de 3 componentes |
| `embed_in` / `embed_out` | dois `[50304,512]`, payloads diferentes | dois slots com papéis distintos; atação verificada por conteúdo |
| 37 × `.bias` | 24 de atenção/MLP + 13 de norma | classe `bias` (24) e `norm`+`norm_component` (13) |

**O ponto que a P0-4J deixou aberto e este projeto fecha:** o nome `attention.bias` sugere um viés de atenção e é, de fato, uma máscara de 4 MiB. A defesa não é uma lista de nomes melhores — é o predicado de conteúdo, que só passa se os bytes forem um 0/1 triangular. Um vetor de pesos chamado `attention.bias` falha; uma máscara declarada como `matrix` falha por classe; uma máscara com um byte trocado falha por predicado (§9, controles).

---

## 6. Impressão digital GPT-NeoX proposta

### 6.1 Derivação

`hpsi-fp/gpt_neox/1`, derivada exclusivamente do `config.json`:

| Slot | Fórmula | Pythia-70m |
|---|---|---|
| `input_embedding` | `[vocab, hidden]`, papel `embedding_table`, eixo 0 | `[50304, 512]` |
| `output_head` | `[vocab, hidden]`, papel `output_embedding`, presente sse `tie_word_embeddings == false` | `[50304, 512]` |
| `final_norm.{weight,bias}` | `[hidden]` | `[512]` ×2 |
| `self_attn.qkv.weight` | `[3*hidden, hidden]`, fusão `[hidden]*3` no eixo 0 | `[1536, 512]` |
| `self_attn.qkv.bias` | `[3*hidden]`, mesma fusão | `[1536]` |
| `self_attn.o_proj` + `.bias` | `[hidden, hidden]` + `[hidden]` | `[512,512]` + `[512]` |
| `mlp.up_proj` + `.bias` | `[intermediate, hidden]` + `[intermediate]` | `[2048,512]` + `[2048]` |
| `mlp.down_proj` + `.bias` | `[hidden, intermediate]` + `[hidden]` | `[512,2048]` + `[512]` |
| `{input,post_attention}_layernorm.{weight,bias}` | `[hidden]` cada | `[512]` ×4 |
| `attention.causal_mask` | `[1,1,max_position_embeddings,max_position_embeddings]`, `U8`, predicado triangular | `[1,1,2048,2048]` |
| `attention.masked_bias` | `[]`, `F16`, predicado −∞ | `[]` |
| `attention.rotary_inv_freq` | `[rotary_dim/2]`, `F16`, `rotary_dim = int(head_dim * rotary_pct)` | `[8]` |

Cada camada: 15 slots. Total: `4 + 15 × num_hidden_layers` = **94** para 6 camadas.

### 6.2 Confronto com o censo real **[F]**

`verify.py derive` deriva os slots do `config.json` e compara com o cabeçalho do `model.safetensors`, incluindo nomes, shapes, dtypes e os três predicados:

```
slots derivados do config: 94
tensores no arquivo:        94
problemas:                  0
```

Zero diferenças — nem faltando, nem sobrando, nem com shape/dtype/predicado divergentes. E o documento proposto passa o verificador de referência com **0 violações e 0 achados**.

### 6.3 O que isso prova e o que não prova

Prova **[F]**: a fórmula de derivação é fechada para este artefato; as seis categorias bastam para descrever 94 tensores; os predicados são satisfeitos por bytes reais; a atar/desatar é decidida por conteúdo.

Não prova **[H]**: que a fórmula generalize para 410m/1b (não medidos); que outro checkpoint da família tenha a mesma política de buffers; que `pythia-70m` (não deduped) compartilhe o layout. Extrapolar de um artefato é exatamente o erro que a P0-4I proibiu.

---

## 7. Regras fail-closed **[D10]**

Toda divergência é **violação** (recusa). Só o bloco `rules` do manifesto pode rebaixar algo a achado, e achado nunca confirma nada.

| Condição | Código | Gravidade | Observação |
|---|---|---|---|
| tensor esperado ausente do manifesto | `missing_tensor` | violação | cobertura é obrigatória por slot |
| tensor esperado ausente do arquivo | `source_missing` | violação | manifesto descreve o que não existe |
| tensor extra no manifesto | `unexpected_tensor` | violação (`reject`) / achado (`report`) | regra da P0-4I-R1 |
| tensor no arquivo não descrito | `omitted_source_tensor` | violação (`require_all`) / achado | idem |
| shape divergente (manifesto ↔ perfil) | `shape` | violação | |
| shape divergente (arquivo ↔ manifesto) | `source_shape` | violação | |
| dtype divergente | `source_dtype` | violação | `U8` só onde o perfil diz máscara |
| nome repetido no manifesto | `duplicate_name` | violação | tempo de parse |
| payload repetido no mesmo slot | duplicata estrutural (v2) | violação | preservada como está |
| payload repetido em slots que o perfil exige distintos | `tied_mismatch` / `shared_group` | violação | embeddings não atados, cópias de máscara |
| buffer declarado como parâmetro | `parameter_class` + `kind` | violação | a classe vem do perfil |
| parâmetro declarado como buffer | `parameter_class` + `kind` | violação | simétrico |
| slot/camada/papel declarados errados | `layer`, `tensor_role`, `index_axis`, `norm_component` | violação | **nome não prova função** |
| fusão com splits que não somam o eixo | `fusion_splits` | violação | |
| fusão com componentes fora da ordem | `fusion_components` | violação | |
| predicado ausente/divergente no manifesto | `predicate_declared` | violação | o perfil manda; o manifesto ecoa |
| conteúdo que não satisfaz o predicado | `predicate` | violação | a única defesa contra arquivo forjado |
| digest do config divergente | `config_digest` | violação | config é a alegação |
| `fingerprint` desconhecido | `fingerprint_id` | violação | sem perfil, sem veredito |
| `require_predicates` falso | `rules` | violação | não se escapa do predicado por regra |

**Precedência entre as três fontes, sem maioria:** o **arquivo** é a evidência, o **config** é a alegação, o **manifesto** é a afirmação. Divergência entre quaisquer duas é violação; nunca se resolve escolhendo a que agrada.

---

## 8. Compatibilidade com Llama/SmolLM2

### 8.1 Estratégia: manifesto v3, não extensão do v2 **[D1]**

O v2 permanece **byte a byte** como está. A missão proíbe alterar os contratos v1/v2, e a P0-4G já fixou a doutrina: a política é versionada pelo manifesto, não pelo leitor. Consequência prática: um manifesto v2 continua sendo lido pelas mesmas regras, com os mesmos vereditos; o NeoX só é alcançável por um documento v3.

Evidência de que isso é verdade hoje **[F]**:

```
.tmp-phase4/phaseNeoXDesign/20-proposed-v3.json: RECUSADO: unsupported architecture manifest version 3
tests/fixtures/smollm2-135m-instruct.manifest.v2.json: ACEITO (2, 211 expectativas)
```

### 8.2 O que é reutilizado, o que generaliza, o que fica específico

| Categoria | Itens |
|---|---|
| **Reutilizado sem mudança** | `Entry` (superconjunto), `LayerSlot`, `Grouping`, `ManifestRules` + `check_manifest_rules`, `resolve_role` (P0-4G), serializador canônico, separação oracle/auditoria, arnês de fuzz, `HpsiFormatError` |
| **Generalizado** | `llama_config` → `profile_from_config(fingerprint, config)`; `MATRIX_BLOCKS`/`NORM_BLOCKS`/`expected_matrix_shape`/`validate_llama_fingerprint` → tabela de slots do perfil + `validate_fingerprint(profile, entries)`; gate `class/model_type` → registro de perfis; `ParameterClass` += `mask`, `constant`; `TensorRole` += `output_embedding`; `parse_shape` (rank 0 condicional) |
| **Fica específico de família** | vocabulário de blocos, fórmulas de shape, política de vieses, fusão padrão, política de embeddings, predicados de buffer |

O leitor fica genérico sobre perfis; **cada perfil é que é específico**. Um perfil novo não toca no leitor.

### 8.3 Prevenção de regressões

1. `manifest_v3.rs` como módulo novo; `manifest_v2.rs` intocado.
2. **Vereditos dourados**: o fixture SmolLM2 (211 expectativas) e os 15 seeds de `fuzz/regressions/manifests/` passam a ter saída congelada (estado, confiança, contagens) e a suíte falha se qualquer byte de veredito mudar.
3. Os 18 casos de `tests/fixtures/manifest_rules_cases.json` continuam válidos: as regras de correspondência não mudam.
4. Alvo de fuzz v2 mantém suas invariantes; alvo novo para v3 com as invariantes de §7.
5. Nenhuma dependência nova; `cargo deny` inalterado.

---

## 9. Protótipo e controles **[F]**

Para tornar a proposta verificável antes de qualquer implementação, o projeto inclui um protótipo **descartável** em `.tmp-phase4/phaseNeoXDesign/` (`profile.py`, `verify.py`, `controls.py`) — explicitamente não é código de produto e não entra no commit.

Ele implementa as três camadas de verificação:

1. **manifesto ↔ arquivo**: shape, dtype e SHA-256;
2. **manifesto ↔ perfil**: classe, `kind`, slot, papéis, eixo, componente de norma, fusão, eco do predicado;
3. **arquivo ↔ config**: predicado de conteúdo — a única camada capaz de detectar um arquivo forjado cujo manifesto é internamente coerente.

### 9.1 Controles executados: 25, todos aprovados

Rodados contra um modelo sintético minúsculo (2 camadas, `hidden 8`, 34 tensores) para exercitar predicados sem tocar no artefato autorizado, e contra o Pythia real para a derivação.

| Controle | O que tenta | Recusa observada |
|---|---|---|
| `mascara_como_matriz` | máscara declarada `matrix` | `parameter_class` |
| `mascara_como_auxiliar` | máscara declarada `auxiliary` (escape) | `parameter_class` |
| `mascara_como_norma` | máscara declarada `norm` | `parameter_class` |
| `mascara_sha_trocado` | SHA-256 de um peso no slot da máscara | `source_sha256` |
| `peso_no_lugar_da_mascara` | **arquivo** com bytes de peso no slot da máscara, manifesto coerente | `predicate`, `shared_group` |
| `mascara_shape_2d` | máscara `[8,8]` em vez de `[1,1,8,8]` | `shape`, `source_shape` |
| `mascara_camada_errada` | máscara da camada 0 declarada na camada 1 | `layer` |
| `mascara_sem_predicado` | omite o predicado exigido | `predicate_declared` |
| `predicado_enfraquecido` | predicado `none` | `predicate_declared` |
| `mascara_divergente` | uma das cópias compartilhadas com 1 byte trocado | `predicate`, `shared_group` |
| `qkv_como_q_proj` | QKV `[24,8]` declarado `[8,8]` | `shape`, `source_shape` |
| `qkv_splits_errados` | splits `[8,8,4]` num eixo de 24 | `fusion_splits` |
| `qkv_componentes_errados` | componentes `[query,key]` | `fusion_components` |
| `escalar_como_rank1` | `masked_bias` declarado `[1]` | `shape`, `source_shape` |
| `inv_freq_sha_trocado` | SHA-256 de outro tensor | `source_sha256` |
| `inv_freq_forjado_no_arquivo` | arquivo com `inv_freq = 0.5` | `predicate` |
| `bias_ausente` | um viés de MLP fora do manifesto | `missing_tensor`, `omitted_source_tensor` |
| `tensor_extra` | tensor fora do perfil | `unexpected_tensor`, `source_missing` |
| `norm_como_bias` | peso de LayerNorm declarado `bias` | `parameter_class` |
| `campo_do_config` | `config_sha256` trocado | `config_digest` |
| `perfil_trocado` | `fingerprint` de outra família | `fingerprint_id` |
| `regra_desligada` | `require_predicates: false` | `rules` |
| `duplicata` | mesma entrada duas vezes | `duplicate_name` |
| `atado_com_cabeca_extra` | config atado, cabeça separada | `tied_mismatch`/`unexpected_tensor` |
| `nao_atado_payload_igual` | config não atado, embeddings idênticos | `tied_mismatch`, `source_sha256` |

**A prova pedida pela missão** — "uma máscara causal não pode ser aceita como matriz de pesos" — aparece em três direções independentes: declarada como `matrix` (classe), com shape de matriz (shape), e com bytes de peso no seu lugar (predicado). A recíproca também: um peso não pode ser aceito como máscara, porque o predicado triangular falha.

**Controles positivos**: o modelo sintético (34 tensores, `tied=false`), o variante atado (33), e o Pythia real (94) passam com 0 violações. Sem eles, os negativos não provariam nada.

---

## 10. Alterações futuras necessárias

| # | Arquivo | Mudança | Tamanho |
|---|---|---|---|
| 1 | `crates/hpsi-ops/src/orientation/manifest_v3.rs` (novo) | esquema v3: `kind`, `mask`/`constant`, `norm_component`, `fusion`, `tied_with`, `shared_group`, `predicate`, rank 0 condicional, `architecture.fingerprint`/`config_sha256` | M |
| 2 | `crates/hpsi-ops/src/orientation/fingerprint.rs` (novo) | `Profile` (tabela de slots por `(config, index)`), `validate_fingerprint`, predicados como funções puras sobre bytes | M |
| 3 | `crates/hpsi-ops/src/orientation/profiles/gpt_neox.rs` (novo) | perfil `hpsi-fp/gpt_neox/1` | S |
| 4 | `crates/hpsi-ops/src/orientation/profiles/llama.rs` (novo) | perfil Llama expresso na mesma forma (sem mudar o v2, que não o usa) | M |
| 5 | `crates/hpsi-ops/src/orientation.rs` | `TensorRole::OutputEmbedding`; despacho por versão no audit; auditoria relata perfis | S |
| 6 | `apps/hpsi-cli/src/orientation.rs` | linha `fingerprint summary:` com perfil, `kind` counts, violações por código | S |
| 7 | `tools/architecture_manifest_from_safetensors.py` | mapa por perfil em vez de constantes; `--fingerprint` explícito | M |
| 8 | `tools/audit_hpsi_container.py` | espelho Python do v3 e dos predicados | M |
| 9 | `fuzz/fuzz_targets/fuzz_manifest_v3.rs` + corpus v3 | invariantes de §7 | M |
| 10 | `fuzz/regressions/manifests/v3/` | seeds v3, incluindo forjados (máscara com peso, splits errados) | S |

Sem dependências novas. Sem tocar em `crates/hpsi-format`.

---

## 11. Riscos

| # | Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|---|
| R1 | Dois leitores (v2/v3) divergem com o tempo | média | alto | esquema comum extraído; testes diferenciais de veredito dourado; revisão que exija o mesmo comportamento para documentos equivalentes |
| R2 | Fórmula de derivação errada para outra variante da família | média | alto | `derive` contra artefato real obrigatório antes de declarar perfil; teste de propriedade sobre configs sintéticos |
| R3 | Predicado rígido demais (máscara não triangular legítima) | baixa | médio | perfil versionado; política de `violation` vs `finding` decidida por perfil (§D4) |
| R4 | `inv_freq` exato em fp16 é frágil | média | médio | exatidão bit a bit só para o dtype declarado; qualquer coisa diferente exige perfil novo (§D5) |
| R5 | A máscara é 15 % do arquivo; descrevê-la custa 6 SHA-256 de 4 MiB | certa | baixo | custo medido é trivial; o benefício é identidade completa |
| R6 | Produtor que deduplica a máscara por offset | média | médio | perfil deve aceitar os dois layouts (§D8) |
| R7 | Estender o manifesto vira caminho para um loader | média | alto | `fusion` é descritivo; nenhuma operação de carga entra no formato (§D3) |
| R8 | Vieses como constante de família quebra outra variante | média | médio | versionar o perfil; recusa é fail-closed |
| R9 | Escopo: suportar 410m/1b sem artefato para validar | alta | médio | declarar suporte só por família validada, tamanho a tamanho |

---

## 12. Matriz de testes

| # | Cenário | Tipo | Onde | Esperado |
|---|---|---|---|---|
| T1 | perfil derivado == censo Pythia (94/94) | positivo | Rust + Python | 0 problemas |
| T2 | documento v3 real verifica com 0 violações | positivo | Rust + CLI | exit 0 |
| T3 | v2 SmolLM2 inalterado (211, todos os contadores) | regressão | Rust + Python | veredito idêntico ao dourado |
| T4 | 15 seeds v1/v2 inalterados | regressão | Rust + Python | vereditos idênticos |
| T5 | 18 casos de regras inalterados | regressão | Rust + Python | idênticos |
| T6 | máscara declarada `matrix`/`auxiliary`/`norm` | negativo | Rust + Python | `parameter_class` |
| T7 | arquivo com peso no lugar da máscara | negativo | Rust + Python | `predicate` |
| T8 | máscara com 1 byte alterado | negativo | Rust + Python | `predicate` |
| T9 | máscara de uma camada diferente das outras | negativo | Rust + Python | `shared_group` |
| T10 | QKV com shape de `q_proj` | negativo | Rust + Python | `shape` |
| T11 | QKV com splits que não somam | negativo | Rust + Python | `fusion_splits` |
| T12 | `masked_bias` declarado `[1]` | negativo | Rust + Python | `shape` |
| T13 | `inv_freq` fora da forma fechada | negativo | Rust + Python | `predicate` |
| T14 | viés ausente / tensor extra | negativo | Rust + Python | `missing_tensor` / `unexpected_tensor` |
| T15 | config atado com cabeça, e não atado com payloads iguais | negativo | Rust + Python | `tied_mismatch` |
| T16 | `require_predicates: false` | negativo | Rust + Python | `rules` |
| T17 | documento v3 com `fingerprint` desconhecido | negativo | Rust + Python | `fingerprint_id` |
| T18 | documento v3 num leitor v2 | negativo | Rust | recusa por versão |
| T19 | tabela compartilhada Rust/Python para v3 (padrão `manifest_rules_cases.json`) | paridade | ambos | listas de violações idênticas |
| T20 | fuzz v3: nenhuma entrada produz pânico ou veredito fora das invariantes | fuzz | ASAN | 0 crashes |
| T21 | gerador v3 determinístico (duas execuções, mesmo SHA-256) | determinismo | Python | bytes idênticos |
| T22 | `--verify` do gerador contra o documento emitido | positivo | Python | exit 0 |

Os controles T6–T17 já foram executados no protótipo (§9.1); a implementação deve reproduzi-los como testes permanentes, não como experimentos.

---

## 13. Critérios objetivos de aceitação

A fase de implementação só pode declarar suporte a GPT-NeoX quando **todos** forem verdadeiros e demonstráveis:

1. `derive_profile(config)` produz exatamente `4 + 15 × num_hidden_layers` slots e **zero** diferenças contra o artefato real.
2. Container real + manifesto real: `verify` exit 0, 0 violações, 0 achados; `inspect` mostra contagens por `kind` (76/6/12).
3. Os 12 controles negativos T6–T17 produzem cada um o código previsto e exit code não-zero.
4. Vereditos dourados de SmolLM2 (211) e dos 15 seeds permanecem **byte a byte** idênticos.
5. Um documento v2 com `gpt_neox` continua recusado; um documento v3 com `llama` é recusado por `fingerprint_id`.
6. Duas execuções do gerador em máquinas/ambientes diferentes produzem o mesmo SHA-256.
7. `cargo fmt`, `clippy -D warnings`, `pytest`, `unittest`, `compileall`, `cargo deny` e `fuzz build` em exit 0, sem dependência nova.
8. Fuzz v3 com campanha ≥ 60 s: 0 crashes, 0 timeouts, 0 artefatos.
9. O relatório declara explicitamente **quais tamanhos** da família foram validados e quais não.
10. Nenhuma alteração em `crates/hpsi-format` nem no comportamento v1/v2 (confirmado por dourados).

---

## 14. Estimativa de complexidade **[H]**

Estimativas, não compromissos; ordens de grandeza relativas entre si.

| Área | Tamanho | Dias (faixa) | Comentário |
|---|---|---|---|
| Esquema v3 + parser | M | 3–5 | o maior risco é duplicação do v2 (R1) |
| Registro de perfis + `validate_fingerprint` | M | 3–4 | abstração central |
| Perfil GPT-NeoX | S | 1–2 | a derivação já está pronta e verificada |
| Perfil Llama na nova forma (sem tocar v2) | M | 2–3 | opcional nesta fase, necessário para coerência |
| Gerador por perfil | M | 3–4 | o mapa nome→slot deixa de ser constante |
| Espelho Python (v3 + predicados) | M | 3–4 | paridade é obrigatória, não desejável |
| Superfície de testes (22 casos + dourados) | L | 5–7 | **dominante**; é o que sustenta o veredito |
| Fuzz v3 + corpus | M | 2–3 | reutiliza o arnês |
| Documentação e auditoria | S | 1–2 | |
| **Total** | | **23–34 dias** | ~70 % é verificação, não escrita de features |

Alternativa de escopo reduzido **[R]**: entregar apenas esquema v3 + perfil NeoX + testes T1/T2/T6–T17, deixando o perfil Llama na nova forma para depois. Reduz para ~16–22 dias, ao custo de dois caminhos de descrição conviventes por mais tempo (R1 sobe).

---

## 15. Decisões que exigem aprovação **[D]**

| # | Decisão | Recomendação | Custo da alternativa |
|---|---|---|---|
| **D1** | Manifesto **v3** em vez de estender v2 | v3 | estender v2 violaria a proibição de alterar contratos e quebraria dourados |
| **D2** | Rank 0 permitido só em `constant`/`auxiliary` | sim, em v3 | sem isso o Pythia não é representável; liberar rank 0 em `matrix` seria frouxo |
| **D3** | Fusão descritiva numa entrada vs três entradas lógicas | uma entrada + `fusion` | três entradas exigem semântica de carga no formato |
| **D4** | Predicado de máscara: violação ou achado | violação para `causal_mask_tril`; perfil pode declarar outro predicado | achado aceitaria arquivo forjado com aviso |
| **D5** | Exatidão bit a bit em `inv_freq` | sim, no dtype declarado | tolerância é política nova e precisa de justificativa por perfil |
| **D6** | Política de vieses como constante de família | sim | depender das flags do config deixaria estes 37 vieses invisíveis |
| **D7** | `derived_absent` no esquema | sim, mesmo sem uso hoje | sem ele o perfil não sabe exigir ausência |
| **D8** | Máscara deduplicada por offset: aceitar? | aceitar os dois layouts, com `shared_group` | aceitar só um obriga conversão de arquivo |
| **D9** | Descrever a máscara de 4 MiB (15 % do arquivo) | sim | ignorá-la perde identidade sobre 25 MB |
| **D10** | Gravidade padrão: tudo violação, `rules` só rebaixa | sim | manter a doutrina da P0-4I-R1 |
| **D11** | Escopo de família: só tamanhos validados | sim | declarar suporte a 410m/1b sem artefato é extrapolação |
| **D12** | Perfil Llama na nova forma agora ou depois | depois (escopo reduzido) | dois caminhos conviventes por mais tempo |

---

## 16. Recomendações **[R]**

1. **Aprovar D1–D11 e D12 como escopo reduzido** antes de qualquer implementação; a fase seguinte deve ser "esquema v3 + perfil NeoX + testes", não "suporte a GPT-NeoX".
2. **Tratar a impressão digital como dado versionado**, não como código por família: `hpsi-fp/<família>/<versão>` no manifesto, tabela fora do leitor.
3. **Manter os três planos de verificação separados** (identidade, função, conteúdo). Colapsá-los é o caminho mais curto para aceitar um arquivo forjado coerente.
4. **Promover o protótipo a especificação executável**: os 25 controles viram testes permanentes, não experimentos descartáveis.
5. **Não declarar suporte antes do critério §13**: até lá o CLI deve continuar dizendo `unsupported` para `gpt_neox`, e o teste T18 deve garantir isso.
6. **Registrar o custo real de `attention.bias`**: 25 MB de 166 MB são máscara; um manifesto que a descreve tem 39 KB — barato, e sem ele a identidade fica incompleta.
7. **Reavaliar P0-4J §7 à luz deste projeto**: as decisões D1–D7 daquela fase estão respondidas aqui, exceto a escolha de família seguinte.

---

## 17. Limitações

1. **Um artefato real.** A derivação foi validada em `pythia-70m-deduped` @ `e93a9faa`. Nenhum outro tamanho ou variante foi medido.
2. **Protótipo, não implementação.** As regras de §7 foram exercitadas sobre um modelo sintético e sobre o real, mas em Python e fora do produto; nenhuma linha de Rust as implementa.
3. **Predicados de conteúdo** cobrem os três buffers observados; um perfil futuro com outro buffer exigirá um predicado novo.
4. **`[H]` sobre 410m/1b**: mesmas fórmulas, camadas diferentes — plausível, não medido.
5. **Estimativas de §14** são ordens de grandeza, não compromissos de cronograma.
6. **Sem avaliação de desempenho**: descrever 94 tensores e hashear 166 MB é custo de importação, não medido aqui.

---

## 18. Git **[F]**

| Item | Estado |
|---|---|
| Código de produto alterado | nenhum (`git status` sem arquivos rastreados modificados antes do commit) |
| Arquivos preparados | apenas `docs/audits/2026-11-16-hpsi-p04k-gpt-neox-design.md` |
| Evidências | `.tmp-phase4/phaseNeoXDesign/`, não rastreadas |
| `git add -A` | não usado |
| Branch nova | não criada (a estratégia da fase é uma branch por fase, e este commit é só documentação) |

---

## 19. Conclusão

**[F]** A proposta é verificável: o perfil derivado do `config.json` casa **94 de 94** tensores do artefato real, sem uma única diferença de nome, shape, dtype ou predicado; o documento v3 proposto tem 94 entradas, 39 KB, e passa o verificador de referência com zero violações; 25 controles negativos são recusados, cada um com o código previsto, incluindo os três que atacam a fronteira máscara/peso.

**[F]** Nada disso altera o produto: o parser atual recusa o documento proposto por versão, o fixture v2 do SmolLM2 continua com as mesmas 211 expectativas, e nenhum arquivo rastreado foi tocado.

**[D]** O que falta é decisão, não descoberta: D1–D12. Com elas aprovadas, a implementação tem escopo fechado, critérios objetivos de aceitação e uma matriz de 22 testes herdada dos 25 controles já executados.

**GPT-NeoX permanece UNSUPPORTED até que §13 esteja integralmente satisfeito** — e é isso que este projeto entrega: a condição de possibilidade de suportá-lo sem que o HPSI passe a aceitar o que não verificou.
