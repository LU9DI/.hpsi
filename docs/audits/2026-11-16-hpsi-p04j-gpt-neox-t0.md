# HPSI — P0-4J: segunda arquitetura real (GPT-NeoX)

**Data:** 2026-11-16
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de referência:** `6bbc20e9c260fd1b18d9bd3fbaa163707de8a1c1` (`6bbc20e`)
**Modelo:** `EleutherAI/pythia-70m-deduped` @ `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`
**Natureza:** medição. Nenhuma linha de código de produto foi alterada, nenhum peso ou container foi modificado, nenhum decoder ou runtime de inferência foi implementado, nenhum benchmark foi executado. Sem push, merge, tag, release, publicação ou deploy. P0-4K não iniciada.

**Veredito: UNSUPPORTED.** GPT-NeoX está fora da impressão digital implementada, e as duas ferramentas o recusam — o gerador antes de escrever qualquer byte, o validador v2 em dez pontos distintos, cada um com diagnóstico próprio. "UNSUPPORTED" aqui significa *fora do que está implementado e recusado corretamente*, não *falha das ferramentas*.

---

## 0. Convenções

| Marca | Significado |
|---|---|
| **[F]** | fato medido nesta fase, com comando e saída preservados em `.tmp-phase4/phaseNeoX/` |
| **[H]** | hipótese: interpretação plausível de um fato, não verificada aqui |
| **[D]** | decisão pendente: exige escolha humana ou de fase posterior |
| **[R]** | recomendação |

---

## 1. Pré-check **[F]**

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD completo | `6bbc20e9c260fd1b18d9bd3fbaa163707de8a1c1` — corresponde ao HEAD de referência informado |
| Árvore rastreada | limpa (`git status --porcelain` sem entradas além de `??`) |
| Índice / staged | vazio (`git diff --cached --name-status` sem saída) |
| Não rastreados | 45 preservados; nenhum removido, nenhum `reset`/`clean`/`checkout`/`restore`/`rebase` executado |
| Histórico | `6bbc20e` docs P0-4I-R1 → `aeca0eb` regras → `5fda36a` docs P0-4I |

Nenhuma divergência inesperada.

---

## 2. Download autorizado **[F]**

Diretório `%TEMP%\hpsi-p04j-pythia70m`. Apenas os dois arquivos permitidos, por `curl` direto contra a revisão imutável — nenhum cliente Hugging Face, nenhum `trust_remote_code`, nenhum código remoto executado.

| Arquivo | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 567 | `002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43` |
| `model.safetensors` | 166 029 852 | `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` |

O SHA-256 do modelo é **idêntico ao esperado** fornecido na missão. Isso identifica os bytes por conteúdo, independentemente do caminho de CDN usado no redirecionamento.

**Revisão efetivamente usada:** `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, no caminho da requisição; o `config.json` resolveu para o cache da API dessa mesma revisão (`/api/resolve-cache/models/EleutherAI/pythia-70m-deduped/e93a9f…/config.json`), e o `model.safetensors` para uma URL de CDN endereçada por conteúdo, cujo payload casa o SHA-256 acima.

**Integridade Safetensors:** `8 + 10 664 (cabeçalho) + 166 019 180 (dados) = 166 029 852` — igual ao tamanho do arquivo, logo não há truncamento nem cauda extra. `__metadata__ = {"format": "pt"}`. Cabeçalho bruto: 10 664 bytes, SHA-256 `fe9aa9eedef3fa614cef8159495e8a54bd111f3217324c5fb29463bed02b403b`.

**Arquivos adicionais baixados:** nenhum. O diretório contém exatamente os dois arquivos; `~/.cache/huggingface` não existe (nenhum downloader do ecossistema HF foi usado). Tokenizer não foi baixado.

---

## 3. Censo arquitetural **[F]**

Leitura apenas do cabeçalho JSON e dos deslocamentos; nenhum peso foi interpretado como tensor, nenhum runtime carregou o modelo.

### 3.1 Totais

| Métrica | Valor |
|---|---|
| Tensores | **94** |
| dtypes | 88 `F16` + 6 `U8` |
| Elementos de peso (parâmetros) | **70 426 624** |
| Elementos de buffer não-peso | 25 165 878 |
| Bytes de peso | 140 853 248 |
| Bytes de buffer | 25 165 932 |
| Camadas | 6 (índices 0–5, uniformes) |
| Tensores por camada | 15 (14 `F16` + 1 `U8`) |
| Tensores globais | 4 (`embed_in`, `embed_out`, `final_layer_norm.weight`, `.bias`) |

84,84 % dos bytes de dados são peso (140 853 248 de 166 019 180); os 15,16 % restantes são quase inteiramente as seis cópias da mesma máscara causal, mais o cabeçalho (ver 3.3).

### 3.2 Inventário completo

Cada padrão abaixo aparece com `N` = 0…5, de forma uniforme; portanto esta tabela descreve os 94 tensores integralmente.

| Padrão de nome | n | dtype | shape | elementos |
|---|---:|---|---|---:|
| `gpt_neox.embed_in.weight` | 1 | F16 | `[50304, 512]` | 25 755 648 |
| `embed_out.weight` | 1 | F16 | `[50304, 512]` | 25 755 648 |
| `gpt_neox.final_layer_norm.weight` | 1 | F16 | `[512]` | 512 |
| `gpt_neox.final_layer_norm.bias` | 1 | F16 | `[512]` | 512 |
| `gpt_neox.layers.{N}.attention.query_key_value.weight` | 6 | F16 | `[1536, 512]` | 4 718 592 |
| `gpt_neox.layers.{N}.attention.query_key_value.bias` | 6 | F16 | `[1536]` | 9 216 |
| `gpt_neox.layers.{N}.attention.dense.weight` | 6 | F16 | `[512, 512]` | 1 572 864 |
| `gpt_neox.layers.{N}.attention.dense.bias` | 6 | F16 | `[512]` | 3 072 |
| `gpt_neox.layers.{N}.mlp.dense_h_to_4h.weight` | 6 | F16 | `[2048, 512]` | 6 291 456 |
| `gpt_neox.layers.{N}.mlp.dense_h_to_4h.bias` | 6 | F16 | `[2048]` | 12 288 |
| `gpt_neox.layers.{N}.mlp.dense_4h_to_h.weight` | 6 | F16 | `[512, 2048]` | 6 291 456 |
| `gpt_neox.layers.{N}.mlp.dense_4h_to_h.bias` | 6 | F16 | `[512]` | 3 072 |
| `gpt_neox.layers.{N}.input_layernorm.weight` | 6 | F16 | `[512]` | 3 072 |
| `gpt_neox.layers.{N}.input_layernorm.bias` | 6 | F16 | `[512]` | 3 072 |
| `gpt_neox.layers.{N}.post_attention_layernorm.weight` | 6 | F16 | `[512]` | 3 072 |
| `gpt_neox.layers.{N}.post_attention_layernorm.bias` | 6 | F16 | `[512]` | 3 072 |
| `gpt_neox.layers.{N}.attention.bias` | 6 | **U8** | `[1, 1, 2048, 2048]` | 25 165 824 |
| `gpt_neox.layers.{N}.attention.masked_bias` | 6 | F16 | `[]` (rank 0) | 6 |
| `gpt_neox.layers.{N}.attention.rotary_emb.inv_freq` | 6 | F16 | `[8]` | 48 |

Shapes por rank: 26 rank-2, 56 rank-1, 6 rank-0, 6 rank-4.

### 3.3 O que os tensores não-peso são, por medição

**[F]** `attention.bias` (6 × 4 MiB `U8`): o payload contém **apenas** os valores `{0, 1}`; verificação linha a linha das 2048 linhas: **0 divergências** de `b"\x01"*(row+1) + b"\x00"*(2048-row-1)` — é exatamente a metade triangular inferior inclusiva de uma matriz 2048×2048. As seis cópias têm o **mesmo SHA-256** (1 digest distinto em 6): são seis materializações do mesmo buffer, não seis dados distintos.

**[F]** `masked_bias` (6 escalares `F16`): 2 bytes, `0xfc00` = **−∞** em fp16. Também idênticos entre camadas.

**[F]** `rotary_emb.inv_freq` (6 × 8 `F16`): cada valor é **exatamente** `fp16(1 / 10000^(2i/16))` para `i = 0…7` — conferido valor a valor contra o arredondamento fp16 do valor exato, todos iguais; idênticos entre camadas. Com `hidden_size / num_attention_heads = 64` de `head_dim` e `rotary_pct = 0.25`, a dimensão rotativa é 16 e o buffer tem 8 pares.

**[F]** `embed_in` e `embed_out` são rank-2 `[50304, 512]` com payloads **diferentes** (sha256 `15f587c4…` × `06f88466…`): não há peso compartilhado, coerente com `tie_word_embeddings: false`. Os dois embeddings somam 51 511 296 elementos, **73,14 %** de todos os parâmetros do modelo.

**[F]** QKV é **fundido**: um único `query_key_value.weight [1536, 512]` com `1536 = 3 × 512` e um único `query_key_value.bias [1536]`. Não existem `q_proj`, `k_proj`, `v_proj` separados.

**[F]** Há **37 tensores `.bias`**: 24 de atenção e MLP (4 por camada) e 13 de norma (2 por camada + 1 final). As normas são LayerNorm (peso **e** viés), não RMSNorm.

### 3.4 Censo contra `config.json`

| Afirmação do config | Como foi medido | Resultado |
|---|---|---|
| `architectures: ["GPTNeoXForCausalLM"]`, `model_type: "gpt_neox"` | 90 nomes `gpt_neox.*` + `embed_out.weight` | consistente com a família GPT-NeoX do HF; **nenhum** nome é de Llama |
| `hidden_size: 512` | normas `[512]`, coluna QKV 512, `attention.dense` 512×512, entrada do MLP 512 | confere |
| `intermediate_size: 2048` | `h_to_4h [2048, 512]`, `4h_to_h [512, 2048]` | confere |
| `num_hidden_layers: 6` | índices 0–5 completos e uniformes | confere |
| `num_attention_heads: 8` | QKV tem `3 × 512` linhas ⇒ `head_dim 64`; `inv_freq` tem 8 pares ⇒ rotação em 16 de 64 | confere (head_dim inferido, não declarado) |
| `vocab_size: 50304` | ambos os embeddings `[50304, 512]` | confere |
| `max_position_embeddings: 2048` | máscara `[1, 1, 2048, 2048]` | confere |
| `torch_dtype: "float16"` | 88 `F16`; **6 `U8`** | confere para os pesos; **não** para os buffers |
| `tie_word_embeddings: false` | payloads dos dois embeddings diferem | confere, por conteúdo |
| `rotary_pct: 0.25` + `rotary_emb_base: 10000` | `inv_freq` = `fp16(1/10000^(2i/16))` | confere |
| `hidden_act: "gelu"` | não observável no cabeçalho | **[H]** |
| `use_parallel_residual: true` | não observável no cabeçalho | **[H]** |
| *(não há `attention_bias` nem `mlp_bias`)* | existem 37 tensores `.bias` | **contradição de vocabulário**: o config não declara os vieses que o arquivo contém |

A última linha é material: um verificador que decida por *flags* do config (`attention_bias: true` ⇒ recusar) não vê nada neste config — as chaves não existem na versão do `transformers` que o gerou. A única detecção confiável dos vieses é no nível dos tensores (§5, sonda F).

**Estruturas não previstas:** tensores rank-0 (6), tensores rank-4 (6), dtype `U8` (6) e buffers derivados (`inv_freq`) não têm precedente em nenhum manifesto do repositório.

---

## 4. Teste do gerador atual **[F]**

Comando exatamente como a missão especifica, gerador **não modificado**:

```
python tools/architecture_manifest_from_safetensors.py \
  --safetensors model.safetensors --config config.json \
  --model-id EleutherAI/pythia-70m-deduped \
  --revision e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
  --license apache-2.0 \
  --output .tmp-phase4/phaseNeoX/pythia70m.manifest.v2.json
```

| Pergunta da missão | Resposta medida |
|---|---|
| GPT-NeoX é suportado? | **Não.** `exit 2`, mensagem `embed_out.weight: unsupported tensor name; this generator covers Llama embedding, per-layer projections and norms, and the final norm` |
| O gerador recusa corretamente? | **Sim.** Recusa antes de escrever: nenhum arquivo foi criado no caminho de saída (verificado com `ls`), nenhum arquivo parcial |
| Existe classificação incorreta? | **Não.** Sonda nome a nome: **0 de 94** tensores aceitos pelo classificador |
| Existe aceitação indevida? | **Não** no caminho v2. No caminho v1, ver §4.2 |
| O que impede? | O mapa nome→slot é literalmente de Llama (§4.1) |

### 4.1 A sonda nome a nome

`21-classify-probe.py` chama `_classify()` para cada um dos 94 nomes observados com a shape real:

```
tensores observados: 94
aceitos pelo classificador atual: 0
recusados: 94
=== recusas por motivo ===
 94x  unsupported tensor name; this generator covers Llama embedding, per-layer projections and …
```

Nenhum nome é aceito por acidente, nenhum é aceito com classe errada: a recusa é total e uniforme. O gerador exige `model.embed_tokens.weight`, `model.norm.weight` e `model.layers.N.<bloco>.weight`; **nenhum** dos 94 nomes do NeoX começa por `model.`, e os blocos que existem (`attention.dense`, `mlp.dense_h_to_4h`, …) não estão na lista de blocos.

Uma sutileza medida separadamente: `load_config()` **aceita** este `config.json` — a validação de config do gerador é agnóstica de arquitetura e só exige `model_type`, exatamente uma `architectures` e `num_hidden_layers` ≤ 512. Portanto **a recusa vem inteiramente do mapa nome→slot**, não de uma checagem de arquitetura no config. Não há, hoje, nenhuma verificação que diga "esta família não é suportada" antes de olhar os tensores.

### 4.2 O caminho v1 não verifica arquitetura **[F]**

Sonda complementar: um manifesto **v1** (que por definição não tem impressão digital) aceita os tensores do NeoX:

| Entrada v1 | Resultado |
|---|---|
| `…query_key_value.weight` `[1536,512]` como `linear_out_in` + `linear_projection` | aceito |
| `…mlp.dense_4h_to_h.weight` como `linear_out_in` + `linear_projection` | aceito |
| `…attention.bias` (**U8 rank-4, uma máscara**) como `linear_out_in` | **aceito** |
| `…masked_bias` (rank 0) como papel `other` | aceito |
| `…rotary_emb.inv_freq` como papel `other` | aceito |
| `…input_layernorm.bias` como papel `other` | aceito |

Isso não é defeito do v1: o v1 nunca prometeu verificar arquitetura, e o papel `other` existe justamente como escape. Mas é um fato que precisa estar escrito: **"container auditado" não implica "arquitetura verificada"**. Só o v2 tem impressão digital, e é ele que recusa o NeoX. Um manifesto v1 pode declarar uma orientação linear para uma máscara de 4 MiB e a ferramenta aceita — porque está apenas registrando uma afirmação, não verificando-a.

---

## 5. Onde a impressão digital Llama pára **[F]**

Sondas sobre o validador v2 (`ArchitectureOracle.load_document`, sem I/O), cada uma usando os valores **reais** do config e as shapes **reais** do censo. A–C variam só o necessário para destravar a etapa anterior; D–J mostram a recusa do tensor por classe/shape. Os nomes de slot em G e J são hipóteses de encaixe ("e se este tensor fosse declarado neste slot?"), não afirmações de que o NeoX seja Llama.

| # | O que se declarou | Recusa |
|---|---|---|
| A | bloco real `GPTNeoXForCausalLM` / `gpt_neox` | `unsupported architecture for the structural fingerprint: GPTNeoXForCausalLM/gpt_neox; only LlamaForCausalLM/llama is implemented` |
| B | classe forçada a Llama, config real | `architecture.config.num_key_value_heads must be a positive integer` (a chave **não existe** neste config) |
| C | + `num_key_value_heads = 8` | `unsupported fingerprint: untied output heads are not implemented` (`tie_word_embeddings: false`) |
| D | + `tie_word_embeddings = true` | `architecture manifest must declare exactly one embedding and one final norm` |
| E | + os dois embeddings reais | `architecture manifest declares more than one embedding` |
| F | bias real `attention.dense.bias [512]` como classe `bias` | `parameter_class bias is not part of the Llama fingerprint` |
| G | QKV fundido `[1536, 512]` no slot `self_attn.q_proj` | `shape [1536, 512] does not match the [512, 512] required by self_attn.q_proj` |
| H | `masked_bias` escalar | `` `shape` must be 1..=8 positive integers `` — rank 0 não é representável no formato |
| H2 | `attention.bias` `U8 [1,1,2048,2048]` | `dtype U8 does not match architecture.config.torch_dtype (F16)` |
| I | `rotary_emb.inv_freq [8]` como `auxiliary` | `parameter_class auxiliary is not part of the Llama fingerprint` |
| J | `input_layernorm.bias [512]` como `norm` | `architecture manifest declares more than one final norm` (norma de camada sem `layer` colide com a norma final) |

Nenhuma sonda foi aceita, e **cada uma recusa por um motivo diferente** — o que mostra que a incompatibilidade não é uma linha a remover, mas um conjunto de suposições independentes:

| Suposição do fingerprint | Situação no NeoX |
|---|---|
| `class == LlamaForCausalLM` e `model_type == "llama"` | `GPTNeoXForCausalLM` / `gpt_neox` |
| `num_key_value_heads` obrigatório no config | ausente (o modelo nem tem GQA) |
| `tie_word_embeddings: true` | `false`, com dois embeddings distintos e 73 % dos parâmetros neles |
| exatamente um embedding, exatamente uma norma final | dois embeddings; normas de camada com viés |
| sete blocos de matriz fixos por camada (`q,k,v,o,gate,up,down`) | quatro matrizes por camada, com QKV fundido e MLP de duas camadas |
| shapes derivadas de `hidden`/`intermediate`/`kv_dim` | `[1536, 512]` não corresponde a nenhum slot |
| nenhum viés (nem de atenção, nem de MLP, nem de norma) | 37 tensores `.bias` |
| só classes `matrix`, `embedding_matrix`, `norm` | precisa de `bias`, `auxiliary` e rank 0 |
| todos os tensores no dtype do config | 6 tensores `U8` |
| toda entrada tem shape 1..=8 dimensões positivas | `masked_bias` é rank 0 |

Vale registrar o que **não** foi impedimento: todas as matrizes do NeoX são rank 2, e a orientação `linear_out_in` (linhas = saídas) descreve corretamente QKV, `attention.dense` e as duas do MLP. A noção de orientação sobrevive à troca de família; o que não sobrevive é o vocabulário de slots e as suposições sobre embeddings/vieses/buffers.

---

## 6. Hipóteses **[H]**

Nenhuma destas foi verificada nesta fase; ficam registradas para não serem confundidas com fatos.

1. **H1** — `attention.bias` é o buffer `tril(ones((2048,2048), uint8)).view(1,1,2048,2048)` do `GPTNeoXAttention` do HF. Os bytes são consistentes (0/1, triangular inferior, idêntico entre camadas), mas nenhum código do repositório de origem foi lido nem executado.
2. **H2** — `masked_bias` é `torch.tensor(-1e9)`, que satura para −∞ ao ser gravado em fp16. Medido: −∞. A origem do valor é conjectura.
3. **H3** — `use_parallel_residual: true` significa que atenção e MLP leem a *mesma* norma de entrada, o que tornaria uma das duas LayerNorms por camada parcialmente redundante na topologia. Não é observável no cabeçalho.
4. **H4** — `hidden_act: "gelu"` descreve MLP de duas camadas com GELU. Não observável no cabeçalho.
5. **H5** — a ausência de `attention_bias`/`mlp_bias` no config indica que o checkpoint veio de um `transformers` anterior à introdução dessas flags (`transformers_version: 4.24.0`). Consequência: qualquer gate baseado nessas flags é inútil para esta família.

---

## 7. Decisões pendentes **[D]**

1. **D1 — Buffers entram no manifesto?** As seis máscaras de 4 MiB são 15 % do arquivo e não são parâmetros. Descrevê-las exige rank 0/4, dtype `U8` e uma classe de buffer; ignorá-las exige uma regra explícita ("tensores que não são parâmetros não são descritos"), porque hoje a regra `require_all_source_tensors: true` as tornaria violações.
2. **D2 — Rank 0.** O formato exige 1..=8 dimensões positivas. Aceitar escalares é mudança de formato; recusá-los é uma limitação permanente a documentar.
3. **D3 — QKV fundido: uma entrada ou três?** Uma entrada é a verdade física; três entradas seriam uma afirmação sobre uma transformação de carga, que o formato não tem hoje. Esta escolha define se GPT-NeoX é representável sem criar semântica nova.
4. **D4 — Embeddings não atados.** O formato exige exatamente um `embedding_matrix` e o validador exige `tie_word_embeddings: true`. Suportar cabeça de saída separada é decisão de política, não de tabela de nomes.
5. **D5 — Vieses.** O v2 já *parseia* `parameter_class: "bias"` e depois recusa na impressão digital. A decisão é se a classe passa a ter papel arquitetural (shapes derivadas de `hidden`/`intermediate`/`kv_dim`) e se a regra de que "norma não tem viés" continua valendo para LayerNorm.
6. **D6 — Como a impressão digital se generaliza.** Hoje ela é `MATRIX_BLOCKS`/`NORM_BLOCKS` + `LlamaConfig` em código. Se a segunda família for suportada, ou isso vira um registro por família declarado no manifesto, ou cada família ganha código próprio — com custos diferentes de auditoria.
7. **D7 — Gate de viés por flag.** Se algum dia houver checagem de viés no nível do config, ela precisa ser por *presença de tensores*, não por `attention_bias`/`mlp_bias` (H5).

---

## 8. Recomendações **[R]**

Se e quando se decidir suportar uma segunda família, a extensão mínima que os fatos desta fase indicam:

1. **Derivar o mapa nome→slot de uma declaração, não de constantes.** O gerador já recusa corretamente; o que falta é uma tabela por família (`gpt_neox` → `query_key_value` = projeção fundida, `dense` = saída de atenção, `dense_h_to_4h`/`dense_4h_to_h` = MLP, `input_layernorm`/`post_attention_layernorm` = normas) com a fórmula de shape de cada slot.
2. **Declarar a fusão explicitamente.** QKV fundido precisa de um campo que diga "este tensor contém q, k e v concatenados na dimensão 0, nesta ordem" — sem isso, um leitor só pode tratá-lo como matriz opaca.
3. **Distinguir parâmetro de buffer no formato.** `auxiliary` existe no esquema e não na impressão digital; essa lacuna é a razão direta das recusas H, I e H2.
4. **Tratar embeddings não atados como caso de primeira classe**, com papel para a cabeça de saída, em vez de exigir exatamente um embedding.
5. **Manter `linear_out_in` como está.** É a única noção que atravessou a troca de família sem ajuste.
6. **Preservar a recusa atual enquanto não houver suporte.** O pior resultado possível seria um gerador que "quase" gera um manifesto para o NeoX: a recusa total e sem arquivo parcial é a propriedade a manter.
7. **Não reutilizar o caminho v1 como substituto** (§4.2): ele aceita qualquer nome e qualquer orientação, inclusive uma máscara declarada como projeção linear.

---

## 9. Segurança e preservação **[F]**

| Requisito | Verificação |
|---|---|
| Formato físico v0.1 intocado | nenhum arquivo em `crates/hpsi-format` foi aberto para escrita; `git status` sem alterações rastreadas |
| Semântica v0.1 intocada | idem |
| Modelo e pesos não modificados | o `model.safetensors` baixado mantém o SHA-256 autorizado; nenhuma escrita no diretório de origem, exceto a criação dos dois arquivos baixados |
| Sem decoder nem runtime | nenhum código de carregamento de pesos foi executado; o censo lê cabeçalho e deslocamentos |
| Sem modelos adicionais | um único modelo, dois arquivos |
| Sem benchmark de inferência | nenhuma inferência executada |
| Sem push/merge/tag/release/deploy | nenhum comando de rede além dos dois `curl` autorizados |

O gerador e o auditor foram **executados**, não modificados: `tools/architecture_manifest_from_safetensors.py` e `tools/audit_hpsi_container.py` estão idênticos ao HEAD (confirmado por `git status`). As sondas importam suas funções em modo somente leitura.

---

## 10. Limitações

1. **Um modelo, uma revisão.** Todas as conclusões valem para `pythia-70m-deduped` nesta revisão. Outros tamanhos da família (410m, 1b) compartilham a topologia, mas não foram medidos; `pythia-70m` não-deduped e variantes com outro `rotary_pct` também não.
2. **Sem leitura do código de origem.** Nada de `transformers` foi baixado ou executado; a identificação dos buffers em §6 é hipótese, sustentada apenas pelos bytes.
3. **Censo por cabeçalho.** Nomes, shapes, dtypes e conteúdo de buffers foram medidos; semântica de ativação e topologia residual não são observáveis dessa forma (H3, H4).
4. **Sondas de encaixe em G e J** usam nomes de slot que o NeoX não tem; elas medem a recusa do validador, não descrevem o modelo.
5. **Amostragem na máscara:** a verificação completa foi feita nas 2048 linhas de uma cópia; a igualdade entre as seis cópias foi estabelecida por SHA-256, não linha a linha em todas.
6. **Windows/MSVC**, mesma plataforma das fases anteriores.

---

## 11. Git **[F]**

| Item | Estado |
|---|---|
| Código de produto alterado | **nenhum** |
| Arquivos rastreados modificados | nenhum antes do commit deste relatório |
| Arquivos preparados para este commit | apenas `docs/audits/2026-11-16-hpsi-p04j-gpt-neox-t0.md` |
| Não rastreados | 45 preservados; 47 ao final — os 45 mais `.tmp-phase4/phaseNeoX/` e este relatório |
| `git add -A` | não usado |

O commit é só de documentação, como a missão exige. As evidências ficam em `.tmp-phase4/phaseNeoX/`, não rastreadas, seguindo o padrão das fases P0-4G/H/I/R1.

---

## 12. Evidências

Diretório `.tmp-phase4/phaseNeoX/`:

| Arquivo | Conteúdo |
|---|---|
| `00-commands.txt` | comandos executados, na ordem |
| `10-census.py`, `10-census.json`, `10-census.txt` | censo do cabeçalho: totais, classes, nomes, shapes, integridade |
| `header.json` | cabeçalho safetensors completo (94 tensores), re-serializado para leitura |
| `20-generator.txt` | execução do gerador atual: `exit 2`, mensagem, nenhum arquivo criado |
| `21-classify-probe.py`, `21-classify-probe.json` | sonda nome a nome (0 de 94 aceitos) |
| `22-validator-probes.py`, `22-validator-probes.txt` | sondas A–J no validador v2 |
| `23-content.py`, `23-content.txt` | conteúdo dos buffers: máscara, escalar −∞, `inv_freq`, embeddings |
| `24-inventory.py`, `24-inventory.txt` | inventário por padrão, verificação completa da máscara, comparação fp16 do `inv_freq` |
| `25-config-probe.txt` | `load_config()` aceita o config do NeoX |
| `26-v1-probe.txt` | o caminho v1 aceita os tensores do NeoX, inclusive a máscara como projeção linear |

Identificadores para reuso sem o download de 166 MB: `model.safetensors` = `3da38833…33fd`, cabeçalho = `fe9aa9ee…403b` (10 664 bytes).

---

## 13. Conclusão

**[F]** GPT-NeoX não é suportado, e a razão não é um detalhe: a impressão digital do manifesto v2 é uma descrição de Llama escrita em código — sete blocos de matriz com shapes derivadas de `hidden`/`intermediate`/`kv_dim`, duas normas sem viés, exatamente um embedding atado e nenhum buffer. O NeoX tem quatro matrizes por camada com QKV fundido, 37 vieses, dois embeddings independentes que somam 73 % dos parâmetros, seis máscaras `U8` de 4 MiB, seis escalares −∞ e um buffer rotativo derivado.

**[F]** A recusa é limpa nas duas ferramentas: o gerador falha com `exit 2` e diagnóstico por nome, sem escrever arquivo algum; o validador v2 recusa em dez pontos independentes, cada um com sua própria mensagem. Não há classificação incorreta nem aceitação indevida no caminho v2.

**[F]** O que surpreendeu, e fica registrado: `load_config()` aceita o config do NeoX (a recusa vem do mapa de nomes), o config não declara os vieses que o arquivo contém, e o caminho v1 aceita qualquer um destes tensores — inclusive a máscara como projeção linear — porque o v1 registra afirmações em vez de verificá-las.

O resultado é o que a missão previa como válido: **a segunda arquitetura real não cabe na impressão digital atual, e a ferramenta diz isso em vez de gerar um manifesto plausível e errado.**

**Veredito: UNSUPPORTED**, com o caminho de extensão mapeado em §7 e §8 e nenhuma decisão de suporte tomada nesta fase.
