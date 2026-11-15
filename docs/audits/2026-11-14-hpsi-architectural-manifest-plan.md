# HPSI — Manifesto arquitetural e especificação de calibração (P0-4E)

**Data:** 2026-11-14
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD na origem:** `8d43b644c9e4c54f835612008a5eeb0ab117846c`
**Natureza:** investigação e especificação. Nenhum código, formato físico, peso ou container foi alterado. Sem push, merge, tag, release, publicação ou deploy; P0-5 não iniciado.

**Correção (2026-11-14, P0-4F):** após leitura integral do parser, os itens F6 e R2 foram ajustados — o manifesto v1 **já** rejeita nomes duplicados e aliases em conflito; a implementação do v2 preservou essas rejeições.

Este documento separa explicitamente **fatos** (§2), **hipóteses** (§3), **proposta** (§4–§6), **decisões pendentes** (§7) e **recomendações** (§8).

---

## 1. Objetivo

Estabelecer como relacionar, de forma verificável:

- tensores originais do modelo;
- nomes e dimensões;
- papéis arquiteturais;
- grupos de quantização;
- reconstrução;
- métricas de fidelidade.

O caso concreto é o SmolLM2-135M-Instruct já validado nas P0-4/P0-4D. Não há implementação nesta missão.

## 2. Fatos observados

### F1. Configuração oficial do modelo

`config.json` (revisão `12fd25f…`): `LlamaForCausalLM`, `model_type=llama`, `hidden_size=576`, `intermediate_size=1536`, `num_hidden_layers=30`, `num_attention_heads=9`, `num_key_value_heads=3` (GQA), `vocab_size=49152`, `tie_word_embeddings=true`, `torch_dtype=bfloat16`, `attention_bias=false`, `mlp_bias=false`, RMSNorm (`rms_norm_eps=1e-5`).

### F2. Censo dos 272 tensores de origem

| Classe | Papel provável | Qtd | Shape |
|---|---|---:|---|
| `model.embed_tokens.weight` | tabela de embeddings (indexada) | 1 | `[49152, 576]` |
| `model.layers.N.self_attn.q_proj.weight` | projeção | 30 | `[576, 576]` |
| `…k_proj.weight` | projeção (KV, GQA) | 30 | `[192, 576]` |
| `…v_proj.weight` | projeção (KV, GQA) | 30 | `[192, 576]` |
| `…o_proj.weight` | projeção | 30 | `[576, 576]` |
| `…mlp.gate_proj.weight` | projeção | 30 | `[1536, 576]` |
| `…mlp.up_proj.weight` | projeção | 30 | `[1536, 576]` |
| `…mlp.down_proj.weight` | projeção | 30 | `[576, 1536]` |
| `…input_layernorm.weight` | normalização | 30 | `[576]` |
| `…post_attention_layernorm.weight` | normalização | 30 | `[576]` |
| `model.norm.weight` | normalização final | 1 | `[576]` |

Camadas: exatamente `0..29`. Não há `lm_head` (embeddings amarrados) nem tensores de bias, consistente com o config.

### F3. Relação com o container importado (483 tensores)

O importador padrão produziu 483 tensores: 61 RAW (as 61 normas rank-1, BF16 byte a byte) + 211 pares VQ (211 codebooks `[1,16,8]` F32 + 211 índices `Opaque`). Os 211 tensores rank-2 viraram pares: matriz original **não** é armazenada; codebook e índices usam os sufixos `.hpsi_vq.codebook` e `.hpsi_vq.indices`.

### F4. Grupos de quantização e taxas efetivas

- Grupo de 8 elementos ao longo das colunas do layout lógico `[out, in]`.
- 1 codebook de 16 centróides por tensor; 1 seletor de 4 bits por grupo → **0,5 bit/peso**.
- Seletores por linha = `cols/8 × codebook_count`; bytes de índices = `rows × seletores_por_linha / 2`; nibble par no nibble baixo, ímpar no alto.
- SmolLM2: 134.479.872 elementos quantizados = 16.809.984 grupos/seletores; índices de `embed_tokens` `[1.769.472]` conferem com a fórmula.
- Tamanho denso F32 equivalente: 537.919.488 B; VQ: 8.513.024 B (63,19×).

### F5. Orientação e papéis hoje registrados

Para todas as 272 entradas, o importador padrão gravou `weight_orientation=linear_out_in`, `orientation_source=legacy_default`, `tensor_role=unknown`. Consequências na auditoria:

- 60 matrizes quadradas (`q_proj`, `o_proj`) ficam `square_not_verifiable`;
- 151 retangulares ficam `declared_not_verified` no auditor Rust; o auditor Python usa `role_unknown` para as 211 rank-2, por desenho;
- nenhuma orientação é **arquiteturalmente confirmada** sem manifesto ou calibração.

### F6. Contrato do manifesto existente (v1)

`ArchitectureFacts::from_json` (`crates/hpsi-ops/src/orientation.rs:371`) exige:

- `format = "hpsi-architecture-manifest"`, `version = 1`;
- `tensors[]` com `name` exato, `weight_orientation` e/ou `tensor_role`, `index_axis` opcional (só `embedding_table`), `source_shape` opcional (2 dimensões), `aliases` e `role_evidence` opcionais;
- cada entrada precisa afirmar orientação **ou** papel; nada é inferido de nome;
- vocabulário de papéis v1: `linear_projection`, `conv1d_projection`, `embedding_table`, `other`, `unknown`;
- o CLI limita o arquivo a 8 MiB (`apps/hpsi-cli/src/main.rs:18`); nomes duplicados e aliases em conflito entre entradas são **rejeitados** (`orientation.rs:663`); `.find()` é apenas a busca exata, que não pode encontrar duplicatas;
- chaves desconhecidas são ignoradas (leitura por `get`), e versão diferente de 1 é rejeitada.

### F7. Identidade por conteúdo

Os 272 payloads do SmolLM2 têm SHA-256 **distintos** (272/272, zero duplicatas). Portanto, neste modelo, o hash do payload identifica o tensor sem depender do nome. Isso não é universal: modelos com pesos amarrados materializados duas vezes podem repetir conteúdo.

### F8. Distorção medida e consistência entre implementações

Auditoria P0-4D (referência decomposta): relative L2 agrupado **0,8073852279595319**, média por tensor 0,8000993834496973, faixa por tensor 0,7508–0,9917. O harness Rust independente concordou com delta máximo de 5,99e-12. O valor é compatível com a taxa de 0,5 bit/peso; não é um critério de aceitação.

## 3. Hipóteses

| # | Hipótese | Como testar | Status |
|---|---|---|---|
| H1 | Em famílias Llama, a configuração mais a topologia determinam univocamente o multiconjunto de shapes por papel | Gerar manifesto a partir do config e auditar: todas as 211 rank-2 devem sair de `role_unknown` para confirmadas; zero achados | não testada |
| H2 | Hash do payload é identidade suficiente quando os payloads são únicos | Já vale para 272/272 neste modelo; repetir em modelo com pesos duplicados e definir desempate por camada/ordinal | parcial |
| H3 | A distorção por papel é estável para o mesmo esquema e depende mais da taxa e das estatísticas do que do nome | Medir o mesmo esquema em ao menos dois modelos e comparar por papel | não testada |
| H4 | `parameter_class` separado de `tensor_role` permite representar normas e bias sem alterar o significado dos papéis existentes | Implementar em v2 e verificar que consumidores v1 continuam rejeitando v2 de forma explícita | não testada |
| H5 | Manifesto externo estrito (v2) não exige mudança no formato físico v0.1 | Auditar container com `--architecture` sem tocar bytes | plausível; depende de D1 |

## 4. Proposta de manifesto v2

### 4.1 Identidade e proveniência

```json
{
  "format": "hpsi-architecture-manifest",
  "version": 2,
  "model": {
    "id": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "license": "apache-2.0",
    "files": [
      {"path": "model.safetensors", "bytes": 269060552,
       "sha256": "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"}
    ]
  },
  "architecture": {
    "class": "LlamaForCausalLM",
    "model_type": "llama",
    "config": {"hidden_size": 576, "intermediate_size": 1536, "num_hidden_layers": 30,
               "num_attention_heads": 9, "num_key_value_heads": 3, "vocab_size": 49152,
               "tie_word_embeddings": true, "torch_dtype": "bfloat16"}
  },
  "rules": {"unknown_tensors": "reject", "require_sha256": true, "require_all_source_tensors": true},
  "provenance": {"generator": "hpsi-manifest/0.1", "derived_from": ["config.json", "safetensors header"]}
}
```

Regras: `model.files` usa caminho relativo ao snapshot (nunca caminho absoluto), tamanho e SHA-256 integrais; revisão obrigatória; `provenance.generator` identifica a ferramenta, sem timestamp obrigatório (determinismo).

### 4.2 Entradas de tensor

Campos propostos (todos validados; sem inferência):

| Campo | Obrigatório | Semântica |
|---|---|---|
| `name` | sim | nome exato no snapshot; único |
| `aliases` | não | nomes alternativos do mesmo parâmetro (tied) |
| `shape` / `dtype` | sim | devem coincidir com o header do Safetensors |
| `sha256` | sim se `require_sha256` | hash do payload original, identidade por conteúdo |
| `parameter_class` | sim (v2) | `matrix`, `embedding_matrix`, `norm`, `bias`, `auxiliary`, `unknown` |
| `tensor_role` | quando aplicável | vocabulário v1 + extensões v2 |
| `orientation` | para matrizes | `linear_out_in`, `conv1d_in_out`; `null` para não-matrizes |
| `index_axis` | só tabela indexada | 0 ou 1 |
| `layer` | para blocos repetidos | `{"index": N, "block": "self_attn|mlp|input_layernorm|..."}` |
| `grouping` | para tensores quantizados | ver §4.3 |
| `evidence` | recomendado | módulo, classe do módulo e origem da inferência (config, module map) |

`parameter_class=norm`/`bias` resolve a lacuna do vocabulário v1 (normas não têm papel arquitetural e hoje ficam fora de qualquer confirmação). `tensor_role=unknown` continua distinto de “sem papel”.

### 4.3 Regras de agrupamento

```json
"grouping": {"scheme": "hpsi_vq_v1", "group_size": 8, "codebook_count": 1,
             "codebook_shape": [1, 16, 8], "selectors": 41472,
             "selector_layout": "nibble_low_first"}
```

- Elegibilidade: rank-2, `in_features % 8 == 0`, dtype F16/BF16/F32.
- Contagens **recalculadas**, nunca confiadas: `groups = rows*cols/8`, `selectors = groups*codebook_count`, `index_bytes = ceil(selectors/2)`; qualquer divergência é erro.
- Matrizes inelegíveis e tensores rank-1 vão para RAW; o manifesto não pode declarar VQ para eles.
- Esquemas futuros (codecs 2–6 do roadmap) entram como novos valores de `scheme`, sem alterar o formato físico.

### 4.4 Identificação sem depender só do nome

Três sinais independentes, combinados:

1. **SHA-256 do payload** (primário quando único). Para payloads repetidos, desempate por `layer.index` + shape + posição no header.
2. **Fingerprint estrutural derivado do config**: multiconjunto de shapes por camada e por bloco (`q [h,h]`, `k/v [kv*d,d]`, `o [h,h]`, `gate/up [i,h]`, `down [h,i]`, normas `[h]`, embedding `[vocab,h]`), contagens exatas (30, 30, …).
3. **Nome**, como rótulo. Divergência entre nome e fingerprint é **achado**, nunca correção silenciosa.

Esse é o mecanismo que faltou no importador padrão: hoje ele assume `linear_out_in` para qualquer rank-2 e `unknown` para o papel, sem consultar a definição do modelo.

### 4.5 Validação de consistência

Rejeitar (falha fechada) quando:

- versão desconhecida, arquivo > 8 MiB, JSON inválido;
- `name` duplicado ou vazio; `aliases` colidindo com outro `name`;
- shape/dtype/sha256 não coincidem com a fonte;
- `tensor_role`/`orientation`/`index_axis` contraditórios entre si (regras já existentes) ou com `parameter_class`;
- tensor de origem ausente do manifesto ou entrada sem correspondência na fonte (salvo `unknown_tensors: "report"`, política explícita);
- contagens de grupo divergentes das fórmulas;
- matriz declarada como não-matriz, ou norma com orientação;
- hash do arquivo do snapshot divergente.

Tensor desconhecido: política padrão `reject` no import (não se inventa papel); política `report` apenas na auditoria, gerando achado explícito e sem confirmar nada.

## 5. Calibração e fidelidade

### 5.1 Seleção de tensores

- **Censo completo** quando o modelo tem ≤ ~250M parâmetros e a auditoria cabe no orçamento (SmolLM2: 211+61 em ~41 s).
- Acima disso, estratificação por `parameter_class`/`tensor_role` × faixa de shape (mínimo, mediana, máximo, larguras ≥8192) e amostragem de camadas (primeira, última, passo fixo), sempre incluindo embeddings, normas e a última camada.
- A seleção é registrada no relatório com a semente e a lista efetiva; nunca é “o que passou”.

### 5.2 Métricas

Por tensor: relative L2 (`‖W−Ŵ‖/‖W‖`), erro absoluto máximo, cosseno por linha (média e p5), erro ponderado por ativação quando houver calibração. Agregados: pooled por norma (não média de ratios), média/percentis por `tensor_role` e `parameter_class`, taxa de compressão. Sempre publicar a distribuição, não apenas a média.

### 5.3 Tolerâncias

Nenhum limite de aprovação é proposto como decidido. Regras propostas:

- **Igualdades exatas** (não negociáveis): CRC32C, RAW byte a byte, contagens de grupo, shapes, presença/ausência de tensores, campos do manifesto.
- **Divergência entre implementações**: manter o 1e-5 já usado pelo comparador existente como **limiar de detecção**, não de qualidade (a P0-4D mediu 6e-12).
- **Qualidade de reconstrução**: a tolerância depende do uso pretendido; deve ser aprovada com evidência de campanha (por papel e por esquema), nunca inventada. O valor medido de 0,807 no esquema de 0,5 bit/peso é registro, não aprovação.

### 5.4 Detecção de reconstrução incorreta

Controles negativos obrigatórios, todos já viáveis com o ferramental atual:

1. transposição da referência (quadradas ficam detectáveis pelo `oracle_asymmetry_ratio`);
2. troca da ordem dos nibbles dos seletores;
3. permutação do codebook (troca de centróides);
4. deslocamento de linha (seletor de outra linha);
5. delta Python×Rust > 1e-5;
6. CRC ou cobertura lógica divergentes.

Cada controle deve degradar a métrica de forma mensurável; a ausência de degradação indica teste cego, não reconstrução correta.

### 5.5 Fidelidade numérica ≠ fidelidade funcional

Métricas de peso provam fidelidade **numérica** ao tensor reconstruído. Equivalência funcional exige perplexidade, KL, top-1 e/ou paridade por camada em corpus fixo, o que requer execução de inferência — **fora do escopo** desta missão. Nenhuma afirmação de equivalência funcional pode ser derivada dos números da §5.2.

## 6. Compatibilidade

### 6.1 Formato físico v0.1

Nenhuma mudança necessária: o manifesto é um JSON externo consumido por `--architecture`. Codecs, metadados e bytes do container permanecem intactos.

### 6.2 Extensão v0.2 e versionamento

- v1 continua aceito sem alteração; v2 é rejeitado por leitores v0.1 (falha fechada), o que é o comportamento seguro.
- v2 é aditivo: novos campos (`model`, `architecture`, `rules`, `provenance`, `parameter_class`, `layer`, `grouping`, `sha256`) e novos valores de papel; nenhum campo v1 muda de significado.
- `scheme` e `parameter_class` são enums versionados; valores futuros exigem nova versão do manifesto, não interpretação aproximada.
- Embutir o manifesto em `user.architecture` é possível (o metadata aceita `user` arbitrário, até 16 MiB), mas **não recomendado** antes de existirem limites de entrada e validação estrita; a opção externa não consome o orçamento de metadata e mantém o container importável por leitores antigos.

### 6.3 Segurança e validação de entradas

O manifesto é entrada não confiável. Propostas: limite de 8 MiB (já no CLI), cap de entradas (≤ `max_tensors`), comprimento máximo de nome/alias, rejeição de nomes duplicados, hashes com tamanho e alfabeto validados, nenhuma execução de código, nenhum caminho de arquivo interpretado, erros determinísticos sem ecoar conteúdo sensível. Um manifesto hostil pode **afirmar** uma orientação, mas o auditor continua comparando com shapes e bytes do container; a confirmação é do par (container, manifesto), não uma prova de correção do modelo.

### 6.4 Outras arquiteturas

O desenho é genérico o suficiente para GPT-2/Conv1D (papel e orientação já existentes), MoE (eixo de especialista em `layer`/`grouping`), modelos com bias e normas (novos `parameter_class`) e codecs 2–6 (`scheme`). O que não é genérico é o **fingerprint**: cada família precisa de um gerador que traduza a definição do modelo em expectativas; nomes continuam sendo rótulos, não a fonte da verdade.

## 7. Decisões pendentes

| # | Decisão | Opções | Observação |
|---|---|---|---|
| D1 | Estratégia de versão | v2 explícito vs. campos aditivos em v1 | v2 é mais seguro; v1 aditivo evita rejeição por leitores antigos |
| D2 | Vocabulário de papéis | adicionar `norm`/`bias` a `tensor_role` vs. `parameter_class` separado | proposta: `parameter_class` separado, sem tocar no significado de `tensor_role` |
| D3 | Tolerâncias numéricas | aprovar limites por papel/esquema | exige campanha com evidência; **não aprovado** |
| D4 | Manifesto embutido | externo apenas vs. `user.architecture` | recomendação: externo na v0.2 |
| D5 | Hash obrigatório | arquivo + por tensor vs. só arquivo | por tensor viabiliza identidade sem nome; custo de manifesto maior |
| D6 | Tensor desconhecido | rejeitar no import vs. apenas reportar na auditoria | recomendação: rejeitar no import |
| D7 | Papel do nome | rótulo com checagem estrutural vs. chave primária | recomendação: hash/fingerprint primários, nome como rótulo |

## 8. Recomendações

1. **R1.** Implementar o manifesto v2 como artefato externo, gerado a partir de `config.json` + header do Safetensors + mapa de módulos; sem tocar no formato físico.
2. **R2.** Manter as rejeições de nome duplicado e de colisão de alias já presentes no v1 e estendê-las ao v2 (implementado na P0-4F, com testes).
3. **R3.** Adicionar `parameter_class` para normas/bias, mantendo `tensor_role` restrito a papéis arquiteturais.
4. **R4.** Exigir `sha256` por tensor na geração; usar fingerprint estrutural como segunda testemunha e nome como rótulo.
5. **R5.** Rodar a calibração de fidelidade por papel com censo completo no SmolLM2 e publicar distribuição; só depois propor tolerâncias com evidência (D3).
6. **R6.** Manter a separação numérico/funcional: nenhuma equivalência funcional sem inferência validada em corpus fixo (missão própria, não P0-4E/P0-5).
7. **R7.** Incluir os controles negativos da §5.4 no pipeline de auditoria antes de qualquer aprovação de qualidade.

## 9. Limitações

- Documento de especificação; nada foi implementado, gerado ou aprovado.
- Os fatos vêm do SmolLM2 e do auditor/importador atuais; outras arquiteturas podem exigir extensões de fingerprint.
- A unicidade de hashes vale para este snapshot (272/272), não como regra universal.
- Nenhuma inferência foi executada e nenhuma equivalência funcional é afirmada.
- O manifesto v2 não existe ainda; o exemplo da §4 é ilustrativo.

## 10. Preservação

Nenhum arquivo de código, formato, peso ou container foi alterado nesta missão. Apenas este relatório é adicionado. Os 41 itens não rastreados, os documentos de roadmap, os relatórios anteriores e as branches anteriores/v0.1 permanecem intactos. `git add -A` não será usado.
