# HPSI — Validação real T0: SmolLM2-135M-Instruct

**Data:** 2026-11-12
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base:** `feat/hpsi-v0.2-p0-3-fuzz-ci` em `e9e2526c51ac51c2ef0251487edecf550f65346c`
**Modelo:** `HuggingFaceTB/SmolLM2-135M-Instruct`
**Revisão fixada:** `12fd25f77366fa6b3b4b768ec3050bf629380bac`
**Repositório de origem:** https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct
**Natureza:** validação de importação/inspeção/verificação de container. **Não é validação de inferência**: HPSI v0.1/v0.2 neste escopo é toolkit de container/importação/verificação, não runtime. Sem push, merge, tag, release, publicação ou deploy.

---

## 1. Pré-check

| Verificação | Resultado |
|---|---|
| Branch inicial | `feat/hpsi-v0.2-p0-3-fuzz-ci` |
| HEAD inicial | `e9e2526c51ac51c2ef0251487edecf550f65346c` (esperado, confirmado) |
| Índice | limpo; 0 alterações rastreadas |
| Itens não rastreados | 41, preservados |
| `docs/roadmap/` | 4 documentos intactos |
| Relatórios anteriores | validação F-01, remediação, fuzzing P0-2 e CI P0-3 intactos |
| Branch v0.1 | `80913dd72ce3f1681804266edc3cae073426f6ab`, inalterada |

## 2. Licença, revisão e integridade

### 2.1 Licença

| Evidência | Resultado |
|---|---|
| API do modelo na revisão fixada | `cardData.license = "apache-2.0"` |
| `README.md` do snapshot (6.772 B) | linha 3: `license: apache-2.0`; seção License aponta Apache 2.0 |
| SHA-256 do README | `4f97533ad95b1b2fea15fbc075c01b94578ebdd7c8138888fa43fa3abd530dc4` |

**PASS** — Apache-2.0 confirmada no snapshot escolhido.

### 2.2 Revisão imutável

A API devolveu `sha = 12fd25f77366fa6b3b4b768ec3050bf629380bac`, idêntico ao pin autorizado. Todos os downloads usaram `/resolve/12fd25f.../`, nunca `main`.

### 2.3 Arquivos baixados e hashes

Somente três arquivos, em `%TEMP%\hpsi-p04-smollm2\` (fora do repositório):

| Arquivo | Bytes | SHA-256 local | Verificação upstream |
|---|---:|---|---|
| `model.safetensors` | 269.060.552 | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` | **igual** ao LFS oid da API (`5af571…8ab8c`) |
| `config.json` | 861 | `8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a` | `git hash-object` = `36293b60…` (SHA-1) igual ao oid da API |
| `README.md` | 6.772 | `4f97533ad95b1b2fea15fbc075c01b94578ebdd7c8138888fa43fa3abd530dc4` | `git hash-object` = `d1681666…` (SHA-1) igual ao oid da API |

Nenhum `training_args.bin`, pickle, `*.onnx`, tokenizer ou arquivo adicional foi baixado. Nenhum código remoto foi executado; nenhuma dependência foi instalada (o auditor Python usa NumPy 2.5.1 já presente).

## 3. Compatibilidade com o caminho de importação

### 3.1 Configuração

| Campo | Valor |
|---|---|
| `architectures` | `["LlamaForCausalLM"]` |
| `model_type` | `llama` |
| `hidden_size` / `intermediate_size` | 576 / 1.536 |
| `num_hidden_layers` | 30 |
| `num_attention_heads` / `num_key_value_heads` | 9 / 3 (GQA) |
| `vocab_size` | 49.152 |
| `tie_word_embeddings` | `true` |
| `torch_dtype` | `bfloat16` |
| `attention_bias` / `mlp_bias` | `false` / `false` |
| Normalização | RMSNorm (`rms_norm_eps` 1e-5) |

### 3.2 Header do Safetensors (verificação independente, sem pickle)

| Propriedade | Resultado |
|---|---|
| Tensores | 272 |
| Dtypes | somente `BF16` |
| Ranks | 1 e 2 |
| Elementos totais | 134.515.008 (≈134,5M, classe T0 ≤160M) |
| Offsets | todos dentro do arquivo; nenhum inválido |
| `lm_head.weight` | ausente (embeddings amarrados, como no config) |
| `model.embed_tokens.weight` | `[49152, 576]` |
| Camadas | 30 (`model.layers.0`…`29`) |

### 3.3 Elegibilidade para o importador

O caminho público classifica como quantizáveis tensores rank-2 BF16/F16/F32 com `in_features % 8 == 0`:

- **211** tensores quantizáveis (todas as projeções e a tabela de embeddings);
- **61** tensores RAW (normas rank-1 de 576 elementos);
- seletores esperados por tensor: `rows × (cols/8) / 2` bytes.

**PASS** — arquitetura e formato compatíveis com o caminho existente. Nenhum formato ou suporte novo foi criado.

**Observação de escopo:** nenhum manifesto de arquitetura nem calibração foi fornecido (não autorizados nesta missão). O importador registra `weight_orientation=linear_out_in` com `orientation_source=legacy_default` e `tensor_role=unknown` para todas as entradas; a auditoria as classifica como `declared_not_verified` (151) ou `square_not_verifiable` (60), nunca como confirmadas. Embeddings amarrados aparecem uma única vez (sem `lm_head`), consistente com o snapshot.

## 4. Importação pelo caminho público

Comando (release, sem flags de calibração/arquitetura):

```bash
hpsi.exe safetensors-import model.safetensors smollm2-135m-instruct.hpsi
```

| Resultado | Valor |
|---|---|
| Saída | `OK: imported 483 HPSI tensors` |
| Container | `smollm2-135m-instruct.hpsi`, **8.925.320 B** |
| SHA-256 do container | `51b5c339d5043bccc603cd5e9b237272725df6142514b642a4986ad312f60cb8` |
| Duração | **242,6 s** (cronômetro do processo, primeira execução) |
| Pico de RSS | **não medido de forma confiável** (ver §8) |
| `calibration_files` | 0 |
| Resumo de orientação | rank2=211; confirmed=0; declared_not_verified=151; square_not_verifiable=60; legacy_undeclared=0; undeclared=0 |
| Papéis | 211 declarados (`unknown`), 0 confirmados |
| Layout físico | consistente em todos os 211 tensores quantizados |

**PASS** — importação concluída e artefato produzido.

## 5. `inspect` e `verify`

| Comando | Exit | Duração | Saída | Resultado |
|---|---:|---:|---|---|
| `hpsi inspect smollm2-135m-instruct.hpsi` | 0 | 1.152 ms | 140.046 B stdout, 0 B stderr | PASS |
| `hpsi verify smollm2-135m-instruct.hpsi` | 0 | 494 ms | 1.947 registros CRC32C; 8.583.296 B lidos; 1.948 operações; 67.911 B stdout | PASS |

O `verify` confirmou a integridade de todos os registros e a auditoria de orientação sem achados `invalid` (as declarações permanecem não confirmadas por ausência de manifesto/calibração, como esperado).

RSS amostrado para `inspect` e `verify`: ≈4,3 MB (medidor de 100 ms; valor indicativo, não pico garantido).

## 6. Validação estrutural independente

Foi executado um verificador Python independente, escrito para esta missão e mantido **fora do repositório** (`%TEMP%\hpsi-p04-smollm2\validate_structural.py`), que lê o header do Safetensors e o container HPSI diretamente (stdlib apenas):

| Verificação | Resultado |
|---|---|
| Tensores de origem | 272 |
| Tensores no container | 483 = 61 RAW + 211 codebooks + 211 índices |
| Blocos / registros de integridade | 1.946 / 1.947 |
| Proveniência | 272 entradas: 211 `quantize_vq`, 61 `preserve_raw` |
| Nomes | conjunto exato (origem + sufixos `.hpsi_vq.codebook`/`.indices`), sem duplicatas |
| Dimensões e dtypes | RAW = shape de origem, BF16, `logical_bytes` correto; codebook `[1,16,8]` F32 (512 B); índices `Opaque` com `rows×(cols/8)/2` bytes |
| Cobertura lógica | soma dos `logical_length` = `logical_nbytes` em todos os companheiros |
| Payload RAW byte a byte | **idêntico** ao bloco de dados da origem nos 61 tensores |
| Resultado final | **PASS** (`all_checks_passed: true`) |

**FAIL (ferramenta do projeto):** `tools/audit_hpsi_container.py` **não suporta fonte BF16** e abortou com `HpsiFormatError: safetensors tensor model.embed_tokens.weight is BF16, expected F32` (exit 1, 26,8 s, pico ≈738 MB). O utilitário não foi alterado. Consequência: as métricas de distorção de quantização e a comparação de payload do auditor independente **não foram obtidas**; esse item fica **FAIL/BLOCKED** e não é compensado por nenhuma alegação numérica.

## 7. Determinismo

O plano exige duas execuções idênticas com o mesmo SHA-256. A segunda importação foi iniciada com um medidor de RSS externo, mas **excedeu o orçamento declarado de 20 min** (≈21 min sem concluir) e foi interrompida. Nenhum segundo container foi produzido.

**BLOCKED** — determinismo não medido nesta missão. O SHA-256 da primeira importação está registrado acima.

## 8. Memória

| Medição | Resultado |
|---|---|
| Importação (PowerShell, 1ª execução) | reportou 9,1 MB de pico, mas o código de saída não foi capturado e o valor é implausível para leitura/quantização de 269 MB; **não confiável** |
| Importação (medidor Win32 dedicado) | não concluída dentro do orçamento; sem valor |
| `inspect` / `verify` (amostragem 100 ms) | ≈4,3 MB (indicativo) |

**BLOCKED** — pico de RSS da importação não foi medido de forma confiável. O ambiente apresentou lentidão anormal de spawn/IO (compilações de um único arquivo levaram >10 min; `rustc --version` não respondeu), o que também impediu a segunda execução.

## 9. Resultados por item

| Item | Veredito |
|---|---|
| Licença Apache-2.0 no snapshot | **PASS** |
| Revisão imutável fixada | **PASS** |
| SHA-256 do peso vs. upstream | **PASS** (exato) |
| Ausência de pickle/training_args no download | **PASS** |
| Configuração/arquitetura compatível com importação | **PASS** |
| Importação pelo caminho público | **PASS** (483 tensores; 242,6 s) |
| Metadados, nomes, dimensões, tipos, contagens | **PASS** (verificador independente) |
| Payload RAW byte a byte | **PASS** |
| `inspect` | **PASS** (exit 0) |
| `verify` | **PASS** (1.947 CRC32C) |
| Distorção de quantização pelo auditor Python do projeto | **FAIL/BLOCKED** (fonte BF16 não suportada; ferramenta não alterada) |
| Determinismo (2ª importação) | **BLOCKED** (orçamento de 20 min excedido) |
| Pico de RSS da importação | **BLOCKED** (medição inválida/incompleta) |
| Validação de inferência | **FORA DE ESCOPO** (não executada, não alegada) |

## 10. Limitações e riscos residuais

1. **Sem calibração/manifesto:** a importação usa `legacy_default` e `tensor_role=unknown`; nenhuma orientação foi arquiteturalmente confirmada. Isso é esperado no escopo, mas limita a validação semântica.
2. **Auditor Python sem BF16:** o oráculo independente do projeto não aceita a fonte deste modelo. Sem alterá-lo, as métricas de distorção (L2 relativo, erro máximo, cosseno, ponderado por ativação) ficam pendentes.
3. **Determinismo não comprovado:** uma execução só; o plano exige duas.
4. **RSS da importação não medido:** os valores reportados não sustentam nenhuma afirmação de memória.
5. **Ambiente degradado:** lentidão anômala de spawn/IO (compilações de um único arquivo levaram >10 min; a consulta de ambiente só respondeu após vários minutos) tornou a segunda execução inviável; a máquina (i7-3537U, 2,0 GHz) não é representativa para tempos.
6. **Embeddings amarrados:** o snapshot contém apenas `model.embed_tokens.weight`; o caminho de identidade/alias não foi exercitado porque não há `lm_head` separado nem calibração.
7. **Sem inferência:** nenhuma perplexidade, KL, top-1 ou paridade funcional foi medida; HPSI não é runtime neste escopo.

## 11. Ambiente

| Item | Valor |
|---|---|
| Sistema | Windows NT 10.0.19045.0 (Windows 10.0.19045.7807), x64 |
| CPU | Intel(R) Core(TM) i7-3537U @ 2.00 GHz |
| Binário | `hpsi 0.1.0`, release, construído do HEAD `e9e2526` |
| Rust / Cargo | rustc 1.85.0 (4d91de4e4 2025-02-17), cargo 1.85.0 (d73d2caf9 2024-12-31) |
| Python | 3.14; NumPy 2.5.1 (pré-existente) |
| Armazenamento | `%TEMP%\hpsi-p04-smollm2` (fora do repositório) |

## 12. Comandos executados

```bash
# metadados e pin
curl -sSL "https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct/revision/12fd25f77366fa6b3b4b768ec3050bf629380bac"
curl -sSL "https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac?recursive=true"

# download apenas dos três arquivos
curl -sSL --fail "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f.../config.json"
curl -sSL --fail "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f.../README.md"
curl -sSL --fail "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f.../model.safetensors"
sha256sum model.safetensors config.json README.md
git hash-object config.json README.md

# importação e validação
target/release/hpsi.exe safetensors-import model.safetensors smollm2-135m-instruct.hpsi
target/release/hpsi.exe inspect smollm2-135m-instruct.hpsi
target/release/hpsi.exe verify smollm2-135m-instruct.hpsi
python validate_structural.py model.safetensors smollm2-135m-instruct.hpsi structural-report.json
python tools/audit_hpsi_container.py --source model.safetensors --hpsi smollm2-135m-instruct.hpsi --out audit-report.json
```

## 13. Preservação

Nenhum peso, tokenizer ou arquivo do modelo foi adicionado ao Git; o snapshot permanece em `%TEMP%`. Nenhum arquivo rastreado foi alterado nesta missão além do commit deste relatório. Os 41 itens não rastreados, os 4 documentos de roadmap, os relatórios anteriores e as branches P0-1/P0-2/P0-3 e v0.1 permanecem intactos.
