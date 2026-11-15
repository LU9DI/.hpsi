# HPSI — Implementação do manifesto arquitetural externo v2 (P0-4F)

**Data:** 2026-11-14
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD na origem:** `f326581a3242238b95002d63ce4d4e3c47a43714`
**Natureza:** implementação do formato de manifesto v2, parser/validação nos dois auditores, testes e fixture do censo SmolLM2. Nenhum byte do formato físico v0.1, peso ou container existente foi alterado. Sem push, merge, tag, release, publicação ou deploy; P0-5 não iniciado.

---

## 1. Escopo entregue

| Item | Entregue |
|---|---|
| Manifesto externo v2 | schema, parser e validação em Rust (`hpsi-ops`) |
| Consumidor Python | `tools/audit_hpsi_container.py` aceita v2 e verifica a fonte |
| Fingerprint estrutural | derivado de `architecture.config`, sem depender de nomes |
| Identidade | revisão + SHA-256 do arquivo + SHA-256 por tensor |
| Classes e papéis | `parameter_class` separado de `tensor_role` |
| Layer e grouping | slots estruturais e regras de quantização recalculadas |
| Segurança | rejeições estritas, limites e política de desconhecidos |
| Fixture | censo SmolLM2 com 272 entradas, sem pesos |
| Testes | Rust e Python, incluindo controles negativos |
| Manifesto embutido | **não implementado**, por decisão da missão |

## 2. Correção da especificação P0-4E

Durante a implementação, a leitura integral do parser mostrou que o item **F6** da P0-4E estava incorreto: o manifesto v1 **já** rejeita nomes duplicados e aliases em conflito (`architecture manifest declares the same tensor twice`). O documento P0-4E foi corrigido nos itens F6 e R2; nenhuma mudança de código foi necessária para isso.

## 3. Schema v2 implementado

### 3.1 Topo

```
format       "hpsi-architecture-manifest"
version      2
model        { id, revision, license, files[] }
architecture { class, model_type, config }
rules        { unknown_tensors, require_sha256, require_all_source_tensors }
provenance   { generator, derived_from[] }
tensors[]    entradas (abaixo)
```

`model.revision` exige 40 caracteres hexadecimais (pin imutável); `files[]` usa caminho relativo POSIX, tamanho e SHA-256 integrais.

### 3.2 Entrada de tensor

`name`, `aliases`, `shape`, `dtype`, `sha256`, `parameter_class`, `tensor_role`, `orientation`, `index_axis`, `layer{index, block}`, `grouping`, `role_evidence`.

Classes: `matrix`, `embedding_matrix`, `norm`, `bias`, `auxiliary`, `unknown`. Normas e bias não podem carregar papel nem orientação; matrizes de projeção exigem `linear_out_in` no fingerprint Llama; a tabela exige `embedding_table` + eixo 0.

### 3.3 Grouping

`scheme="hpsi_vq_v1"`, `group_size=8`, `codebook_count 1..=4`, `codebook_shape=[c,16,8]`, `selectors` recalculados de `rows × cols/8 × c`, `selector_layout="nibble_low_first"`. Dtype elegível: F16/BF16/F32; rank 2; colunas múltiplas de 8.

### 3.4 Fingerprint estrutural (Llama, tied, sem bias)

Derivado de `architecture.config`: um embedding `[vocab, hidden]`, uma norma final, e por camada `0..N-1` exatamente `q/o [h,h]`, `k/v [kv·d,h]`, `gate/up [i,h]`, `down [h,i]`, `input_layernorm` e `post_attention_layernorm` `[h]`. O conjunto precisa cobrir cada slot exatamente uma vez; shapes são conferidos contra as fórmulas, dtypes contra `torch_dtype`. Nomes não participam da decisão; `layer.block` é o slot estrutural.

### 3.5 Limites e validações

| Limite/validação | Valor |
|---|---|
| Entradas | ≤ 1.000.000 |
| Aliases / evidence / files / derived_from | ≤ 64 / 64 / 64 / 16 |
| Strings / caminhos | ≤ 1.024 / 512 bytes |
| Arquivo do manifesto | 8 MiB (cap existente do CLI) |
| Camadas no fingerprint | ≤ 512 |
| Chaves desconhecidas | rejeitadas no v2 (topo, model, architecture, rules, provenance, entry, layer, grouping, files) |
| Nomes/aliases | únicos; alias não pode colidir com outro nome |
| Hashes | 64 hex; duplicata de payload só em slots estruturais distintos |
| Desconhecidos | `reject` (padrão) ou `report` explícito |

## 4. Implementação

### 4.1 Rust (`hpsi-ops`)

- Novo módulo `crates/hpsi-ops/src/orientation/manifest_v2.rs`; `ArchitectureFacts::from_json` despacha `version=2` para ele e mantém o caminho v1 intacto.
- O v2 valida identidade/fingerprint/grouping e então **reduz** as entradas a um manifesto v1 interno, reutilizando o único conjunto de regras de papel/orientação/alias já existente — evita duas semânticas divergentes.
- Erros são `OrientationError` com contexto (`{tensor}: ...`), preservando o estilo das mensagens v1.

### 4.2 Python (`tools/audit_hpsi_container.py`)

- `ArchitectureOracle.load` aceita `version == 2` (`_load_v2`), com as mesmas validações (duplicatas, hashes, classes, grouping, fingerprint).
- `verify_source` fecha a lacuna que o Rust não pode fechar sem a fonte: confere SHA-256 do arquivo, shape/dtype e SHA-256 de cada payload, e aplica `unknown_tensors`/`require_all_source_tensors`.
- `audit()` chama `verify_source` para manifestos v2 e reporta `manifest_version` no resumo.

## 5. Fixture do censo SmolLM2

`tests/fixtures/smollm2-135m-instruct.manifest.v2.json` — **162.978 B**, SHA-256 `22f6132af21934c11bb9a51393a236d61a990e0dda06b55e8a51531a9876eb91`.

Derivada do snapshot pinado (`model.safetensors` SHA-256 `5af571cb…8ab8c`, revisão `12fd25f…`) e do `config.json`; contém nomes, shapes, dtypes, hashes **dos pesos** (não os pesos), camadas, papéis, orientações e groupings. 272 entradas: 210 matrizes de projeção, 1 `embedding_matrix`, 61 normas; 211 com grouping. O gerador foi um script local desta missão e não foi commitado (lacuna registrada na §9).

## 6. Testes

### 6.1 Rust

| Suíte | Resultado |
|---|---|
| `cargo test -p hpsi-ops --test manifest_v2` | **11 passed** |
| `cargo test --workspace --all-targets` | **304 passed, 0 failed** |
| `cargo clippy --workspace --all-targets -- -D warnings` | exit 0 |
| `cargo fmt --all -- --check` | exit 0 |

Cobrem: censo positivo; duplicatas; hash/revisão malformados; campos desconhecidos; shape transposto/incorreto; slot ausente/extra; grouping divergente; classe/papel/orientação conflitantes; colisão de alias; arquitetura não suportada; regressão v1.

### 6.2 Python

`python -m pytest tests -q` → **221 passed, 0 failed** (11 novos de v2/controles).

Cobrem: carga do fixture SmolLM2; duplicatas/aliases; hashes/revisão; campos desconhecidos; transposição/ slot ausente; grouping e conflitos de identidade; arquitetura não suportada; verificação de identidade da fonte (arquivo, shape/dtype, payload) e política de desconhecidos; controles negativos de reconstrução.

### 6.3 Controles negativos de reconstrução

Sobre uma matriz 8×8 reconstruída com acerto exato (relative L2 = 0):

| Controle | relative L2 vs referência |
|---|---:|
| Troca de nibbles dos seletores | > 0,1 |
| Permutação do codebook | > 0,1 |
| Transposição da referência | > 0,1 |

O limiar 0,1 é expectativa de teste de sensibilidade, não tolerância de produto. Nenhum critério de fidelidade foi aprovado nesta missão.

### 6.4 Modelo real (SmolLM2 já baixado)

| Execução | Resultado |
|---|---|
| Python com manifesto v2 completo | exit 0, 41 s; identidade da fonte verificada; 1.947 CRC; RAW byte-idêntico; distorção com base `architecture_oracle`; pooled 0,8073852279595319; média vs oráculo 0,8000993834496973 |
| Rust `inspect --architecture` (manifesto completo) | exit 0, 649 ms; **211 achados** `role_disagrees_with_architecture`; `rank2=0` (entradas descartadas) |
| Rust com variante sem papéis nas matrizes | exit 0; **rank2=210, confirmed=210**; 1 achado (papel do embedding) |

Interpretação na §7.

## 7. Conflito descoberto: `tensor_role=unknown`

O container importado sem calibração grava `tensor_role=unknown` em todas as entradas. O manifesto v2 declara os papéis verdadeiros (`linear_projection`, `embedding_table`). Pela semântica v0.1 — preservada nesta missão — um papel declarado que diverge do manifesto é **achado** e, no Rust, a entrada é descartada (`rank2=0`). No Python, o status `role_unknown` também bloqueia a confirmação arquitetural da orientação, embora as métricas contra o oráculo sejam calculadas.

Evidência de que o mecanismo de confirmação funciona: removendo os papéis das matrizes (variante temporária), o Rust confirma **210/210** orientações, incluindo as 60 quadradas.

Conclusão: o v2 está funcional; o uso com containers legados exige uma decisão de política (abaixo), não uma mudança silenciosa nesta missão.

## 8. Compatibilidade e segurança

- **Formato físico v0.1:** intocado; o manifesto é um arquivo externo (`--architecture`).
- **v1:** continua aceito sem mudança; todos os testes v1 passam.
- **v2 rejeitado por leitores v0.1:** o parser antigo exige `version == 1` e falha fechada com “unsupported architecture manifest version”.
- **Manifesto embutido:** não implementado; o metadata do container não recebeu nada.
- **Sem execução de código, sem caminhos interpretados, sem download:** o parser só lê JSON; caminhos de arquivos são apenas metadados validados.
- **Fixture:** nenhum peso no Git; apenas nomes, shapes, dtypes e hashes.

## 9. Decisões pendentes e lacunas

| # | Decisão/lacuna | Opções |
|---|---|---|
| D1 | `tensor_role=unknown` vs papel declarado | (a) tratar `unknown` como não confirmado em vez de contradição (mudança de semântica v0.2); (b) gerar manifesto sem papéis para containers legados; (c) importar com proveniência de papel. **Recomendação: (a) como decisão explícita do v0.2**, precedida de testes de contrato |
| D2 | Fingerprint | só Llama tied/sem bias; untied, bias e outras famílias precisam de gerador/validador próprio |
| D3 | Divergência Rust×Python | com manifesto completo o Rust descarta entradas e o Python as reporta; unificar na v0.2 junto de D1 |
| D4 | Gerador do manifesto | script desta missão não versionado; recomenda-se `tools/architecture_manifest_from_safetensors.py` com testes |
| D5 | Fuzzing do parser v2 | não adicionado para não ampliar o CI nesta missão; recomenda-se alvo dedicado em missão de fuzzing |
| D6 | Manifesto embutido | mantido fora de escopo, conforme a missão |

Nenhum limiar numérico de fidelidade foi introduzido; a distorção medida continua sendo registro, não aprovação.

## 10. Limitações

- O fingerprint Llama cobre apenas o caso tied/sem bias do SmolLM2.
- Hashes por tensor são verificados quando a fonte está disponível (auditor Python); o CLI Rust não recebe a fonte e valida apenas formato/estrutura.
- A fixture foi gerada por script não commitado; seu SHA-256 está registrado acima.
- A auditoria real foi executada sobre o snapshot já baixado; nenhum download ocorreu nesta missão.
- Nenhuma inferência foi executada e nenhuma equivalência funcional é afirmada.

## 11. Reprodução

```bash
cd /c/Users/lucas/HPSI
cargo test -p hpsi-ops --test manifest_v2
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
python -m pytest tests -q

# modelo real (snapshot já presente, não baixado nesta missão)
D="$LOCALAPPDATA/Temp/hpsi-p04d-smollm2"
python tools/audit_hpsi_container.py --source "$D/model.safetensors" \
  --hpsi "$D/smollm2-135m-instruct.hpsi" \
  --architecture tests/fixtures/smollm2-135m-instruct.manifest.v2.json \
  --out "$D/audit-v2.json" --label smollm2-v2
target/debug/hpsi.exe inspect "$D/smollm2-135m-instruct.hpsi" \
  --architecture tests/fixtures/smollm2-135m-instruct.manifest.v2.json
```

## 12. Preservação

Somente código de manifesto/auditor, testes e a fixture de metadados foram adicionados; nenhum peso, container ou byte do formato físico foi alterado. Os 41 itens não rastreados, os 4 documentos de roadmap, os relatórios anteriores e as branches P0-1/P0-2/P0-3/v0.1 permanecem intactos. Staging conferido antes de cada commit; `git add -A` não foi usado.
