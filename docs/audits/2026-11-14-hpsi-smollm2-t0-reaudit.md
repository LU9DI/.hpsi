# HPSI — Reauditoria BF16 do SmolLM2 T0 (P0-4D)

**Data:** 2026-11-14
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD inicial:** `54430b55397f10263666b8f018a462768929f53c`
**Commits anteriores:** `d6345d2` (BF16 no auditor), `54430b5` (relatório P0-4C)
**Natureza:** recuperação de snapshot, reauditoria e documentação. Nenhum código foi alterado nesta missão; nenhum formato HPSI, peso ou container existente foi modificado. Sem push, merge, tag, release, publicação ou deploy.

---

## 1. Pré-check

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `54430b55397f10263666b8f018a462768929f53c` (esperado, confirmado) |
| Índice | limpo; 0 alterações rastreadas |
| Itens não rastreados | 41, preservados |
| P0-4C | `d6345d2` intacto (auditor BF16 + testes; 191+/6−) |
| v0.1 | `80913dd72ce3f1681804266edc3cae073426f6ab`, inalterada |

## 2. Recuperação

| Item | Valor |
|---|---|
| Modelo | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Revisão | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Arquivo | **somente** `model.safetensors` |
| URL | `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/model.safetensors` |
| Diretório | `%TEMP%\hpsi-p04d-smollm2\` (fora do repositório) |
| Cópia corrompida | **não reutilizada** |
| Outros arquivos/modelos | nenhum baixado |
| Código remoto | não executado |

O download levou 54,9 s.

## 3. Gate de integridade — PASS

O hash esperado foi obtido da fonte oficial (API do repositório na revisão fixada, campo LFS `oid`), não do relatório abreviado:

- **SHA-256 oficial:** `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`
- **Tamanho oficial:** 269.060.552 B
- **SHA-256 local** (`sha256sum` e `Get-FileHash`): `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`
- **Tamanho local:** 269.060.552 B

Correspondência exata; nenhum reparo, preenchimento ou reconstrução de bytes foi tentado.

## 4. Importação, `inspect` e `verify`

### 4.1 Importação

```bash
hpsi.exe safetensors-import model.safetensors smollm2-135m-instruct.hpsi
```

| Resultado | Valor |
|---|---|
| Saída | `OK: imported 483 HPSI tensors` |
| Exit | 0 |
| Duração | 128,1 s |
| Pico de RSS (amostrado 100 ms) | 9,4 MB |
| Container | 8.925.320 B |
| SHA-256 do container novo | `51b5c339d5043bccc603cd5e9b237272725df6142514b642a4986ad312f60cb8` |
| Container da P0-4 | `51b5c339…f60cb8`, **inalterado** |

O hash idêntico ao container produzido na P0-4, com a mesma entrada e o mesmo binário, corrobora o determinismo do importador (não é um teste de duas execuções desta missão, mas é evidência de que a recuperação reproduziu o artefato original). O container original não foi reescrito.

### 4.2 `inspect` e `verify`

| Comando | Exit | Parede | RSS | Evidência |
|---|---:|---:|---:|---|
| `inspect` | 0 | 0,6 s | 4,3 MB | 140.100 B de saída |
| `verify` | 0 | 1,3 s | 4,3 MB | **1.947 registros CRC32C**, 8.583.296 B lidos |

## 5. Auditoria BF16 independente — PASS

```bash
python tools/audit_hpsi_container.py \
  --source model.safetensors \
  --hpsi   smollm2-135m-instruct.hpsi \
  --out    audit-report.json --md audit-report.md \
  --label  smollm2-135m-instruct
```

| Resultado | Valor |
|---|---|
| Exit | 0 |
| Duração | 41,1 s |
| Pico de RSS | 1.008,5 MB |
| Tensores auditados | 211 quantizados + 61 RAW = 272 |
| CRC verificados | 1.947, sem falhas |
| RAW byte a byte | idêntico |
| Achados | **0** |
| Base da distorção | `declared_orientation_self_consistency` (sem manifesto) |

### 5.1 Métricas de distorção (referência: BF16 alargado exatamente para F32/F64)

| Métrica | Valor |
|---|---|
| Relative L2 agrupado (pooled) | **0,8073852279595319** |
| Média por tensor | 0,8000993834496973 |
| MAE pooled | 0,11233778873808185 |
| RMSE pooled | 0,14704940360150762 |
| Máximo erro absoluto | 7,38218030333519 |
| Elementos no agregado | 134.479.872 |
| Bytes densos F32 equivalentes | 537.919.488 |
| Bytes VQ armazenados | 8.513.024 |
| Razão de compressão | 63,19× |
| Bits por peso | 0,5 (1 codebook, grupo 8, seletor de 4 bits) |

Distribuição por tensor (211): mínimo 0,7508; p25 0,7861; mediana 0,7958; p75 0,8073; p95 0,8398; máximo 0,9917.

A distorção alta é compatível com a taxa do esquema padrão (0,5 bit/peso), não com erro de leitura: a média de 0,80 equivale a um codebook de 16 centróides para grupos de 8 pesos. Nenhum limiar de qualidade foi inventado; o valor é registrado como medido.

### 5.2 Cruzamento com o harness Rust — PASS

O exemplo `audit_reconstruction` (implementação independente em Rust, sem código compartilhado com o auditor Python) foi executado sobre a mesma fonte e container:

| Resultado | Python | Rust | Delta |
|---|---:|---:|---:|
| Pooled relative L2 | 0,8073852279595319 | 0,8073852279603071 | 7,8e-13 |
| Média por tensor | 0,8000993834496973 | 0,8000993834497716 | 7,4e-14 |
| Máximo delta por tensor | — | — | 5,99e-12 |
| Tensores quantizados / RAW | 211 / 61 | 211 / 61 | 0 |
| CRC / falhas | 1.947 / 0 | 1.947 / 0 | 0 |
| RAW byte a byte | idêntico | idêntico | 0 |
| Achados | 0 | 0 | 0 |

O delta máximo por tensor (5,99e-12) está muito abaixo da tolerância de 1e-5 usada pelo comparador existente. O harness Rust rodou em 212 s com pico de 221,2 MB.

## 6. Resultados por etapa

| Etapa | Veredito |
|---|---|
| Integridade do arquivo (tamanho + SHA-256 integral oficial) | **PASS** |
| Importação (`safetensors-import`, 483 tensores) | **PASS** |
| `inspect` | **PASS** |
| `verify` (1.947 CRC32C) | **PASS** |
| Auditoria BF16 independente | **PASS** |
| Distorção + cruzamento Rust×Python | **PASS** |
| Confirmação arquitetural | **BLOCKED** — sem manifesto/calibração nesta missão; status `role_unknown`/`not_a_matrix`, nenhuma orientação confirmada |
| Validação de inferência | **FORA DE ESCOPO** |

## 7. Integridade e escopo

- O snapshot recuperado corresponde bit a bit ao artefato oficial (SHA-256 integral).
- O container novo é idêntico ao da P0-4; nenhum peso ou container existente foi alterado.
- Sem manifesto de arquitetura, a distorção mede a fidelidade ao layout **declarado**; não é uma confirmação de que a declaração corresponde ao modelo.
- Nenhuma métrica funcional (perplexidade, KL, top-1) foi calculada; HPSI não é runtime neste escopo.
- Nenhum arquivo do modelo entrou no Git.

## 8. Ambiente

| Item | Valor |
|---|---|
| Sistema | Windows NT 10.0.19045.0 (10.0.19045.7807), x64 |
| CPU | Intel(R) Core(TM) i7-3537U @ 2.00 GHz |
| Binário | `hpsi 0.1.0`, release, HEAD `54430b5` |
| Rust / Cargo | rustc 1.85.0, cargo 1.85.0 |
| Python / NumPy | 3.14 / 2.5.1 |
| Medição de RSS | amostragem Win32 a cada 100 ms (indicativa do pico) |

## 9. Limitações

1. **Sem manifesto ou calibração:** a orientação permanece não confirmada e a distorção é de autoconsistência; não há como afirmar correção arquitetural a partir do container.
2. **Distorção é do esquema VQ padrão** (0,5 bit/peso), não um critério de aceitação; nenhum limite numérico foi proposto.
3. **RSS amostrado**, não instrumentado; valores são indicativos.
4. **Tempos de uma máquina lenta** (i7 de 2013, ambiente com I/O intermitente); não são representativos para latência.
5. **Sem duas execuções novas de importação**; o determinismo é corroborado pelo hash idêntico ao da P0-4, não por um par de execuções desta missão.
6. **Sem inferência**: nenhuma saída de modelo foi avaliada.

## 10. Comandos executados

```bash
# hash oficial (API na revisão fixada)
curl -sSL "https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac?recursive=true"

# download somente do peso
curl -sSL --fail "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f.../model.safetensors"
sha256sum model.safetensors
powershell "(Get-FileHash -Algorithm SHA256 -LiteralPath 'model.safetensors').Hash"

# importação e verificação
hpsi.exe safetensors-import model.safetensors smollm2-135m-instruct.hpsi
hpsi.exe inspect smollm2-135m-instruct.hpsi
hpsi.exe verify  smollm2-135m-instruct.hpsi

# auditoria independente e cruzamento
python tools/audit_hpsi_container.py --source model.safetensors --hpsi smollm2-135m-instruct.hpsi --out audit-report.json --md audit-report.md --label smollm2-135m-instruct
cargo run --release -p hpsi-ops --example audit_reconstruction -- --source model.safetensors --hpsi smollm2-135m-instruct.hpsi --out rust-audit.json --label smollm2-135m-instruct
```

## 11. Preservação

Nenhum código alterado nesta missão; nenhum peso, tokenizer ou arquivo de modelo entrou no Git. O snapshot e os relatórios JSON ficam em `%TEMP%`. O relatório P0-4C, os 41 itens não rastreados, os 4 documentos de roadmap, as branches P0-1/P0-2/P0-3 e a branch v0.1 permanecem intactos. Staging conferido antes do commit; `git add -A` não foi usado.
