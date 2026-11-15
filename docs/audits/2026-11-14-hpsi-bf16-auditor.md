# HPSI — Suporte BF16 no auditor independente de containers (P0-4C)

**Data:** 2026-11-14
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Base:** `9dccae0978ca3ae31a4cf3b62ec1fe1e76510140`
**Commits:** `d6345d2` (implementação e testes), mais o commit deste documento
**Natureza:** correção de ferramenta de auditoria e testes. Nenhum formato HPSI, runtime de inferência, peso de modelo ou outro item do roadmap foi alterado. Sem push, merge, tag, release, publicação ou deploy.

**Veredito: PARTIAL** — o suporte BF16 foi implementado e verificado (PASS em testes e em importação/auditoria sintética ponta a ponta), mas a reauditoria exigida do SmolLM2 ficou **BLOCKED** por corrupção física do snapshot local já baixado, e a missão proíbe novo download.

---

## 1. Causa raiz

`SafeTensorFile.f32_values` aceitava **somente** `dtype == "F32"` e levantava `HpsiFormatError` para qualquer outro dtype. Como o caminho de distorção (`logical_from_source`) usa esse método para obter a referência arquitetural, qualquer fonte BF16 abortava a auditoria antes de calcular métricas:

```
HpsiFormatError: safetensors tensor model.embed_tokens.weight is BF16, expected F32
```

Registro da P0-4: exit 1 após 26,8 s, pico ≈738,4 MB, no primeiro tensor do SmolLM2.

A verificação de premissa confirmou que **NumPy 2.5.1 não tem BF16 nativo**:

```
TypeError: data type 'bfloat16' not understood
```

Portanto o suporte não podia depender de `np.dtype("bfloat16")`.

## 2. Investigação da representação

BF16 é a metade superior de um `binary32` IEEE-754: mesmo bit de sinal, mesmos 8 bits de expoente e os 8 bits superiores da mantissa; os 16 bits inferiores da mantissa são zero. Consequências verificadas:

- **É conversão de representação, não perda de precisão:** todo padrão BF16 corresponde a um único `float32` com bits idênticos nos 16 bits superiores.
- Zeros (±0), subnormais, infinitos e NaNs (inclusive sinalizantes) são preservados bit a bit; não há canonicalização nem passagem por FP16.
- Valores extremos: maior finito `0x7F7F` = `3,3895313892515355e38`; menor normal `0x0080` = `2^-126`; subnormal `0x0001` = `2^-133`.

## 3. Implementação

| Arquivo | Mudança |
|---|---|
| `tools/audit_hpsi_container.py` | `bf16_bits_to_f32` (alargamento exato) e `SafeTensorFile.values_f64`, que aceita F32 e BF16, valida tamanho contra a shape e mantém a conversão para `float64` usada pelas métricas |
| `tests/test_audit_hpsi_container.py` | 5 testes novos (4 de decodificação e erros + 1 ponta a ponta), stub de teste atualizado |

Detalhes:

- `bf16_bits_to_f32(bits)`: `bits.astype(uint32) << 16`, vistos como `float32`. Nenhuma dependência nova; apenas NumPy, já exigido pelo auditor.
- `values_f64`: F32 continua exatamente como antes; BF16 rejeita payload de comprimento ímpar e divergência entre contagem de valores e shape; qualquer outro dtype continua rejeitado, agora com mensagem `expected F32 or BF16`.
- **F16 permanece não suportado**, como antes; a missão pediu apenas BF16 e não houve ampliação silenciosa.
- Nenhuma tolerância, métrica ou critério de aprovação foi alterado. `metrics()` e `audit()` não mudaram.

## 4. Metodologia do oráculo

O suporte foi verificado por três caminhos independentes entre si:

1. **Vetores conhecidos**, com o significado decimal calculado à mão (1,0; −1,0; ±0; 2⁻¹²⁶; 2⁻¹³³; maior finito; ±∞; NaN quieto e sinalizante). Os bits de NaN são conferidos como `uint32` (`0x7FC00000`, `0xFFC00000`, `0x7F810000`), não por igualdade de `float`.
2. **Todos os 65.536 padrões BF16** comparados, bit a bit, contra uma construção independente em `struct`: cada valor é montado como bytes `00 00 <padrão LE>` e interpretado como `float32`, sem passar por `float` do Python — o que destruiria o bit de NaN sinalizante. Resultado: igualdade integral de representações.
3. **Ponta a ponta sintético**: um Safetensors BF16 real (matriz `[8,16]` + bias `[8]`) é importado pelo CLI Rust público (`safetensors-import`) e auditado pela ferramenta Python; verifica-se 1 quantizado, 1 RAW byte-idêntico, CRC ok, `findings` vazio e distorção finita sobre 128 elementos.

## 5. Testes e resultados

| Execução | Resultado |
|---|---|
| `python -m pytest tests/test_audit_hpsi_container.py -q` | **101 passed** |
| `python -m pytest tests -q` (suíte Python completa) | **210 passed** |
| Antes da correção, no SmolLM2 | exit 1 com `HpsiFormatError` (BF16 rejeitado) |
| Depois, no fixture BF16 sintético | PASS (importação + auditoria + métricas) |

Cobertura dos testes novos:

| Teste | Fixa |
|---|---|
| `test_bf16_known_patterns_have_their_exact_float32_meaning` | valores conhecidos, ±0, subnormal, maior finito, ±∞, NaN quieto/sinalizante e payload |
| `test_bf16_widening_is_bit_exact_for_every_pattern_against_stdlib` | 65.536 padrões contra oráculo `struct`, inclusive NaN |
| `test_bf16_source_values_feed_the_orientation_helpers` | `SafeTensorFile` real + `logical_from_source`; regressão F32 na mesma fonte |
| `test_values_f64_rejects_unsupported_dtype_and_malformed_payloads` | dtype não suportado, payload ímpar, contagem divergente da shape |
| `test_end_to_end_bf16_source_is_audited` | importador Rust + auditoria completa, sem download |

## 6. Reauditoria do SmolLM2 — BLOCKED

A execução exigida não pôde ser concluída porque o snapshot local baixado na P0-4 está **fisicamente corrompido**:

| Evidência | Resultado |
|---|---|
| `model.safetensors` | 269.060.552 B esperados; primeiros 205.520.896 B (196 MiB) legíveis |
| Hash do prefixo legível | `281780d9e0d57ecb9e8c864111c4349f66bdae5928b283e87bef5767dac98967` |
| Leitura sequencial (`cp`, `dd`, Python, `Get-FileHash`) | `Input/output error` / `FileReadError` ao cruzar 205.520.896 B |
| Cópia via PowerShell (`Copy-Item`) | tamanho completo, mas **os 59.345.352 B finais (a partir de 200 MiB) são todos zero** (0 bytes não nulos) |
| SHA-256 da cópia | `c276d0c1cc5e091a53689928aaaf2142d1e0756ca8809feebea26cb207cf8748` ≠ upstream `5af571cb…8ab8c` |

O SHA-256 upstream (`5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c`) foi confirmado no download original; o arquivo atual não pode mais ser hasheado nem lido integralmente. Auditar uma fonte com a cauda zerada produziria métricas inválidas, então a execução foi recusada. **Nenhum download novo foi feito**, conforme a restrição da missão; a recuperação exige autorização para rebaixar o mesmo artefato pinado e reconferir o hash.

Consequências: não há números de distorção do SmolLM2 nesta missão; os valores da P0-4 permanecem os únicos registrados (e não incluíam distorção).

## 7. Comparação antes/depois

| Aspecto | Antes | Depois |
|---|---|---|
| Fonte BF16 | rejeitada com `expected F32` | aceita; alargamento bit-exato |
| Métricas em BF16 | impossíveis | calculadas sobre a referência exata |
| F32 | suportado | inalterado (suíte completa verde) |
| F16 | não suportado | não suportado (sem mudança) |
| Dependências | NumPy | NumPy (nenhuma nova) |
| Precisão | — | BF16 → F32 → F64 exato, sem FP16 |
| SmolLM2 | falhava por dtype | **BLOCKED** por corrupção local |

## 8. Limitações restantes

1. **SmolLM2 sem métricas** enquanto o snapshot local não for recuperado com autorização; a corrupção é do armazenamento, não do auditor nem do modelo.
2. **F16 e F8 não são suportados**; continuam rejeitados explicitamente. Ampliar seria outra missão.
3. **Sem manifesto de arquitetura**, a distorção continua sendo autoconsistência com a orientação declarada; isso não muda com BF16.
4. **Ambiente com falhas de I/O**: leituras longas e spawns de processo apresentaram erros intermitentes nesta máquina, o que agravou o diagnóstico e impediu tentativas adicionais.
5. **Sem alegação de inferência**: nenhuma métrica funcional (perplexidade, KL) foi produzida.

## 9. Veredito

**PARTIAL.**

- **PASS:** suporte BF16 implementado sem dependências novas, com alargamento exato demonstrado para todos os padrões; 101 testes do auditor e 210 da suíte Python passam; importação e auditoria BF16 ponta a ponta funcionam; F32 preservado.
- **BLOCKED:** reauditoria de distorção do SmolLM2, por corrupção física do snapshot local já baixado, sem autorização para novo download.

## 10. Reprodução

```bash
cd /c/Users/lucas/HPSI
git checkout feat/hpsi-v0.2-p0-4-smollm2-t0

python -m pytest tests/test_audit_hpsi_container.py -q
python -m pytest tests -q

# fixture sintético (dentro do teste) e, quando o snapshot estiver íntegro:
python tools/audit_hpsi_container.py \
  --source "$LOCALAPPDATA/Temp/hpsi-p04-smollm2/model.safetensors" \
  --hpsi   "$LOCALAPPDATA/Temp/hpsi-p04-smollm2/smollm2-135m-instruct.hpsi" \
  --out    "$LOCALAPPDATA/Temp/hpsi-p04-smollm2/audit-report-bf16.json" \
  --label  smollm2-135m-instruct
```

## 11. Preservação

Nenhum peso ou arquivo do modelo entrou no Git; o snapshot permanece em `%TEMP%`. Apenas a ferramenta e o arquivo de testes foram alterados, além deste relatório. Os 41 itens não rastreados, os 4 documentos de roadmap, os relatórios anteriores e as branches P0-1/P0-2/P0-3 e v0.1 permanecem intactos. Staging conferido antes de cada commit; `git add -A` não foi usado.
