# HPSI Qwen2.5-14B — Pré-registro bits mistos (25/12/2026, noite)

Escrito ANTES de qualquer corrida GPU nova. Trabalho local CPU apenas;
nenhuma cota queimada. Pacotes originais (`hpsi-colab-v5/`,
`proactivity/hpsi-kaggle-v5/`) intactos.

## Gate (congelado, nunca afrouxar)

Compressão **total** ≥ 3,50× (embed+lm_head int4 grupo128 incluídos,
norms/biases fp16, overhead de escalas incluído); ΔPPL ≤ +5% em cada
uma das 4 janelas e no pooled; hashes conferidos;
`dense_bytes_materialized` 0 por desenho (uma projeção por vez).
Alvo de desenho da alocação: ≥ 3,55× (margem p/ overhead fora da conta).

## Fato que motiva (v5 Colab T4, 48 camadas, A0_GPTQ_CD_BLOCOS_AVAL5)

GATE GERAL **false**: ΔPPL pooled **+33,55%** (base pooled 3,3226);
janelas +71,61% / +62,37% / +5,42% / +8,30%. Projeções 4,25 bpw
(3,7647×), total 2,9147× porque embed+lm_head ficaram fp16 nessa
execução — ou seja, o dano de PPL medido é **só das projeções**.
A0 uniforme int4 grupo128 está **reprovado e fora**: não repetir.

## Hipóteses (ordenadas, testáveis)

- **H1 (concentração):** o dano concentra em poucas camadas/projeções
  (candidatos: `down_proj` — entrada com outliers e Hessiano
  rank-deficiente, cal de 8.192 tokens < in=13.824 —, bordas 0–7/40–47,
  `v/o_proj`). Se o top-10% dos componentes concentrar ≥ 50% do proxy
  total, bits mistos dentro do orçamento podem fechar o gate.
- **H2 (calibração):** cal de 4×2048 = 8.192 tokens é pouco demais
  (GPTQ típico usa ~128×2048); Hessiano ruidoso + CD de 2 passes
  sobreajustam a calibração. Se o dano for difuso, o conserto é
  calibração maior / act-order / damp, não bits.
- **H3 (compounding sequencial):** Hessiano calculado sobre hidden já
  quantizado da camada anterior acumula erro camada a camada;
  drift de hidden por camada cresce superlinearmente.

Bits mistos sozinhos **não** são prometidos como conserto de +33,55%
→ +5%: se H1 falhar (dano difuso), o braço morre na triagem e o
próximo ataque é H2. Negativo com o mesmo destaque.

## Braços (uma variável por vez, parar quando fechar)

- **B0 — sensibilidade (sem quantizar de novo):** ler proxies do
  `manifesto_quant.json` v5 + drift de hidden por camada; gerar
  `sensibilidade.json` e o ranking de dano. Decide H1 vs H2.
- **B1 — prior bits mistos:** alocação fixa de `alocador.alocacao_prior_b1()`
  (down int6 todas; v int6 todas; o int6 bordas; q grupo64 bordas
  extremas; gate/up int3 miolo 8–39; resto int4 grupo128;
  embed+lm_head int4 grupo128). **3,5568×**, 4,4984 bpw total,
  margem 134.762.788 bytes sobre o gate.
- **B2 — sensibilidade-alocada:** `alocar_por_sensibilidade(dano)`
  com teto 3,55×, alocação congelada em `alocacao.json` ANTES de
  quantizar. Só roda se B0 mostrar concentração (H1 viva).
- **B3 — calibração 8× (32×2048) + int4 uniforme:** isola H2. Só se
  B1/B2 morrerem na triagem ou B0 mostrar dano difuso.
- Fora: A0 uniforme (reprovado), AWQ+RHT (piorou no sintético do
  Plano A; AWQ já morreu em v9), métodos v17–v26.

## Triagem (só reprova cedo, nunca aprova gate) — limiares fixos

Ordem: fatia → subconjunto → completo só se encostar.

1. **Fatia (minutos):** 1 camada sensível (a de maior proxy no B0;
   sem B0, L0) quantizada na alocação do braço, resto fp16, PPL de
   1 janela. **MATA se ΔPPL > +2,0%.** Segue ≠ aprovado.
2. **Subconjunto:** 12 camadas (0–3, 22–25, 44–47) quantizadas,
   4 janelas. **MATA se pooled > +9% ou pior janela > +22%**
   (funil do Plano A). **Completo só se pooled ≤ +5% e pior ≤ +10%.**
   Vivo mas longe: ajustar alocação, não gastar a corrida inteira.
3. **Completo:** 48 camadas, gate congelado inteiro. Só ele aprova.

Referência: o A0 v5 (pooled +33,55%, pior +71,61%) teria morrido no
subconjunto — a triagem existe para não pagar 48 camadas por isso.

## O que conta FAIL

- Qualquer janela ou pooled > +5% no completo = FAIL do braço.
- Compressão total < 3,50× (bytes reais em arquivo) = FAIL, mesmo
  com PPL bom. Alocação que não fecha 3,55× no papel nem roda.
- Triagem MATA = braço morto, registrado; não re-rodar com limiar
  afrouxado. Sintético PASS não é evidência de gate.
- Hash/proveniência divergente, hidden não-finito, baseline pooled
  > 15 = avaliação inválida, abortar (não reportar delta).

## Instrumentação mínima na próxima corrida (sem custo relevante)

Por (camada, proj), com W/rec/H já na mão: proxy Hessiano (já existe
no manifesto v5), `rel_mse_peso`, diag(H) max/média e p99/média
(outlier de canal), rank efetivo de H, absmax/RMS de W. Por camada:
drift do hidden quant vs baseline (rel L2 + cosseno, cal e ev).
Nenhum forward extra. Schema `hpsi-sensibilidade/v1`
(`sensibilidade.py`); o alocador consome via `dano_de_sensibilidade`.

## Comando exato da próxima corrida (Kaggle lu9di10, pós-reset 21:00)

```bash
# 1) conferir alocação sem gastar GPU (CPU, segundos)
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-v5 python3 celula_gpu.py
# 2) fatia primeiro (triagem), depois subconjunto, completo só se encostar
HPSI_FASE=triagem HPSI_MAX_LAYER=0 HPSI_EMBED_LMHEAD_INT4=1 python3 celula_gpu.py
```

Uma conta por vez, sem cobrança, interação periódica anti-inatividade,
checkpoint/resume por projeção do v5. Não executar sem confirmar cota
resetada e disco (shards bf16 ~29,5 GB).
