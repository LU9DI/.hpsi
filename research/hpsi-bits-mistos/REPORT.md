# HPSI Qwen2.5-14B — autópsia v5 + desenho de bits mistos (25/12/2026, noite)

Trabalho **local CPU apenas**: sem GPU, sem Colab/Kaggle/ModelScope,
sem queimar cota, sem deletar/mover, sem deploy, custo zero. Pacote
novo em `workspace/hpsi-bits-mistos/`; originais intactos.

## Veredito honesto (resumo)

O A0 uniforme int4 grupo128 está reprovado com folga (+33,55% pooled
contra teto de +5%) e **bits mistos dentro do mesmo orçamento não são
conserto garantido**: eles só fecham se o dano estiver concentrado em
poucas camadas/projeções — e hoje **não existe dado local por camada
para saber**. O que fechou nesta noite: contabilidade exata com
margem (prior B1 = **3,5568×**), alocador por sensibilidade testado,
instrumentação mínima pronta, triagem pré-registrada que teria matado
o A0 antes das 48 camadas, e célula/notebook prontos para a próxima
GPU. O gargalo real é medir onde o dano concentra (B0) antes de
gastar outra corrida completa.

## 1. Autópsia com o que existe local

**Procurado e NÃO encontrado localmente:** `resultado_gate_v5.json`,
`manifesto_quant.json` (proxies por camada/projeção), métricas por
camada, checkpoint — estão no Drive do usuário, inacessíveis daqui.
Local só há os sintéticos (`resultado_sintetico.json` dos dois
pacotes, PASS) e o código. Portanto **nenhuma afirmação por camada é
feita a partir de dado**; abaixo é o que os números agregados e o
código permitem concluir, e o que falta está declarado.

**O que os números v5 dizem:**

| janela | PPL quant | PPL base | Δ | ΔNLL/token |
|---|---|---|---|---|
| 1 | 3,9149 | 2,2813 | +71,61% | 0,540 |
| 2 | 6,0408 | 3,7204 | +62,37% | 0,485 |
| 3 | 4,4296 | 4,2019 | +5,42% | 0,053 |
| 4 | 3,7012 | 3,4175 | +8,30% | 0,080 |
| pooled | — | 3,3226 | +33,55% | 0,289 |

- O dano é **só das projeções**: embed+lm_head estavam fp16 nessa
  execução (total 2,9147×). Quantizar embed/lm_head int4 (braço do
  Kaggle) só pode piorar o PPL a partir daqui — o gate de PPL já
  reprova antes dele.
- **Heterogeneidade brutal entre janelas** (+71/+62% vs +5/+8%):
  não é degradação uniforme de quantização; as duas primeiras
  janelas (início do test) explodem e as últimas quase encostam no
  gate. Compatível com (a) canais/camadas específicas que certas
  ativações disparam, ou (b) Hessiano de calibração que não cobre o
  regime das primeiras janelas. Não dá para separar sem dado por
  camada — é exatamente o que o B0 mede.
- **Calibração minúscula:** `N_CAL=4`, seq 2048 → **8.192 tokens**.
  Para `down_proj` (in=13.824), o Hessiano é necessariamente
  rank-deficiente (rank ≤ 8.192 < 13.824) e o damp de 1% + jitter
  seguram a inversão. GPTQ de referência usa ~128 sequências
  (262 mil tokens, 32× mais). Este é o suspeito nº 1 junto com
  concentração, e o CD de 2 passes sobre esse Hessiano pode
  sobreajustar a calibração (proxy cai, PPL de teste sobe).
- **Compounding sequencial:** o Hessiano de cada camada é calculado
  sobre o hidden já quantizado da anterior (desenho correto p/
  medir o modelo final, mas acumula erro); sem drift por camada não
  se sabe se o erro cresce linear ou explode em alguma camada.
- Sem act-order, escalas estáticas do W original, hidden fp16 entre
  camadas, forward bf16 — desvios menores, registrados, não são a
  explicação de +33%.
- Contexto: o 7B passou com 3,878×/+1,04%. Um 14B degradar 30× mais
  que o 7B no mesmo método é anômalo (maior costuma ser mais
  robusto) e reforça causa específica (camada/canal/calibração),
  não "int4 não funciona".

**O que falta exatamente (p/ a próxima corrida coletar, custo ~zero):**
proxies por (camada, proj) — já gravados no manifesto v5, basta ler;
`rel_mse_peso`; diag(H) max/média e p99/média (outlier de canal);
rank efetivo de H; drift do hidden quant vs baseline por camada
(rel L2 + cosseno, cal e ev). Implementado em `sensibilidade.py`
(schema `hpsi-sensibilidade/v1`), usando W/rec/H já na mão — nenhum
forward extra.

## 2. Desenho de bits mistos — contabilidade exata

Formato: codes em bitstream `ceil(params×bits/8)` bytes + scale fp16
+ zero fp16 por grupo (4 B/grupo) ⇒ bpw = bits + 32/group, exato nos
shapes do 14B. Params totais 14.770.033.664; fp16 = 29.540.067.328 B.
Uniforme int4 grupo128 (c/ embed+lm_head int4) = 7.847.815.168 B =
**3,7641×** — sobram **592,2 MB** até o teto do gate (3,50×) e
473,3 MB até o alvo de desenho (3,55×). É esse espaço que financia a
proteção; o int3 no miolo libera o resto.

**Prior B1** (sem dado por camada; hipótese H1 do PREREG):

| componente | bits/grupo | camadas | params | bytes | bpw |
|---|---|---|---|---|---|
| down_proj | int6/128 | 48 | 3.397.386.240 | 2.654.208.000 | 6,25 |
| gate_proj | int3/128 | 32 (miolo 8–39) | 2.264.924.160 | 920.125.440 | 3,25 |
| gate_proj | int4/128 | 16 (bordas) | 1.132.462.080 | 601.620.480 | 4,25 |
| up_proj | int3/128 | 32 (miolo) | 2.264.924.160 | 920.125.440 | 3,25 |
| up_proj | int4/128 | 16 (bordas) | 1.132.462.080 | 601.620.480 | 4,25 |
| o_proj | int6/128 | 16 (bordas 0–7, 40–47) | 419.430.400 | 327.680.000 | 6,25 |
| o_proj | int4/128 | 32 | 838.860.800 | 445.644.800 | 4,25 |
| v_proj | int6/128 | 48 | 251.658.240 | 196.608.000 | 6,25 |
| q_proj | int4/64 | 8 (0–3, 44–47) | 209.715.200 | 117.964.800 | 4,50 |
| q_proj | int4/128 | 40 | 1.048.576.000 | 557.056.000 | 4,25 |
| k_proj | int4/128 | 48 | 251.658.240 | 133.693.440 | 4,25 |
| embed+lm_head | int4/128 | — | 1.557.135.360 | 827.228.160 | 4,25 |
| norms/biases | fp16 | — | 840.704 | 1.681.408 | 16,00 |
| **total** | | | **14.770.033.664** | **8.305.256.448** | **4,4984** |

**Compressão total = 3,5568×** (gate 3,50×; margem **+0,0568× =
134.762.788 bytes**; bpw total 4,4984 < 4,5185 do Plano A). Overhead
de escalas incluído em cada linha. Racional: `down_proj` int6 em
todas (outliers + Hessiano rank-deficiente), `v_proj` int6 em todas
(barato), bordas protegidas, miolo gate/up int3 pagando a conta.

**Alocador por sensibilidade (B2):** greedy dano/byte sobre opções
(3,128)…(8,128) com modelo de erro declarado (bit ≈ ÷4 no MSE,
grupo metade ≈ ×0,7), teto 3,55×, determinístico, fail-closed sem
dano medido. No sintético com dano concentrado em down, protege
down L0 com int8 e mantém gate do miolo em int4, fechando 3,5502×.

## 3. Triagem pré-registrada (só mata, nunca aprova)

Limiares fixos antes de medir (detalhe no `PREREG.md`):
**fatia** 1 camada sensível, resto fp16, 1 janela — mata se
ΔPPL > +2,0%; **subconjunto** 12 camadas (0–3, 22–25, 44–47),
4 janelas — mata se pooled > +9% ou pior > +22%; **completo** só se
pooled ≤ +5% e pior ≤ +10%. O A0 v5 (+33,55%/+71,61%) teria morrido
no subconjunto, economizando a corrida de 48 camadas.

## 4. Implementação local + sintético

`workspace/hpsi-bits-mistos/`: `alocador.py` (contabilidade/alocação/
triagem), `sensibilidade.py` (instrumentação), `quant_misto.py`
(RTN + GPTQ+CD generalizados bits 3–8 + bitstream), `celula_gpu.py`
(fases alocacao/sensibilidade/triagem/completo + `gptq_cd_gpu_misto`
torch generalizado), `hpsi_bits_mistos.ipynb` (célula única, módulos
embutidos), `build_notebook.py`, `test_sintetico.py`, `PREREG.md`,
este `REPORT.md`.

**Sintético CPU: PASS** (13,2 s, `resultado_sintetico.json`):
contabilidade reproduz os totais v5 exatos (7.847.815.168 B,
3,7641135×); B1 3,5568× com margem > 100 MB; alocador respeita teto
e protege o componente quente; pack/unpack roundtrip int3/4/6/8 com
bytes exatos; GPTQ+CD bate RTN no proxy em todos os formatos
(razão ~0,89 no sintético com outliers — **não** os 0,133× do Plano
A, regime diferente: aqui n=4.096, outlier 8×; registrado como
negativo parcial do otimizador neste regime); monotonia int6 < int4
< int3; instrumentação detecta outlier (diag max/média 33,3) e drift;
triagem mata o A0 real e nunca aprova. `py_compile` ok em tudo;
notebook parse ok; `HPSI_FASE=alocacao` executado local imprimindo a
tabela B1 congelada. **GPU não executada.**

Limite honesto da célula: o loop de camadas GPU reusa o streaming v5
com troca pontual documentada (`gptq_cd_gpu` → `gptq_cd_gpu_misto`,
salvar via bitstream); a integração final se confere na **fatia**,
antes de gastar subconjunto/completo. Não é notebook "aperta e
passa" — é o pacote pronto p/ a ordem fatia→subconjunto→completo.

## 5. Negativos e riscos

- Sem dado por camada local, B1 é prior fundamentado, não medição.
  Se o dano for difuso (H1 falsa), B1/B2 morrem na triagem e o
  ataque vira calibração 8× (B3) — pré-registrado, sem afrouxar.
- gate/up int3 no miolo é a aposta que paga a proteção; se gate/up
  forem sensíveis, a triagem mata e o alocador B2 redistribui.
- embed+lm_head int4 RTN nunca teve custo de PPL medido; entra por
  cima de um PPL que já reprova. Medir isolado na fatia se possível.
- Margem de 134,8 MB não é folga p/ overhead inventado: bytes reais
  em arquivo conferidos antes de qualquer claim (regra Plano A).

## 6. Próximos passos + comando exato

1. **B0 primeiro** (barato): ler proxies do manifesto v5 no Drive/
   Kaggle + drift → ranking de dano → decide H1 (bits mistos) vs H2
   (calibração). Se o manifesto estiver acessível na sessão GPU,
   isso é minutos, não uma corrida.
2. Fatia → subconjunto → completo só se encostar (limiares no PREREG).
3. Uma conta por vez, sem cobrança, confirmar cota/disco antes.

```bash
# conferir alocação sem gastar GPU (CPU, segundos)
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-v5 python3 celula_gpu.py
# fatia de triagem na próxima GPU (Kaggle lu9di10 pós-reset 21:00 / Colab)
HPSI_FASE=triagem HPSI_MAX_LAYER=0 HPSI_EMBED_LMHEAD_INT4=1 python3 celula_gpu.py
```

Gate intacto: ≥3,50× total, ΔPPL ≤ +5% cada janela e pooled, hashes,
`dense_bytes_materialized` 0. Nada aprovado nesta noite além do
sintético — o avanço é desenho fechado + instrumentação + triagem
prontos para a próxima cota ser gasta medindo, não repetindo o A0.
