# HPSI Qwen2.5-14B — atacar os fracos sem enfraquecer os fortes (25/12/2026, noite)

Trabalho **local CPU apenas**: sem GPU, sem browser, sem Colab/Kaggle/
ModelScope, sem queimar cota, sem deletar/mover, sem deploy, custo zero.
Pacote novo em `workspace/hpsi-ataque-fracos/`; originais intactos.
Pré-registro em `PREREG.md`, escrito antes de qualquer corrida nova.

## Veredito honesto (resumo)

Dá para proteger down/bordas **sem** pagar com gate/up int3 — mas só
porque a maior alavanca desta rodada não é bit, é método: calibração
64× maior e multi-domínio, act-order e clip search custam quase zero
bytes (a permutação, 4,3 MB, agora está contabilizada). Se o dano for
majoritariamente calibração — hipótese forte, dado que o v5 calibrou com
8.192 tokens para um Hessiano de entrada 13.824 — o S0 (int4 uniforme,
3,7621×) fecha com folga enorme. Se o dano concentrar nos fracos, S1/S2
protegem down/bordas/v mantendo gate/up em int4 e fechando 3,55×+. O
que **não** fecha é o Gemini literal: embed6/lm_head8 consome sozinho
quase toda a margem do gate (3,5017×, 4,0 MB de folga) e deixa o down
desprotegido; com down int5 fura o gate (3,3338×). Nada aqui é evidência
de gate: é desenho fechado no papel + triagem que mata cedo + pacote
pronto para a próxima cota ser gasta medindo, não repetindo o A0
(+33,55% pooled, janelas +71/+62/+5/+8%) nem o B1 sem saber se gate/up
aguentam int3.

## 1. Contabilidade exata dos cenários

Base: 14.770.033.664 params, fp16 = 29.540.067.328 bytes. Formato:
codes bitstream + scale/zero fp16 por grupo (bpw = bits + 32/grupo),
norms/biases fp16, **permutação act-order uint16 = 4.276.224 bytes** e
patch contabilizados. Uniforme int4 grupo128 sem permutação reproduz o
número conhecido do v5: 7.847.815.168 bytes = 3,7641×; B1 sem
permutação reproduz 8.305.256.448 = 3,5568×. Orçamento de proteção:
473,3 MB até o alvo de desenho (3,55×), 592,2 MB até o gate (3,50×).

Custo exato de cada alavanca (sobre o uniforme int4 grupo128):

| alavanca | bytes extras |
|---|---|
| down int4→int5, 48 camadas | +424.673.280 |
| down grupo128→64, 48 camadas | +106.168.320 |
| grupo64 em todas as projeções | +412.876.800 |
| o int4→int6 nas bordas (16) | +104.857.600 |
| v int4→int6, 48 camadas | +62.914.560 |
| embed ou lm_head +1 bit | +97.320.960 cada |
| embed6+lm_head8 (Gemini literal) | +583.925.760 |
| patch 64 colunas/camada no down | +31.463.424 |
| permutação act-order (tudo) | +4.276.224 |
| gate/up int4→int3 no miolo (B1) | −566.231.040 (o que evitamos) |

Cenários pré-registrados (todos com act-order+clip+calibração 256;
S0–S5 com gate/up ≥ int4 em todas as camadas, conferido em código):

| cenário | desenho | bytes | compressão | margem gate | margem alvo |
|---|---|---|---|---|---|
| S0_CAL | int4 uniforme, só método | 7.852.091.392 | **3,7621×** | 587.927.844 | 469.054.334 |
| S1_DOWN5 | down5+v5 todas, q g64 extremas | 8.314.775.552 | **3,5527×** | 125.243.684 | 6.370.174 |
| S2_BORDAS | down6 bordas, down g64 miolo, o5 bordas, v5, q g64 extr. | 8.296.425.472 | **3,5606×** | 143.593.764 | 24.720.254 |
| S3_EMBED_LM | embed5/lm6, down g64, v6 | 8.313.137.152 | **3,5534×** | 126.882.084 | 8.008.574 |
| S4_GRUPO64 | grupo64 em tudo incl. embed/lm | 8.313.628.672 | **3,5532×** | 126.390.564 | 7.517.054 |
| S5_PATCH | down g64+patch64, o6 bordas, v6, embed5, lm g64 | 8.285.700.096 | **3,5652×** | 154.319.140 | 35.445.630 |
| REF_B1 | B1 com permutação (gate/up int3 miolo) | 8.309.532.672 | 3,5550× | 130.486.564 | 11.613.054 |
| REF_GEMINI_LITERAL | embed6/lm8, resto uniforme | 8.436.017.152 | 3,5017× | 4.002.084 | **−114.871.426** |
| REF_GEMINI_DOWN5 | literal + down5 | 8.860.690.432 | **3,3338×** | −420.671.196 | −539.544.706 |
| REF_GEMINI_FUNDED | literal pago com gate/up int3 miolo | 7.869.786.112 | 3,7536× | 570.233.124 | 451.359.614 |

Leitura: S1/S3/S4 fecham o alvo com margem fina (6–8 MB) — qualquer
tensor extra não contabilizado quebra o alvo (não o gate, cuja margem é
125 MB+); por isso permutação e patch entraram na conta e o pré-registro
proíbe tensor extra fora do manifesto. S2 e S5 têm folga maior sobre o
alvo. O Gemini literal é inviável como braço: ou não protege o down, ou
fura o gate, ou sacrifica gate/up — as três saídas estão proibidas ou
reprovadas nesta rodada. A versão pagável (embed5/lm6) é o S3, e mesmo
ela só roda se a fatia isolada provar que embed/lm int4 é parte do dano.

## 2. Calibração ampliada (desenho)

256 sequências × 2048 = 524.288 tokens (64× os 8.192 do v5), cotas
fixas multi-domínio (wikitext_train 64, en_geral 64, pt_geral 32, código
32, matemática/ciência 32, diálogo/instrução 32), split estratificado
224 Hessiano + 32 held-out para selecionar damp/clip/act-order sem tocar
no eval. Manifesto com fonte+licença+sha256 congelado antes da GPU,
descontaminação por 13-grama exata contra as janelas de eval e dedup
exata, fail-closed (`calibracao.py`). Escalação para 512 só por gatilho
split-half medido na fatia (proxy cruzado desvia >20%), dentro do teto
de orçamento — é o teto do GPT (256–512) sem gastar 512 por padrão.

Estimativas declaradas (não medição; eficiência T4 assumida de
25 TFLOPS efetivos, refutável pelo relógio da fatia): forward de
calibração 15,49 PFLOP (~10 min), Hessiano completo 17,54 PFLOP
(~12 min), Hessiano do subconjunto 4,38 PFLOP (~3 min), eval das
4 janelas 484 TFLOP. Loops GPTQ/CD em Python e I/O de shards dominam o
relógio real — por isso o kill é por teto de relógio, não pela
estimativa: fatia ≤60 min, subconjunto ≤150 min, completo ≤420 min,
**pacote ≤600 min (10 h das 30 h semanais do Kaggle)**.

## 3. Método anti-outlier e paridade de kernel

Act-order (colunas em ordem decrescente de diag(H), grupos na ordem
permutada, codes armazenados permutados + perm uint16), clip search por
grupo (grade inclui 1,0: nunca pior que min/max no MSE declarado, zero
bytes extras), damp selecionado em held-out, patch das 64 colunas de
maior contribuição ao proxy no S5. AWQ/RHT/SmoothQuant fora (negativos
anteriores registrados). Paridade de kernel como pré-condição: scale/zero
arredondados fp16 antes de GPTQ/CD, dequant de referência bit-igual ao
kernel-sim com perm+patch, pack/unpack exato — sem paridade, sem PPL.

## 4. Triagem rápida e kill criteria

Papel → fatias isoladas → subconjunto → completo só encostando.
Fatia L0 (resto fp16, janela 1, a pior do A0): ΔPPL > +2,0% mata.
Fatia embed/lm isolada decide a alavanca Gemini antes de pagá-la
(int4 ≤ +0,5% ⇒ alavanca morta; protegido > +2,0% ⇒ braço morto).
Ablação act-order na fatia (melhora <0,2 pp e <10% de proxy ⇒ fora).
Subconjunto 12 camadas (0–3, 22–25, 44–47): pooled > +9% ou pior > +22%
mata (o A0 real, +33,55/+71,61, morreria aqui); completo só com pooled
≤ +5% e pior ≤ +10%, um braço só. Vivo mas longe ⇒ próximo cenário
pré-registrado, sem inventar alocação pós-hoc e sem afrouxar limiar.
Kill por relógio e por orçamento acima; avaliação inválida (baseline
pooled >15, hash divergente, não-finito) aborta sem reportar delta.

## 5. Sintético CPU: PASS

`test_sintetico.py` em 3,5 s, `resultado_sintetico.json`:
contabilidade reproduz uniforme (7.847.815.168 B, 3,7641×) e B1
(8.305.256.448 B, 3,5568×); S0–S5 fecham ≥3,55× com permutação na conta
e gate/up ≥ int4; Gemini literal fora do alvo, com down5 fora do gate,
financiado só com gate/up int3; manifesto de calibração aceita o válido
e rejeita contaminado/duplicado, split 224/32 estratificado, gatilho
512 e seleção held-out corretos; Hessiano em chunks igual ao direto;
act-order+clip cortam o proxy sintético para 0,903× do sem-método
(clip sozinho: MSE de RTN 0,891×); patch de 16 colunas corta 48,3% do
proxy sintético; paridade kernel bit-igual com perm+patch; pack/unpack
int3/4/5/6/8 exato; triagem mata o A0 real e nunca aprova; orçamento
aborta acima dos tetos. `py_compile` ok em tudo; fases CPU da célula
executadas local (alocação congelada + paridade OK); fase GPU sem
confirmação de cota recusa (fail-closed conferido); notebook parse ok.
**GPU não executada.** Limite honesto: o loop de camadas GPU reusa o
streaming do pacote v5 do Kaggle com quantizador/alocação novos;
integração se confere na fatia antes de gastar subconjunto/completo —
não é notebook "aperta e passa".

Riscos registrados: margem de alvo fina em S1/S3/S4 (6–8 MB); fatia L0
pode não representar o miolo (subconjunto cobre); patch sintético é
regime favorável (outlier 8×, 16/512 colunas) e não promete 48% no
modelo real; calibração multi-domínio pode diluir o domínio do eval
(mitiga: 64/256 wikitext_train + held-out estratificado); act-order
aumenta complexidade de kernel (mitiga: paridade + ablação com kill).

## 6. Próximos passos + comando exato

1. Congelar manifesto de calibração (fontes/licenças/sha256) e validar
   com `calibracao.validar_manifesto` — CPU, antes de qualquer GPU.
2. Na próxima janela Kaggle (cota confirmada, uma conta, sem cobrança,
   disco conferido): fatias isoladas → subconjunto → completo só
   encostando, tetos de relógio do PREREG.

```bash
# CPU, segundos, sem gastar GPU
HPSI_FASE=alocacao HPSI_ROOT=/kaggle/working/hpsi-ataque-fracos python3 celula_kaggle.py
HPSI_FASE=paridade python3 celula_kaggle.py
# fatia (teto 60 min), depois subconjunto/completo só pelos vereditos
HPSI_FASE=fatia HPSI_CENARIO=S0_CAL HPSI_CONFIRMA_COTA=1 HPSI_CONFIRMA_DISCO=1 python3 celula_kaggle.py
```

Gate intacto: ≥3,50× total, ΔPPL ≤ +5% cada janela e pooled, hashes,
`dense_bytes_materialized` 0. Artefatos: `PREREG.md`, `REPORT.md`,
`README.md`, `contabilidade.py`, `quant_ataque.py`, `calibracao.py`,
`triagem.py`, `celula_kaggle.py`, `build_notebook.py`,
`hpsi_ataque_fracos.ipynb`, `test_sintetico.py`,
`resultado_sintetico.json`, `alocacoes_congeladas.json` — todos em
`workspace/hpsi-ataque-fracos/`.
