# HPSI Qwen2.5-14B — Pré-registro: atacar os fracos sem enfraquecer os fortes (25/12/2026, noite)

Escrito ANTES de qualquer corrida GPU nova. Trabalho local CPU apenas;
nenhuma cota queimada, nenhum browser, nenhum deploy, nada deletado ou
movido. Pacotes anteriores (`hpsi-bits-mistos/`, `hpsi-colab-v5/`,
`proactivity/hpsi-kaggle-v5/`) intactos; este pacote é novo em
`workspace/hpsi-ataque-fracos/`.

## Gate (congelado, nunca afrouxar)

Compressão **total ≥ 3,50×** (embed+lm_head, norms/biases fp16, escalas,
permutação do act-order e patch incluídos nos bytes) e **ΔPPL ≤ +5% em
cada uma das 4 janelas e no pooled**, hashes conferidos,
`dense_bytes_materialized` 0 por desenho. Alvo de desenho **≥ 3,55×**:
cenário que não fecha o alvo no papel não roda. Sintético PASS não é
evidência de gate; triagem só mata, nunca aprova.

## Fatos que motivam

- A0 uniforme int4 grupo128 (v5, 48 camadas): **reprovado**, ΔPPL pooled
  **+33,55%**, janelas **+71,61 / +62,37 / +5,42 / +8,30%**, compressão
  total **2,91×** (embed+lm_head fp16 naquela execução — o dano medido é
  só das projeções). Não repetir.
- B1 bits mistos (rodada anterior): **3,5568×**, mas paga a proteção de
  down/bordas com **gate/up int3 no miolo** — enfraquece os presumidos
  fortes sem medição de que eles aguentam. Nesta rodada B1 é só
  referência de triagem, não braço principal.
- Calibração do v5: **4×2048 = 8.192 tokens**, um domínio. Para
  `down_proj` (in=13.824) o Hessiano é necessariamente rank-deficiente.
- Suspeitos fracos: `down_proj` (outliers + Hessiano), bordas 0–7/40–47,
  `v/o_proj`, embed/lm_head int4 nunca medido isolado. Presumidos fortes:
  `gate/up_proj` — **piso int4 em todos os braços S0–S5, sem exceção**.

## Sugestões recebidas, julgadas

**Gemini:** embed6/lm_head8 — **morto no papel** (contabilidade em
`contabilidade.py`): com o resto uniforme int4 fecha só **3,5017×**
(margem de 4,0 MB sobre o gate, −114,9 MB do alvo) e zero proteção ao
down; somando down int5 cai para **3,3338×** (fura o gate); financiar
com gate/up int3 no miolo fecha 3,7536× sacrificando os fortes, proibido
nesta rodada. Versão pagável vira o S3 (embed5/lm_head6). Calibração
multi-domínio: **adotada** (desenho abaixo). Anti-outlier: adotado como
act-order + clip search + damp selecionado em held-out (AWQ/RHT fora:
AWQ morreu na v9, AWQ+RHT piorou no sintético do Plano A). Patching:
adotado como S5 (64 colunas/camada do down, bytes contabilizados).

**GPT:** paridade de kernel — **adotada como pré-condição** (dequant/
perm/patch/pack bit-iguais à referência antes de qualquer PPL; scale/zero
arredondados fp16 antes de GPTQ/CD). Calibração 256–512 sequências:
**adotada** (256 primário, 512 só por gatilho medido). Act-order:
adotado com permutação **contabilizada** (4.276.224 bytes) e ablação na
fatia. Grupo64: adotado como S4 e seletivo em S2/S3/S5.

## Cenários (contabilidade exata, act-order incluído; detalhe no REPORT)

| cenário | ideia | compressão | margem gate | gate/up |
|---|---|---|---|---|
| S0_CAL | só método: cal 256 + act-order + clip, int4 uniforme | 3,7621× | 587,9 MB | int4 |
| S1_DOWN5 | down int5 + v int5 todas, q g64 extremas | 3,5527× | 125,2 MB | int4 |
| S2_BORDAS | down int6 bordas + down g64 miolo + o int5 bordas + v int5 | 3,5606× | 143,6 MB | int4 |
| S3_EMBED_LM | embed5/lm6 + down g64 + v int6 | 3,5534× | 126,9 MB | int4 |
| S4_GRUPO64 | grupo64 em tudo, incl. embed/lm | 3,5532× | 126,4 MB | int4 |
| S5_PATCH | down g64 + patch 64 col + o int6 bordas + v int6 + embed5 | 3,5652× | 154,3 MB | int4 |
| REF_B1 | referência anterior (gate/up int3 miolo) | 3,5550× | 130,5 MB | **int3** |
| REF_GEMINI_LITERAL | embed6/lm8, resto uniforme | 3,5017× | 4,0 MB | int4 — não roda |

## Hipóteses e ordem (uma alavanca por vez, parar quando fechar)

- **H-CAL:** o dano é majoritariamente calibração/método (8.192 tokens,
  sem act-order, sem clip). Teste: S0 na fatia + ablação act-order.
- **H-FRACO:** o dano concentra em down/bordas/v. Teste: S1 vs S2 na
  mesma fatia (mesmo Hessiano, mesma janela).
- **H-EMBED:** embed/lm int4 é parte relevante do dano. Teste: fatia
  isolada embed/lm (int4 vs protegido) antes de pagar o S3.
- **H-GRUPO:** grupo64 resolve onde bit extra não precisa. Teste: S4.
- S5 (composto) só entra se patch/proteções isoladas mostrarem sinal;
  composto primeiro confundiria a atribuição.

Ordem de gasto: papel (feito) → fatias isoladas (L0 + embed/lm, até 4
braços comparados no mesmo Hessiano) → subconjunto 12 camadas
(0–3, 22–25, 44–47) com 1–2 braços vivos → completo com **um** braço,
só encostando. Completo reprovado não gera segundo completo na mesma
sessão sem novo pré-registro/ordem.

## Calibração ampliada (desenho congelado)

256 sequências × 2048 = **524.288 tokens** (64× o v5): wikitext_train 64,
en_geral 64, pt_geral 32, código 32, matemática/ciência 32,
diálogo/instrução 32. Split estratificado determinístico: **224 para o
Hessiano + 32 held-out** para selecionar damp/clip/act-order — nunca
selecionar pelas janelas de avaliação. Fontes congeladas por manifesto
(fonte+licença+sha256) antes da GPU; fonte indisponível não é substituída
em silêncio. Descontaminação: rejeita sequência com 13-grama exata das
janelas de eval ou duplicata exata (`calibracao.validar_manifesto`,
fail-closed). Sequência é trecho único de documento. Escalação para 512
só se o gatilho split-half disparar (proxy cruzado desvia >20% de 1) e
dentro do teto de orçamento. Hessiano sequencial sobre hidden já
quantizado no completo; no subconjunto, sequencial dentro do subconjunto
com as demais camadas fp16; na fatia L0, entrada fp16 (isola a camada).

## Kill criteria (limiares fixos antes de medir; `triagem.py`)

- **Papel:** cenário < 3,55× ou gate/up < int4 não roda (Gemini literal e
  B1 mortos aqui como braços principais).
- **Paridade:** kernel ≠ referência bit a bit ⇒ aborta antes de PPL.
- **Fatia L0** (resto fp16, janela 1 — a pior do A0, pré-registrada):
  ΔPPL > **+2,0%** mata o braço.
- **Fatia embed/lm:** int4 custando ≤ +0,5% ⇒ alavanca morta (não pagar
  S3); protegido ainda > +2,0% ⇒ braço morto.
- **Act-order:** melhora < 0,2 pp de ΔPPL e < 10% de proxy ⇒ descartar
  (permutação+kernel não pagam). **Patch:** corta < 15% do proxy ⇒ fora.
- **Subconjunto:** pooled > +9% ou pior janela > +22% mata; completo só
  se pooled ≤ +5% **e** pior ≤ +10%; vivo mas longe ⇒ próximo cenário
  pré-registrado, sem gastar o completo e sem inventar alocação nova.
- **Completo:** qualquer janela/pooled > +5% ou compressão < 3,50× =
  FAIL do braço, registrado com o mesmo destaque. Baseline pooled > 15,
  hash divergente ou hidden não-finito = avaliação inválida, abortar.
- **Relógio/orçamento Kaggle:** fatia ≤ 60 min, subconjunto ≤ 150 min,
  completo ≤ 420 min, **pacote ≤ 600 min (10 h das 30 h semanais)**.
  Estourou ⇒ aborta e preserva checkpoint; uma conta por vez, sem
  cobrança, confirmar cota resetada e disco (~29,5 GB de shards +
  hidden de calibração) antes de ligar GPU.

## Instrumentação mínima (sem custo relevante)

Por (camada, proj): proxy Hessiano em held-out, rel_mse, diag(H)
max/média e p99/média, rank efetivo, jitter do Cholesky, mudanças do CD.
Por camada: drift do hidden quant vs baseline (rel L2 + cosseno).
Manifesto por projeção com bytes reais em arquivo + sha256; bytes reais
conferidos contra a contabilidade antes de qualquer claim.
