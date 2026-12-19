# Pré-registro: grupo menor + escala fp16 e AWQ por canal no VQ de lineares

Fixado ANTES de rodar (2026-12-18, rodada noturna HPSI). Não alterar
limiar depois de ver número. Negativo tem o mesmo destaque que positivo.
Nenhum gate existente é afrouxado; codec de produção não muda por este
experimento — no máximo vira candidato para o sweep v7 do 14B.

## Contexto

Codec atual dos lineares (7B aprovado 3,878x / PPL agregado +1,04%;
14B reprovado, erro estrutural nos lineares): VQ dim=2, K=256
(4 bits/peso) + escala fp32 por (linha, grupo=128), treinado/encodado
com momentos diagonais `a = sqrt(E[x^2])` normalizados, sem clipping.
Bytes/peso: 4 + 32/128 = 4,25 bpw (fora codebook).

## Variantes (mesmo VQ, mesmos momentos, mesmo orçamento de k-means)

- `base_g128_fp32`: codec atual replicado (grupo 128, escala fp32).
- `g64_fp16`: grupo 64, escala fp16. Bytes de escala idênticos ao base
  (2/64 = 4/128 B/peso) → comparação a bytes iguais.
- `g128_fp16`: grupo 128, escala fp16 (menos bytes: 4,125 bpw).
- `awq_g128_fp32`: escala por canal `s_j = (a_j/geomean(a))^alpha`,
  alpha em {0; 0,25; 0,5; 0,75; 1} escolhido pelo objetivo ponderado de
  calibração (alpha=0 = base sempre no grid); encoda `W diag(s)` com
  momentos ajustados `a'_j = a_j/s_j`, decodifica dividindo por `s`.
  Bytes extras honestos: fp16 por coluna.

Bytes honestos de cada variante = codes + codebook fp32 (256x2) +
escalas (+ vetor AWQ). Sem download, tudo sintético semeado.

## Casos sintéticos (512x1024, sementes fixas no benchmark)

1. `iid`: W gaussiano iid; `a` lognormal sigma=1.
2. `colscale`: escala por coluna do W lognormal sigma=0,7; `a` lognormal sigma=1.
3. `outlier`: 1% das colunas com `a` x20; W gaussiano.
4. `blockscale`: escala por (linha, bloco de 128) lognormal sigma=0,5
   (caso que favorece grupo menor — declarado); `a` lognormal sigma=1.

Held-out: 256 amostras `x_j ~ N(0, a_j^2)` independentes (mesma hipótese
diagonal do objetivo do codec — limitação declarada, não é PPL).
Métricas: MSE relativo de saída held-out
`E||(W-Ŵ)x||²/E||Wx||²`, cosseno de saída, MSE relativo dos pesos.

Desvio declarado vs script Kaggle: k-means com amostra 16384 subvetores
e 12 iterações (script: 65536/25) por orçamento de CPU local; idêntico
para todas as variantes.

## Limiares (fixados antes)

- Primário `g64_fp16` vs base: razão média (entre casos) do MSE
  relativo held-out <= 0,90 E nenhum caso > 1,02 E bytes <= base.
  Passar = candidato ao sweep v7; falhar = não recomendar.
- `awq_g128_fp32`: razão média <= 0,90 E nenhum caso > 1,05 E
  bytes <= 1,01x base.
- `g128_fp16`: razão <= 1,01 na média e em cada caso (economia de
  bytes sem custo de erro mensurável).
