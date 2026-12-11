# Feature 019 — Inicialização k-means++ no treino de codebooks

Origem: lacuna no treino (003/008/009). `train_codebook` inicializa
os centros por Forgy (k pontos da amostra uniformes sem reposição);
Lloyd a partir de centros iniciais mal espalhados cai em ótimo local
pior, e o multi-restart (014) paga restarts inteiros para mitigar
isso. k-means++ (Arthur & Vassilvitskii, 2007 — técnica conhecida,
não invenção do HPSI) amostra cada centro seguinte com
probabilidade proporcional à distorção quadrática ao centro mais
próximo já escolhido, espalhando a inicialização. Hipótese a medir,
não assumida: mesmo orçamento de iterações, MSE final menor após
beam+par. Sem fixture real (D-15 G0 continua bloqueado; nenhum
fixture sintético substitui esse gate), sem mudança de formato, sem
decisão D1–D5 (Feature 007 intocada) e sem decisão de linhagem:
mesma representação, mesmos stages/K/dim e bytes; kernels não
mudam. Não duplica as frentes 018 em curso (pair-joint e
shortlist adaptativa no par): esta feature é só inicialização de
treino. Default segue Forgy, reproduzindo o comportamento atual
exatamente (mesma sequência de RNG).

Protótipo sintético (seed 7, treino `sample_size=16384,
iterations=10`, beam 8, par shortlist 16): 512x512, MSE após
beam+par — 2 estágios Forgy 1,7913e-4 vs k-means++ 1,7862e-4
(−0,29%); 4 estágios 1,5435e-5 vs 1,5363e-5 (−0,46%). Em 256x256
(`sample_size=8192`): 4 estágios −3,0%, mas 2 estágios +0,45%
(pior). Ou seja: ganho intermitente, dependente de escala/estágios
— por isso opção explícita com default inalterado, não troca de
default.

## Requisitos

- FR-001: `init="kmeans++"` em `train_codebook`,
  `train_codebook_weighted`, `train_additive_codebooks` e
  `train_additive_codebooks_weighted`. Primeiro centro uniforme na
  amostra; cada seguinte com probabilidade ∝ distorção ao centro
  mais próximo (ponderada por `moments` na variante 009). Se toda
  a distorção for zero (amostra degenerada), centro uniforme.
  `init="forgy"` (default) reproduz o atual exatamente.
- FR-002: Taxa/representação inalteradas; kernels consomem sem
  mudança. Nenhuma guarda de MSE é prometida: inicialização não é
  refinamento guardado — pode perder (medido em 256x256/2
  estágios) e isso é divulgado, não escondido.
- FR-003: Determinístico dada a seed (mesmo `default_rng(seed)`;
  amostragem da amostra idêntica nos dois modos, só a escolha dos
  centros iniciais difere).
- FR-004: Validação antes de treinar: `init` fora de
  `{"forgy", "kmeans++"}` levanta `ValueError`; demais validações
  intactas. `k` maior que a amostra levanta `ValueError` nos dois
  modos (antes: erro do RNG no Forgy).
- FR-005 (custo divulgado): encoder-only. Inicialização
  `O(k * sample_size * dim)` sequencial em k (256 passos vetorizados
  sobre a amostra), sem cópias densas novas além de um vetor de
  distorções da amostra.
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature019.py`, mesma taxa, beam+par com treino Forgy
  vs k-means++ (mesmas iterações) e k-means++ com metade das
  iterações, 2 e 4 estágios. Nenhum claim de tensor real.

## Clarificações

- Não compõe com multi-restart (014) nesta feature: `init` não é
  exposto lá; compor é trabalho futuro se o ganho se confirmar.
- Trocar o default exigiria evidência em mais seeds/escalas e
  tensor real (G0); fora de escopo.
