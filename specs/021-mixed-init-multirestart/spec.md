# Feature 021 — init misto por restart no multi-restart

Origem: item aberto do converge da Feature 020 ("init misto por
restart"). A 020 compôs um único `init` com todos os restarts da 014:
Forgy em todos ou k-means++ em todos. Hipótese a medir, não assumida:
alternar os dois inits entre restarts compra diversidade de ótimos
locais que um init só não compra, no mesmo número de restarts e na
mesma taxa — ou, ao contrário, dilui o init melhor e perde para o
puro. Sem fixture real (D-15 G0 continua bloqueado; nenhum fixture
sintético substitui esse gate), sem mudança de formato, sem decisão
D1–D5 (Feature 007 intocada) e sem decisão de linhagem: mesma
representação, mesmos stages/K/dim e bytes; kernels não mudam.
Default segue Forgy, reproduzindo a 014/020 exatamente.

## Requisitos

- FR-001: `init="mixed"` em `train_additive_multirestart`: restart
  `r` par treina com Forgy, `r` ímpar com k-means++ (019), nas
  variantes plain e ponderada por momentos (009). Os treinadores de
  um codebook só continuam rejeitando `"mixed"` (não é um init de
  centros, é uma política entre restarts).
- FR-002: O restart 0 do misto é Forgy, logo a guarda da 014
  compara contra o pipeline de 1 restart Forgy: o resultado misto
  nunca é pior que esse pipeline, na mesma taxa. Nenhuma guarda
  contra o puro k-means++ é prometida: o misto pode perder para ele
  e isso é medido, não escondido. `restarts=1` com `"mixed"` é
  exatamente o pipeline de 1 restart Forgy.
- FR-003: Determinístico dadas as seeds (mesma derivação
  `seed + r * 10007` da 014; só o init de cada restart alterna).
  `init="forgy"`/`"kmeans++"` reproduzem a 020 exatamente.
- FR-004: Validação antes de treinar: `init` fora de
  `{"forgy", "kmeans++", "mixed"}` levanta `ValueError`; demais
  validações da 014/020 intactas.
- FR-005 (custo divulgado): encoder-only. Custo da 014/020 com a
  inicialização k-means++ `O(k * sample_size * dim)` só nos restarts
  ímpares; nenhum pipeline final extra.
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature021.py`, mesma taxa, multi-restart 4 Forgy vs
  4 k-means++ vs 4 misto vs 2 misto, 2 e 4 estágios. Nenhum claim
  de tensor real.

## Clarificações

- Trocar o default exigiria evidência em mais seeds/escalas e tensor
  real (G0); fora de escopo.
- Medir k-means++/misto sob beam-joint/triple-joint segue aberto
  (019/020); esta feature não toca esses pipelines.
