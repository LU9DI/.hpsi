# Feature 026 — entropia conjunta entre estágios (diagnóstico)

Origem: item aberto do converge da Feature 023 ("entropia conjunta
entre estágios"). A 023 mediu só marginais e divulgou que o piso
independente ignora correlação entre estágios (entropia conjunta
<= soma das marginais). O próximo passo natural da 025 (triple-joint
no tensor real da 024) e escala 4096 seguem abertos, mas o pipeline
multi-restart completo no tensor 512x2048 custaria muito mais que o
encode único de 55–138 s medido na 024; esta rodada pega o item
menor executável do converge. Diagnóstico somente leitura, sem
mudança de formato/taxa/kernel, sem decisão D1–D5 nem de linhagem.
Benchmark sintético rotulado; D-15 G0 segue NÃO aprovado e nenhum
fixture sintético substitui o gate.

## Requisitos

- FR-001: `joint_code_usage_stats(rep)` em `hpsi/codec.py`, só
  `AdditiveRepresentation` (revalidada; outro tipo -> `ValueError`).
  Para cada par de estágios adjacentes devolve: amostras, bins
  conjuntos ocupados/totais (K^2), entropias marginais, entropia
  conjunta plug-in, entropia condicional H(s+1|s), informação
  mútua plug-in e corrigida por Miller–Madow.
- FR-002: Viés divulgado, não escondido: o estimador plug-in
  subestima entropia conjunta (e superestima MI) quando as
  amostras são poucas frente a K^2 bins. A correção Miller–Madow
  `(m-1)/(2*N*ln2)` (m = bins ocupados) é reportada ao lado do
  valor bruto; MI corrigida pode ficar negativa (sem clamp) —
  leitura: sem evidência de correlação acima do viés. A correção
  é aproximação de primeira ordem, não garantia em regime esparso.
- FR-003: Agregados honestos: piso independente (023), piso em
  cadeia de Markov adjacente `H(s0) + soma H(s+1|s)` bruto e
  corrigido, em bits/peso, e o ganho extra potencial da codificação
  conjunta adjacente (= soma das MI). Ignora dependência
  não-adjacente, overhead de codebooks/índices/modelo entrópico e
  custo de acesso aleatório: diagnóstico, não promessa de formato.
  Estágio único: sem pares, piso em cadeia = piso independente.
- FR-004: Somente leitura, determinístico, O(códigos) por par e
  memória O(K^2) de contagem; fora do caminho do kernel. O
  alinhamento entre estágios usa a mesma posição nos códigos
  armazenados (transpose interno idêntico por estágio).
- FR-005: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature026.py`, 1024x1024 (4x códigos/estágio da 023,
  para reduzir o viés frente aos K^2 bins), greedy k-means++ +
  beam, 2 e 4 estágios, mesma taxa; baseline de embaralhamento
  determinístico (permutação dos códigos do estágio seguinte) como
  checagem empírica do viés do MI plug-in. Sem claim real.

## Clarificações

- MI adjacente positiva não autoriza codificação entrópica
  conjunta: formato, modelo de contexto e acesso aleatório
  exigiriam spec própria com tensor real (G0).
- Correlação em sintético gaussiano i.i.d. não implica correlação
  em pesos reais estruturados, e vice-versa.
