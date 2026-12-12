# Feature 023 — diagnóstico de entropia de uso dos códigos

Origem: ideia pesquisada registrada em
`docs/ideas-inventory-2026-12-11.md` ("Diagnóstico de entropia de
uso dos códigos", a partir de VQ com restrição de entropia/RDVQ) e
item aberto do converge da Feature 021. Codificação entrópica dos
códigos mudaria formato e acesso aleatório do kernel — decisão de
formato, fora de escopo sem spec própria. O passo subordinado e
seguro é só medir: quanta taxa fixa (log2 K bits/código) é
desperdiçada pela distribuição empírica de uso de cada estágio, e
quantos centros estão mortos. Sem fixture real (D-15 G0 continua
bloqueado; nenhum fixture sintético substitui esse gate), sem
mudança de formato/taxa/kernel e sem decisão D1–D5 (Feature 007
intocada): diagnóstico puro sobre representações já validadas.

## Requisitos

- FR-001: `code_usage_stats(rep)` em `hpsi/codec.py` aceita
  `AdditiveRepresentation`, `CodebookRepresentation` e
  `ScaledCodebookRepresentation` (revalidadas antes de medir) e
  devolve, por estágio: códigos totais, centros usados/mortos,
  entropia empírica em bits/código, teto fixo log2 K, desperdício
  (teto − entropia) e perplexidade 2^H. Tipo fora dessas três
  representações levanta `ValueError`.
- FR-002: Agregados honestos: taxa fixa e piso entrópico em
  bits/peso (soma das entropias marginais por estágio / dim) e o
  desperdício correspondente. O piso é o de codificação entrópica
  independente por estágio: ignora correlação entre estágios
  (entropia conjunta ≤ soma das marginais), overhead de
  codebooks/índices e custo de acesso aleatório — é diagnóstico de
  taxa desperdiçada, não promessa de formato nem de compressão.
- FR-003: Somente leitura e determinístico: não muta a
  representação, resultado idêntico em chamadas repetidas e
  invariante ao layout transposto interno dos códigos (contagem
  sobre todos os códigos do estágio). Custo O(códigos) por estágio,
  memória O(K); fora do caminho do kernel.
- FR-004: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature023.py`, treino greedy com init k-means++ (019) +
  encode beam (011), 2 e 4 estágios, mesma taxa; sem pair
  refinement/multi-restart — o diagnóstico é sobre os códigos,
  não sobre o pipeline, e o custo de encode nesta VM não paga o
  pipeline completo só para medir entropia, entropia/desperdício/centros mortos por
  estágio ao lado do MSE. Nenhum claim de tensor real.

## Clarificações

- Entropia baixa não autoriza sozinha codificação entrópica:
  formato, acesso aleatório e kernel teriam de ser redesenhados e
  medidos em spec própria, com tensor real (G0).
- Centros mortos em sintético gaussiano não implicam centros
  mortos em pesos reais estruturados.
