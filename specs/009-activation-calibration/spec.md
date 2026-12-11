# Feature 009 — Activation-aware calibration (diagonal moments)

Origem: inventário `docs/ideas-inventory-2026-12-11.md` ("Calibração
ciente de ativações (momentos diagonais) ... na main dá para testar
com ativações sintéticas correlacionadas; valor real exige ativações
reais; exige spec própria e cuidado para não virar claim real").
Esta spec é esse cuidado: tudo aqui é sintético, nenhum claim sobre
modelo real, sem fixture G0, sem formato novo.

## Ideia

O erro de saída de uma linha é `sum_j x_j * (w_j - ŵ_j)`; sob
independência, sua variância esperada é `sum_j E[x_j^2] * e_j^2`.
Treinar/codificar o VQ minimizando MSE de pesos puro trata toda
coluna igual; ponderar a distorção pelos momentos diagonais
`E[x_j^2]` estimados num split de calibração concentra a taxa nas
colunas que as ativações realmente amplificam. Representação e taxa
são as da Feature 004 (mesmos codes/codebook em bytes); só o
treino/encode mudam. Momentos não vão para o artefato (são
parâmetro de conversão; descritor é Feature 007/D1-D5).

## Requisitos

- FR-001: `diagonal_moments(x_cal)` retorna `mean(x^2, axis=0)`
  normalizado para média 1 (invariante a escala global das
  ativações), float64, validado (2-D, finito, não-vazio).
- FR-002: `train_codebook_weighted(w, moments, ...)` é o Lloyd
  determinístico da Feature 003 com atribuição e atualização de
  centros ponderadas por coordenada: distância
  `sum_j a_ij (x_ij - c_kj)^2`, centro
  `sum_i a_ij x_ij / sum_i a_ij` sobre atribuídos, onde `a_i` são os
  momentos das colunas do subvetor `i`. Cluster vazio: reseed
  determinístico no ponto de maior distorção ponderada.
- FR-003: `encode_codebook_weighted(w, codebook16, moments, dim)`
  atribui cada subvetor pelo mesmo critério ponderado.
- FR-004: Momentos validados: 1-D, comprimento `n`, finitos,
  `>= 0`, nem todos zero. Momento zero é permitido (coluna que a
  calibração nunca ativa não recebe taxa).
- FR-005: Protocolo de avaliação honesto: momentos só do split de
  calibração; erro reportado em split held-out disjunto; MSE de
  pesos pode piorar (é a troca) e deve ser reportado junto.
- FR-006: Sem claim real: ativações sintéticas com escalas por
  coluna heterogêneas; com ativações i.i.d. o ganho esperado é ~0.

## Fora de escopo

Hessiana completa/off-diagonal (GPTQ etc.), calibração em modelo
real, persistir momentos no formato, Additive ponderado e joint ponderado (008 x 009) foram
implementados como follow-ups na mesma rodada (ver converge).

## Aceitação

- AC-001: Em sintético com escalas heterogêneas, erro held-out do
  ponderado < não ponderado na mesma taxa; MSE de pesos reportado.
- AC-002: Momentos uniformes reproduzem aproximadamente o caminho
  não ponderado; determinismo; validação de momentos.
- AC-003: Suíte completa verde; nenhum artefato de benchmark tocado.
