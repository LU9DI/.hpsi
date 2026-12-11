# Feature 016 — Shortlist adaptativa no refinamento triplo

Origem: item aberto nomeado no converge da Feature 015
("shortlist adaptativa"). O triplo fixo (015) gasta o mesmo número
de candidatos em todo subvetor; subvetores já bem aproximados têm
pouco a ganhar com shortlist larga, e os de resíduo grande são os
que ainda compram MSE. Realocar o mesmo orçamento médio de
candidatos para o quartil de maior resíduo deve render mais
distorção por candidato — hipótese a medir, não assumida. Sem
fixture real (D-15 G0 continua bloqueado; nenhum fixture sintético
substitui esse gate), sem mudança de formato, sem decisão D1–D5
(Feature 007 intocada) e sem decisão de linhagem: mesma
`AdditiveRepresentation`, mesmos stages/K/dim e bytes; kernels não
mudam. Default segue o comportamento fixo da 015.

## Requisitos

- FR-001: `refine_additive_triples(..., adaptive=True)` trata
  `shortlist` como orçamento médio: por visita de trinca, o quartil
  exato de subvetores com maior distorção residual corrente
  (ponderada com `moments`, 009) usa shortlist larga e o restante
  shortlist estreita (`shortlist-2`), dimensionadas para a média de
  candidatos por subvetor nunca exceder `(shortlist+1)**3`
  (incumbente incluído). `shortlist=8` → 11/6 (média 689 ≤ 729);
  `shortlist=6` → 7/4 (média 222 ≤ 343); `shortlist=1` degenera
  para o fixo. Incumbente sempre candidato; centros intocados.
- FR-002 (guarda): idêntica à 015 — passe só aceito se a distorção
  medida não piorar; resultado nunca pior que a entrada; empate
  encerra. Adaptativo não é garantido melhor que o fixo de mesmo
  orçamento: isso é resultado medido (FR-006), não invariante.
- FR-003: Taxa inalterada; kernels consomem sem mudança.
  `adaptive=False` (default) reproduz a 015 exatamente.
- FR-004: Determinístico (sem RNG; quartil por argpartition sobre
  distorção residual, empates pela ordem de índice). Validação:
  `adaptive` deve ser `bool`; demais validações da 015 intactas.
  `stages < 3` devolve `rep` inalterado.
- FR-005 (custo divulgado): encoder-only. Candidatos médios por
  subvetor ≤ fixo de mesmo `shortlist`; o buffer de score é
  limitado pelo tier largo (chunk adaptativo ~4M elementos). O
  custo de ordenar o resíduo por visita é `O(m*n/dim)`.
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature016.py`, mesma taxa, beam+par vs +triplo fixo
  8 vs +triplo adaptativo 8 (mesmo orçamento) vs +triplo
  adaptativo 6 (orçamento menor), 3 e 4 estágios. Nenhum claim de
  tensor real.

## Clarificações

- Não compõe treino novo nem reajusta centros; é alocação de
  candidatos dentro do refinamento de códigos da 015.
- 4-opt e beam-joint por restart seguem abertos (converge 015).
