# Feature 015 — Refinamento triplo (3-opt) de códigos aditivos

Origem: item aberto nomeado nos converges das Features 013/014
("3-opt/shortlist adaptativa", adiado). O par (013) reotimiza dois
estágios por vez sobre centros congelados; um segundo passe de par
satura (protótipo 512x512 sintético, 4 estágios: par 1,54346e-5 →
par2 1,54333e-5, −0,01%). Reotimizar três estágios conjuntamente
escapa desse ótimo local de pares. Sem fixture real (D-15 G0
continua bloqueado; nenhum fixture sintético substitui esse gate),
sem mudança de formato, sem decisão D1–D5 (Feature 007 intocada) e
sem decisão de linhagem: mesma `AdditiveRepresentation`, mesmos
stages/K/dim e bytes; kernels não mudam.

## Requisitos

- FR-001: `refine_additive_triples(w, rep, passes=1, shortlist=8,
  moments=None)` visita, por passe, cada trinca de estágios
  `(s, t, u)` e, por subvetor, escolhe a melhor trinca exata dentro
  do produto de três shortlists: os `shortlist` centros de cada
  estágio com menor distorção individual contra
  `subvetor - contribuição dos demais estágios`, mais o código
  incumbente (sempre candidato). `shortlist >= K` é o ótimo exato
  da trinca. Centros nunca são tocados.
- FR-002 (guarda): passe só é aceito se a distorção medida (MSE de
  pesos, ou ponderada com `moments`, 009) não piorar; senão para e
  devolve o incumbente. Resultado nunca pior que a entrada; passes
  extras nunca prejudicam. Empate de distorção encerra (saturado).
- FR-003: Taxa inalterada (mesmos shapes/bytes de codes/codebooks);
  kernels 003/005 consomem sem mudança.
- FR-004: Determinístico (sem RNG; empates pelo primeiro candidato
  na ordem shortlist ordenada, incumbente por último). Validação
  completa antes de refinar (padrão do codec): `passes >= 1`,
  `shortlist` em `1..MAX_CODEBOOK_K`, shape de `rep` == `w`,
  `moments` válido. `stages < 3` devolve `rep` inalterado.
- FR-005 (custo divulgado): encoder-only. Por passe e trinca,
  `O((m*n/dim) * (K*dim + shortlist**3))` mais cópias densas fp32
  de `w` (disciplina 008/012/013); buffers de score limitados por
  chunk adaptativo (~4M elementos fp32). Default `shortlist=8`
  (729 candidatos com incumbente) porque o custo cresce ao cubo;
  shortlist maior é opção explícita do chamador.
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature015.py`, mesma taxa, comparando beam+par
  (011+013) vs +triplo e vs segundo passe de par (alternativa
  barata), 3 e 4 estágios. Nenhum claim de tensor real.

## Clarificações

- Não compõe treino novo nem reajusta centros (012/014 seguem
  ortogonais e compõem antes); é refinamento de códigos como 013.
- Shortlist adaptativa por subvetor fica adiada: o ganho medido do
  triplo fixo já supera o par extra; adaptatividade adicionaria
  heurística sem evidência de necessidade.
