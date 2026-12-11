# Feature 018 — Alternância par↔centros (pair-joint), 1–2 estágios

Origem: item aberto do converge da Feature 016 ("reajuste puro para
1–2 estágios") e lacuna simétrica à que a 016 fechou para ≥3
estágios. O beam-joint (012) reajusta centros para códigos do beam;
o par (013) reotimiza códigos sobre centros congelados; o
triple-joint (016) alterna triplo↔reajuste mas devolve a entrada
inalterada com menos de 3 estágios. Com 2 estágios, nenhuma função
reajusta os centros para os códigos já refinados pelo par: o joint
008 reajusta, mas re-codifica gulosamente e a guarda devolve a
entrada quando isso perde o ganho do par. Com 1 estágio, não há par:
o passo de códigos é a re-codificação exata (centro mais próximo,
ponderada com momentos 009) sobre os centros reajustados — iteração
de Lloyd sobre `w` inteiro, não sobre a amostra de treino.

Protótipo sintético (seed 7, treino `sample_size=16384,
iterations=10`, beam 8, beam-joint 2 passes, par shortlist 16):
512x512, 2 estágios, sobre beam-joint+par (MSE 1,7017e-4):
só-reajuste 1,6895e-4 (−0,72% relativo), par→reajuste→par
1,6865e-4 (−0,89%); joint 008 sobre beam+par devolveu a entrada
inalterada. 1 estágio, sobre beam-joint (6,0810e-4):
reajuste→re-codificação 6,0635e-4 (−0,29%). 256x256/2 estágios:
−1,29% relativo sobre beam-joint+par. Sem fixture real (D-15 G0
continua bloqueado; nenhum fixture sintético substitui esse gate),
sem mudança de formato, sem decisão D1–D5 (Feature 007 intocada) e
sem decisão de linhagem: mesma `AdditiveRepresentation`, mesmos
stages/K/dim e bytes; kernels não mudam. Centros mudam de valor
(fp16, mesmo shape/bytes) — é o ponto da feature. Não duplica a shortlist
adaptativa (Feature 017, PR 15 mergeado de outra frente; esta
feature nasceu como 017 e foi renumerada para 018 no rebase).

## Requisitos

- FR-001: `refine_additive_pair_joint(w, rep, passes=1,
  shortlist=16, moments=None)` executa, por passe: refinamento de
  códigos sobre o incumbente — par (013) se `stages >= 2`,
  re-codificação exata (`encode_additive` /
  `encode_additive_weighted`) se `stages == 1` —; reajuste
  sequencial de centros para os códigos resultantes
  (`_refit_additive_centers`, 012, média ponderada com `moments`,
  009); novo refinamento de códigos sobre os centros reajustados.
  O candidato intermediário só-reajuste também é avaliado.
- FR-002 (guarda): passe só é aceito se o melhor candidato medido
  (MSE de pesos, ou distorção ponderada com `moments`) for
  estritamente menor que o incumbente; senão para e devolve o
  incumbente. Resultado nunca pior que a entrada; passes extras
  nunca prejudicam. Default `passes=1`, como na 016.
- FR-003: Taxa inalterada (mesmos shapes/bytes de codes/codebooks);
  kernels 003/005 consomem sem mudança. Vale para qualquer
  `stages >= 1`; para ≥3 estágios o triple-joint (016) segue sendo
  a alternância mais forte medida — esta função não o substitui.
- FR-004: Determinístico (sem RNG). Validação completa antes de
  refinar (padrão do codec): `passes >= 1`, `shortlist` em
  `1..MAX_CODEBOOK_K`, `rep` é `AdditiveRepresentation` com shape
  == `w`, `moments` válido.
- FR-005 (custo divulgado): encoder-only. Por passe, 2x o custo do
  par (013) — ou 2 re-codificações exatas com 1 estágio — mais um
  reajuste `O(stages * m * n)` com cópias densas fp32 (disciplina
  008/012/013/016).
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature018.py`, mesma taxa, escada beam+par →
  beam-joint+par (melhor composição existente em 1–2 estágios) →
  +pair-joint 1 e 2 passes, e alternativa joint 008 sobre o mesmo
  ponto, 1 e 2 estágios; registrado em 4096x4096 (tamanho padrão
  do script), com protótipos 256/512 na spec. Nenhum claim de
  tensor real.

## Clarificações

- Não re-codifica com beam (012 segue ortogonal e compõe antes);
  não treina codebooks novos nem muda K/dim/stages.
- Shortlist adaptativa e 4-opt seguem adiados (evidência da 016);
  beam-joint por restart segue aberto.
