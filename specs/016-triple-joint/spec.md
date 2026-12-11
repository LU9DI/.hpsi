# Feature 016 — Alternância triplo↔centros (triple-joint)

Origem: lacuna entre as Features 012 e 015. O beam-joint (012)
reajusta centros para códigos do beam e re-codifica; o triplo (015)
reotimiza códigos sobre centros congelados. Nenhuma função reajusta
os centros para os códigos já refinados por par/triplo — os centros
seguem os do treino guloso/beam-joint, embora os códigos tenham
mudado. Protótipo 512x512 sintético, 4 estágios, sobre o melhor
pipeline existente (beam-joint 2 passes + par + triplo8,
MSE 1,398141e-5): só o reajuste de centros para esses códigos cai
para 1,373046e-5 (−1,79% relativo, ~0,1 s); triplo→reajuste→triplo
chega a 1,372360e-5 (−1,85%). Alternativas medidas no mesmo ponto:
triplo shortlist 12 ganha só −0,22% relativo; um passe extra de
beam-joint+par+triplo ganha mais (−2,30% relativo) a ~2x o tempo da
rodada triplo-joint — composição do chamador, não duplicada aqui.
Shortlist adaptativa e 4-opt, itens abertos do converge 015, foram
prototipados e não escolhidos: adaptativa 25%@12+75%@4 ≈ triplo12
fixo em ganho e tempo (−0,62% vs −0,64% sobre beam+par); 4-opt
shortlist 4/5 ganhou −0,04%/−0,09% sobre beam+par, muito abaixo do
triplo8 (−0,38%). Sem fixture real (D-15 G0 continua bloqueado;
nenhum fixture sintético substitui esse gate), sem mudança de
formato, sem decisão D1–D5 (Feature 007 intocada) e sem decisão de
linhagem: mesma `AdditiveRepresentation`, mesmos stages/K/dim e
bytes; kernels não mudam. Centros mudam de valor (fp16, mesmo
shape/bytes) — é o ponto da feature.

## Requisitos

- FR-001: `refine_additive_triple_joint(w, rep, passes=1,
  shortlist=8, moments=None)` executa, por passe: refinamento
  triplo (015) sobre o incumbente; reajuste sequencial de centros
  para os códigos resultantes (`_refit_additive_centers`, 012,
  média ponderada com `moments`, 009); novo refinamento triplo
  sobre os centros reajustados. O candidato intermediário
  só-reajuste (códigos do primeiro triplo, centros novos) também é
  avaliado — o protótipo mostrou que ele captura quase todo o
  ganho.
- FR-002 (guarda): passe só é aceito se o melhor candidato medido
  (MSE de pesos, ou distorção ponderada com `moments`) for
  estritamente menor que o incumbente; senão para e devolve o
  incumbente. Resultado nunca pior que a entrada; passes extras
  nunca prejudicam. Default `passes=1`: a segunda rodada medida
  ganhou só −0,10% relativo (saturação).
- FR-003: Taxa inalterada (mesmos shapes/bytes de codes/codebooks);
  kernels 003/005 consomem sem mudança.
- FR-004: Determinístico (sem RNG). Validação completa antes de
  refinar (padrão do codec): `passes >= 1`, `shortlist` em
  `1..MAX_CODEBOOK_K`, shape de `rep` == `w`, `moments` válido.
  `stages < 3` devolve `rep` inalterado (sem trinca, sem
  alternância; reajuste puro para 1–2 estágios fica fora de escopo).
- FR-005 (custo divulgado): encoder-only. Por passe, 2x o custo do
  triplo (015) mais um reajuste `O(stages * m * n)` com cópias
  densas fp32 (disciplina 008/012/013/015).
- FR-006: Medição honesta: benchmark sintético rotulado em
  `benchmarks/feature016.py`, mesma taxa, escada beam+par →
  beam-joint+par+triplo (melhor composição existente) →
  +triple-joint 1 e 2 passes, e alternativa triplo12 sobre o mesmo
  ponto, 3 e 4 estágios. Nenhum claim de tensor real.

## Clarificações

- Não re-codifica com beam (012 segue ortogonal e compõe antes ou
  depois; o passe extra de beam-joint medido ganha mais a ~2x o
  tempo — decisão de custo do chamador).
- Não treina codebooks novos nem muda K/dim/stages; reajusta só os
  valores dos centros para os códigos refinados.
- Shortlist adaptativa e 4-opt seguem adiados com evidência nova
  (protótipos acima); beam-joint por restart segue aberto.
