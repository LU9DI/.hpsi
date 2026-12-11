# Feature 013 — Refinamento aditivo por pares (2-opt com shortlist)

Origem: lacuna deixada pelas Features 003/008/011/012. O refinamento
por coordenadas (003) troca o código de **um** estágio por vez; o beam
(011) busca prefixos; o beam-joint (012) reajusta centros para os
códigos do beam. Nenhum deles, dados centros fixos e os demais
estágios, reotimiza **dois estágios ao mesmo tempo**: um ótimo local
por coordenadas pode esconder um par melhor que nenhuma troca isolada
alcança. Sem fixture real (D-15 G0 continua bloqueado; nenhum fixture
sintético substitui esse gate), sem mudança de formato, sem decisão
D1–D5 (Feature 007 intocada) e sem decisão de linhagem main × Rust: a
representação é exatamente a das Features 003/005
(`AdditiveRepresentation`, mesmos stages/K/dim e contagem de bytes) e
os kernels não mudam. Alternativas medidas em protótipo nesta rodada e
não escolhidas: beam no treino guloso por resíduo (pior que o padrão
em 512x512/4 estágios após beam e após beam-joint) e multi-restart de
treino (ganho ~0,5–1% a 4x o custo de treino, sem garantia por
subvetor) — números no converge.

## Problema

Com centros fixos, para cada subvetor e cada par de estágios (s, t),
o alvo `subvetor - contribuição dos outros estágios` admite um par
ótimo exato entre K² combinações — caro demais em K=256 para todos os
subvetores nesta referência Python (protótipo ingênuo não terminou em
tempo útil). Mas os centros plausíveis de cada estágio são poucos:
os `shortlist` mais próximos do alvo, individualmente. Reotimizar o
par exatamente dentro do produto das duas shortlists (incluindo
sempre o par vigente) é um 2-opt barato e nunca piora o subvetor.

## Requisitos

- FR-001: `refine_additive_pairs(w, rep, passes=1, shortlist=16,
  moments=None)` percorre, por passe, todos os pares de estágios
  (s < t) em ordem; para cada subvetor, monta a shortlist de cada
  estágio do par como os `shortlist` centros de menor distorção
  individual contra o alvo (MSE, ou distorção ponderada por momentos
  da Feature 009), **mais o código vigente** (mesmo que fora da
  shortlist), e escolhe o par de menor distorção exata dentro do
  produto das shortlists. Empates: primeiro índice na ordem
  (shortlist ordenada por código, vigente por último).
- FR-002 (monotonicidade): como o par vigente está sempre entre os
  candidatos, nenhum passo aumenta a distorção de nenhum subvetor
  (aritmética exata). Guarda medida por passe: um passe só é aceito
  se a distorção medida (MSE de pesos, ou ponderada com `moments`)
  for `<=` a do melhor vigente; senão para e devolve o melhor
  vigente. Logo o resultado nunca é pior que a entrada e passes
  adicionais nunca pioram o resultado medido.
- FR-003: Taxa inalterada: mesmos `codes`/`codebooks` em shape e
  bytes (centros não são tocados); kernels 003/005 consomem sem
  mudança; nenhum byte de artefato muda de significado.
- FR-004: Determinístico, sem RNG; validação no padrão do codec
  (`passes` int `>= 1`, `shortlist` int em `1..MAX_CODEBOOK_K`,
  `rep` é `AdditiveRepresentation` com shape igual ao de `w`,
  finitude, `moments` por `_check_moments`), antes de qualquer
  refinamento. `shortlist >= K` é o par exato (todas as combinações),
  com buffers limitados por chunk adaptativo.
- FR-005 (divulgação de custo): encoder-side apenas. Por passe e por
  par: `O((m*n/dim) * (K*dim + shortlist²))` — distâncias individuais
  para as shortlists mais o produto das shortlists — com cópias
  densas fp32 de subvetores/aproximação de `w` (mesma disciplina de
  memória do encoder da 008/012) e buffers de score limitados por
  chunk adaptativo (~4M elementos fp32). Nenhum número de latência de
  kernel é alegado; tempo de encode medido em escala de teste vai ao
  converge e ao benchmark sintético (`benchmarks/feature013.py`,
  pasta separada) com configuração exata. Medição em 4096 e em tensor
  real seguem pendentes (custo/G0).

## Fora de escopo

Triplas de estágios (3-opt), shortlist adaptativa por subvetor,
reajuste de centros dentro do passo de par (é a 012), beam no treino
guloso por resíduo e multi-restart (medidos e adiados, ver converge),
escalas por grupo aditivas, Hessiana completa/off-diagonal, tensor
real/rate-distortion real (G0), mudança de formato/descritor
(Feature 007, D1–D5), linhagem Rust, lookup por linhas,
GPU/MoE/low-rank/outliers (roadmap).

## Aceitação

- AC-001: Distorção do resultado `<=` entrada nos testes (2 e 4
  estágios, com e sem `moments`, sobre greedy, beam e beam-joint),
  mesma contagem de bytes e codebooks idênticos aos da entrada.
- AC-002: Melhora estrita sobre o beam e sobre o beam-joint no caso
  sintético de teste; passes adicionais nunca pioram; shortlist maior
  nunca piora (na distorção medida, a menos da guarda).
- AC-003: Determinismo bit a bit entre chamadas; kernel lookup
  confere com a referência decodificada; validação rejeita entradas
  inválidas sem exceção não tratada; 1 estágio devolve a entrada.
- AC-004: Suíte completa verde; nenhum artefato antigo de
  `benchmarks/results/` tocado (benchmark novo escreve só
  `feature013.*` e recusa sobrescrever, padrão B-08).
