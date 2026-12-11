# Feature 014 — Multi-restart de treino aditivo com finalista guardado

Origem: item aberto nomeado no converge da Feature 013
("multi-restart de treino", medido em protótipo e adiado: ganho
~0,5–1% a 4x o custo de treino, sem garantia por subvetor). O treino
guloso por resíduo (003) depende da inicialização semeada do k-means
de cada estágio; um único restart pode cair num ótimo local pior que
outro restart com a mesma configuração. Sem fixture real (D-15 G0
continua bloqueado; nenhum fixture sintético substitui esse gate),
sem mudança de formato, sem decisão D1–D5 (Feature 007 intocada) e
sem decisão de linhagem main × Rust: a representação é exatamente a
das Features 003/005 (`AdditiveRepresentation`, mesmos
stages/K/dim e contagem de bytes) e os kernels não mudam.

## Problema

Rodar o pipeline completo (treino → beam 011 → par 013) para cada
restart custa `restarts`x o pipeline inteiro, e o beam/par dominam o
custo de encode em escala de teste. Mas selecionar o restart só pela
distorção gulosa pode escolher o restart errado para o pipeline
final (protótipo 512x512/4 estágios: o melhor guloso não foi o
melhor beam+par, e o melhor beam+par foi o próprio baseline).
É preciso capturar a maior parte do ganho pagando só treino+guloso
por restart extra, sem nunca entregar pior que o pipeline de um
restart só.

## Requisitos

- FR-001: `train_additive_multirestart(w, stages, dim=ADDITIVE_DIM,
  k=CODEBOOK_K, sample_size=65536, iterations=25,
  seed=SEED_CODEBOOK, restarts=4, beam_width=8, pair_passes=1,
  pair_shortlist=16, moments=None)` treina `restarts` conjuntos de
  codebooks gulosos por resíduo com seeds determinísticas
  `seed + r * 10007` (r = 0..restarts-1; o restart 0 é exatamente o
  treino padrão de `train_additive_codebooks` com `seed`). Com
  `moments` (009), treino, encode guloso, beam e par usam o critério
  ponderado.
- FR-002 (seleção em duas fases): fase 1 codifica cada restart
  gulosamente (`encode_additive` / ponderado) e mede a distorção
  (MSE de pesos, ou ponderada com `moments`); retém apenas os
  codebooks do restart 0 (baseline) e do melhor restart guloso
  (empate: menor r). Fase 2 roda o pipeline final beam (011) + par
  (013, se `pair_passes >= 1`) sobre o baseline e, se distinto,
  sobre o finalista guloso, e devolve o de menor distorção medida
  (empate: baseline).
- FR-003 (monotonicidade): como o pipeline final do baseline é
  sempre um candidato avaliado, o resultado nunca é pior, na
  distorção medida, que o pipeline de um restart só com a mesma
  configuração (`train_additive_codebooks(seed)` → beam → par).
  `restarts=1` devolve exatamente esse pipeline. Restarts adicionais
  podem não melhorar (a seleção gulosa é heurística e pode perder o
  melhor final entre os não-finalistas) — nunca pioram.
- FR-004: Taxa inalterada: mesmos `codes`/`codebooks` em shape e
  bytes que o pipeline de um restart; kernels 003/005 consomem sem
  mudança; nenhum byte de artefato muda de significado.
- FR-005: Determinístico dadas as seeds; validação completa antes de
  qualquer treino (padrão do codec): `restarts` int em
  `1..MAX_RESTARTS` (32), `stages >= 1`, `dim >= 1` dividindo `n`,
  `k` em `1..MAX_CODEBOOK_K`, `sample_size >= 1`, `iterations >= 0`,
  `beam_width` em `1..MAX_BEAM_WIDTH`, `pair_passes >= 0` (0 pula o
  par), `pair_shortlist` em `1..MAX_CODEBOOK_K`, finitude de `w`,
  `moments` por `_check_moments`.
- FR-006 (divulgação de custo): encoder-side apenas. Custo =
  `restarts`x (treino guloso + encode guloso + medição) + até 2x
  (beam + par). Memória: no máximo dois conjuntos de codebooks
  retidos entre fases, além das cópias densas fp32 já divulgadas dos
  passos reusados (003/011/013). Nenhum número de latência de kernel
  é alegado; tempo de encode medido em escala de teste vai ao
  converge e ao benchmark sintético (`benchmarks/feature014.py`,
  pasta separada) com configuração exata. Medição em 4096 e em
  tensor real seguem pendentes (custo/G0).

## Fora de escopo

Avaliar o pipeline final em todos os restarts (custo `restarts`x
beam+par; a fase gulosa é o filtro), beam-joint (012) por restart,
inicialização k-means++ ou outra mudança do treino base, 3-opt,
shortlist adaptativa, escalas por grupo aditivas, Hessiana
completa/off-diagonal, tensor real/rate-distortion real (G0),
mudança de formato/descritor (Feature 007, D1–D5), linhagem Rust,
lookup por linhas, GPU/MoE/low-rank/outliers (roadmap).

## Aceitação

- AC-001: Distorção do resultado `<=` pipeline baseline de um
  restart nos testes (2 e 4 estágios, com e sem `moments`), mesma
  contagem de bytes; `restarts=1` idêntico ao pipeline baseline.
- AC-002: Melhora estrita sobre o baseline no caso sintético de
  teste em que um restart não-baseline vence; mais restarts nunca
  pioram o resultado medido em relação a menos restarts quando o
  conjunto de seeds de um contém o do outro apenas via a guarda do
  baseline (sem promessa de monotonicidade entre contagens, pois o
  finalista guloso pode mudar — só a guarda contra o baseline vale).
- AC-003: Determinismo bit a bit entre chamadas; kernel lookup
  confere com a referência decodificada; validação rejeita entradas
  inválidas antes de treinar, sem exceção não tratada.
- AC-004: Suíte completa verde; nenhum artefato antigo de
  `benchmarks/results/` tocado (benchmark novo escreve só
  `feature014.*` e recusa sobrescrever, padrão B-08).
