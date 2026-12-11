# Feature 012 — Beam-aware joint additive training

Origem: follow-up aberto no converge da Feature 011 ("beam no treino de
codebooks") e fora de escopo na spec 011 ("Beam-search no *treino* de
codebooks (aprendizado conjunto tipo AQ com beam)"). Sem fixture real
(D-15 G0 continua bloqueado; nenhum fixture sintético substitui esse
gate), sem mudança de formato, sem decisão D1–D5 (Feature 007
intocada) e sem decisão de linhagem main × Rust: a representação é
exatamente a das Features 003/005 (`AdditiveRepresentation`, mesmos
stages/K/dim e contagem de bytes) e os kernels não mudam.

## Problema

As Features 008 e 011 compõem mal numa ordem e bem na outra, e nenhuma
das duas fecha o laço:

- 008 (`refine_additive_joint`) reajusta centros e códigos por descida
  por blocos, mas a reatribuição de códigos é um estágio por vez
  (gulosa por coordenadas) e a recodificação final é gulosa; partindo
  de uma representação já codificada por beam, o candidato conjunto
  recodificado guloso pode perder o ganho do beam e a guarda devolve a
  entrada sem melhorar nada (medido no converge desta feature).
- 011 (`encode_additive_beam`) busca códigos melhores, mas sobre
  codebooks congelados treinados para atribuições gulosas: os centros
  nunca são reajustados para as atribuições que o beam escolhe.

A alternância que falta é: beam escolhe códigos → centros são
reajustados (média, ou média ponderada por momentos) para *esses*
códigos, estágio a estágio levando os outros em conta → beam
recodifica sobre os centros novos → repetir enquanto a distorção
medida melhorar.

## Requisitos

- FR-001: `refine_additive_beam_joint(w, rep, passes=2, beam_width=8,
  refinement_passes=2, moments=None)` alterna, por passe: (a) reajuste
  sequencial dos centros de cada estágio como média de
  `subvetor - contribuição dos outros estágios` sobre os subvetores
  atribuídos pelos códigos vigentes (cluster vazio mantém o centro;
  com `moments`, média ponderada e coordenada de peso total zero
  mantém o centro — mesmo critério das Features 008/009), com os
  centros já reajustados dos estágios anteriores valendo para os
  seguintes dentro do mesmo passe; (b) arredondamento fp16 dos centros
  e recodificação completa por `encode_additive_beam` (Feature 011,
  com o mesmo `beam_width`/`refinement_passes`/`moments`).
- FR-002 (guardas): o ponto de partida é o melhor medido entre a
  representação de entrada e o beam sobre os codebooks dela; cada
  passe só é aceito se a distorção medida do candidato (MSE de pesos,
  ou distorção ponderada com `moments`) for estritamente menor que a
  do melhor vigente — caso contrário a alternância para e retorna o
  melhor vigente (repetir o passe a partir do mesmo ponto reproduziria
  o mesmo candidato). Logo o resultado nunca é pior que a entrada nem
  que o beam puro sobre os codebooks de entrada, na distorção
  escolhida.
- FR-003: Taxa inalterada: mesmos `codes`/`codebooks` em shape e
  bytes; kernels 003/005 consomem sem mudança; nenhum byte de artefato
  muda de significado.
- FR-004: Determinístico, sem RNG; validação no padrão do codec
  (`passes` int `>= 1`, `beam_width`/`refinement_passes` validados
  como na Feature 011, shape de `w` igual à da representação,
  finitude, `moments` por `_check_moments`). Validação de parâmetros
  acontece antes de qualquer encode.
- FR-005: `train_additive_beam_joint(w, stages, ..., joint_passes=2,
  beam_width=8, moments=None)` = treino guloso (ponderado se
  `moments`) + beam + `refine_additive_beam_joint`, mesmos parâmetros
  de treino da Feature 003/008. Com `moments=None` o caminho é o
  plain-MSE; com momentos, treino/beam/reajuste usam o critério
  ponderado da Feature 009 de ponta a ponta.
- FR-006 (divulgação de custo): encoder-side apenas. Custo dominante:
  até `passes + 1` codificações beam completas (a inicial mais uma por
  passe aceito ou tentado), cada uma já incluindo o encode guloso da
  guarda da Feature 011; mais, por passe, um reajuste
  `O(stages * m * n)` com cópias densas fp32 de subvetores/aproximação
  de `w` (mesma disciplina de memória do encoder da 008). Nenhum
  número de latência de kernel é alegado; tempo de encode medido em
  escala de teste vai ao converge e ao benchmark sintético
  (`benchmarks/feature012.py`, pasta separada) com configuração
  exata. Medição em 4096 e em tensor real seguem pendentes
  (custo/G0).

## Fora de escopo

Beam-search durante o treino guloso estágio a estágio (resíduo),
escalas por grupo aditivas, Hessiana completa/off-diagonal, tensor
real/rate-distortion real (G0), mudança de formato/descritor
(Feature 007, D1–D5), linhagem Rust, lookup por linhas, GPU/MoE/
low-rank/outliers (roadmap).

## Aceitação

- AC-001: Distorção do resultado `<=` entrada e `<=` beam puro sobre
  os codebooks de entrada nos testes (2 e 4 estágios, com e sem
  `moments`), mesma contagem de bytes.
- AC-002: Melhora estrita sobre o beam puro no caso sintético de
  teste (a alternância fecha ganho que nem 008 nem 011 fecham
  sozinhos); passes adicionais nunca pioram.
- AC-003: Determinismo bit a bit entre chamadas; kernel lookup
  confere com a referência decodificada; validação rejeita entradas
  inválidas sem exceção não tratada.
- AC-004: Suíte completa verde; nenhum artefato antigo de
  `benchmarks/results/` tocado (benchmark novo escreve só
  `feature012.*` e recusa sobrescrever, padrão B-08).
