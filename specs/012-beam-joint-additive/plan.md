# Feature 012 — Plan

- `hpsi/codec.py`: `refine_additive_beam_joint` e
  `train_additive_beam_joint` logo após `train_additive_joint`,
  reusando `encode_additive_beam` (011), as guardas de distorção
  `_additive_mse` / `_additive_weighted_distortion`, `_check_moments`
  e o padrão de validação de `refine_additive_joint` (008). Nenhum
  kernel, formato, reader ou writer tocado.
- Reajuste de centros em helper privado
  `_refit_additive_centers(w, rep, moments)`: sequencial por estágio
  (centros novos dos estágios anteriores já entram na aproximação),
  média/média ponderada sobre os códigos vigentes, cluster vazio ou
  coordenada de peso zero mantém o centro. Diferente da 008, os
  códigos NÃO são reatribuídos estágio a estágio aqui — quem
  reatribui é o beam sobre todos os estágios de uma vez, que é o
  ponto da feature.
- Guardas FR-002 com parada antecipada: candidato sem melhora
  estrita encerra a alternância (o próximo passe partiria do mesmo
  ponto e reproduziria o candidato). Isso também limita o custo real
  quando a alternância satura antes de `passes`.
- `tests/test_beam_joint_additive.py`: monotonicidade vs entrada e vs
  beam puro (2/4 estágios), melhora estrita, passes crescentes nunca
  pioram, ponderado nunca pior na distorção ponderada, determinismo,
  kernel vs referência, end-to-end `train_additive_beam_joint`
  (plain e ponderado), validação.
- `benchmarks/feature012.py` (pasta separada de experimentos, padrão
  B-08 da 008): compara, na mesma taxa e nos mesmos dados sintéticos,
  guloso (003), joint (008), beam (011), beam sobre codebooks joint
  (008→011) e beam-joint (012, 2 e 4 estágios), com bytes de artefato
  via container, MSE de pesos, erro held-out, tempo de encode e
  latência do kernel lookup. Rodado em escala sintética de teste
  (512) nesta rodada — rotulado como tal no relatório e no converge;
  4096 segue pendente por custo de encode (T006). Pesos sintéticos
  i.i.d. ≠ tensor real: nenhum claim de modelo real.
