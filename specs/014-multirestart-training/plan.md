# Feature 014 — Plan

- `hpsi/codec.py`: `train_additive_multirestart` logo após
  `refine_additive_pairs` (013), reusando treino guloso
  (`train_additive_codebooks` / `_weighted`), encode guloso, beam
  (011), par (013), guardas de distorção `_additive_mse` /
  `_additive_weighted_distortion`, `_check_moments` e o padrão de
  validação das features anteriores. Nenhum kernel, formato, reader
  ou writer tocado.
- Fase 1 retém só codebooks do baseline e do melhor guloso
  (representações gulosas descartadas após medir); fase 2 avalia o
  pipeline final nos dois candidatos e devolve o melhor medido.
  Constante `MAX_RESTARTS = 32` como teto de validação (princípio 6:
  teto antes de alocar/treinar).
- `tests/test_multirestart_training.py`: guarda vs baseline (2/4
  estágios), melhora estrita onde um restart vence, `restarts=1`
  idêntico ao pipeline baseline, ponderado nunca pior na distorção
  ponderada, `pair_passes=0`, determinismo, kernel vs referência,
  validação, smoke do benchmark.
- `benchmarks/feature014.py` (pasta separada, padrão B-08): mesma
  taxa e mesmos dados sintéticos da 013, baseline beam+par de um
  restart vs multi-restart 4 (2 e 4 estágios), com bytes de artefato
  via container, MSE, erro held-out, tempo de encode cumulativo e
  latência do kernel lookup. Rodado em escala sintética de teste
  (512); 4096 segue pendente por custo. Pesos sintéticos i.i.d. ≠
  tensor real: nenhum claim de modelo real.
