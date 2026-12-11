# Feature 011 — Plan

- `hpsi/codec.py`: `encode_additive_beam` logo após
  `encode_additive_weighted`, reusando `_check_weight_matrix`,
  `_check_fp16`, `_check_codebook`, `_check_moments`,
  `_nearest_codes`, `_weighted_labels` e as guardas de distorção
  `_additive_mse` / `_additive_weighted_distortion` (estas últimas
  definidas adiante no módulo; resolução em tempo de chamada, como
  `refine_additive_joint` já faz com `encode_additive`). Nenhum
  kernel, formato, reader ou writer tocado.
- Expansão vetorizada por chunk de subvetores: chunk dimensionado
  para ~4M elementos fp32 no buffer de escores `(chunk, beam, K)`,
  com piso de 1 subvetor; teto `beam_width <= 1024` validado antes
  de alocar. Escores pela expansão quadrática
  `sum a r^2 - 2 (a r) C^T + a (C^2)^T` (mesma de
  `_nearest_codes`/`_weighted_labels`), sem materializar candidatos
  `(beam, K, dim)`.
- Poda por `np.argpartition` sobre `beam*K` candidatos achatados em
  ordem (pai, código) + ordenação dos sobreviventes por
  (erro, pai, código). Ordenação completa estável foi medida e
  dominava o tempo de encode (~6x o custo da partição no buffer de
  escores); empate exato na fronteira troca sobreviventes de mesma
  distorção, divulgado na spec.
- Refinamento por coordenadas idêntico ao de `encode_additive`
  (ponderado se `moments`), seguido da guarda FR-003 contra a
  codificação gulosa correspondente.
- `tests/test_beam_additive.py`: monotonicidade vs guloso (2/4
  estágios), mesma taxa, `beam_width=1` ≈ guloso, ponderado nunca
  pior na distorção ponderada, determinismo, kernel vs referência,
  validação.
- Sem benchmark novo em `benchmarks/`: como na Feature 008, um
  artefato em escala smoke seria enganoso e 4096 custa demais nesta
  VM; o converge registra medição sintética em escala de teste com
  configuração exata, rotulada como tal (constituição, princípio 3).
