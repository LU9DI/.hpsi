# Feature 027 — Plan

- Codec em `hpsi/codec.py`, reusando `normalize_groups` (006),
  treino/encode aditivo ponderado (009) e o padrão de kernel agrupado
  de `scaled_codebook_lookup_kernel` (006) com loop de estágios (005).
  Sem código novo de treino: a novidade é a composição
  normalizar → treinar/encodar → ajustar escalas LS, e a
  representação/kernel correspondentes.
- Benchmark `benchmarks/feature027.py`: forward NumPy próprio do
  GPT-NeoX (parallel residual, rotary parcial 0,25), BPE byte-level
  do `tokenizer.json` oficial (roundtrip conferido), fixture com
  tamanho+SHA-256 conferidos antes do uso (como 024). Calibração:
  momentos diagonais das entradas reais de cada linear, capturados
  num texto distinto do de avaliação. Decode denso só para medir
  qualidade no benchmark; o caminho de kernel é medido à parte com
  `KernelStats`/tracemalloc.
- Testes `tests/test_feature027.py` (unittest, sem modelo): kernel vs
  referência, monotonicidade LS, heterogeneidade de linhas, validação,
  matriz zero, smoke do benchmark em diretório temporário.
- Taxa honesta: bpw = 8·(códigos+codebooks+escalas)/pesos. Num modelo
  pequeno o codebook pesa (24 matrizes × estágios × 256×8×2 B);
  comparar também com o bpw do INT (packed+escalas).
