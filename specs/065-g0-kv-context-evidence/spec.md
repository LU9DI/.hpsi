# Feature 065 — evidência G0 KV-cache/contexto (analítico)

Origem: D-15 G0 não aprovado; pacote 062–064 mediu pesos codificados,
encode, decode e embedding/head, mas não o KV cache residente, que
cresce com o contexto (410m: 24 camadas × 1024 hidden, FP16 K+V =
98.304 bytes/token; ctx 2048 ≈ 201 MB, ctx 8192 ≈ 805 MB, mais que
os 359 MB de pesos tied). Esta fatia explicita o termo por contexto,
FP16 e int8, sem implementar nem alegar quantização de KV.
Analítico NÃO aprova G0 nem substitui artefato/perplexidade real.

## AC
- AC-001 KV bytes/token e por contexto conferem com 2×camadas×ctx×hidden×bytes.
- AC-002 residente (pesos tied + KV) em benchmarks/results/feature065.{json,md},
  G0 NÃO aprovado explícito.
