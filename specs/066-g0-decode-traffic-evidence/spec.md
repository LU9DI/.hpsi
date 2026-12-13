# Feature 066 — evidência G0 tráfego de decode (analítico)

Origem: D-15 G0 não aprovado; 062 mediu decode batch1 só lineares
(1,30 s/tok), 064 somou head (1,40 s/tok), 065 explicitou KV residente.
Falta o tráfego de memória por token: decode batch1 relê pesos e lê
todo o KV a cada token, então bytes/token cresce com o contexto e põe
piso de latência por banda de memória. Analítico NÃO aprova G0.

## AC
- AC-001 bytes/token = pesos tied + KV(ctx); piso s/tok = bytes/banda.
- AC-002 tabela por contexto×banda em benchmarks/results/feature066.{json,md},
  G0 NÃO aprovado explícito.
