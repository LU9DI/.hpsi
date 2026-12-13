# Feature 067 — evidência G0 amortização por batch (analítico)

Origem: D-15 G0 não aprovado; 066 mostrou decode batch1
compute-bound com piso de banda por bytes/token. Falta quanto o
batch amortiza a leitura dos pesos: num passo de decode com batch B
os pesos são lidos uma vez para B tokens, mas o KV de cada sequência
continua lido inteiro, então bytes/token = pesos/B + KV(ctx) e o
ganho satura quando KV domina. Analítico NÃO aprova G0.

## AC
- AC-001 bytes/token(batch, ctx) = pesos tied/batch + KV(ctx);
  batch de crossover onde pesos/batch = KV(ctx).
- AC-002 tabela por contexto×batch em
  benchmarks/results/feature067.{json,md}, G0 NÃO aprovado explícito.
