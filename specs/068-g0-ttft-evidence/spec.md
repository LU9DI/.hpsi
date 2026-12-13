# Feature 068 — evidência G0 TTFT/prefill (analítico)

Origem: D-15 G0 não aprovado; 062 mediu prefill batch16 2,28 s
(só lineares) e 064 decode com head 1,40 s/tok. Falta o tempo até
o primeiro token por tamanho de prompt: TTFT ≈ prefill(prompt) +
decode(1), com prefill linear extrapolado de batch16 (atenção
quadrática ignorada, logo piso otimista). Analítico NÃO aprova G0.

## AC
- AC-001 TTFT(prompt) = prompt/16 × prefill16 + decode1, tabela
  16..8192 tokens.
- AC-002 resultados em benchmarks/results/feature068.{json,md},
  G0 NÃO aprovado explícito.
