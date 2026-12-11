# Feature 010 — Kernel allocation limits (opt-in)

Origem: resto do achado M-06 da auditoria ("tetos de m/n/batch/stages
nos kernels; exige decisão/spec"), registrado em ideias-HPSI.md.
Decisão tomada aqui, no molde do `STRICT_LIMITS` do reader: perfil
opt-in, padrão inalterado — quem não passa `limits=` aceita
exatamente o que aceitava antes, benchmarks não mudam de contrato.

## Requisitos

- FR-001: `KernelLimits(max_m, max_n, max_batch, max_stages,
  max_accumulator_bytes)` congelado e validado (ints `>= 1`).
- FR-002: Todo kernel (`fp16`, `int`, codebook slab/lookup, scaled
  lookup, additive slab/lookup) aceita `limits=` keyword-only e
  checa `m`, `n`, `batch`, `stages` (aditivo) e bytes do acumulador
  fp32 `m x batch` antes de alocar o acumulador; violação é
  `ValueError` determinístico nomeando o teto.
- FR-003: `STRICT_KERNEL_LIMITS` (m/n 16384, batch 1024, stages 8,
  acumulador 64 MiB) admite todos os benchmarks registrados
  (4096x4096, batch 64, 4 estágios) com folga.
- FR-004: Saída bit-idêntica com e sem limites quando dentro dos
  tetos; `limits` de tipo errado é `TypeError`.

## Fora de escopo

Tetos no encoder/treino (offline, dono dos dados), mudar o padrão
para limitado (seria quebra de contrato; decisão do dono), limites
de tempo/CPU.
