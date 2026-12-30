# Feature 064 — G0 embedding+head evidence (synthetic)

Origin: D-15 G0 not approved; the 062 package measured only layer linears.
This slice adds the 410m embedding+lm_head (50304×1024, synthetic dim2/
group128/stages2 rep): encoded bytes vs FP16, lm_head batch1
(native kernel 036), decode of one embedding row from
codes/codebooks/scales, and whole-model totals combining 062.
Synthetic does NOT approve G0 nor replace a real artifact/perplexity.

## AC
- AC-001 decoded row checks against dense reconstruction (rel err < 1e-6).
- AC-002 bytes/times/RSS and totals in benchmarks/results/feature064.{json,md},
  G0 NOT approved, explicit.
