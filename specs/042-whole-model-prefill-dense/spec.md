# Feature 042 — whole-model dense-chunk prefill
Origin: 041 caveat — dense wins by shape at batch64, but
confirm whole-model before adopting it in the runtime.
## Scope
- `benchmarks/feature042.py`: full forward (030), prompt 64,
  96 linears via NativeDense (041) vs numpy lookup, interleaved
  rounds, real 410m artifact (033), model outside Git.
- No new kernel/format; batch1 decode intact (036).
## AC
- AC-001 logits argmax identical at all 64 positions; diff declared.
- AC-002 honest same-run whole-model speedup; if <1, declare it
  and do not adopt. G0 NOT approved by this feature.
