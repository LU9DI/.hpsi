# Feature 042 — prefill whole-model dense-chunk
Origem: ressalva da 041 — dense ganha por shape em batch64, mas
confirmar whole-model antes de adotar no runtime.
## Escopo
- `benchmarks/feature042.py`: forward completo (030) prompt 64,
  96 lineares via NativeDense (041) vs lookup numpy, rounds
  interleaved, artefato real 410m (033), modelo fora do Git.
- Sem kernel/formato novos; decode batch1 intacto (036).
## AC
- AC-001 argmax dos logits idêntico nas 64 posições; diff declarado.
- AC-002 speedup whole-model honesto same-run; se <1, declarar
  e não adotar. G0 NÃO aprovado por esta feature.
