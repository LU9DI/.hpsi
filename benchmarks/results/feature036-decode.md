# Feature 036 — whole-model decode com kernel nativo (410m, artefato 033)

Greedy batch1, prompt 16, 32 tokens, 2 rounds interleaved, VM compartilhada, OMP_NUM_THREADS=2. IDs gerados idênticos numpy vs nativo nos 2 rounds.

| variante | round0 | round1 | ms/token |
|---|---:|---:|---:|
| numpy dim2 | 0,635 tok/s | 0,643 tok/s | ~1565 |
| nativo C | 1,544 tok/s | 1,392 tok/s | ~683 |

Speedup whole-model decode ~2,3x (média). Prompt/prefill segue numpy (batch>1 nativo perde). Ainda longe de denso/INT4 em tok/s absoluto; G0 NÃO aprovado.
