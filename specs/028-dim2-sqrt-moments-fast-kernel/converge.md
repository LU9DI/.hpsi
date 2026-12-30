# Feature 028 — Converge (2026-12-12)

Protocol: Pythia-70m canonical fixture (166.029.852 B, SHA-256
checked, outside Git), in-house NumPy forward, 512 evaluation
tokens, calibration on a distinct text (512 tokens), k-means++
training sample 32768/10 it. bpw counts codes+codebooks+scales
(INT: packed+scales). Times on this VM under contention vary
(dim2-sqrt encode measured at 25,8 s and 39,4 s in two rounds; INT4
4,1–6,4 s); PPL/MSE/bpw are deterministic and identical in both.

## Whole model (`benchmarks/results/feature028.*`)

| Variant | Scope | PPL | bpw | Artifact MB | Encode s | Weight MSE |
|---|---|---:|---:|---:|---:|---:|
| FP16 | — | 5,05 | — | — | — | — |
| INT4 | linears | 8,79 | 4,125 | 9,73 | 6,4 | 3,95e-05 |
| dim 8, 4 stages, moments (027 redone) | linears | 12,45 | 4,292 | 10,13 | 228–234 | ~9e-04 |
| dim 4, 2 stages, moments^0,5 | linears | 6,74 | 4,167 | 9,83 | 137,6 | 8,03e-05 |
| dim 2, 1 stage, moments | linears | 6,99 | 4,135 | 9,76 | 39,3 | 1,74e-04 |
| **dim 2, 1 stage, moments^0,5** | linears | **6,60** | 4,135 | 9,76 | 39,4 | 5,00e-05 |
| dim 2, moments^0,5 | +embeddings | 8,96 | 4,128 | 36,32 | 81,8 | 2,91e-05 |
| INT4 (027) | +embeddings | 70,73 | 4,125 | 36,29 | 16,3 | — |
| dim 8 scaled+calib (027) | +embeddings | 22,44 | 4,173 | 36,72 | 521,8 | — |

The 4-bit gap CLOSED and inverted on the linears: 6,60 against INT4's
8,79 (−25% PPL) with bpw 4,135 against 4,125 (+0,25%). Cause: dim 2/1
stage approximates better at the same rate and spends less on the codebook;
moments^0,5 adds 6,99 → 6,60. Weight MSE remains worse than INT4
(5,00e-05 against 3,95e-05): the calibrated error distribution, not
MSE, decides PPL. Caveat: the redone dim 8 gave 12,45 against
027's 11,24 — the fast k-means++ RNG sequence changed and there is
relevant seed variance; the dim2 vs INT4 comparison has a large
margin, but a single seed on 512 tokens is not a general proof.

## Encode and kernel

Linears encode: 271 s (027) → 25,8–39,4 s (dim2-sqrt), still
~6× INT4. Hybrid kernel (median ms, peak MB; timed without
tracemalloc — 027 timed under tracing and inflated the lookup):

| Shape | batch | hybrid | INT4 | dense fp32 |
|---|---:|---:|---:|---:|
| 512x2048 | 1 | 11,18 / 0,05 | 3,91 / 8,92 | 1,11 |
| 512x2048 | 64 | 121,7 / 0,76 | 102,6 / 9,04 | 99,3 |
| 2048x512 | 1 | 2,91 / 0,08 | 3,56 / 2,24 | 1,01 |
| 2048x512 | 64 | 28,1 / 1,71 | 98,4 / 2,75 | 95,6 |
| 1536x512 | 1 | 2,62 / 0,06 | 2,72 / 2,24 | 0,76 |
| 512x512 | 1 | 1,95 / 0,02 | 0,99 / 2,23 | 0,26 |
| 512x512 | 64 | 15,3 / 0,50 | 18,5 / 2,36 | 17,2 |

Batch 1 beats INT4 at 2048x512/1536x512 and loses at
512x2048 (2,9×) and 512x512 (2,0×), with a 28–180× smaller peak.
Against dense fp32 it remains 3–10× slower at batch 1: a native
kernel is still needed for decode.

## Verdict

AC-001 met: the 4-bit PPL gap closed/inverted under this
protocol, encode ~7–10× faster than 027, mixed batch-1.
D-15 G0 NOT approved: a 70M model on 512 tokens, single seed,
does not prove running heavy models locally at very low cost;
encode still ~6× INT4 and batch-1 behind dense. Next attacks:
a larger model, more seeds/texts, joint refinement on dim 2,
a native kernel.

Full suite: 290 tests, 1 pre-existing failure
(`test_adaptive_pair` benchmark smoke, 018 numbering collision;
reproduced identically on the 027 base without this feature's changes).
