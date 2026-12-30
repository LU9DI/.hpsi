# Feature 027 — Converge (2026-12-12)

Protocol: Pythia-70m canonical fixture (166.029.852 B, SHA-256
checked, outside Git), in-house NumPy forward, 512 evaluation
tokens, calibration on a distinct text (512 tokens), k-means++
training sample 32768/10 it, greedy+refinement. bpw counts
codes+codebooks+scales (INT: packed+scales).

## Isolated cause (4 stages, 24 linears)

| Variant | PPL | bpw |
|---|---:|---:|
| FP16 | 5,05 | — |
| pure additive | 379,8 | 4,167 |
| calibration only (moments) | 268,9 | 4,167 |
| group-128 scales only | 11,43 | 4,292 |
| scales + calibration | 11,24 | 4,292 |
| group-64 scales + calib. | 10,88 | 4,417 |
| scales + calib. + clip 3,0 | 16,60 | 4,292 |
| INT4 (group 128) | 8,79 | 4,125 |

The main cause was the absence of group scales (379,8 →
11,43); calibration alone is smaller (→268,9) and adds little on top of the
scales (11,43 → 11,24). Clipping normalized outliers made things worse;
group 64 gains little for +0,125 bpw. Adopted default: group 128,
no clip, optional calibration.

## Whole model remeasured (`benchmarks/results/feature027.*`)

| Variant | Scope | PPL | bpw | Artifact MB | Encode s |
|---|---|---:|---:|---:|---:|
| INT2 | linears | 2.698,3 | 2,125 | 5,01 | 3,8 |
| scaled+calib 2 | linears | 276,6 | 2,208 | 5,21 | 128,7 |
| INT4 | linears | 8,79 | 4,125 | 9,73 | 3,9 |
| scaled+calib 4 | linears | 11,24 | 4,292 | 10,13 | 271,0 |
| INT4 | +embeddings | 70,73 | 4,125 | 36,29 | 16,3 |
| scaled+calib 4 | +embeddings | 22,44 | 4,173 | 36,72 | 521,8 |

Before (pure additive): 2-stage linears 3.917; 4-stage
linears 379,8; 4 +embeddings 6.491. The scaled version beats INT at
2 bits (10×) and with embeddings at 4 bits (3,2×), but loses on the
linears at 4 bits (11,24 vs 8,79, with higher bpw due to the codebook).
Encode remains ~70× slower than INT.

## Kernel/memory (median, 7 trials)

512×2048 batch 64: scaled 155,7 ms, peak 0,56 MB; pure additive
151,8 ms/0,37 MB; INT4 74,9 ms/9,05 MB; dense fp32 71,9 ms.
2048×512 batch 64: scaled 54,7 ms/1,74 MB beats INT4 83,1 ms and
dense 70,1 ms. Batch 1 remains slow (25,9 ms vs INT4 3,7 ms at
512×2048): Python/NumPy kernel, native still needed for decode.
Peak memory of the scaled path is ~16× smaller than INT
(chunked dequant) at 512×2048.

## Verdict

AC-001 met (remeasured at the same rate, numbers recorded).
D-15 G0 NOT approved: 4-bit quality on the linears still behind
INT4, encode very slow, batch-1 decode slow, and a 70M
model on 512 tokens does not prove running heavy models locally at
very low cost. Plausible next attacks: joint refinement
on the normalized values, beam, capped/powered moments, and a native
kernel — always measuring whole-model PPL, not tensor MSE.
