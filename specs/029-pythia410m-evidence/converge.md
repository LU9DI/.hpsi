# Feature 029 — converge

Model: EleutherAI/pythia-410m-deduped (Apache-2.0 via the HF API),
`model.safetensors` 911.373.632 bytes, SHA-256
`e7ae132489f63d5d86009a8178a75c7d5d195410d067fca01a3160623e370fae`,
405.334.208 parameters, outside Git
(`~/workspace/hpsi/models/pythia-410m-deduped/`). Same protocol
as 028: cal 512 / eval 512 tokens, distinct texts, linears from
the 24 layers (301.989.888 weights) quantized, the rest intact.

| Variant | PPL | NLL | real bpw | artifact | encode |
|---|---:|---:|---:|---:|---:|
| FP16 | 3,273 | 1,1858 | — | — | — |
| INT4 g128 | 4,285 | 1,4551 | 4,125 | 155,71 MB | 81,8 s |
| dim2 moments^0,5 | 3,842 | 1,3461 | 4,128 | 155,81 MB | 247,6 s |

Model total (compressed linears + FP16 rest): 362,5 MB
vs 911,4 MB for the FP16 file. Similar weight MSE
(1,02e-5 vs 0,97e-5) — the advantage is in the output, not the weights.
Peak RSS of the measurement process: 3.558 MB (FP32 weights +
dense decode to measure quality; not the kernel runtime).

Batch-1 kernel on the real shapes (hybrid vs INT4, tracemalloc peak):
3072×1024: 7,05 vs 10,50 ms (0,17 vs 4,47 MB);
1024×1024: 4,55 vs 3,64 ms (0,06 vs 4,46 MB);
4096×1024: 8,51 vs 14,70 ms (0,22 vs 4,47 MB);
1024×4096: 17,68 vs 13,64 ms (0,16 vs 17,83 MB).
Batch 64 at 3072×1024: 86,9 vs 221,0 ms. Dense FP32 still wins
batch-1 on all 4 shapes (1,05–4,49 ms) on this slow reference
BLAS (~2,5 measured GFLOPS); absolute times belong to the environment,
the relative comparison and the peaks are the signal.

## Verdict

- AC-001: met. On a model 5,8× larger than the 70m, dim2
  moments^0,5 still beats INT4 at the same rate
  (PPL 3,84 vs 4,29; gap to FP16 falls from INT4's +31% to
  +17%), with practically equal bpw (+0,003) and a 20–110× smaller kernel
  peak; it loses on encode (3,0× INT4) and on 2/4 batch-1
  shapes, and dense FP32 remains faster at batch-1 here.
- D-15 G0: still NOT approved. 410M/512 tokens is intermediate
  evidence consistent with the 70m, not proof of running a heavy
  model locally at very low cost: a ≥1B model, a larger
  evaluation, a full inference runtime through the kernel
  (without dense decode), and faster encode are missing.
- No push/PR/merge this round (express instruction); local
  branch `feat/029-pythia410m-evidence`. Nothing deleted, no cost.
