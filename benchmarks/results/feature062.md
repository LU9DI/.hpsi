# Feature 062 results (G0 evidence pack, synthetic 410m stack)

24 layers x 6 linears, dim2/group128 synthetic reps, hybrid selector (batch1 native, batch>1 dense); median of 3, shared VM, ratios are the signal. Real artifact absent: synthetic does NOT approve G0, perplexity on the real model still owed, G0-09 T-items undefined in this lineage.

- decode batch1: 1.30 s/token (0.77 tok/s, linears only)
- prefill batch16: 2.28 s (linears only)
- encoded 307.0 MB vs FP16 604.0 MB (1.97x)
- peak RSS: 935 MB
- max rel err vs NumPy: 3.68e-07
