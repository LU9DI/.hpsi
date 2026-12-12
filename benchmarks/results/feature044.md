# Feature 044 results (hybrid batch selector, 410m 033)

Prompt 16 (dense), 8 greedy decode tokens batch1 (native), 2 interleaved rounds, median; shared VM, ratio is the signal; G0 NOT approved.

- native: prefill 32.89 s + decode 14.60 s (0.55 tok/s) = total 47.49 s
- dense: prefill 14.34 s + decode 85.00 s (0.09 tok/s) = total 99.34 s
- hybrid: prefill 16.25 s + decode 14.19 s (0.56 tok/s) = total 30.45 s

Tokens identical: True [310, 417, 1919, 253, 4260, 14, 7553, 24644]

Nota: VM muito disputada neste run (tempos absolutos ~2-11x piores que 043); rounds interleaved, vale a razao same-run.
