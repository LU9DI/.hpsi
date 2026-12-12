# Feature 043 results (whole-model decode batch1, 410m 033)

Prompt 16, 8 greedy tokens, 2 interleaved rounds, median; 96 linears; prefill timed separately; shared VM, ratio is the signal; G0 NOT approved.

- numpy: decode 15.92 s (0.50 tok/s, 1.00x vs numpy), prefill16 11.04 s
- native: decode 6.69 s (1.20 tok/s, 2.38x vs numpy), prefill16 13.51 s
- dense: decode 7.62 s (1.05 tok/s, 2.09x vs numpy), prefill16 3.87 s

Tokens identical across variants: True [310, 417, 1919, 253, 4260, 14, 7553, 24644]
