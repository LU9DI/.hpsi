# Feature 042 results (whole-model prefill, 410m artifact 033)

Prompt 64, 2 interleaved rounds, median; all 96 linears dense-chunk (041) vs numpy lookup; shared VM, ratio is the signal; G0 NOT approved.

- numpy: 75.25 s (0.85 tok/s)
- dense: 31.99 s (2.00 tok/s)
- speedup: 2.35x; argmax match (all 64 positions): True; logits max abs diff 4.03e-03
