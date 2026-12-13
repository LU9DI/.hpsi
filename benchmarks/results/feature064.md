# Feature 064 results (G0 embedding+head, synthetic 410m)

50304x1024 dim2/group128/stages2 synthetic rep; median of 5, shared VM. Synthetic does NOT approve G0; real artifact/perplexity still owed.

- lm_head batch1: 107.3 ms; row decode: 0.14 ms
- encoded 52.3 MB vs FP16 103.0 MB (1.97x)
- whole-model tied 359.3 MB, untied 411.6 MB
- decode batch1 with head: 1.40 s/token
- peak RSS: 137 MB; rel err 0.00e+00
