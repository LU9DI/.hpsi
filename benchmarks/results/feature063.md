# Feature 063 results (practical encode, synthetic 410m shapes)

Real encoder (dim2/group128/stages2, moments^0.5 synthetic calibration), one linear per distinct shape, extrapolated to 24 layers. Synthetic does NOT approve G0; real artifact and perplexity still owed.

- (1024, 1024) x96: 4.7 s/linear, rel err 0.013
- (4096, 1024) x24: 8.1 s/linear, rel err 0.013
- (1024, 4096) x24: 8.1 s/linear, rel err 0.013
- extrapolated whole-model encode: 13.9 min
- extrapolated encoded: 307.0 MB
- peak RSS: 220 MB
