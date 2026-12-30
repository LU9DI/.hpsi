# Feature 062 — G0 evidence pack (synthetic whole-model)

Origin: D-15 G0 not approved; missing (1) G0-09 T10/T15/T17/T18
(definitions outside this lineage — owner's decision), (2) native
kernel speed, (3) full-model perplexity, (4) practical encode.
Real 410m/70m artifact absent in this environment and outside Git.

This slice measures what is measurable without an artifact: a synthetic stack in the
Pythia-410m shapes (24 layers × 6 linears = 144, dim2/group128),
hybrid selector 044 (batch1 native 036, batch>1 dense 041):
batch1 decode latency (sum of the linears), batch16 prefill,
encoded artifact bytes vs FP16, process peak RSS and
relative error vs the NumPy kernel. Synthetic does NOT approve G0 nor substitute for
real perplexity/artifact; it is the reproducible baseline for
comparing when the artifact returns.

## AC
- AC-001 native/dense rel err vs NumPy < 1e-4 on the measured shapes.
- AC-002 decode/prefill/bytes/RSS reported same-run in
  benchmarks/results/feature062.{json,md}, with G0 NOT approved explicit.
