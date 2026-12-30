# Random Hadamard rotation per group before INT8 (g16)

Local/synthetic verdict (no gate): **KILL**

Single variable vs symmetric g16 baseline: y=H(s.x)/4 per group of 16 (Sylvester H, s signs +-1 per group from fixed seed 202612270756, regenerated at decode, 0 B stored; seed 8 B once). Same INT8/scales rule.

Self-test: orthogonality error 0.0, roundtrip without quant 4.77e-07 -> passed.

- 8x128: RMS 1.1127% (baseline 1.1159%, limit 1,00%); weight RMS 0.4694% (baseline 0.4698%); payload 1355800 B vs 1355792 B (1.000006x, limit 1,05x); determinism True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 1.0036% (baseline 1.0742%, limit 1,00%); weight RMS 0.4688% (baseline 0.4692%); payload 2666520 B vs 2666512 B (1.000003x, limit 1,05x); determinism True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 1.2117% (baseline 1.2219%, limit 1,00%); weight RMS 0.4691% (baseline 0.4691%); payload 5333016 B vs 5333008 B (1.000002x, limit 1,05x); determinism True, NaN/Inf 0/0 -> KILL.

Full formula/count in the pre-registration in `resultado_hadamard.json` and in the docstring of `benchmark_hadamard.py`.
