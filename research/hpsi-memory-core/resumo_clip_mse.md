# Optimal MSE clip per group16 in symmetric INT8

Local/synthetic verdict (no gate): **KILL**

Only variable vs the symmetric g16 baseline: per group, the fraction f of the fixed grid {0,70;0,75;0,80;0,85;0,90;0,95;1,00} of the absmax that minimizes the group's MSE; scale=f*absmax/127 stored in FP32 (fraction not stored), same codes/metadata/decode as the baseline. No sweep beyond the pre-fixed grid.

Self-test: Gaussian clip MSE 2.197e-05 vs baseline 2.197e-05, zero group ok -> passed.

- 8x128: RMS 1.1159% (baseline 1.1159%, limit 1,00%); weight RMS 0.4698% (baseline 0.4698%); payload 1355792 B vs 1355792 B (1.000000x, limit 1,05x); fractions [0.70:0.0%, 0.75:0.0%, 0.80:0.0%, 0.85:0.0%, 0.90:0.0%, 0.95:0.0%, 1.00:100.0%]; determinism True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 1.0742% (baseline 1.0742%, limit 1,00%); weight RMS 0.4692% (baseline 0.4692%); payload 2666512 B vs 2666512 B (1.000000x, limit 1,05x); fractions [0.70:0.0%, 0.75:0.0%, 0.80:0.0%, 0.85:0.0%, 0.90:0.0%, 0.95:0.0%, 1.00:100.0%]; determinism True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 1.2219% (baseline 1.2219%, limit 1,00%); weight RMS 0.4691% (baseline 0.4691%); payload 5333008 B vs 5333008 B (1.000000x, limit 1,05x); fractions [0.70:0.0%, 0.75:0.0%, 0.80:0.0%, 0.85:0.0%, 0.90:0.0%, 0.95:0.0%, 1.00:100.0%]; determinism True, NaN/Inf 0/0 -> KILL.

Reading: f=1,00 won in 100% of groups in the 3 configs, so the variant is identical to the baseline. At 8 bits the step is already absmax/127: clipping 5% generates error (0,05*absmax)^2 on the maximum element alone, ~30x the group's total quantization MSE (~16*(absmax/127)^2/12); MSE clip with a coarse grid has nowhere to win. A finer grid near 1,00 was not tested (outside the preregistration).

Full formula/count in the preregistration of `resultado_clip_mse.json` and in the docstring of `benchmark_clip_mse.py`.
