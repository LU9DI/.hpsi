# FP8 E4M3 scale with group8 in symmetric INT8

Local/synthetic verdict (no gate): **KILL**

Sole intervention vs the symmetric g16/FP32-scale baseline (1,25 B/weight): group8 with an absmax/127 scale quantized to FP8 E4M3 (1 B/group; 1,125 B/weight), codes and dequantization using the decoded FP8 scale. No sweep, no shared exponent.

E4M3 self-test (known values, roundtrip of the 127 finite positive codes, RNE tie, saturation, zero group): passed.

- 8x128: RMS 97.7576% (baseline 1.1159%, limit 1,00%); weight RMS 47.4695% (baseline 0.4698%); payload 1224720 B vs 1355792 B (0.903324x); FP32 scale [9.500e-05, 3.306e-03], zero underflow 63242/131072 groups (48.25%), subnormal 51.75%, saturated 0, mean relative scale error 74.41% (max 100.00%); determinism True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 91.7491% (baseline 1.0742%, limit 1,00%); weight RMS 77.0223% (baseline 0.4692%); payload 2404368 B vs 2666512 B (0.901690x); FP32 scale [9.167e-05, 2.401e-03], zero underflow 208295/262144 groups (79.46%), subnormal 20.54%, saturated 0, mean relative scale error 93.75% (max 100.00%); determinism True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 96.5526% (baseline 1.2219%, limit 1,00%); weight RMS 77.1074% (baseline 0.4691%); payload 4808720 B vs 5333008 B (0.901690x); FP32 scale [4.819e-05, 2.585e-03], zero underflow 417106/524288 groups (79.56%), subnormal 20.44%, saturated 0, mean relative scale error 93.78% (max 100.00%); determinism True, NaN/Inf 0/0 -> KILL.

Reading: see the numbers above. The E4M3 exponent range (minimum subnormal 2^-9 ~ 1,95e-3) sits above the absmax/127 scales of these synthetic weights, so the pure FP8 scale loses range before it loses mantissa: underflow and subnormals dominate the error, not group8. Storing the absmax in FP8 (dequant code*absmax_fp8/127) or a shared exponent would be a different intervention and was not tested in this round (outside the pre-registration).

Full formula/count in the pre-registration in `resultado_escala_fp8_g8.json` and in the docstring of `benchmark_escala_fp8_g8.py`.
