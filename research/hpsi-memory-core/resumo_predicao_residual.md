# Sequential residual prediction INT8 (FP16 anchor/32 rows)

Local/synthetic verdict (no gate): **KILL**

Adaptation: unit = tensor row (streaming order), FP16 anchor every 32 rows, the rest INT8 group16 over W_i - recon_{i-1} (closed loop). Synthetic i.i.d. weights per row: no exploitable sequential correlation.

- 8x128: RMS 1.6690% (baseline 1.1159%, limit 1,00%); payload 1380368 B vs 1355792 B (1.0181x, limit 1,05x); drift pos16-31/pos1-15 1.005 (limit 1,25); adjacent-row corr. -0.0004; determinism True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 1.6377% (baseline 1.0742%, limit 1,00%); payload 2715664 B vs 2666512 B (1.0184x, limit 1,05x); drift pos16-31/pos1-15 0.999 (limit 1,25); adjacent-row corr. -0.0000; determinism True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 2.0866% (baseline 1.2219%, limit 1,00%); payload 5431312 B vs 5333008 B (1.0184x, limit 1,05x); drift pos16-31/pos1-15 1.000 (limit 1,25); adjacent-row corr. -0.0004; determinism True, NaN/Inf 0/0 -> KILL.

Full formula/count in the pre-registration in `resultado_predicao_residual.json` and in the docstring of `benchmark_predicao_residual.py`.
