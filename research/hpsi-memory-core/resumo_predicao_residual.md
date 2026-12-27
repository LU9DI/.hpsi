# Predicao residual sequencial INT8 (ancora FP16/32 linhas)

Veredito local/sintetico (sem gate): **KILL**

Adaptacao: unidade = linha do tensor (ordem de streaming), ancora FP16 a cada 32 linhas, demais INT8 grupo16 sobre W_i - recon_{i-1} (laco fechado). Pesos sinteticos i.i.d. por linha: sem correlacao sequencial exploravel.

- 8x128: RMS 1.6690% (baseline 1.1159%, limite 1,00%); payload 1380368 B vs 1355792 B (1.0181x, limite 1,05x); deriva pos16-31/pos1-15 1.005 (limite 1,25); corr. linhas adjacentes -0.0004; determinismo True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 1.6377% (baseline 1.0742%, limite 1,00%); payload 2715664 B vs 2666512 B (1.0184x, limite 1,05x); deriva pos16-31/pos1-15 0.999 (limite 1,25); corr. linhas adjacentes -0.0000; determinismo True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 2.0866% (baseline 1.2219%, limite 1,00%); payload 5431312 B vs 5333008 B (1.0184x, limite 1,05x); deriva pos16-31/pos1-15 1.000 (limite 1,25); corr. linhas adjacentes -0.0004; determinismo True, NaN/Inf 0/0 -> KILL.

Formula/contagem completas no pre-registro de `resultado_predicao_residual.json` e no docstring de `benchmark_predicao_residual.py`.
