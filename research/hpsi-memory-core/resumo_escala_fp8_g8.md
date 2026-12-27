# Escala FP8 E4M3 com grupo8 no INT8 simetrico

Veredito local/sintetico (sem gate): **KILL**

Unica intervencao vs baseline simetrico g16/escala FP32 (1,25 B/peso): grupo8 com escala absmax/127 quantizada para FP8 E4M3 (1 B/grupo; 1,125 B/peso), codigos e dequant usando a escala FP8 decodificada. Sem varredura, sem expoente compartilhado.

Autoteste E4M3 (valores conhecidos, roundtrip dos 127 codigos positivos finitos, empate RNE, saturacao, grupo zero): passou.

- 8x128: RMS 97.7576% (baseline 1.1159%, limite 1,00%); peso RMS 47.4695% (baseline 0.4698%); payload 1224720 B vs 1355792 B (0.903324x); escala FP32 [9.500e-05, 3.306e-03], underflow zero 63242/131072 grupos (48.25%), subnormal 51.75%, saturados 0, erro rel. medio da escala 74.41% (max 100.00%); determinismo True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 91.7491% (baseline 1.0742%, limite 1,00%); peso RMS 77.0223% (baseline 0.4692%); payload 2404368 B vs 2666512 B (0.901690x); escala FP32 [9.167e-05, 2.401e-03], underflow zero 208295/262144 grupos (79.46%), subnormal 20.54%, saturados 0, erro rel. medio da escala 93.75% (max 100.00%); determinismo True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 96.5526% (baseline 1.2219%, limite 1,00%); peso RMS 77.1074% (baseline 0.4691%); payload 4808720 B vs 5333008 B (0.901690x); escala FP32 [4.819e-05, 2.585e-03], underflow zero 417106/524288 grupos (79.56%), subnormal 20.44%, saturados 0, erro rel. medio da escala 93.78% (max 100.00%); determinismo True, NaN/Inf 0/0 -> KILL.

Leitura: ver numeros acima. A faixa de expoente do E4M3 (minimo subnormal 2^-9 ~ 1,95e-3) fica acima das escalas absmax/127 destes pesos sinteticos, logo a escala FP8 pura perde a faixa antes de perder mantissa: underflow e subnormal dominam o erro, nao o grupo8. Guardar o absmax em FP8 (dequant codigo*absmax_fp8/127) ou um expoente compartilhado seria outra intervencao e nao foi testada nesta rodada (fora do pre-registro).

Formula/contagem completas no pre-registro de `resultado_escala_fp8_g8.json` e no docstring de `benchmark_escala_fp8_g8.py`.
