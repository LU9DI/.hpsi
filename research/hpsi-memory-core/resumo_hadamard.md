# Rotacao Hadamard aleatoria por grupo antes do INT8 (g16)

Veredito local/sintetico (sem gate): **KILL**

Unica variavel vs baseline simetrico g16: y=H(s.x)/4 por grupo de 16 (H Sylvester, s sinais +-1 por grupo da seed fixa 202612270756, regenerados no decode, 0 B guardados; seed 8 B uma vez). Mesma regra INT8/escalas.

Autoteste: ortogonalidade erro 0.0, roundtrip sem quant 4.77e-07 -> passou.

- 8x128: RMS 1.1127% (baseline 1.1159%, limite 1,00%); peso RMS 0.4694% (baseline 0.4698%); payload 1355800 B vs 1355792 B (1.000006x, limite 1,05x); determinismo True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 1.0036% (baseline 1.0742%, limite 1,00%); peso RMS 0.4688% (baseline 0.4692%); payload 2666520 B vs 2666512 B (1.000003x, limite 1,05x); determinismo True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 1.2117% (baseline 1.2219%, limite 1,00%); peso RMS 0.4691% (baseline 0.4691%); payload 5333016 B vs 5333008 B (1.000002x, limite 1,05x); determinismo True, NaN/Inf 0/0 -> KILL.

Formula/contagem completas no pre-registro de `resultado_hadamard.json` e no docstring de `benchmark_hadamard.py`.
