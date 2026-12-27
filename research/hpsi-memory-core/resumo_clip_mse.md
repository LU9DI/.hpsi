# Clip otimo MSE por grupo16 no INT8 simetrico

Veredito local/sintetico (sem gate): **KILL**

Unica variavel vs baseline simetrico g16: por grupo, fracao f da grade fixa {0,70;0,75;0,80;0,85;0,90;0,95;1,00} do absmax que minimiza o MSE do grupo; escala=f*absmax/127 guardada em FP32 (fracao nao guardada), mesmos codigos/metadado/decode do baseline. Sem varredura alem da grade pre-fixada.

Autoteste: MSE gaussiano clip 2.197e-05 vs baseline 2.197e-05, grupo zero ok -> passou.

- 8x128: RMS 1.1159% (baseline 1.1159%, limite 1,00%); peso RMS 0.4698% (baseline 0.4698%); payload 1355792 B vs 1355792 B (1.000000x, limite 1,05x); fracoes [0.70:0.0%, 0.75:0.0%, 0.80:0.0%, 0.85:0.0%, 0.90:0.0%, 0.95:0.0%, 1.00:100.0%]; determinismo True, NaN/Inf 0/0 -> KILL.
- 4x256: RMS 1.0742% (baseline 1.0742%, limite 1,00%); peso RMS 0.4692% (baseline 0.4692%); payload 2666512 B vs 2666512 B (1.000000x, limite 1,05x); fracoes [0.70:0.0%, 0.75:0.0%, 0.80:0.0%, 0.85:0.0%, 0.90:0.0%, 0.95:0.0%, 1.00:100.0%]; determinismo True, NaN/Inf 0/0 -> KILL.
- 8x256: RMS 1.2219% (baseline 1.2219%, limite 1,00%); peso RMS 0.4691% (baseline 0.4691%); payload 5333008 B vs 5333008 B (1.000000x, limite 1,05x); fracoes [0.70:0.0%, 0.75:0.0%, 0.80:0.0%, 0.85:0.0%, 0.90:0.0%, 0.95:0.0%, 1.00:100.0%]; determinismo True, NaN/Inf 0/0 -> KILL.

Leitura: f=1,00 venceu em 100% dos grupos nas 3 configs, logo a variante e identica ao baseline. A 8 bits o passo ja e absmax/127: clipar 5% gera erro (0,05*absmax)^2 so no elemento maximo, ~30x o MSE total de quantizacao do grupo (~16*(absmax/127)^2/12); clip MSE com grade grossa nao tem onde ganhar. Grade mais fina perto de 1,00 nao foi testada (fora do pre-registro).

Formula/contagem completas no pre-registro de `resultado_clip_mse.json` e no docstring de `benchmark_clip_mse.py`.
