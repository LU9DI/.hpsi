# Orcamento adaptativo de bits por bloco vs INT8

Veredito local/sintetico (sem gate): **KILL**

Regra unica pre-registrada (sem varredura): niveis {4,6,8,10,12} bits/bloco de 32 linhas, grupo16, escala FP32 absmax/(2^(b-1)-1), tabela de tags 1 B/bloco; sensibilidade analitica var_entrada*ganho^2*(1+0.10*camadas restantes) (Q/K 0.05, V 0.10, attn_out 0.25, mlp_in 0.1225, mlp_out 0.35); alocacao gulosa por beneficio previsto/byte com MSE exato do bloco, de 4 bits ate esgotar o orcamento total do baseline (codigos+escalas+tags+small+header). Protocolo: heads4, mlp=2*hidden, seed23, seq16, 15 reps intercaladas AB/BA, throughput=seq/latencia mediana de decode+compute no mesmo harness. PASS: RMS<=1%, bytes<=baseline e throughput>=baseline nas 3 configs.

| config | RMS base | RMS adapt | bytes base/adapt | tok/s base/adapt | bits medios | histograma 4/6/8/10/12 | veredito |
|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.1187% | 1355792/1354992 | 666.8/664.4 | 7.9922 | 0/1/223/0/0 | KILL |
| 4x256 | 1.0742% | 1.0692% | 2666512/2664688 | 363.6/358.1 | 7.9922 | 0/1/223/0/0 | KILL |
| 8x256 | 1.2219% | 1.2219% | 5333008/5331408 | 167.0/177.5 | 7.9961 | 0/1/447/0/0 | KILL |

Interpretacao: a alocacao gulosa degenerou para quase-uniforme (1 bloco 6 bits pagando as tags, resto 8 bits, nenhum 4/10/12): a faixa de sensibilidade entre blocos e menor que o fator ~16x de queda de MSE entre niveis de 2 bits, logo subir 6->8 o bloco menos sensivel sempre vale mais que 8->10 o mais sensivel. Redistribuir bits entre blocos nao compra RMS neste modelo; bytes ficaram <= baseline e throughput em paridade (ruido), mas RMS >1% nas 3 configs mata a hipotese.

Checks por config: {"8x128": {"rms_rel<=0.01": false, "bytes_adaptativo<=baseline": true, "throughput_adaptativo>=baseline": false, "determinismo": true, "zero_nan_inf": true}, "4x256": {"rms_rel<=0.01": false, "bytes_adaptativo<=baseline": true, "throughput_adaptativo>=baseline": false, "determinismo": true, "zero_nan_inf": true}, "8x256": {"rms_rel<=0.01": false, "bytes_adaptativo<=baseline": true, "throughput_adaptativo>=baseline": true, "determinismo": true, "zero_nan_inf": true}}
