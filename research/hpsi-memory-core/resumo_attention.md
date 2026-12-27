# Atencao multicamada INT8 streaming — benchmark menor

Veredito local/sintetico (sem gate): **PASS**

- Config reduzida: 3 camadas, hidden 128, heads 4, mlp 256, seq 16, batch 1, block_rows 32, group 16, seed 23; 84 blocos, 3 execucoes + warmup.
- RMS relativo vs FP32: 0.9271% (limite 1%); NaN/Inf: 0/0; hashes 3x identicos: True.
- Memoria: residente declarado 180736 B < payload INT8 491520 B < pesos FP32 1572864 B; peak_slots 2 (double buffering, sem materializacao integral); RSS base 36208640 B, pico 36470784 B, delta 262144 B (orcamento 16777216 B).
- Latencia mediana: streaming INT8 0.00687 s vs FP32 residente 0.00516 s.
- Checks: {"rms_rel<=0.01": true, "zero_nan_inf": true, "reprodutivel_3x_bitwise": true, "residente<payload_int8": true, "residente<pesos_fp32": true, "rss_delta<=16MiB": true, "peak_slots==2_streaming": true}

## Curva de estabilidade INT8 (camadas x hidden, seq16)

Veredito local/sintetico (sem gate): **KILL**

Protocolo identico ao benchmark menor: heads 4, mlp=2*hidden, block_rows 32, group 16, seed 23, batch 1, 3 reps + warmup; timeout 20 s/config (timeout = sem veredito da config). PASS: RMS<=1% em todas, determinismo 3 reps, residente<payload, NaN/Inf 0. KILL: qualquer >1% ou nao determinismo.

| camadas | hidden | RMS rel. | det. 3x | NaN/Inf | residente B | payload B | lat. med. s | veredito |
|---|---|---|---|---|---|---|---|---|
| 3 | 128 | 0.9271% | sim | 0/0 | 180736 | 491520 | 0.00833 | PASS |
| 3 | 256 | 0.9562% | sim | 0/0 | 357376 | 1966080 | 0.02129 | PASS |
| 4 | 128 | 0.9798% | sim | 0/0 | 186368 | 655360 | 0.01015 | PASS |
| 4 | 256 | 1.0742% | sim | 0/0 | 368640 | 2621440 | 0.028 | KILL |
| 6 | 128 | 1.0790% | sim | 0/0 | 197632 | 983040 | 0.01253 | KILL |
| 6 | 256 | 1.1454% | sim | 0/0 | 391168 | 3932160 | 0.04314 | KILL |
| 8 | 128 | 1.1159% | sim | 0/0 | 208896 | 1310720 | 0.01624 | KILL |
| 8 | 256 | 1.2219% | sim | 0/0 | 413696 | 5242880 | 0.06135 | KILL |

## Escala INT8 por camada isolada (calibracao sintetica)

Veredito local/sintetico (sem gate): **KILL**

Uma variavel: alpha por camada sobre escalas absmax/127 linha/grupo16 (grid 0,99-1,02), calibrado por camada isolada (MSE vs FP32) em 8 inputs sinteticos seeds 7001-7008; cruzada seeds 8001-8008; teste seed23, resto constante (heads4, mlp=2*hidden, block_rows32, group16, seq16, 3 reps+warmup). PASS: RMS<=1% todas incl. 8x256 nas duas calibracoes, sem regredir 4x128, determinismo, residente<payload, NaN/Inf 0, manifesto reproduzivel. KILL: qualquer >1% ou ganho so numa calibracao.

| config | baseline alpha=1 | primaria | cruzada | alphas primaria | det. 3x | NaN/Inf | residente B | payload B | veredito |
|---|---|---|---|---|---|---|---|---|---|
| 4x128 | 0.9798% | 0.9601% | 0.9662% | [0.9995, 0.9995, 1.0, 1.0] | sim | 0/0 | 186384 | 655360 | PASS |
| 8x128 | 1.1159% | 1.1369% | 1.0532% | [0.9995, 0.9995, 1.0, 1.0, 0.999, 1.0, 0.9995, 1.0] | sim | 0/0 | 208928 | 1310720 | KILL |
| 4x256 | 1.0742% | 1.0779% | 1.0663% | [1.0, 1.0, 0.9995, 0.999] | sim | 0/0 | 368656 | 2621440 | KILL |
| 8x256 | 1.2219% | 1.2075% | 1.2570% | [1.0, 1.0, 0.9995, 0.999, 1.0, 0.999, 1.001, 0.9995] | sim | 0/0 | 413728 | 5242880 | KILL |

## Residuo FP16 top-k (k=1/grupo, uma variavel)

Veredito local/sintetico (sem gate): **KILL**

Uma variavel: indice uint8 + residuo FP16 do maior erro de cada grupo linha/grupo16 (k=1 pre-fixado, sem varredura; 3 B/grupo streamados no bloco), mesmos tensores/entradas/codigos/escalas do baseline INT8 (verificado por bloco), resto constante (heads4, mlp=2*hidden, block_rows32, group16, seed23, seq16, 3 reps+warmup). PASS: RMS<=1% em 8x128 e 4x256 (8x256 so reportado), erro maximo de saida nao piora, determinismo 3x, NaN/Inf 0, residente declarado com residuo < payload e < FP32, manifesto reproduzivel. KILL: qualquer check falhar.

| config | RMS baseline | RMS residuo | erro max base | erro max residuo | payload extra | residente base->residuo B | det. 3x | NaN/Inf | veredito |
|---|---|---|---|---|---|---|---|---|---|
| 8x128 (gate) | 1.1159% | 1.0776% | 0.096075 | 0.089020 | +196608 B (15.0%) | 208896->212096 | sim | 0/0 | KILL |
| 4x256 (gate) | 1.0742% | 1.0022% | 0.052365 | 0.048110 | +393216 B (15.0%) | 368640->375040 | sim | 0/0 | KILL |
| 8x256 (reportado) | 1.2219% | 1.0943% | 0.098014 | 0.079270 | +786432 B (15.0%) | 413696->420096 | sim | 0/0 | PASS |

## Assimetrico INT8 group32 (pacote pre-fixado, byte-igual)

Veredito local/sintetico (sem gate): **KILL**

Baseline confirmado: simetrico absmax/127 group16, escala FP32 4 B/grupo. Pacote: afim group32, escala FP32 (max-min)/255 + min FP32 = 8 B/grupo (payload/residente byte-iguais ao baseline); isolamento diagnostico afim group16 (payload maior, fora do veredito). Sem residuo, sem escala de camada, sem varredura. Protocolo: heads4, mlp=2*hidden, block_rows32, seed23, seq16, 3 reps+warmup. PASS: RMS<=1% simultaneo nas 3 configs (g32), determinismo 3x, NaN/Inf 0, residente<payload, residente<=256KiB onde baseline cabe (8x128).

| config | RMS baseline g16 sim | RMS g32 assim | RMS g16 assim (isolado) | payload base/g32/g16 B | residente g32 B | det. 3x | NaN/Inf | veredito g32 |
|---|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.1424% | 0.9448% | 1310720/1310720/1572864 | 208896 | sim | 0/0 | KILL |
| 4x256 | 1.0742% | 1.0917% | 0.8602% | 2621440/2621440/3145728 | 368640 | sim | 0/0 | KILL |
| 8x256 | 1.2219% | 1.2816% | 0.9754% | 5242880/5242880/6291456 | 413696 | sim | 0/0 | KILL |

## Escala compartilhada por bloco + min implicito (pre-registrado)

Veredito local/sintetico (sem gate): **KILL**

Pre-registro (antes de rodar): u FP32/bloco = (max_bloco-min_bloco)/(255*254) (4 B/bloco); por grupo g16 2 B: k uint8 (s=k*u, k=clip(ceil((max_g-min_g)/(255*u)),1,255)) + zp uint8 (clip(floor(-min_g/s),0,255)); min nao guardado, min_implicito=-zp*s; codigo uint8 clip(rint(W/s)+zp,0,255); dequant (codigo-zp)*s; layout codigos+k+zp+u; metadado/bloco 2*rows*ng+4 B. Variavel unica, resto congelado (heads4, mlp=2*hidden, block_rows32, seed23, seq16, 3 reps+warmup). PASS: RMS<=1% nas 3 configs, payload<=baseline+2%, metadado<baseline, determinismo 3x, NaN/Inf 0, baseline simetrico g16 reproduzido.

| config | RMS baseline g16 | RMS compartilhada | payload base->var B (%) | metadado base->var B (%) | residente var B | det. 3x | NaN/Inf | veredito |
|---|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.2016% | 1310720->1180544 (-9.93%) | 262144->131968 (-49.66%) | 206856 | sim | 0/0 | KILL |
| 4x256 | 1.0742% | 1.1763% | 2621440->2360192 (-9.97%) | 524288->263040 (-49.83%) | 364552 | sim | 0/0 | KILL |
| 8x256 | 1.2219% | 1.4389% | 5242880->4720384 (-9.97%) | 1048576->526080 (-49.83%) | 409608 | sim | 0/0 | KILL |

## Arredondamento estocastico com feedback de erro (pre-registrado)

Veredito local/sintetico (sem gate): **KILL**

Pre-registro (antes de rodar): unica variavel feedback on/off no arredondamento estocastico; mesmas escalas absmax/127 FP32/grupo16, layout e metadados do baseline rint; SR codigo=clip(floor(x)+(u<frac(x)),-127,127), u FP32 seed fixa 20261227 reiniciada por config/variante, sorteio por bloco na ordem do manifesto (u identicos on/off); ON: cadeia nas 16 posicoes do grupo, v_i=W_i+acc_{i-1}, acc_i=FP16(v_i-codigo_i*escala), reset por bloco; acumulador 1 buffer FP16 (block_rows x max_ngroups) reutilizado no encode streaming, fora do payload/residente de inferencia. Resto congelado (heads4, mlp=2*hidden, block_rows32, seed23, seq16, 3 reps+warmup). PASS: RMS<=1% nas 3 configs, payload adicional<=2%, sem acumulo (max|acc|/escala e final<=1,001; 2a metade<=1,5x 1a), determinismo 3 reps, re-encode reproduzivel.

| config | RMS baseline rint | RMS SR sem feedback | RMS SR com feedback | payload base->on B (%) | max\|acc\|/esc | max final/esc | RMS acc/esc 1a->2a metade | acumulador B | det. 3x | NaN/Inf | veredito |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.6010% | 2.4682% | 1310720->1310720 (+0.00%) | 0.9985 | 0.9970 | 0.4063->0.4082 | 1024 | sim | 0/0 | KILL |
| 4x256 | 1.0742% | 1.5910% | 2.1383% | 2621440->2621440 (+0.00%) | 0.9993 | 0.9987 | 0.4070->0.4080 | 2048 | sim | 0/0 | KILL |
| 8x256 | 1.2219% | 1.9554% | 2.6517% | 5242880->5242880 (+0.00%) | 0.9993 | 0.9987 | 0.4067->0.4082 | 2048 | sim | 0/0 | KILL |
