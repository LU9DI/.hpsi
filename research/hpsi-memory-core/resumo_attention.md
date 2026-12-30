# Multilayer INT8 streaming attention — smaller benchmark

Local/synthetic verdict (no gate): **PASS**

- Reduced config: 3 layers, hidden 128, heads 4, mlp 256, seq 16, batch 1, block_rows 32, group 16, seed 23; 84 blocks, 3 runs + warmup.
- Relative RMS vs FP32: 0.9271% (limit 1%); NaN/Inf: 0/0; hashes identical 3x: True.
- Memory: declared resident 180736 B < INT8 payload 491520 B < FP32 weights 1572864 B; peak_slots 2 (double buffering, no full materialization); base RSS 36208640 B, peak 36470784 B, delta 262144 B (budget 16777216 B).
- Median latency: INT8 streaming 0.00687 s vs resident FP32 0.00516 s.
- Checks: {"rms_rel<=0.01": true, "zero_nan_inf": true, "reprodutivel_3x_bitwise": true, "residente<payload_int8": true, "residente<pesos_fp32": true, "rss_delta<=16MiB": true, "peak_slots==2_streaming": true}

## INT8 stability curve (layers x hidden, seq16)

Local/synthetic verdict (no gate): **KILL**

Protocol identical to the smaller benchmark: heads 4, mlp=2*hidden, block_rows 32, group 16, seed 23, batch 1, 3 reps + warmup; timeout 20 s/config (timeout = no verdict for the config). PASS: RMS<=1% in all, determinism 3 reps, resident<payload, NaN/Inf 0. KILL: any >1% or non-determinism.

| layers | hidden | rel. RMS | det. 3x | NaN/Inf | resident B | payload B | med. lat. s | verdict |
|---|---|---|---|---|---|---|---|---|
| 3 | 128 | 0.9271% | yes | 0/0 | 180736 | 491520 | 0.00833 | PASS |
| 3 | 256 | 0.9562% | yes | 0/0 | 357376 | 1966080 | 0.02129 | PASS |
| 4 | 128 | 0.9798% | yes | 0/0 | 186368 | 655360 | 0.01015 | PASS |
| 4 | 256 | 1.0742% | yes | 0/0 | 368640 | 2621440 | 0.028 | KILL |
| 6 | 128 | 1.0790% | yes | 0/0 | 197632 | 983040 | 0.01253 | KILL |
| 6 | 256 | 1.1454% | yes | 0/0 | 391168 | 3932160 | 0.04314 | KILL |
| 8 | 128 | 1.1159% | yes | 0/0 | 208896 | 1310720 | 0.01624 | KILL |
| 8 | 256 | 1.2219% | yes | 0/0 | 413696 | 5242880 | 0.06135 | KILL |

## Per-layer isolated INT8 scale (synthetic calibration)

Local/synthetic verdict (no gate): **KILL**

One variable: alpha per layer over absmax/127 row/group16 scales (grid 0,99-1,02), calibrated per isolated layer (MSE vs FP32) on 8 synthetic inputs seeds 7001-7008; cross seeds 8001-8008; test seed23, rest constant (heads4, mlp=2*hidden, block_rows32, group16, seq16, 3 reps+warmup). PASS: RMS<=1% in all incl. 8x256 in both calibrations, without regressing 4x128, determinism, resident<payload, NaN/Inf 0, reproducible manifest. KILL: any >1% or gain in only one calibration.

| config | baseline alpha=1 | primary | cross | primary alphas | det. 3x | NaN/Inf | resident B | payload B | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 4x128 | 0.9798% | 0.9601% | 0.9662% | [0.9995, 0.9995, 1.0, 1.0] | yes | 0/0 | 186384 | 655360 | PASS |
| 8x128 | 1.1159% | 1.1369% | 1.0532% | [0.9995, 0.9995, 1.0, 1.0, 0.999, 1.0, 0.9995, 1.0] | yes | 0/0 | 208928 | 1310720 | KILL |
| 4x256 | 1.0742% | 1.0779% | 1.0663% | [1.0, 1.0, 0.9995, 0.999] | yes | 0/0 | 368656 | 2621440 | KILL |
| 8x256 | 1.2219% | 1.2075% | 1.2570% | [1.0, 1.0, 0.9995, 0.999, 1.0, 0.999, 1.001, 0.9995] | yes | 0/0 | 413728 | 5242880 | KILL |

## FP16 top-k residual (k=1/group, one variable)

Local/synthetic verdict (no gate): **KILL**

One variable: uint8 index + FP16 residual of the largest error in each row/group16 group (k=1 pre-fixed, no sweep; 3 B/group streamed in the block), same tensors/inputs/codes/scales as the INT8 baseline (verified per block), rest constant (heads4, mlp=2*hidden, block_rows32, group16, seed23, seq16, 3 reps+warmup). PASS: RMS<=1% in 8x128 and 4x256 (8x256 only reported), maximum output error does not worsen, determinism 3x, NaN/Inf 0, declared resident with residual < payload and < FP32, reproducible manifest. KILL: any check fails.

| config | baseline RMS | residual RMS | base max error | residual max error | extra payload | resident base->residual B | det. 3x | NaN/Inf | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 8x128 (gate) | 1.1159% | 1.0776% | 0.096075 | 0.089020 | +196608 B (15.0%) | 208896->212096 | yes | 0/0 | KILL |
| 4x256 (gate) | 1.0742% | 1.0022% | 0.052365 | 0.048110 | +393216 B (15.0%) | 368640->375040 | yes | 0/0 | KILL |
| 8x256 (reported) | 1.2219% | 1.0943% | 0.098014 | 0.079270 | +786432 B (15.0%) | 413696->420096 | yes | 0/0 | PASS |

## Asymmetric INT8 group32 (pre-fixed package, byte-equal)

Local/synthetic verdict (no gate): **KILL**

Confirmed baseline: symmetric absmax/127 group16, FP32 scale 4 B/group. Package: affine group32, FP32 scale (max-min)/255 + FP32 min = 8 B/group (payload/resident byte-equal to the baseline); diagnostic affine group16 isolation (larger payload, outside the verdict). No residual, no layer scale, no sweep. Protocol: heads4, mlp=2*hidden, block_rows32, seed23, seq16, 3 reps+warmup. PASS: simultaneous RMS<=1% in the 3 configs (g32), determinism 3x, NaN/Inf 0, resident<payload, resident<=256KiB where the baseline fits (8x128).

| config | baseline RMS g16 sym | RMS g32 asym | RMS g16 asym (isolated) | payload base/g32/g16 B | resident g32 B | det. 3x | NaN/Inf | g32 verdict |
|---|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.1424% | 0.9448% | 1310720/1310720/1572864 | 208896 | yes | 0/0 | KILL |
| 4x256 | 1.0742% | 1.0917% | 0.8602% | 2621440/2621440/3145728 | 368640 | yes | 0/0 | KILL |
| 8x256 | 1.2219% | 1.2816% | 0.9754% | 5242880/5242880/6291456 | 413696 | yes | 0/0 | KILL |

## Shared scale per block + implicit min (pre-registered)

Local/synthetic verdict (no gate): **KILL**

Pre-registration (before running): u FP32/block = (max_bloco-min_bloco)/(255*254) (4 B/block); per g16 group 2 B: k uint8 (s=k*u, k=clip(ceil((max_g-min_g)/(255*u)),1,255)) + zp uint8 (clip(floor(-min_g/s),0,255)); min not stored, min_implicito=-zp*s; uint8 code clip(rint(W/s)+zp,0,255); dequant (codigo-zp)*s; layout codes+k+zp+u; metadata/block 2*rows*ng+4 B. Single variable, rest frozen (heads4, mlp=2*hidden, block_rows32, seed23, seq16, 3 reps+warmup). PASS: RMS<=1% in the 3 configs, payload<=baseline+2%, metadata<baseline, determinism 3x, NaN/Inf 0, symmetric g16 baseline reproduced.

| config | baseline RMS g16 | shared RMS | payload base->var B (%) | metadata base->var B (%) | resident var B | det. 3x | NaN/Inf | verdict |
|---|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.2016% | 1310720->1180544 (-9.93%) | 262144->131968 (-49.66%) | 206856 | yes | 0/0 | KILL |
| 4x256 | 1.0742% | 1.1763% | 2621440->2360192 (-9.97%) | 524288->263040 (-49.83%) | 364552 | yes | 0/0 | KILL |
| 8x256 | 1.2219% | 1.4389% | 5242880->4720384 (-9.97%) | 1048576->526080 (-49.83%) | 409608 | yes | 0/0 | KILL |

## Stochastic rounding with error feedback (pre-registered)

Local/synthetic verdict (no gate): **KILL**

Pre-registration (before running): single variable feedback on/off in stochastic rounding; same absmax/127 FP32/group16 scales, layout and metadata as the rint baseline; SR codigo=clip(floor(x)+(u<frac(x)),-127,127), u FP32 fixed seed 20261227 restarted per config/variant, draw per block in manifest order (identical u on/off); ON: chain across the 16 positions of the group, v_i=W_i+acc_{i-1}, acc_i=FP16(v_i-codigo_i*escala), reset per block; accumulator 1 FP16 buffer (block_rows x max_ngroups) reused in streaming encode, outside the inference payload/resident. Rest frozen (heads4, mlp=2*hidden, block_rows32, seed23, seq16, 3 reps+warmup). PASS: RMS<=1% in the 3 configs, additional payload<=2%, no accumulation (max|acc|/escala and final<=1,001; 2nd half<=1,5x 1st), determinism 3 reps, reproducible re-encode.

| config | baseline rint RMS | SR RMS without feedback | SR RMS with feedback | payload base->on B (%) | max\|acc\|/esc | max final/esc | RMS acc/esc 1st->2nd half | accumulator B | det. 3x | NaN/Inf | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.6010% | 2.4682% | 1310720->1310720 (+0.00%) | 0.9985 | 0.9970 | 0.4063->0.4082 | 1024 | yes | 0/0 | KILL |
| 4x256 | 1.0742% | 1.5910% | 2.1383% | 2621440->2621440 (+0.00%) | 0.9993 | 0.9987 | 0.4070->0.4080 | 2048 | yes | 0/0 | KILL |
| 8x256 | 1.2219% | 1.9554% | 2.6517% | 5242880->5242880 (+0.00%) | 0.9993 | 0.9987 | 0.4067->0.4082 | 2048 | yes | 0/0 | KILL |
