# Adaptive per-block bit budget vs INT8

Local/synthetic verdict (no gate): **KILL**

Single preregistered rule (no sweep): levels {4,6,8,10,12} bits/block of 32 rows, group16, FP32 scale absmax/(2^(b-1)-1), tag table 1 B/block; analytic sensitivity var_entrada*ganho^2*(1+0.10*camadas restantes) (Q/K 0.05, V 0.10, attn_out 0.25, mlp_in 0.1225, mlp_out 0.35); greedy allocation by predicted benefit/byte with the block's exact MSE, from 4 bits until exhausting the baseline's total budget (codes+scales+tags+small+header). Protocol: heads4, mlp=2*hidden, seed23, seq16, 15 interleaved AB/BA reps, throughput=seq/median decode+compute latency in the same harness. PASS: RMS<=1%, bytes<=baseline and throughput>=baseline in the 3 configs.

| config | base RMS | adapt RMS | base/adapt bytes | base/adapt tok/s | mean bits | histogram 4/6/8/10/12 | verdict |
|---|---|---|---|---|---|---|---|
| 8x128 | 1.1159% | 1.1187% | 1355792/1354992 | 666.8/664.4 | 7.9922 | 0/1/223/0/0 | KILL |
| 4x256 | 1.0742% | 1.0692% | 2666512/2664688 | 363.6/358.1 | 7.9922 | 0/1/223/0/0 | KILL |
| 8x256 | 1.2219% | 1.2219% | 5333008/5331408 | 167.0/177.5 | 7.9961 | 0/1/447/0/0 | KILL |

Interpretation: the greedy allocation degenerated to near-uniform (1 block at 6 bits paying for the tags, the rest 8 bits, no 4/10/12): the sensitivity range across blocks is smaller than the ~16x MSE drop factor between 2-bit levels, so raising the least sensitive block 6->8 is always worth more than 8->10 for the most sensitive. Redistributing bits across blocks does not buy RMS in this model; bytes stayed <= baseline and throughput at parity (noise), but RMS >1% in the 3 configs kills the hypothesis.

Checks per config: {"8x128": {"rms_rel<=0.01": false, "bytes_adaptativo<=baseline": true, "throughput_adaptativo>=baseline": false, "determinismo": true, "zero_nan_inf": true}, "4x256": {"rms_rel<=0.01": false, "bytes_adaptativo<=baseline": true, "throughput_adaptativo>=baseline": false, "determinismo": true, "zero_nan_inf": true}, "8x256": {"rms_rel<=0.01": false, "bytes_adaptativo<=baseline": true, "throughput_adaptativo>=baseline": true, "determinismo": true, "zero_nan_inf": true}}
