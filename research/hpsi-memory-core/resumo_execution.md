# Execution Core multicamada quantizado + streaming — PASS local

Sem gate aprovado. 12 camadas MLP residuais (LN→W1→GELU→W2), hidden 512,
seq 16, INT8 grupo 16, payload 7.50 MiB em
96 blocos; double buffering (produtor: preadv+SHA256+dequant;
consumidor: compute), orçamento residente 0.66 MiB, RSS 64 MiB,
3 reps/modo ordem alternada, 20 passes/run, 1 thread BLAS, page cache quente.

| métrica (mediana) | streaming | baseline residente |
|---|---|---|
| throughput | 207.4 tok/s | 197.7 tok/s (razão ×1.049) |
| latência pass p50/p95 | 76.4/81.4 ms | 80.4/82.8 ms |
| RSS pico | 36.2 MiB | 43.1 MiB |
| espera I/O consumidor / load+dequant produtor | 0.007 s / 0.273 s | — |

Erro vs referência FP32 não-streaming: RMS rel. 0.853% (≤1%), máx abs
0.04074, cosseno 0.999963. Determinismo: hash idêntico nas 3 reps e
igual ao baseline: True.
Fail-closed (corrupção/truncamento/reordenação): {'corruption': True, 'truncation': True, 'reorder': True}. Vazamento 100 ciclos:
crescimento 24 KiB, slope 460 B/ciclo.
Critérios: {"rms_rel_err_le_1pct": true, "determinism_hash_3_reps": true, "stream_equals_baseline_hash": true, "integrity_fail_closed": true, "rss_peak_le_budget": true, "resident_le_budget": true, "throughput_stream_ge_baseline": true, "no_leak_100_cycles": true}
Detalhe: `resultado_execution.json`. Rodar: `python3 benchmark_execution.py`.
