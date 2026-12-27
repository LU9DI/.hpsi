# Pressão real + double buffering (sintético multicamadas) — PASS local

Sem gate aprovado. 8 camadas × 16 blocos × 512 KiB = 64 MiB; orçamento
residente 1 MiB (2 buffers), orçamento RSS processo 32 MiB, RLIMIT_AS 160 MiB,
subprocesso novo por execução, 3 reps/modo ordem alternada, 6 passes/run.
Load = preadv + SHA256; compute = CRC32 + soma inteira exata; hash de saída
idêntico nos 6 runs: True.

| métrica (mediana) | sequencial | double buffering |
|---|---|---|
| espera I/O consumidor | 0.345 s | 0.067 s (−80.6%) |
| throughput | 195.6 MiB/s | 225.0 MiB/s (×1.150) |
| latência camada p50/p95 | 40.3/41.2 ms | 34.7/37.8 ms (p95 ×0.916) |
| RSS pico/médio | 17.6/17.6 MiB | 18.4/18.4 MiB |
| CPU total | 2.00 s | 2.09 s |

Critérios: {"rss_peak_le_budget_plus_5pct": true, "io_wait_reduction_ge_20pct": true, "throughput_drop_le_5pct": true, "p95_worsening_le_10pct": true, "no_leak_100_cycles": true, "hash_identical_3_reps": true}
Vazamento 100 ciclos: crescimento 24 KiB
(mediana ciclos 11–20 vs 91–100), slope 309 B/ciclo.
Cold-cache (1 pass, informativo): espera seq 0.100 s vs
double 0.038 s; throughput 174.7
vs 195.9 MiB/s.
Detalhe: `resultado_pressao.json` (page faults, RSS por fronteira de pass,
memória liberada pós-trim, overhead). Rodar: `python3 benchmark_pressure.py`.
