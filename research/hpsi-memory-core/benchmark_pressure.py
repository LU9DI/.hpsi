"""Pressure + double-buffering benchmark: 3 reps/mode, alternating order,
fresh subprocess per run (clean RSS/page faults), cold-cache pair reported
separately. Predefined PASS (local/synthetic): peak RSS <= RSS budget+5%;
double buffering cuts consumer I/O wait >=20%; throughput drop <=5%;
layer p95 worsening <=10%; no leak growth after 100 cycles
(<=max(1MiB,2%)); identical output hash in all runs. Else KILL."""
import json, os, statistics, subprocess, sys, tempfile
from pressure_stream import gen_dataset, RSS_BUDGET

HERE = os.path.dirname(os.path.abspath(__file__))

def child(mode, path, manifest, passes=6, cold=False):
    cmd = [sys.executable, os.path.join(HERE, "pressure_stream.py"), mode, path, manifest,
           "--passes", str(passes)] + (["--cold"] if cold else [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0: raise RuntimeError(f"{mode} failed: {r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])

def med(runs, key): return statistics.median(r[key] for r in runs)

def main(out_json="resultado_pressao.json", out_md="resumo_pressao.md"):
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        path, manifest = os.path.join(td, "layers.bin"), os.path.join(td, "hashes.json")
        json.dump(gen_dataset(path), open(manifest, "w"))
        runs = {"seq": [], "double": []}
        for rep in range(3):  # alternate starting mode to cancel drift
            for mode in (["seq", "double"] if rep % 2 == 0 else ["double", "seq"]):
                runs[mode].append(child(mode, path, manifest))
        cold = {m: child(m, path, manifest, passes=1, cold=True) for m in ("seq", "double")}
        leak = child("leak", path, manifest)
    seq, dbl = runs["seq"], runs["double"]
    wait_red = 1 - med(dbl, "io_wait_s") / med(seq, "io_wait_s")
    thr_ratio = med(dbl, "throughput_mib_s") / med(seq, "throughput_mib_s")
    p95_ratio = med(dbl, "layer_latency_p95_s") / med(seq, "layer_latency_p95_s")
    hashes = {r["output_hash"] for r in seq + dbl}
    leak_limit = max(1 << 20, 0.02 * leak["rss_early_median_bytes"])
    criteria = {
        "rss_peak_le_budget_plus_5pct": max(r["peak_rss_bytes"] for r in seq + dbl) <= RSS_BUDGET * 1.05,
        "io_wait_reduction_ge_20pct": wait_red >= 0.20,
        "throughput_drop_le_5pct": thr_ratio >= 0.95,
        "p95_worsening_le_10pct": p95_ratio <= 1.10,
        "no_leak_100_cycles": leak["growth_bytes"] <= leak_limit,
        "hash_identical_3_reps": len(hashes) == 1,
    }
    verdict = "PASS" if all(criteria.values()) else "KILL"
    result = {"verdict_local_synthetic": verdict, "gate_claim": None,
              "criteria": criteria,
              "summary": {"io_wait_reduction_pct": round(wait_red * 100, 1),
                          "throughput_ratio_double_over_seq": round(thr_ratio, 3),
                          "p95_ratio_double_over_seq": round(p95_ratio, 3),
                          "median_seq": {k: med(seq, k) for k in
                              ("wall_s", "io_wait_s", "throughput_mib_s", "layer_latency_p50_s",
                               "layer_latency_p95_s", "peak_rss_bytes", "mean_rss_bytes", "cpu_s")},
                          "median_double": {k: med(dbl, k) for k in
                              ("wall_s", "io_wait_s", "throughput_mib_s", "layer_latency_p50_s",
                               "layer_latency_p95_s", "peak_rss_bytes", "mean_rss_bytes", "cpu_s")},
                          "double_buffer_overhead": {
                              "extra_resident_bytes": dbl[0]["peak_resident_bytes"] - seq[0]["peak_resident_bytes"],
                              "cpu_delta_pct": round((med(dbl, "cpu_s") / med(seq, "cpu_s") - 1) * 100, 1),
                              "peak_rss_delta_bytes": int(med(dbl, "peak_rss_bytes") - med(seq, "peak_rss_bytes"))}},
              "runs": runs, "cold_cache_single_pass": cold, "leak_100_cycles": leak,
              "note": "steady-state page cache (per-token reuse); cold pair informational; "
                      "RSS budget is total-process, resident budget is payload-only"}
    json.dump(result, open(os.path.join(HERE, out_json), "w"), indent=2)
    s, d = result["summary"]["median_seq"], result["summary"]["median_double"]
    md = f"""# Pressão real + double buffering (sintético multicamadas) — {verdict} local

Sem gate aprovado. 8 camadas × 16 blocos × 512 KiB = 64 MiB; orçamento
residente 1 MiB (2 buffers), orçamento RSS processo 32 MiB, RLIMIT_AS 160 MiB,
subprocesso novo por execução, 3 reps/modo ordem alternada, 6 passes/run.
Load = preadv + SHA256; compute = CRC32 + soma inteira exata; hash de saída
idêntico nos 6 runs: {len(hashes) == 1}.

| métrica (mediana) | sequencial | double buffering |
|---|---|---|
| espera I/O consumidor | {s['io_wait_s']:.3f} s | {d['io_wait_s']:.3f} s (−{wait_red*100:.1f}%) |
| throughput | {s['throughput_mib_s']:.1f} MiB/s | {d['throughput_mib_s']:.1f} MiB/s (×{thr_ratio:.3f}) |
| latência camada p50/p95 | {s['layer_latency_p50_s']*1000:.1f}/{s['layer_latency_p95_s']*1000:.1f} ms | {d['layer_latency_p50_s']*1000:.1f}/{d['layer_latency_p95_s']*1000:.1f} ms (p95 ×{p95_ratio:.3f}) |
| RSS pico/médio | {s['peak_rss_bytes']/2**20:.1f}/{s['mean_rss_bytes']/2**20:.1f} MiB | {d['peak_rss_bytes']/2**20:.1f}/{d['mean_rss_bytes']/2**20:.1f} MiB |
| CPU total | {s['cpu_s']:.2f} s | {d['cpu_s']:.2f} s |

Critérios: {json.dumps(criteria)}
Vazamento 100 ciclos: crescimento {leak['growth_bytes']/1024:.0f} KiB
(mediana ciclos 11–20 vs 91–100), slope {leak['slope_bytes_per_cycle']:.0f} B/ciclo.
Cold-cache (1 pass, informativo): espera seq {cold['seq']['io_wait_s']:.3f} s vs
double {cold['double']['io_wait_s']:.3f} s; throughput {cold['seq']['throughput_mib_s']:.1f}
vs {cold['double']['throughput_mib_s']:.1f} MiB/s.
Detalhe: `resultado_pressao.json` (page faults, RSS por fronteira de pass,
memória liberada pós-trim, overhead). Rodar: `python3 benchmark_pressure.py`.
"""
    open(os.path.join(HERE, out_md), "w").write(md)
    print(md); return result

if __name__ == "__main__":
    main()
