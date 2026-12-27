"""Benchmark MENOR: atencao multicamada INT8 streaming vs FP32 (sintetico).

Carga reduzida vs default de attention_core (4x512/1024, seq64):
3 camadas, hidden128, heads4, mlp256, seq16, block_rows32, group16.
Orcamentos declarados ANTES da medicao:
- residente estrutural = resident_budget(cfg, seq) (2 slots+ativacoes+small)
  e deve ser < payload INT8 e < pesos FP32 integrais (sem materializacao);
- delta de RSS (pico amostrado - base pos-warmup/trim) <= 16 MiB.
PASS: RMS rel. <=1% vs referencia FP32, zero NaN/Inf, 3 execucoes
bit-identicas, orcamentos ok, peak_slots==2. Senao KILL. Sem gate/claim.
"""
import hashlib, json, os, shutil, statistics, tempfile, time
import numpy as np
import attention_core as ac
from pressure_stream import RssSampler, malloc_trim, rss_bytes

CFG = dict(layers=3, hidden=128, heads=4, mlp=256, block_rows=32,
           group=16, seed=23)
SEQ, REPS, RSS_DELTA_BUDGET = 16, 3, 16 << 20
HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    d = tempfile.mkdtemp(prefix="attn_bench_")
    try:
        m = ac.write_dataset(d, **CFG)
        cfg = m["config"]
        resident = ac.resident_budget(cfg, seq=SEQ)
        fp32_bytes = ac.fp32_weight_bytes(cfg)
        x0 = ac.gen_input(SEQ, CFG["hidden"], CFG["seed"])
        ref = ac.fp_reference(
            ac.gen_fp(CFG["layers"], CFG["hidden"], CFG["mlp"], CFG["seed"]),
            x0, CFG["heads"])
        ex = ac.StreamingExecutor(d)
        ex.run(x0)  # warmup fora da medicao
        malloc_trim(); base_rss = rss_bytes()
        sampler = RssSampler(); sampler.start()
        runs = []
        for _ in range(REPS):
            t0 = time.perf_counter(); y = ex.run(x0)
            lat = time.perf_counter() - t0
            rms = float(np.sqrt(np.mean((y - ref) ** 2)) /
                        np.sqrt(np.mean(ref ** 2)))
            runs.append({"latency_s": round(lat, 5), "rms_rel": rms,
                         "nan": int(np.isnan(y).sum()),
                         "inf": int(np.isinf(y).sum()),
                         "hash": hashlib.sha256(y.tobytes()).hexdigest()})
        peak_rss, mean_rss = sampler.finish()
        peak_slots, blocks = ex.peak_slots, len(m["blocks"])
        ex.close()
        base_ex = ac.ResidentFP32Executor(d); base_ex.run(x0)
        blat = []
        for _ in range(REPS):
            t0 = time.perf_counter(); base_ex.run(x0)
            blat.append(time.perf_counter() - t0)
        rss_delta = peak_rss - base_rss
        checks = {
            "rms_rel<=0.01": all(r["rms_rel"] <= 0.01 for r in runs),
            "zero_nan_inf": all(r["nan"] == r["inf"] == 0 for r in runs),
            "reprodutivel_3x_bitwise": len({r["hash"] for r in runs}) == 1,
            "residente<payload_int8": resident < m["payload_bytes"],
            "residente<pesos_fp32": resident < fp32_bytes,
            "rss_delta<=16MiB": rss_delta <= RSS_DELTA_BUDGET,
            "peak_slots==2_streaming": peak_slots == 2,
        }
        verdict = "PASS" if all(checks.values()) else "KILL"
        out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
               "config": {**CFG, "seq": SEQ, "batch": 1, "reps": REPS},
               "blocks": blocks, "payload_int8_bytes": m["payload_bytes"],
               "pesos_fp32_bytes": fp32_bytes,
               "resident_budget_bytes": resident,
               "rss_delta_budget_bytes": RSS_DELTA_BUDGET,
               "base_rss_bytes": base_rss, "peak_rss_bytes": peak_rss,
               "mean_rss_bytes": int(mean_rss), "rss_delta_bytes": rss_delta,
               "peak_slots": peak_slots, "runs_streaming_int8": runs,
               "latency_streaming_median_s":
                   round(statistics.median(r["latency_s"] for r in runs), 5),
               "latency_fp32_residente_median_s":
                   round(statistics.median(blat), 5),
               "checks": checks}
        with open(os.path.join(HERE, "resultado_attention.json"), "w") as f:
            json.dump(out, f, indent=2)
        md = f"""# Atencao multicamada INT8 streaming — benchmark menor

Veredito local/sintetico (sem gate): **{verdict}**

- Config reduzida: {CFG['layers']} camadas, hidden {CFG['hidden']}, heads {CFG['heads']}, mlp {CFG['mlp']}, seq {SEQ}, batch 1, block_rows {CFG['block_rows']}, group {CFG['group']}, seed {CFG['seed']}; {blocks} blocos, {REPS} execucoes + warmup.
- RMS relativo vs FP32: {runs[0]['rms_rel']:.4%} (limite 1%); NaN/Inf: {runs[0]['nan']}/{runs[0]['inf']}; hashes 3x identicos: {checks['reprodutivel_3x_bitwise']}.
- Memoria: residente declarado {resident} B < payload INT8 {m['payload_bytes']} B < pesos FP32 {fp32_bytes} B; peak_slots {peak_slots} (double buffering, sem materializacao integral); RSS base {base_rss} B, pico {peak_rss} B, delta {rss_delta} B (orcamento {RSS_DELTA_BUDGET} B).
- Latencia mediana: streaming INT8 {out['latency_streaming_median_s']} s vs FP32 residente {out['latency_fp32_residente_median_s']} s.
- Checks: {json.dumps(checks)}
"""
        with open(os.path.join(HERE, "resumo_attention.md"), "w") as f:
            f.write(md)
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(d, ignore_errors=True)

if __name__ == "__main__":
    main()
