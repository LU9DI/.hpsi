"""Benchmark Execution Core: streaming double-buffer vs baseline residente.
3 reps/modo ordem alternada, subprocesso novo, 1 thread BLAS (determinismo).
Criterios predefinidos (PASS/KILL): erro RMS rel <=1% vs FP32 nao-streaming;
hash identico 3 reps; corrupcao/truncamento/reordenacao fail-closed;
RSS pico <= orcamento; throughput streaming >= baseline; vazamento 100
ciclos crescimento mediano <=1MiB. Sem claim de gate."""
import json, os, shutil, statistics, subprocess, sys, tempfile
import numpy as np
import execution_core as ec

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1"}

def child(mode, directory, out=""):
    r = subprocess.run([sys.executable, "execution_core.py", mode, directory,
                        "--out", out, "--passes", "20"],
                       cwd=HERE, env=ENV, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"{mode} failed: {r.stderr[-2000:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])

def integrity_probes(directory):
    probes = {}
    def clone():
        d = tempfile.mkdtemp(); shutil.copytree(directory, d, dirs_exist_ok=True); return d
    d = clone(); p = os.path.join(d, "payload.bin")
    data = bytearray(open(p, "rb").read()); data[len(data) // 2] ^= 0xFF
    open(p, "wb").write(data)
    try:
        ex = ec.StreamingExecutor(d); ex.run(ec.gen_input()); ex.close(); probes["corruption"] = False
    except Exception: probes["corruption"] = True
    shutil.rmtree(d)
    d = clone(); p = os.path.join(d, "payload.bin")
    open(p, "wb").write(open(p, "rb").read()[:-16])
    try: ec.StreamingExecutor(d); probes["truncation"] = False
    except Exception: probes["truncation"] = True
    shutil.rmtree(d)
    d = clone(); mp = os.path.join(d, "manifest.json"); m = json.load(open(mp))
    m["blocks"][3], m["blocks"][4] = m["blocks"][4], m["blocks"][3]
    json.dump(m, open(mp, "w"))
    try: ec.StreamingExecutor(d); probes["reorder"] = False
    except Exception: probes["reorder"] = True
    shutil.rmtree(d)
    return probes

def main():
    directory = tempfile.mkdtemp(prefix="hpsi-exec-")
    try:
        manifest = ec.write_dataset(directory)
        runs = {"stream": [], "baseline": []}
        for rep in range(3):
            order = ["stream", "baseline"] if rep % 2 == 0 else ["baseline", "stream"]
            for mode in order:
                out = os.path.join(directory, f"out_{mode}.bin") if rep == 0 else ""
                runs[mode].append(child(mode, directory, out))
        leak = child("leak", directory)
        probes = integrity_probes(directory)
        x0 = ec.gen_input()
        ref = ec.fp_reference(ec.gen_fp(), x0)
        y = np.fromfile(os.path.join(directory, "out_stream.bin"), dtype=np.float32).reshape(ref.shape)
        rms_rel = float(np.sqrt(np.mean((y - ref) ** 2)) / np.sqrt(np.mean(ref ** 2)))
        cos = float((y.ravel() @ ref.ravel()) /
                    (np.linalg.norm(y) * np.linalg.norm(ref)))
        med = lambda mode, k: statistics.median(r[k] for r in runs[mode])
        criteria = {
            "rms_rel_err_le_1pct": rms_rel <= 0.01,
            "determinism_hash_3_reps": len({r["output_hash"] for r in runs["stream"]}) == 1,
            "stream_equals_baseline_hash":
                runs["stream"][0]["output_hash"] == runs["baseline"][0]["output_hash"],
            "integrity_fail_closed": all(probes.values()),
            "rss_peak_le_budget": max(r["peak_rss_bytes"] for r in runs["stream"]) <= ec.RSS_BUDGET,
            "resident_le_budget": max(r["peak_resident_bytes"] for r in runs["stream"]) <= ec.RESIDENT_BUDGET,
            "throughput_stream_ge_baseline":
                med("stream", "tokens_per_s") >= med("baseline", "tokens_per_s"),
            "no_leak_100_cycles": leak["growth_bytes"] <= (1 << 20),
        }
        result = {
            "config": manifest["config"], "seq": ec.SEQ,
            "payload_bytes": manifest["payload_bytes"],
            "blocks": len(manifest["blocks"]), "passes_per_run": 20, "reps": 3,
            "rss_budget_bytes": ec.RSS_BUDGET, "resident_budget_bytes": ec.RESIDENT_BUDGET,
            "rms_rel_err": rms_rel, "max_abs_err": float(np.abs(y - ref).max()),
            "cosine": cos, "integrity_probes_fail_closed": probes,
            "median": {mode: {k: med(mode, k) for k in
                               ("tokens_per_s", "weights_mib_s", "wall_s", "peak_rss_bytes",
                                "pass_latency_p50_s", "pass_latency_p95_s", "compute_s")}
                       for mode in runs},
            "stream_io_wait_s_median": med("stream", "io_wait_s"),
            "stream_load_dequant_s_median": med("stream", "load_dequant_s"),
            "throughput_ratio_stream_over_baseline":
                med("stream", "tokens_per_s") / med("baseline", "tokens_per_s"),
            "leak_100_cycles": leak, "criteria": criteria,
            "verdict": "PASS" if all(criteria.values()) else "KILL",
            "gate_claim": None, "runs": runs,
            "note": "sintetico local CPU, page cache quente (warmup), 1 thread BLAS; "
                    "baseline = pesos quantizados residentes, dequant+compute seriais; "
                    "streaming sobrepoe load+SHA256+dequant (produtor) com compute"}
        with open(os.path.join(HERE, "resultado_execution.json"), "w") as f:
            json.dump(result, f, indent=1)
        ms, mb = result["median"]["stream"], result["median"]["baseline"]
        resumo = f"""# Execution Core multicamada quantizado + streaming — {result['verdict']} local

Sem gate aprovado. {ec.LAYERS} camadas MLP residuais (LN→W1→GELU→W2), hidden {ec.HIDDEN},
seq {ec.SEQ}, INT8 grupo {ec.GROUP}, payload {manifest['payload_bytes']/2**20:.2f} MiB em
{len(manifest['blocks'])} blocos; double buffering (produtor: preadv+SHA256+dequant;
consumidor: compute), orçamento residente {ec.RESIDENT_BUDGET/2**20:.2f} MiB, RSS {ec.RSS_BUDGET>>20} MiB,
3 reps/modo ordem alternada, 20 passes/run, 1 thread BLAS, page cache quente.

| métrica (mediana) | streaming | baseline residente |
|---|---|---|
| throughput | {ms['tokens_per_s']:.1f} tok/s | {mb['tokens_per_s']:.1f} tok/s (razão ×{result['throughput_ratio_stream_over_baseline']:.3f}) |
| latência pass p50/p95 | {ms['pass_latency_p50_s']*1000:.1f}/{ms['pass_latency_p95_s']*1000:.1f} ms | {mb['pass_latency_p50_s']*1000:.1f}/{mb['pass_latency_p95_s']*1000:.1f} ms |
| RSS pico | {ms['peak_rss_bytes']/2**20:.1f} MiB | {mb['peak_rss_bytes']/2**20:.1f} MiB |
| espera I/O consumidor / load+dequant produtor | {result['stream_io_wait_s_median']:.3f} s / {result['stream_load_dequant_s_median']:.3f} s | — |

Erro vs referência FP32 não-streaming: RMS rel. {rms_rel*100:.3f}% (≤1%), máx abs
{result['max_abs_err']:.5f}, cosseno {cos:.6f}. Determinismo: hash idêntico nas 3 reps e
igual ao baseline: {criteria['determinism_hash_3_reps'] and criteria['stream_equals_baseline_hash']}.
Fail-closed (corrupção/truncamento/reordenação): {probes}. Vazamento 100 ciclos:
crescimento {leak['growth_bytes']/1024:.0f} KiB, slope {leak['slope_bytes_per_cycle']:.0f} B/ciclo.
Critérios: {json.dumps(criteria)}
Detalhe: `resultado_execution.json`. Rodar: `python3 benchmark_execution.py`.
"""
        with open(os.path.join(HERE, "resumo_execution.md"), "w") as f:
            f.write(resumo)
        print(resumo)
    finally:
        shutil.rmtree(directory, ignore_errors=True)

if __name__ == "__main__":
    main()
