"""Escala INT8 por camada isolada (uma variavel), calibracao sintetica.

Unica mudanca vs curva de estabilidade: multiplicador alpha por camada
sobre as escalas absmax/127 de linha/grupo16, aplicado antes do
arredondamento (clip +-127). Resto constante: heads4, mlp=2*hidden,
block_rows32, group16, seed23 (pesos+input de teste), seq16, batch1,
3 reps+warmup, referencia FP32, RMS rel., determinismo bitwise,
NaN/Inf, residente<payload, manifesto reproduzivel (2 escritas,
hash payload+manifesto identicos).

Calibracao: alpha de cada camada escolhido isoladamente (entrada =
estado FP32 entrando na camada, saida FP32 da camada) minimizando MSE
em 8 inputs sinteticos seq16 de seeds distintas do teste
(primaria 7001-7008; cruzada 8001-8008 p/ dependencia de calibracao).
Grid fixo em torno de 1 (alpha<=0.99 ja degrada forte por clip do
absmax do grupo; ver resultado). Teste sempre no input seed23.

Configs: 4x128 (aprovada na curva), 8x128, 4x256, 8x256 (1,2219%).
PASS: RMS<=1% todas incl. 8x256 nas DUAS calibracoes, sem regredir
4x128 vs baseline alpha=1, determinismo, residente<payload, NaN/Inf 0,
manifesto reproduzivel. KILL: qualquer RMS>1% ou ganho so numa
calibracao. Local/sintetico, sem gate/claim.
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import attention_core as ac

SEQ, REPS, TIMEOUT_S = 16, 3, 120
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = [(4, 128), (8, 128), (4, 256), (8, 256)]
GRID = [0.99, 0.995, 0.997, 0.999, 0.9995, 1.0, 1.0005, 1.001,
        1.003, 1.005, 1.01, 1.02]
CAL_A, CAL_B = list(range(7001, 7009)), list(range(8001, 8009))

def _quant_layer(L, alpha, group=16):
    D = dict(L)
    for t in ("qkv", "attn_out", "mlp_in", "mlp_out"):
        W = L[t]; rows, cols = W.shape
        g = W.reshape(rows, cols // group, group)
        s = (np.abs(g).max(axis=2) / 127.0).astype(np.float32)
        s = (s * np.float32(alpha)).astype(np.float32)
        s[s == 0] = 1.0
        codes = np.clip(np.rint(g / s[:, :, None]), -127, 127)
        D[t] = (codes * s[:, :, None]).reshape(rows, cols).astype(np.float32)
    return D

def calibrate(fp, hidden, cal_seeds):
    states = [[ac.gen_input(SEQ, hidden, s) for s in cal_seeds]]
    for L in fp:
        states.append([ac.fp_reference([L], x, 4) for x in states[-1]])
    alphas = []
    for li, L in enumerate(fp):
        best = None
        for a in GRID:
            QL = _quant_layer(L, a)
            mse = float(np.mean([np.mean(
                (ac.fp_reference([QL], x, 4) - y) ** 2)
                for x, y in zip(states[li], states[li + 1])]))
            if best is None or mse < best[1]:
                best = (a, mse)
        alphas.append(best[0])
    return alphas

def _stream_rms(directory, x0, ref, reps):
    ex = ac.StreamingExecutor(directory)
    ex.run(x0)  # warmup
    runs = []
    for _ in range(reps):
        t0 = time.perf_counter(); y = ex.run(x0)
        runs.append({
            "latency_s": round(time.perf_counter() - t0, 5),
            "rms_rel": float(np.sqrt(np.mean((y - ref) ** 2)) /
                             np.sqrt(np.mean(ref ** 2))),
            "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
            "hash": hashlib.sha256(y.tobytes()).hexdigest()})
    peak = ex.peak_slots; ex.close()
    return runs, peak

def _file_hashes(directory):
    return {n: hashlib.sha256(
        open(os.path.join(directory, n), "rb").read()).hexdigest()
        for n in ("payload.bin", "manifest.json")}

def run_one(layers, hidden):
    base_kw = dict(layers=layers, hidden=hidden, heads=4, mlp=2 * hidden,
                   block_rows=32, group=16, seed=23)
    fp = ac.gen_fp(layers, hidden, 2 * hidden, 23)
    x0 = ac.gen_input(SEQ, hidden, 23)
    ref = ac.fp_reference(fp, x0, 4)
    alphas_a = calibrate(fp, hidden, CAL_A)
    alphas_b = calibrate(fp, hidden, CAL_B)
    dirs = [tempfile.mkdtemp(prefix="attn_escala_") for _ in range(4)]
    try:
        # baseline alpha=1 (sem layer_alphas), 1 rep
        m0 = ac.write_dataset(dirs[0], **base_kw)
        base_runs, _ = _stream_rms(dirs[0], x0, ref, 1)
        # calibracao primaria escrita 2x: manifesto reproduzivel
        m = ac.write_dataset(dirs[1], **base_kw, layer_alphas=alphas_a)
        ac.write_dataset(dirs[2], **base_kw, layer_alphas=alphas_a)
        repro = _file_hashes(dirs[1]) == _file_hashes(dirs[2])
        runs, peak = _stream_rms(dirs[1], x0, ref, REPS)
        # calibracao cruzada, 1 rep
        ac.write_dataset(dirs[3], **base_kw, layer_alphas=alphas_b)
        runs_b, _ = _stream_rms(dirs[3], x0, ref, 1)
        resident = ac.resident_budget(m["config"], seq=SEQ)
        checks = {
            "rms_rel<=0.01_primaria": all(r["rms_rel"] <= 0.01 for r in runs),
            "rms_rel<=0.01_cruzada": runs_b[0]["rms_rel"] <= 0.01,
            "zero_nan_inf": all(r["nan"] == r["inf"] == 0
                                for r in runs + runs_b),
            "determinismo_3x_bitwise": len({r["hash"] for r in runs}) == 1,
            "residente<payload_int8": resident < m["payload_bytes"],
            "peak_slots==2": peak == 2,
            "manifesto_reproduzivel": repro,
        }
        return {"layers": layers, "hidden": hidden, "mlp": 2 * hidden,
                "heads": 4, "seq": SEQ, "reps": REPS,
                "blocks": len(m["blocks"]),
                "payload_int8_bytes": m["payload_bytes"],
                "resident_budget_bytes": resident, "peak_slots": peak,
                "alphas_primaria": alphas_a, "alphas_cruzada": alphas_b,
                "rms_rel_baseline_alpha1": base_runs[0]["rms_rel"],
                "rms_rel": runs[0]["rms_rel"],
                "rms_rel_cruzada": runs_b[0]["rms_rel"],
                "nan": runs[0]["nan"], "inf": runs[0]["inf"],
                "hashes_unicos": len({r["hash"] for r in runs}),
                "latency_median_s": sorted(r["latency_s"] for r in runs)[1],
                "checks": checks,
                "verdict": "PASS" if all(checks.values()) else "KILL"}
    finally:
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)

def main():
    if len(sys.argv) == 3:
        print(json.dumps(run_one(int(sys.argv[1]), int(sys.argv[2]))))
        return
    rows = []
    for layers, hidden in CONFIGS:
        try:
            p = subprocess.run([sys.executable, os.path.abspath(__file__),
                                str(layers), str(hidden)],
                               capture_output=True, text=True,
                               timeout=TIMEOUT_S, cwd=HERE)
            if p.returncode != 0:
                rows.append({"layers": layers, "hidden": hidden,
                             "verdict": "SEM_VEREDITO",
                             "erro": p.stderr.strip()[-300:]})
            else:
                rows.append(json.loads(p.stdout.strip().splitlines()[-1]))
        except subprocess.TimeoutExpired:
            rows.append({"layers": layers, "hidden": hidden,
                         "verdict": "SEM_VEREDITO",
                         "erro": f"timeout {TIMEOUT_S}s"})
    ok = [r for r in rows if r["verdict"] != "SEM_VEREDITO"]
    # sem regredir aprovada: 4x128 primaria <= baseline alpha=1
    aprov = next((r for r in ok if (r["layers"], r["hidden"]) == (4, 128)),
                 None)
    sem_regressao = bool(aprov and aprov["rms_rel"] <=
                         aprov["rms_rel_baseline_alpha1"])
    kill = any(r["verdict"] == "KILL" for r in rows) or not sem_regressao
    sem = any(r["verdict"] == "SEM_VEREDITO" for r in rows)
    verdict = "KILL" if kill else ("SEM_VEREDITO" if sem else "PASS")
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "variavel_unica": "alpha por camada sobre escalas absmax/127 "
                             "linha/grupo16, antes do arredondamento",
           "protocolo": "heads4, mlp=2*hidden, block_rows32, group16, "
                        "seed23, seq16, batch1, 3 reps+warmup, "
                        "timeout 120s/config",
           "calibracao": {"grid_alpha": GRID, "primaria_seeds": CAL_A,
                          "cruzada_seeds": CAL_B,
                          "metodo": "por camada isolada, MSE saida da "
                                    "camada vs FP32, inputs sinteticos "
                                    "distintos do teste seed23"},
           "criterio": "PASS RMS<=1% todas incl 8x256 nas duas "
                       "calibracoes + sem regredir 4x128 vs alpha=1 + "
                       "determinismo + residente<payload + NaN/Inf 0 + "
                       "manifesto reproduzivel; KILL qualquer >1% ou "
                       "ganho so numa calibracao",
           "sem_regressao_4x128": sem_regressao,
           "configs": rows}
    with open(os.path.join(HERE, "resultado_escala_camada.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["", "## Escala INT8 por camada isolada (calibracao sintetica)",
             "", f"Veredito local/sintetico (sem gate): **{verdict}**", "",
             "Uma variavel: alpha por camada sobre escalas absmax/127 "
             "linha/grupo16 (grid 0,99-1,02), calibrado por camada "
             "isolada (MSE vs FP32) em 8 inputs sinteticos seeds "
             "7001-7008; cruzada seeds 8001-8008; teste seed23, resto "
             "constante (heads4, mlp=2*hidden, block_rows32, group16, "
             "seq16, 3 reps+warmup). PASS: RMS<=1% todas incl. 8x256 "
             "nas duas calibracoes, sem regredir 4x128, determinismo, "
             "residente<payload, NaN/Inf 0, manifesto reproduzivel. "
             "KILL: qualquer >1% ou ganho so numa calibracao.", "",
             "| config | baseline alpha=1 | primaria | cruzada | alphas primaria | det. 3x | NaN/Inf | residente B | payload B | veredito |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["verdict"] == "SEM_VEREDITO":
            lines.append(f"| {r['layers']}x{r['hidden']} | - | - | - | - | "
                         f"- | - | - | - | SEM_VEREDITO ({r.get('erro','')}) |")
        else:
            lines.append(
                f"| {r['layers']}x{r['hidden']} | "
                f"{r['rms_rel_baseline_alpha1']:.4%} | {r['rms_rel']:.4%} | "
                f"{r['rms_rel_cruzada']:.4%} | {r['alphas_primaria']} | "
                f"{'sim' if r['hashes_unicos'] == 1 else 'NAO'} | "
                f"{r['nan']}/{r['inf']} | {r['resident_budget_bytes']} | "
                f"{r['payload_int8_bytes']} | {r['verdict']} |")
    lines.append("")
    with open(os.path.join(HERE, "resumo_attention.md"), "a") as f:
        f.write("\n".join(lines))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
