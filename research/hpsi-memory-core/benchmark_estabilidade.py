"""Curva de estabilidade INT8: camadas 3/4/6/8 x hidden 128/256, seq16.

Protocolo identico ao benchmark menor (benchmark_attention.py):
heads4, mlp=2*hidden, block_rows32, group16, seed23, batch1, 3 reps+warmup,
referencia FP32, RMS rel., determinismo bitwise, NaN/Inf, residente<payload.
Cada config roda em subprocesso com timeout curto; timeout = sem veredito
daquela config (registrado, nao trava a matriz).
PASS: RMS<=1% em todas, determinismo 3 reps, residente<payload, NaN/Inf 0.
KILL: qualquer config >1% ou nao determinismo. Sem gate/claim.
"""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import attention_core as ac

SEQ, REPS, TIMEOUT_S = 16, 3, 20
HERE = os.path.dirname(os.path.abspath(__file__))
LAYERS, HIDDENS = (3, 4, 6, 8), (128, 256)

def run_one(layers, hidden):
    cfg_kw = dict(layers=layers, hidden=hidden, heads=4, mlp=2 * hidden,
                  block_rows=32, group=16, seed=23)
    d = tempfile.mkdtemp(prefix="attn_stab_")
    try:
        m = ac.write_dataset(d, **cfg_kw)
        cfg = m["config"]
        resident = ac.resident_budget(cfg, seq=SEQ)
        x0 = ac.gen_input(SEQ, hidden, 23)
        ref = ac.fp_reference(ac.gen_fp(layers, hidden, 2 * hidden, 23), x0, 4)
        ex = ac.StreamingExecutor(d)
        ex.run(x0)  # warmup
        runs = []
        for _ in range(REPS):
            t0 = time.perf_counter(); y = ex.run(x0)
            runs.append({
                "latency_s": round(time.perf_counter() - t0, 5),
                "rms_rel": float(np.sqrt(np.mean((y - ref) ** 2)) /
                                 np.sqrt(np.mean(ref ** 2))),
                "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
                "hash": hashlib.sha256(y.tobytes()).hexdigest()})
        peak_slots = ex.peak_slots; ex.close()
        checks = {
            "rms_rel<=0.01": all(r["rms_rel"] <= 0.01 for r in runs),
            "zero_nan_inf": all(r["nan"] == r["inf"] == 0 for r in runs),
            "determinismo_3x_bitwise": len({r["hash"] for r in runs}) == 1,
            "residente<payload_int8": resident < m["payload_bytes"],
            "peak_slots==2": peak_slots == 2,
        }
        return {"layers": layers, "hidden": hidden, "mlp": 2 * hidden,
                "heads": 4, "seq": SEQ, "reps": REPS, "blocks": len(m["blocks"]),
                "payload_int8_bytes": m["payload_bytes"],
                "resident_budget_bytes": resident, "peak_slots": peak_slots,
                "rms_rel": runs[0]["rms_rel"],
                "nan": runs[0]["nan"], "inf": runs[0]["inf"],
                "hashes_unicos": len({r["hash"] for r in runs}),
                "latency_median_s": sorted(r["latency_s"] for r in runs)[1],
                "checks": checks,
                "verdict": "PASS" if all(checks.values()) else "KILL"}
    finally:
        shutil.rmtree(d, ignore_errors=True)

def main():
    if len(sys.argv) == 3:  # filho: uma config, JSON no stdout
        print(json.dumps(run_one(int(sys.argv[1]), int(sys.argv[2]))))
        return
    rows = []
    for layers in LAYERS:
        for hidden in HIDDENS:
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
    kill = any(r["verdict"] == "KILL" for r in rows)
    sem = any(r["verdict"] == "SEM_VEREDITO" for r in rows)
    verdict = "KILL" if kill else ("SEM_VEREDITO" if sem else "PASS")
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "protocolo": "identico ao benchmark menor: heads4, mlp=2*hidden, "
                        "block_rows32, group16, seed23, seq16, batch1, "
                        "3 reps+warmup, timeout 20s/config",
           "criterio": "PASS RMS<=1% todas + determinismo 3 reps + "
                       "residente<payload + NaN/Inf 0; KILL qualquer >1% "
                       "ou nao determinismo",
           "configs": rows}
    with open(os.path.join(HERE, "resultado_estabilidade.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["", "## Curva de estabilidade INT8 (camadas x hidden, seq16)", "",
             f"Veredito local/sintetico (sem gate): **{verdict}**", "",
             "Protocolo identico ao benchmark menor: heads 4, mlp=2*hidden, "
             "block_rows 32, group 16, seed 23, batch 1, 3 reps + warmup; "
             "timeout 20 s/config (timeout = sem veredito da config). "
             "PASS: RMS<=1% em todas, determinismo 3 reps, "
             "residente<payload, NaN/Inf 0. KILL: qualquer >1% ou "
             "nao determinismo.", "",
             "| camadas | hidden | RMS rel. | det. 3x | NaN/Inf | residente B | payload B | lat. med. s | veredito |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["verdict"] == "SEM_VEREDITO":
            lines.append(f"| {r['layers']} | {r['hidden']} | - | - | - | - | - | - | SEM_VEREDITO ({r.get('erro','')}) |")
        else:
            lines.append(
                f"| {r['layers']} | {r['hidden']} | {r['rms_rel']:.4%} | "
                f"{'sim' if r['hashes_unicos']==1 else 'NAO'} | "
                f"{r['nan']}/{r['inf']} | {r['resident_budget_bytes']} | "
                f"{r['payload_int8_bytes']} | {r['latency_median_s']} | "
                f"{r['verdict']} |")
    lines.append("")
    with open(os.path.join(HERE, "resumo_attention.md"), "a") as f:
        f.write("\n".join(lines))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
