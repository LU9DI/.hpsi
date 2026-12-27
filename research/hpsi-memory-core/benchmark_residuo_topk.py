"""Residuo FP16 top-k (uma variavel) sobre INT8 linha/grupo16.

Unica mudanca vs baseline INT8 (curva KILL >4x128; escala por camada
KILL): k=1 pre-fixado por grupo (sem varredura de k) — indice uint8 +
residuo FP16 (W - dequant) do maior erro absoluto de cada grupo,
streamado no bloco (3 B/grupo) e somado ao dequant. Mesmos tensores,
entradas, codigos e escalas do baseline (verificado byte a byte por
bloco). Resto constante: heads4, mlp=2*hidden, block_rows32, group16,
seed23, seq16, batch1, 3 reps+warmup, referencia FP32.

Configs antes KILL: 8x128 e 4x256 (gate), 8x256 reportada.
PASS: RMS rel. <=1% em 8x128 E 4x256, erro maximo de saida vs FP32
nao piora vs baseline nas 3 configs, determinismo 3x bitwise,
NaN/Inf 0, residente declarado (2 slots com residuo + ativacoes +
small + arange) < payload com residuo e < pesos FP32, manifesto
reproduzivel, codigos/escalas identicos ao baseline.
KILL: qualquer check acima falhar (8x256 RMS e so reportado, nao gate,
conforme instrucao; declarado aqui para nao baixar gate as escondidas).
Local/sintetico, sem gate/claim.
"""
import hashlib, json, os, shutil, tempfile, time
import numpy as np
import attention_core as ac

SEQ, REPS = 16, 3
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = [(8, 128), (4, 256), (8, 256)]
GATE_CONFIGS = {(8, 128), (4, 256)}

def _stream(directory, x0, ref, reps=REPS):
    ex = ac.StreamingExecutor(directory)
    ex.run(x0)  # warmup
    runs = []
    for _ in range(reps):
        t0 = time.perf_counter(); y = ex.run(x0)
        runs.append({
            "latency_s": round(time.perf_counter() - t0, 5),
            "rms_rel": float(np.sqrt(np.mean((y - ref) ** 2)) /
                             np.sqrt(np.mean(ref ** 2))),
            "max_abs_err": float(np.abs(y - ref).max()),
            "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
            "hash": hashlib.sha256(y.tobytes()).hexdigest()})
    peak = ex.peak_slots; ex.close()
    return runs, peak

def _codes_scales_identical(dir_base, m_base, dir_res, m_res):
    """Codigos+escalas de cada bloco identicos entre baseline e residuo."""
    pb = open(os.path.join(dir_base, "payload.bin"), "rb").read()
    pr = open(os.path.join(dir_res, "payload.bin"), "rb").read()
    group = m_base["config"]["group"]
    for bb, br in zip(m_base["blocks"], m_res["blocks"]):
        n = bb["rows"] * bb["cols"] + bb["rows"] * (bb["cols"] // group) * 4
        if pb[bb["offset"]:bb["offset"] + n] != pr[br["offset"]:br["offset"] + n]:
            return False
    return True

def _file_hashes(directory):
    return {n: hashlib.sha256(
        open(os.path.join(directory, n), "rb").read()).hexdigest()
        for n in ("payload.bin", "manifest.json")}

def run_one(layers, hidden):
    kw = dict(layers=layers, hidden=hidden, heads=4, mlp=2 * hidden,
              block_rows=32, group=16, seed=23)
    fp = ac.gen_fp(layers, hidden, 2 * hidden, 23)
    x0 = ac.gen_input(SEQ, hidden, 23)
    ref = ac.fp_reference(fp, x0, 4)
    dirs = [tempfile.mkdtemp(prefix="attn_resid_") for _ in range(3)]
    try:
        m_base = ac.write_dataset(dirs[0], **kw)
        base_runs, base_peak = _stream(dirs[0], x0, ref)
        m_res = ac.write_dataset(dirs[1], **kw, residual_topk=1)
        ac.write_dataset(dirs[2], **kw, residual_topk=1)
        repro = _file_hashes(dirs[1]) == _file_hashes(dirs[2])
        res_runs, res_peak = _stream(dirs[1], x0, ref)
        same = _codes_scales_identical(dirs[0], m_base, dirs[1], m_res)
        resident_base = ac.resident_budget(m_base["config"], seq=SEQ)
        resident_res = ac.resident_budget(m_res["config"], seq=SEQ)
        fp32_bytes = ac.fp32_weight_bytes(m_res["config"])
        extra_payload = m_res["payload_bytes"] - m_base["payload_bytes"]
        checks = {
            "erro_max_nao_piora": res_runs[0]["max_abs_err"]
                                  <= base_runs[0]["max_abs_err"],
            "determinismo_3x_bitwise": len({r["hash"] for r in res_runs}) == 1
                                       and len({r["hash"] for r in base_runs}) == 1,
            "zero_nan_inf": all(r["nan"] == r["inf"] == 0
                                for r in base_runs + res_runs),
            "residente_residuo<payload_residuo":
                resident_res < m_res["payload_bytes"],
            "residente_residuo<pesos_fp32": resident_res < fp32_bytes,
            "peak_slots==2": base_peak == res_peak == 2,
            "manifesto_reproduzivel": repro,
            "codigos_escalas_identicos_baseline": same,
        }
        if (layers, hidden) in GATE_CONFIGS:
            checks["rms_rel<=0.01_gate"] = res_runs[0]["rms_rel"] <= 0.01
        return {"layers": layers, "hidden": hidden, "mlp": 2 * hidden,
                "heads": 4, "seq": SEQ, "reps": REPS, "k_por_grupo": 1,
                "gate_rms": (layers, hidden) in GATE_CONFIGS,
                "blocks": len(m_res["blocks"]),
                "payload_baseline_bytes": m_base["payload_bytes"],
                "payload_residuo_bytes": m_res["payload_bytes"],
                "payload_extra_bytes": extra_payload,
                "payload_extra_pct": round(100.0 * extra_payload /
                                           m_base["payload_bytes"], 2),
                "resident_baseline_bytes": resident_base,
                "resident_residuo_bytes": resident_res,
                "resident_extra_bytes": resident_res - resident_base,
                "pesos_fp32_bytes": fp32_bytes,
                "peak_slots": res_peak,
                "rms_rel_baseline": base_runs[0]["rms_rel"],
                "rms_rel_residuo": res_runs[0]["rms_rel"],
                "max_abs_err_baseline": base_runs[0]["max_abs_err"],
                "max_abs_err_residuo": res_runs[0]["max_abs_err"],
                "nan": res_runs[0]["nan"], "inf": res_runs[0]["inf"],
                "hashes_unicos_residuo": len({r["hash"] for r in res_runs}),
                "latency_median_baseline_s":
                    sorted(r["latency_s"] for r in base_runs)[1],
                "latency_median_residuo_s":
                    sorted(r["latency_s"] for r in res_runs)[1],
                "checks": checks,
                "verdict": "PASS" if all(checks.values()) else "KILL"}
    finally:
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)

def main():
    rows = [run_one(layers, hidden) for layers, hidden in CONFIGS]
    verdict = "PASS" if all(r["verdict"] == "PASS" for r in rows) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "variavel_unica": "residuo FP16 top-k, k=1 pre-fixado por grupo "
                             "linha/grupo16 (indice uint8 + FP16 = 3 B/grupo), "
                             "sem varredura de k; mesmos tensores/entradas/"
                             "codigos/escalas do baseline INT8",
           "protocolo": "heads4, mlp=2*hidden, block_rows32, group16, "
                        "seed23, seq16, batch1, 3 reps+warmup",
           "criterio": "PASS RMS<=1% em 8x128 e 4x256 (8x256 RMS so "
                       "reportado) + erro maximo de saida nao piora nas 3 "
                       "configs + determinismo 3x + NaN/Inf 0 + residente "
                       "declarado com residuo < payload com residuo e < "
                       "pesos FP32 + manifesto reproduzivel + codigos/"
                       "escalas identicos ao baseline; KILL qualquer check",
           "configs": rows}
    with open(os.path.join(HERE, "resultado_residuo_topk.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["", "## Residuo FP16 top-k (k=1/grupo, uma variavel)", "",
             f"Veredito local/sintetico (sem gate): **{verdict}**", "",
             "Uma variavel: indice uint8 + residuo FP16 do maior erro de "
             "cada grupo linha/grupo16 (k=1 pre-fixado, sem varredura; "
             "3 B/grupo streamados no bloco), mesmos tensores/entradas/"
             "codigos/escalas do baseline INT8 (verificado por bloco), "
             "resto constante (heads4, mlp=2*hidden, block_rows32, "
             "group16, seed23, seq16, 3 reps+warmup). PASS: RMS<=1% em "
             "8x128 e 4x256 (8x256 so reportado), erro maximo de saida "
             "nao piora, determinismo 3x, NaN/Inf 0, residente declarado "
             "com residuo < payload e < FP32, manifesto reproduzivel. "
             "KILL: qualquer check falhar.", "",
             "| config | RMS baseline | RMS residuo | erro max base | erro max residuo | payload extra | residente base->residuo B | det. 3x | NaN/Inf | veredito |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['layers']}x{r['hidden']}{' (gate)' if r['gate_rms'] else ' (reportado)'} | "
            f"{r['rms_rel_baseline']:.4%} | {r['rms_rel_residuo']:.4%} | "
            f"{r['max_abs_err_baseline']:.6f} | {r['max_abs_err_residuo']:.6f} | "
            f"+{r['payload_extra_bytes']} B ({r['payload_extra_pct']}%) | "
            f"{r['resident_baseline_bytes']}->{r['resident_residuo_bytes']} | "
            f"{'sim' if r['hashes_unicos_residuo'] == 1 else 'NAO'} | "
            f"{r['nan']}/{r['inf']} | {r['verdict']} |")
    lines.append("")
    with open(os.path.join(HERE, "resumo_attention.md"), "a") as f:
        f.write("\n".join(lines))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
