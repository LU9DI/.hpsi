"""Escala compartilhada por bloco + min implicito (pre-registro GPT 06:35).

DESENHO EXATO (fixado antes de rodar; sem ajuste apos resultado):
- Bloco = bloco streaming existente (block_rows=32 x cols do tensor).
- 1 unidade-base FP32 compartilhada por bloco (4 B/bloco):
  u = (max_bloco - min_bloco) / (255*254).
- Por grupo linha/g16, 2 B de metadado: k uint8 e zp uint8, com
  escala efetiva s = k*u, k = clip(ceil((max_g-min_g)/(255*u)),1,255),
  zp = clip(floor(-min_g/s), 0, 255).
- Min NAO e guardado: deriva implicitamente min_implicito = -zp*s.
  Codigos uint8 0..255: codigo = clip(rint(W/s)+zp, 0, 255);
  dequant W = (codigo - zp) * s.
- Layout/bloco: codigos rows*cols B + k rows*ng B + zp rows*ng B
  + u 4 B. Metadado/bloco = 2*rows*ng+4 B < baseline 4*rows*ng B
  (escala FP32/grupo16 simetrico absmax/127).
- Variavel unica: formato de metadado/quantizacao acima. Resto
  congelado: g16, heads4, mlp=2*hidden, block_rows32, seed23,
  seq16, batch1, 3 reps+warmup, referencia FP32, sem residuo,
  sem escala de camada, sem varredura.
PASS: RMS<=1% simultaneo em 8x128, 4x256, 8x256 + payload
<=baseline+2% nas 3 + metadado < baseline nas 3 + determinismo
3x + NaN/Inf 0 + manifesto reproduzivel + baseline simetrico g16
reproduzido (RMS igual ao resultado_assimetrico_g32.json, tol 1e-9).
KILL: qualquer violacao. Sem gate/claim.
"""
import hashlib, json, os, shutil, tempfile, time
import numpy as np
import attention_core as ac

SEQ, REPS = 16, 3
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = ((8, 128), (4, 256), (8, 256))
BASELINE_RMS = {(8, 128): 0.011159435845911503,
                (4, 256): 0.010742325335741043,
                (8, 256): 0.012218806892633438}

def run_variant(layers, hidden, kw, ref, x0, reproducible=False):
    base = dict(layers=layers, hidden=hidden, heads=4, mlp=2 * hidden,
                block_rows=32, seed=23)
    d = tempfile.mkdtemp(prefix="attn_shared_")
    try:
        m = ac.write_dataset(d, **base, **kw)
        repro = None
        if reproducible:
            d2 = tempfile.mkdtemp(prefix="attn_shared_repro_")
            try:
                ac.write_dataset(d2, **base, **kw)
                h = lambda dd, n: hashlib.sha256(
                    open(os.path.join(dd, n), "rb").read()).hexdigest()
                repro = all(h(d, n) == h(d2, n)
                            for n in ("payload.bin", "manifest.json"))
            finally:
                shutil.rmtree(d2, ignore_errors=True)
        ex = ac.StreamingExecutor(d)
        ex.run(x0)  # warmup
        runs = []
        for _ in range(REPS):
            t0 = time.perf_counter(); y = ex.run(x0)
            runs.append({
                "latency_s": round(time.perf_counter() - t0, 5),
                "rms_rel": float(np.sqrt(np.mean((y - ref) ** 2)) /
                                 np.sqrt(np.mean(ref ** 2))),
                "max_abs_err": float(np.abs(y - ref).max()),
                "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
                "hash": hashlib.sha256(y.tobytes()).hexdigest()})
        peak_slots = ex.peak_slots; ex.close()
        weights = sum(b["rows"] * b["cols"] for b in m["blocks"])
        return {"group": kw["group"],
                "shared_zp": bool(kw.get("shared_zp")),
                "payload_bytes": m["payload_bytes"],
                "codigos_bytes": weights,
                "metadado_bytes": m["payload_bytes"] - weights,
                "resident_budget_bytes": ac.resident_budget(m["config"], seq=SEQ),
                "peak_slots": peak_slots,
                "rms_rel": runs[0]["rms_rel"],
                "max_abs_err": runs[0]["max_abs_err"],
                "nan": runs[0]["nan"], "inf": runs[0]["inf"],
                "hashes_unicos": len({r["hash"] for r in runs}),
                "latency_median_s": sorted(r["latency_s"] for r in runs)[1],
                "manifesto_reproduzivel": repro}
    finally:
        shutil.rmtree(d, ignore_errors=True)

def main():
    rows = []
    for layers, hidden in CONFIGS:
        x0 = ac.gen_input(SEQ, hidden, 23)
        ref = ac.fp_reference(ac.gen_fp(layers, hidden, 2 * hidden, 23), x0, 4)
        base = run_variant(layers, hidden, dict(group=16), ref, x0)
        var = run_variant(layers, hidden, dict(group=16, shared_zp=1),
                          ref, x0, reproducible=True)
        checks = {
            "rms_rel<=0.01": var["rms_rel"] <= 0.01,
            "payload<=baseline+2%":
                var["payload_bytes"] <= base["payload_bytes"] * 1.02,
            "metadado<baseline":
                var["metadado_bytes"] < base["metadado_bytes"],
            "determinismo_3x_bitwise": var["hashes_unicos"] == 1,
            "zero_nan_inf": var["nan"] == var["inf"] == 0,
            "residente<payload":
                var["resident_budget_bytes"] < var["payload_bytes"],
            "manifesto_reproduzivel": var["manifesto_reproduzivel"] is True,
            "baseline_g16_reproduzido":
                abs(base["rms_rel"] - BASELINE_RMS[(layers, hidden)]) <= 1e-9,
            "peak_slots==2": var["peak_slots"] == 2,
        }
        rows.append({"layers": layers, "hidden": hidden, "mlp": 2 * hidden,
                     "heads": 4, "seq": SEQ, "reps": REPS,
                     "variantes": {"baseline_simetrico_g16": base,
                                   "escala_compartilhada_min_implicito": var},
                     "payload_vs_baseline_pct": round(
                         100.0 * (var["payload_bytes"] / base["payload_bytes"] - 1), 4),
                     "metadado_vs_baseline_pct": round(
                         100.0 * (var["metadado_bytes"] / base["metadado_bytes"] - 1), 4),
                     "checks": checks,
                     "verdict": "PASS" if all(checks.values()) else "KILL"})
    verdict = "PASS" if all(r["verdict"] == "PASS" for r in rows) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "pre_registro": "u FP32/bloco=(max_bloco-min_bloco)/(255*254) "
                           "(4 B/bloco); por grupo g16 2 B: k uint8 "
                           "(s=k*u, k=clip(ceil((max_g-min_g)/(255*u)),1,255)) "
                           "+ zp uint8 (clip(floor(-min_g/s),0,255)); min nao "
                           "guardado, min_implicito=-zp*s; codigo uint8 "
                           "clip(rint(W/s)+zp,0,255); dequant (codigo-zp)*s; "
                           "layout codigos+k+zp+u; metadado/bloco "
                           "2*rows*ng+4 B < baseline 4*rows*ng B",
           "baseline": "simetrico absmax/127 group16, escala FP32 4 B/grupo, "
                       "reproduzido vs resultado_assimetrico_g32.json (tol 1e-9)",
           "protocolo": "heads4, mlp=2*hidden, block_rows32, seed23, seq16, "
                        "batch1, 3 reps+warmup, referencia FP32, variavel "
                        "unica, resto congelado, sem varredura",
           "criterio": "PASS RMS<=1% simultaneo 8x128+4x256+8x256 + payload "
                       "<=baseline+2% + metadado<baseline + determinismo 3x "
                       "+ NaN/Inf 0 + manifesto reproduzivel + baseline "
                       "reproduzido; KILL qualquer violacao",
           "configs": rows}
    with open(os.path.join(HERE, "resultado_escala_compartilhada.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["", "## Escala compartilhada por bloco + min implicito (pre-registrado)", "",
             f"Veredito local/sintetico (sem gate): **{verdict}**", "",
             "Pre-registro (antes de rodar): u FP32/bloco = "
             "(max_bloco-min_bloco)/(255*254) (4 B/bloco); por grupo g16 "
             "2 B: k uint8 (s=k*u, k=clip(ceil((max_g-min_g)/(255*u)),1,255)) "
             "+ zp uint8 (clip(floor(-min_g/s),0,255)); min nao guardado, "
             "min_implicito=-zp*s; codigo uint8 clip(rint(W/s)+zp,0,255); "
             "dequant (codigo-zp)*s; layout codigos+k+zp+u; metadado/bloco "
             "2*rows*ng+4 B. Variavel unica, resto congelado (heads4, "
             "mlp=2*hidden, block_rows32, seed23, seq16, 3 reps+warmup). "
             "PASS: RMS<=1% nas 3 configs, payload<=baseline+2%, "
             "metadado<baseline, determinismo 3x, NaN/Inf 0, baseline "
             "simetrico g16 reproduzido.", "",
             "| config | RMS baseline g16 | RMS compartilhada | payload base->var B (%) | metadado base->var B (%) | residente var B | det. 3x | NaN/Inf | veredito |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r["variantes"]["baseline_simetrico_g16"]
        v = r["variantes"]["escala_compartilhada_min_implicito"]
        lines.append(
            f"| {r['layers']}x{r['hidden']} | {b['rms_rel']:.4%} | "
            f"{v['rms_rel']:.4%} | {b['payload_bytes']}->{v['payload_bytes']} "
            f"({r['payload_vs_baseline_pct']:+.2f}%) | "
            f"{b['metadado_bytes']}->{v['metadado_bytes']} "
            f"({r['metadado_vs_baseline_pct']:+.2f}%) | "
            f"{v['resident_budget_bytes']} | "
            f"{'sim' if v['hashes_unicos'] == 1 else 'NAO'} | "
            f"{v['nan']}/{v['inf']} | {r['verdict']} |")
    lines.append("")
    with open(os.path.join(HERE, "resumo_attention.md"), "a") as f:
        f.write("\n".join(lines))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
