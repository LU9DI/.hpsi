"""Quantizacao assimetrica INT8 group32 (pacote pre-fixado) vs baseline.

Baseline confirmado no codigo: simetrico absmax/127, group16, escala
FP32 (4 B/grupo). Pacote: afim por linha/grupo32, escala FP32
(max-min)/255 + min FP32 (8 B/grupo) -> payload/residente byte-iguais
ao baseline. Isolamento diagnostico (sem varredura): afim group16,
mesma formula, payload maior. Sem residuo, sem escala de camada.

Protocolo identico ao anterior: heads4, mlp=2*hidden, block_rows32,
seed23, seq16, batch1, 3 reps+warmup, referencia FP32.
PASS (pacote g32): RMS<=1% simultaneo em 8x128, 4x256 e 8x256 +
determinismo 3x + NaN/Inf 0 + residente<payload nas 3 + residente
<=256KiB onde o baseline ja cabe (8x128) + payload g32 == baseline +
manifesto reproduzivel. KILL: qualquer violacao. Sem gate/claim.
"""
import hashlib, json, os, shutil, tempfile, time
import numpy as np
import attention_core as ac

SEQ, REPS = 16, 3
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIGS = ((8, 128), (4, 256), (8, 256))
VARIANTS = (("baseline_simetrico_g16", dict(group=16)),
            ("assimetrico_g32", dict(group=32, asymmetric=1)),
            ("assimetrico_g16_isolado", dict(group=16, asymmetric=1)))
BUDGET_256K = 256 * 1024

def run_variant(layers, hidden, kw, ref, x0, reproducible=False):
    base = dict(layers=layers, hidden=hidden, heads=4, mlp=2 * hidden,
                block_rows=32, seed=23)
    d = tempfile.mkdtemp(prefix="attn_asym_")
    try:
        m = ac.write_dataset(d, **base, **kw)
        repro = None
        if reproducible:
            d2 = tempfile.mkdtemp(prefix="attn_asym_repro_")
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
        return {"group": kw["group"],
                "asymmetric": bool(kw.get("asymmetric")),
                "payload_bytes": m["payload_bytes"],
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
        vs = {name: run_variant(layers, hidden, kw, ref, x0,
                                reproducible=(name == "assimetrico_g32"))
              for name, kw in VARIANTS}
        g32, base = vs["assimetrico_g32"], vs["baseline_simetrico_g16"]
        budget_aplicavel = base["resident_budget_bytes"] <= BUDGET_256K
        checks = {
            "rms_rel<=0.01": g32["rms_rel"] <= 0.01,
            "determinismo_3x_bitwise": g32["hashes_unicos"] == 1,
            "zero_nan_inf": g32["nan"] == g32["inf"] == 0,
            "residente<payload": g32["resident_budget_bytes"] < g32["payload_bytes"],
            "residente<=256KiB_quando_baseline_cabe":
                (g32["resident_budget_bytes"] <= BUDGET_256K)
                if budget_aplicavel else True,
            "payload_g32==payload_baseline":
                g32["payload_bytes"] == base["payload_bytes"],
            "manifesto_reproduzivel": g32["manifesto_reproduzivel"] is True,
            "peak_slots==2": g32["peak_slots"] == 2,
        }
        rows.append({"layers": layers, "hidden": hidden, "mlp": 2 * hidden,
                     "heads": 4, "seq": SEQ, "reps": REPS,
                     "orcamento_256KiB_aplicavel": budget_aplicavel,
                     "variantes": vs, "checks_g32": checks,
                     "verdict_g32": "PASS" if all(checks.values()) else "KILL"})
    verdict = "PASS" if all(r["verdict_g32"] == "PASS" for r in rows) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "baseline_confirmado": "simetrico absmax/127 group16, escala FP32 "
                                  "4 B/grupo (attention_core.py)",
           "pacote_pre_fixado": "assimetrico afim group32: escala FP32 "
                                "(max-min)/255 + min FP32 = 8 B/grupo, "
                                "payload/residente byte-iguais ao baseline; "
                                "sem residuo, sem escala de camada, sem varredura",
           "isolamento": "assimetrico group16 mesma formula (diagnostico, "
                         "payload maior, nao entra no veredito)",
           "protocolo": "heads4, mlp=2*hidden, block_rows32, seed23, seq16, "
                        "batch1, 3 reps+warmup, referencia FP32",
           "criterio": "PASS RMS<=1% simultaneo 8x128+4x256+8x256 (g32) + "
                       "determinismo 3x + NaN/Inf 0 + residente<payload + "
                       "residente<=256KiB onde baseline cabe + payload "
                       "g32==baseline + manifesto reproduzivel; KILL qualquer violacao",
           "configs": rows}
    with open(os.path.join(HERE, "resultado_assimetrico_g32.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["", "## Assimetrico INT8 group32 (pacote pre-fixado, byte-igual)", "",
             f"Veredito local/sintetico (sem gate): **{verdict}**", "",
             "Baseline confirmado: simetrico absmax/127 group16, escala FP32 "
             "4 B/grupo. Pacote: afim group32, escala FP32 (max-min)/255 + "
             "min FP32 = 8 B/grupo (payload/residente byte-iguais ao "
             "baseline); isolamento diagnostico afim group16 (payload "
             "maior, fora do veredito). Sem residuo, sem escala de camada, "
             "sem varredura. Protocolo: heads4, mlp=2*hidden, block_rows32, "
             "seed23, seq16, 3 reps+warmup. PASS: RMS<=1% simultaneo nas 3 "
             "configs (g32), determinismo 3x, NaN/Inf 0, residente<payload, "
             "residente<=256KiB onde baseline cabe (8x128).", "",
             "| config | RMS baseline g16 sim | RMS g32 assim | RMS g16 assim (isolado) | payload base/g32/g16 B | residente g32 B | det. 3x | NaN/Inf | veredito g32 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v = r["variantes"]
        b, g, i = (v["baseline_simetrico_g16"], v["assimetrico_g32"],
                   v["assimetrico_g16_isolado"])
        lines.append(
            f"| {r['layers']}x{r['hidden']} | {b['rms_rel']:.4%} | "
            f"{g['rms_rel']:.4%} | {i['rms_rel']:.4%} | "
            f"{b['payload_bytes']}/{g['payload_bytes']}/{i['payload_bytes']} | "
            f"{g['resident_budget_bytes']} | "
            f"{'sim' if g['hashes_unicos'] == 1 else 'NAO'} | "
            f"{g['nan']}/{g['inf']} | {r['verdict_g32']} |")
    lines.append("")
    with open(os.path.join(HERE, "resumo_attention.md"), "a") as f:
        f.write("\n".join(lines))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
