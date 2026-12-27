"""Arredondamento estocastico com feedback de erro (pre-registro GPT 06:55).

DESENHO EXATO (fixado antes de rodar; sem ajuste apos resultado):
- Unica variavel: feedback de erro ligado/desligado dentro do
  arredondamento estocastico (SR). Controle = SR sem feedback;
  baseline de protocolo = rint deterministico existente.
- Mesmos metadados/escalas/grupos nas 3 variantes: simetrico
  absmax/127, escala FP32 4 B/grupo, group16, layout codigos+escalas
  identico; payload adicional esperado 0 B.
- SR: x=v/escala; codigo=clip(floor(x)+(u<frac(x)),-127,127),
  u uniforme FP32. Seed estocastica fixa 20261227, reiniciada por
  config/variante; sorteios na ordem dos blocos do manifesto,
  bloco inteiro (rows x cols) de uma vez: u identicos on/off.
- Feedback ON: cadeia sequencial nas 16 posicoes de cada grupo
  linha/grupo16, v_i=W_i+acc_{i-1}, acc_i=FP16(v_i-codigo_i*escala);
  reset do acumulador no inicio de cada bloco (sem cruzar
  grupo/tensor/camada). OFF: v_i=W_i (residuo calculado, nao somado).
- Acumulador: 1 buffer FP16 (block_rows x max_ngroups) alocado uma
  vez e reutilizado bloco a bloco no encode streaming; nao vai no
  payload nem no residente de inferencia (reportado a parte).
- Resto congelado: heads4, mlp=2*hidden, block_rows32, seed23,
  seq16, batch1, 3 reps+warmup, referencia FP32, sem residuo/escala
  de camada/assimetrico/compartilhada, sem varredura de seed.
PASS: RMS<=1% simultaneo em 8x128, 4x256, 8x256 (feedback ON) +
payload adicional <=2% vs baseline (e igual ao controle) + sem
acumulo de erro: max|acc|/escala<=1,001, max|acc_final|/escala
(=|soma dos erros do grupo|/escala)<=1,001 e RMS(acc/escala) da
2a metade das posicoes <=1,5x a da 1a metade + determinismo 3 reps
bitwise + re-encode reproduzivel (payload/manifesto) + NaN/Inf 0 +
baseline rint reproduzido (RMS resultado_escala_compartilhada.json,
tol 1e-9). KILL: qualquer violacao. Sem gate/claim.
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
    d = tempfile.mkdtemp(prefix="attn_sr_")
    try:
        stats = {}
        m = ac.write_dataset(d, **base, **kw, encode_stats=stats)
        repro = None
        if reproducible:
            d2 = tempfile.mkdtemp(prefix="attn_sr_repro_")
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
        return {"payload_bytes": m["payload_bytes"],
                "codigos_bytes": weights,
                "metadado_bytes": m["payload_bytes"] - weights,
                "resident_budget_bytes": ac.resident_budget(m["config"], seq=SEQ),
                "acumulador_fp16_bytes": stats.get("acumulador_bytes", 0),
                "peak_slots": peak_slots,
                "rms_rel": runs[0]["rms_rel"],
                "max_abs_err": runs[0]["max_abs_err"],
                "nan": runs[0]["nan"], "inf": runs[0]["inf"],
                "hashes_unicos": len({r["hash"] for r in runs}),
                "latency_median_s": sorted(r["latency_s"] for r in runs)[1],
                "manifesto_reproduzivel": repro,
                "encode_stats": stats}
    finally:
        shutil.rmtree(d, ignore_errors=True)

def main():
    rows = []
    for layers, hidden in CONFIGS:
        x0 = ac.gen_input(SEQ, hidden, 23)
        ref = ac.fp_reference(ac.gen_fp(layers, hidden, 2 * hidden, 23), x0, 4)
        base = run_variant(layers, hidden, dict(group=16), ref, x0)
        off = run_variant(layers, hidden,
                          dict(group=16, stochastic_feedback=0), ref, x0)
        on = run_variant(layers, hidden,
                         dict(group=16, stochastic_feedback=1), ref, x0,
                         reproducible=True)
        st = on["encode_stats"]
        checks = {
            "rms_rel<=0.01": on["rms_rel"] <= 0.01,
            "payload_adicional<=2%":
                on["payload_bytes"] <= base["payload_bytes"] * 1.02,
            "payload_igual_controle_e_baseline":
                on["payload_bytes"] == off["payload_bytes"]
                == base["payload_bytes"],
            "sem_acumulo_max_acc/escala<=1.001":
                st["max_abs_acc_sobre_escala"] <= 1.001,
            "sem_acumulo_final_e_soma_grupo<=1.001":
                st["max_abs_acc_final_sobre_escala"] <= 1.001,
            "sem_acumulo_2a_metade<=1.5x_1a":
                st["rms_acc_sobre_escala_2a_metade"]
                <= 1.5 * st["rms_acc_sobre_escala_1a_metade"],
            "determinismo_3x_bitwise": on["hashes_unicos"] == 1,
            "reencode_reproduzivel": on["manifesto_reproduzivel"] is True,
            "zero_nan_inf": on["nan"] == on["inf"] == 0,
            "residente+acumulador<payload":
                on["resident_budget_bytes"] + on["acumulador_fp16_bytes"]
                < on["payload_bytes"],
            "baseline_rint_reproduzido":
                abs(base["rms_rel"] - BASELINE_RMS[(layers, hidden)]) <= 1e-9,
            "peak_slots==2": on["peak_slots"] == 2,
        }
        rows.append({"layers": layers, "hidden": hidden, "mlp": 2 * hidden,
                     "heads": 4, "seq": SEQ, "reps": REPS,
                     "variantes": {"baseline_rint_g16": base,
                                   "sr_sem_feedback": off,
                                   "sr_com_feedback": on},
                     "payload_vs_baseline_pct": round(
                         100.0 * (on["payload_bytes"] / base["payload_bytes"] - 1), 4),
                     "checks": checks,
                     "verdict": "PASS" if all(checks.values()) else "KILL"})
    verdict = "PASS" if all(r["verdict"] == "PASS" for r in rows) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "pre_registro": "unica variavel feedback on/off no SR; mesmas "
                           "escalas absmax/127 FP32/grupo16 e layout "
                           "codigos+escalas; SR codigo=clip(floor(x)+"
                           "(u<frac(x)),-127,127), x=v/escala, u FP32 "
                           "seed fixa 20261227 reiniciada por config/"
                           "variante, sorteio por bloco na ordem do "
                           "manifesto (u identicos on/off); ON: cadeia "
                           "nas 16 posicoes do grupo, v_i=W_i+acc_{i-1}, "
                           "acc_i=FP16(v_i-codigo_i*escala), reset por "
                           "bloco; acumulador 1 buffer FP16 "
                           "(block_rows x max_ngroups) reutilizado no "
                           "encode streaming, fora do payload/residente "
                           "de inferencia",
           "baseline": "rint deterministico simetrico g16 (mesmo protocolo) "
                       "+ controle SR sem feedback",
           "protocolo": "heads4, mlp=2*hidden, block_rows32, seed23, seq16, "
                        "batch1, 3 reps+warmup, referencia FP32, variavel "
                        "unica, resto congelado, sem varredura de seed",
           "criterio": "PASS RMS<=1% simultaneo 8x128+4x256+8x256 + payload "
                       "adicional<=2% + sem acumulo (max|acc|/escala e "
                       "final/soma do grupo <=1,001; RMS 2a metade "
                       "<=1,5x 1a) + determinismo 3 reps + re-encode "
                       "reproduzivel + NaN/Inf 0 + baseline reproduzido; "
                       "KILL qualquer violacao",
           "configs": rows}
    with open(os.path.join(HERE, "resultado_feedback_estocastico.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["", "## Arredondamento estocastico com feedback de erro (pre-registrado)", "",
             f"Veredito local/sintetico (sem gate): **{verdict}**", "",
             "Pre-registro (antes de rodar): unica variavel feedback "
             "on/off no arredondamento estocastico; mesmas escalas "
             "absmax/127 FP32/grupo16, layout e metadados do baseline "
             "rint; SR codigo=clip(floor(x)+(u<frac(x)),-127,127), "
             "u FP32 seed fixa 20261227 reiniciada por config/variante, "
             "sorteio por bloco na ordem do manifesto (u identicos "
             "on/off); ON: cadeia nas 16 posicoes do grupo, "
             "v_i=W_i+acc_{i-1}, acc_i=FP16(v_i-codigo_i*escala), "
             "reset por bloco; acumulador 1 buffer FP16 "
             "(block_rows x max_ngroups) reutilizado no encode "
             "streaming, fora do payload/residente de inferencia. "
             "Resto congelado (heads4, mlp=2*hidden, block_rows32, "
             "seed23, seq16, 3 reps+warmup). PASS: RMS<=1% nas 3 "
             "configs, payload adicional<=2%, sem acumulo "
             "(max|acc|/escala e final<=1,001; 2a metade<=1,5x 1a), "
             "determinismo 3 reps, re-encode reproduzivel.", "",
             "| config | RMS baseline rint | RMS SR sem feedback | RMS SR com feedback | payload base->on B (%) | max\\|acc\\|/esc | max final/esc | RMS acc/esc 1a->2a metade | acumulador B | det. 3x | NaN/Inf | veredito |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        b = r["variantes"]["baseline_rint_g16"]
        o = r["variantes"]["sr_sem_feedback"]
        v = r["variantes"]["sr_com_feedback"]
        st = v["encode_stats"]
        lines.append(
            f"| {r['layers']}x{r['hidden']} | {b['rms_rel']:.4%} | "
            f"{o['rms_rel']:.4%} | {v['rms_rel']:.4%} | "
            f"{b['payload_bytes']}->{v['payload_bytes']} "
            f"({r['payload_vs_baseline_pct']:+.2f}%) | "
            f"{st['max_abs_acc_sobre_escala']:.4f} | "
            f"{st['max_abs_acc_final_sobre_escala']:.4f} | "
            f"{st['rms_acc_sobre_escala_1a_metade']:.4f}->"
            f"{st['rms_acc_sobre_escala_2a_metade']:.4f} | "
            f"{v['acumulador_fp16_bytes']} | "
            f"{'sim' if v['hashes_unicos'] == 1 else 'NAO'} | "
            f"{v['nan']}/{v['inf']} | {r['verdict']} |")
    lines.append("")
    with open(os.path.join(HERE, "resumo_attention.md"), "a") as f:
        f.write("\n".join(lines))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
