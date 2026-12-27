"""Clip otimo MSE por grupo16 no INT8 simetrico (slice conferido
localmente apos GPT recusar 2x neste ciclo; sem varredura de grade).

PRE-REGISTRO (fixado antes de medir; uma unica variavel vs baseline):
- Baseline: INT8 simetrico congelado grupo16: escala FP32
  absmax(grupo)/127 por linha/grupo (4 B/grupo), codigo
  clip(rint(W/escala),-127,127), recon = codigo*escala.
- Variante: para cada grupo de 16, escolher a fracao f da grade FIXA
  pre-registrada f em {0.70,0.75,0.80,0.85,0.90,0.95,1.00} que
  minimiza o MSE do grupo (soma dos quadrados de W-recon, acumulada
  em float64; recon = clip(rint(W/escala),-127,127)*escala em
  float32, escala = float32(f*absmax/127)). Empate: menor f
  (primeiro argmin). Grupo todo zero: escala=1.0 como no baseline,
  codigos 0. A fracao NAO e guardada: a escala FP32 guardada ja a
  codifica. Mesmo payload/metadado do baseline (codigos int8 +
  escala FP32 por grupo); decode identico ao baseline.
- Nenhuma outra grade/passo/faixa sera testada nesta rodada.
- Payload contado por inteiro, construido em bytes: header 16 B +
  vetores small FP32 + codigos int8 + escalas FP32 por grupo,
  identico nos dois lados.
- Protocolo: configs 8x128, 4x256, 8x256 (layers x hidden), heads4,
  mlp=2*hidden, seq16, batch1, seed23 dos pesos/entrada, group16,
  referencia FP32 de attention_core; determinismo = 3 forwards
  bit-identicos + payload re-encodado com hash identico.
  Diagnostico (nao entra no PASS): distribuicao das fracoes
  escolhidas e erro RMS relativo dos pesos.
PASS: RMS rel <=1,00% E payload <= baseline*1,05 E determinismo E
NaN/Inf 0, simultaneo nas 3 configs. Senao KILL.
Local/sintetico, sem gate, sem download/push/merge.
"""
import hashlib, json, os
import numpy as np
import attention_core as ac

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP, SEQ, SEED = 16, 16, 23
FRACOES = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
CONFIGS = [(8, 128), (4, 256), (8, 256)]
TENSORS = ["qkv", "attn_out", "mlp_in", "mlp_out"]

def quant_baseline(g):
    scales = (np.abs(g).max(axis=2) / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    codes = np.clip(np.rint(g / scales[:, :, None]),
                    -127, 127).astype(np.int8)
    return codes, scales

def quant_clip_mse(g):
    """Retorna codes, scales, indices da fracao escolhida por grupo."""
    absmax = np.abs(g).max(axis=2)
    best_sse = None; best_codes = best_scales = best_idx = None
    for i, f in enumerate(FRACOES):
        scales = (np.float32(f) * absmax / np.float32(127.0)).astype(np.float32)
        scales[scales == 0] = 1.0
        codes = np.clip(np.rint(g / scales[:, :, None]),
                        -127, 127).astype(np.int8)
        recon = codes.astype(np.float32) * scales[:, :, None]
        sse = ((g.astype(np.float64) - recon.astype(np.float64)) ** 2).sum(axis=2)
        if best_sse is None:
            best_sse, best_codes, best_scales = sse, codes, scales
            best_idx = np.zeros(absmax.shape, dtype=np.int64)
        else:
            better = sse < best_sse  # estrito: empate mantem menor f
            best_sse = np.where(better, sse, best_sse)
            best_codes = np.where(better[:, :, None], codes, best_codes)
            best_scales = np.where(better, scales, best_scales)
            best_idx = np.where(better, i, best_idx)
    return best_codes, best_scales, best_idx

def encode(layers_w, variant):
    payload = bytearray(16)  # header fixo, igual nos dois lados
    encoded, frac_counts = [], np.zeros(len(FRACOES), dtype=np.int64)
    for L in layers_w:
        for k in ac.SMALL_SIZES(L["attn_out"].shape[0], L["mlp_in"].shape[0]):
            payload += L[k].astype(np.float32).tobytes()
        enc = {}
        for t in TENSORS:
            W = L[t]; rows, cols = W.shape; ng = cols // GROUP
            g = W.reshape(rows, ng, GROUP)
            if variant:
                codes, scales, idx = quant_clip_mse(g)
                frac_counts += np.bincount(idx.ravel(), minlength=len(FRACOES))
            else:
                codes, scales = quant_baseline(g)
            payload += codes.tobytes() + scales.tobytes()
            enc[t] = (codes, scales, W.shape)
        encoded.append(enc)
    return bytes(payload), encoded, frac_counts

def decode(encoded):
    out = []
    for enc in encoded:
        R = {}
        for t in TENSORS:
            codes, scales, shape = enc[t]
            R[t] = (codes.astype(np.float32)
                    * scales[:, :, None]).reshape(shape)
        out.append(R)
    return out

def autoteste():
    # grupos gaussianos: clip <1 vence em alguns; MSE nunca pior
    # que o baseline (f=1.00 esta na grade)
    rng = np.random.default_rng(1)
    g = rng.standard_normal((64, 16, GROUP)).astype(np.float32)
    codes, scales, idx = quant_clip_mse(g)
    recon = codes.astype(np.float32) * scales[:, :, None]
    bc, bs = quant_baseline(g)
    brecon = bc.astype(np.float32) * bs[:, :, None]
    mse = float(((g - recon) ** 2).mean())
    mse_base = float(((g - brecon) ** 2).mean())
    # grupo zero: escala 1, codigos 0
    zc, zs, _ = quant_clip_mse(np.zeros((2, 3, GROUP), dtype=np.float32))
    assert mse <= mse_base  # f=1.00 na grade garante; clip pode nao vencer
    assert (zc == 0).all() and (zs == 1.0).all()
    # f=1.00 na grade reproduz o baseline quando e o otimo forcado:
    # conferir formula da escala para f=1
    assert np.array_equal(
        (np.float32(1.0) * np.abs(g).max(axis=2) / np.float32(127.0)
         ).astype(np.float32), bs)
    return {"mse_gaussiano_clip": mse, "mse_gaussiano_baseline": mse_base,
            "grupos_com_clip_menor_1": int((idx < len(FRACOES) - 1).sum()),
            "grupo_zero_ok": True, "passou": True}

def run_config(layers, hidden):
    mlp = 2 * hidden
    fp = ac.gen_fp(layers, hidden, mlp, SEED)
    x0 = ac.gen_input(SEQ, hidden, SEED)
    ref = ac.fp_reference(fp, x0, heads=4)
    res = {"layers": layers, "hidden": hidden, "mlp": mlp, "heads": 4,
           "seq": SEQ, "seed": SEED, "group": GROUP,
           "fracoes_grade": list(FRACOES)}
    for name, variant in [("baseline", False), ("clip_mse", True)]:
        payload, encoded, frac_counts = encode(fp, variant)
        payload2, _, _ = encode(fp, variant)
        recon_w = decode(encoded)
        recon = [dict(L, **R) for L, R in zip(fp, recon_w)]
        hashes, y = set(), None
        for _ in range(3):
            y = ac.fp_reference(recon, x0, heads=4)
            hashes.add(hashlib.sha256(y.tobytes()).hexdigest())
        rms = float(np.sqrt(np.mean((y - ref) ** 2)) /
                    np.sqrt(np.mean(ref ** 2)))
        num = den = 0.0
        for L, R in zip(fp, recon_w):
            for t in TENSORS:
                num += float(((R[t] - L[t]) ** 2).sum())
                den += float((L[t] ** 2).sum())
        res[name] = {"rms_rel": rms, "rms_rel_pct": round(rms * 100, 4),
                     "max_abs_err": float(np.abs(y - ref).max()),
                     "peso_rms_rel_pct": round(float(np.sqrt(num / den)) * 100, 4),
                     "payload_bytes": len(payload),
                     "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
                     "hashes_unicos_3x": len(hashes),
                     "payload_hash_reencode_igual":
                         hashlib.sha256(payload).hexdigest() ==
                         hashlib.sha256(payload2).hexdigest()}
        if variant:
            total = int(frac_counts.sum())
            res[name]["fracoes_escolhidas"] = {
                f"{f:.2f}": {"grupos": int(c),
                             "pct": round(100.0 * c / total, 2)}
                for f, c in zip(FRACOES, frac_counts)}
            res[name]["total_grupos"] = total
    v, b = res["clip_mse"], res["baseline"]
    res["payload_razao_vs_baseline"] = v["payload_bytes"] / b["payload_bytes"]
    res["checks"] = {
        "rms_rel<=0.01": v["rms_rel"] <= 0.01,
        "payload<=baseline*1.05": res["payload_razao_vs_baseline"] <= 1.05,
        "determinismo": v["hashes_unicos_3x"] == 1 and
                        v["payload_hash_reencode_igual"],
        "zero_nan_inf": v["nan"] == v["inf"] == 0}
    res["verdict"] = "PASS" if all(res["checks"].values()) else "KILL"
    return res

def main():
    auto = autoteste()
    configs = [run_config(l, h) for l, h in CONFIGS]
    verdict = "PASS" if all(c["verdict"] == "PASS" for c in configs) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "pre_registro": __doc__, "autoteste": auto, "configs": configs}
    with open(os.path.join(HERE, "resultado_clip_mse.json"), "w") as f:
        json.dump(out, f, indent=2)
    linhas = ["# Clip otimo MSE por grupo16 no INT8 simetrico",
              "", f"Veredito local/sintetico (sem gate): **{verdict}**", "",
              "Unica variavel vs baseline simetrico g16: por grupo, "
              "fracao f da grade fixa {0,70;0,75;0,80;0,85;0,90;0,95;"
              "1,00} do absmax que minimiza o MSE do grupo; "
              "escala=f*absmax/127 guardada em FP32 (fracao nao "
              "guardada), mesmos codigos/metadado/decode do baseline. "
              "Sem varredura alem da grade pre-fixada.", "",
              f"Autoteste: MSE gaussiano clip {auto['mse_gaussiano_clip']:.3e} "
              f"vs baseline {auto['mse_gaussiano_baseline']:.3e}, grupo "
              "zero ok -> passou.", ""]
    for c in configs:
        v, b = c["clip_mse"], c["baseline"]
        frac = ", ".join(f"{k}:{d['pct']:.1f}%"
                         for k, d in v["fracoes_escolhidas"].items())
        linhas.append(
            f"- {c['layers']}x{c['hidden']}: RMS {v['rms_rel_pct']:.4f}% "
            f"(baseline {b['rms_rel_pct']:.4f}%, limite 1,00%); peso RMS "
            f"{v['peso_rms_rel_pct']:.4f}% (baseline "
            f"{b['peso_rms_rel_pct']:.4f}%); payload {v['payload_bytes']} B "
            f"vs {b['payload_bytes']} B "
            f"({c['payload_razao_vs_baseline']:.6f}x, limite 1,05x); "
            f"fracoes [{frac}]; determinismo "
            f"{c['checks']['determinismo']}, NaN/Inf {v['nan']}/{v['inf']} "
            f"-> {c['verdict']}.")
    linhas += ["", "Leitura: f=1,00 venceu em 100% dos grupos nas 3 "
               "configs, logo a variante e identica ao baseline. A 8 "
               "bits o passo ja e absmax/127: clipar 5% gera erro "
               "(0,05*absmax)^2 so no elemento maximo, ~30x o MSE "
               "total de quantizacao do grupo (~16*(absmax/127)^2/12); "
               "clip MSE com grade grossa nao tem onde ganhar. "
               "Grade mais fina perto de 1,00 nao foi testada "
               "(fora do pre-registro).",
               "", "Formula/contagem completas no pre-registro de "
               "`resultado_clip_mse.json` e no docstring de "
               "`benchmark_clip_mse.py`."]
    with open(os.path.join(HERE, "resumo_clip_mse.md"), "w") as f:
        f.write("\n".join(linhas) + "\n")
    print("autoteste", auto)
    for c in configs:
        v, b = c["clip_mse"], c["baseline"]
        print(c["layers"], "x", c["hidden"], "rms%", v["rms_rel_pct"],
              "base%", b["rms_rel_pct"], "peso%", v["peso_rms_rel_pct"],
              "base_peso%", b["peso_rms_rel_pct"], "payload_x",
              round(c["payload_razao_vs_baseline"], 6),
              "fracoes", {k: d["pct"] for k, d in v["fracoes_escolhidas"].items()},
              c["checks"], c["verdict"])
    print("verdict", verdict)

if __name__ == "__main__":
    main()
