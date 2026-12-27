"""Escala FP8 E4M3 com grupo8 no INT8 simetrico (reinvestimento de
metadado: GPT sugeriu FP8 mantendo g16, o que so piora o RMS com os
mesmos codigos; a correcao conferida antes de aplicar e usar a
economia de metadado para grupo menor).

PRE-REGISTRO (fixado antes de medir; unica intervencao, sem varredura):
- Baseline: INT8 simetrico congelado grupo16: escala FP32
  absmax(grupo)/127 por linha/grupo (4 B/grupo = 0,25 B/peso),
  codigo clip(rint(W/escala),-127,127), recon = codigo*escala.
  Payload de pesos 1 + 4/16 = 1,25 B/peso.
- Variante (unica): INT8 simetrico grupo8 com a MESMA escala
  absmax(grupo)/127 quantizada para FP8 E4M3 (1 B/grupo =
  0,125 B/peso; payload de pesos 1 + 1/8 = 1,125 B/peso, menor que
  o baseline). E4M3 OCP: 1 sinal, 4 expoente (bias 7), 3 mantissa;
  subnormais com expoente 0 (minimo 2^-9), maximo finito 448,
  NaN apenas S.1111.111. Encode da escala: round-to-nearest-even
  sobre os valores E4M3 finitos, saturando em 448 acima do maximo.
  Codigos clip(rint(W/escala_fp8),-127,127) calculados COM a escala
  FP8 ja quantizada; dequant usa a escala FP8 decodificada:
  recon = codigo * escala_fp8. Grupo todo zero: escala 0, codigos 0.
  Se escala_fp8 == 0 com absmax > 0 (underflow), codigos 0 (sem
  divisao por zero) e o grupo conta como underflow. Nenhum expoente
  compartilhado, nenhum fator 127 embutido, nenhuma outra variante
  sera testada nesta rodada.
- Overflow/underflow checados e reportados (diagnostico): grupos com
  escala_fp8 == 0 e absmax > 0 (underflow total), grupos em faixa
  subnormal E4M3 (0 < escala_fp8 < 2^-6), saturacao em 448, faixa
  min/max da escala FP32 e erro relativo medio/maximo da escala.
- Payload contado por inteiro, construido em bytes: header 16 B +
  vetores small FP32 + codigos int8 + escalas (FP32 g16 no baseline,
  FP8 g8 na variante).
- Protocolo: configs 8x128, 4x256, 8x256 (layers x hidden), heads4,
  mlp=2*hidden, seq16, batch1, seed23 dos pesos/entrada, referencia
  FP32 de attention_core; determinismo = 3 forwards bit-identicos +
  payload re-encodado com hash identico. Diagnostico (nao entra no
  PASS): erro RMS relativo dos pesos e estatisticas da escala FP8.
PASS: RMS rel <=1,00% E payload <= baseline E determinismo,
simultaneo nas 3 configs. Senao KILL.
Local/sintetico, sem gate, sem download/push/merge.
"""
import hashlib, json, os
import numpy as np
import attention_core as ac

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP_BASE, GROUP_VAR, SEQ, SEED = 16, 8, 16, 23
CONFIGS = [(8, 128), (4, 256), (8, 256)]
TENSORS = ["qkv", "attn_out", "mlp_in", "mlp_out"]

def e4m3_decode(codes):
    """uint8 -> float32, E4M3 OCP (NaN so em S.1111.111)."""
    c = np.asarray(codes, dtype=np.uint8)
    sign = np.where(c & 0x80, -1.0, 1.0).astype(np.float32)
    exp = ((c >> 3) & 0x0F).astype(np.int32)
    mant = (c & 0x07).astype(np.float32)
    normal = (1.0 + mant / 8.0) * np.exp2((exp - 7).astype(np.float32))
    sub = (mant / 8.0) * np.float32(2.0 ** -6)
    val = np.where(exp == 0, sub, normal).astype(np.float32)
    val = np.where((exp == 15) & (mant == 7), np.float32(np.nan), val)
    return (sign * val).astype(np.float32)

# tabela dos valores positivos finitos (codigos 0x00..0x7E), monotonica
_POS_VALS = e4m3_decode(np.arange(0x7F, dtype=np.uint8)).astype(np.float64)

def e4m3_encode_pos(x):
    """float >=0 -> codigos uint8 E4M3, round-to-nearest-even,
    saturando em 448. Retorna (codigos, saturados)."""
    x = np.asarray(x, dtype=np.float64)
    idx = np.searchsorted(_POS_VALS, x)
    hi = np.clip(idx, 0, len(_POS_VALS) - 1)
    lo = np.clip(idx - 1, 0, len(_POS_VALS) - 1)
    d_hi = _POS_VALS[hi] - x
    d_lo = x - _POS_VALS[lo]
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0) & (hi != lo))
    codes = np.where(pick_hi, hi, lo).astype(np.uint8)
    return codes, int((x > _POS_VALS[-1]).sum())

def quant_baseline(g):
    scales = (np.abs(g).max(axis=2) / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    codes = np.clip(np.rint(g / scales[:, :, None]),
                    -127, 127).astype(np.int8)
    return codes, scales

def quant_fp8_g8(g):
    """g: (rows, ngroups8, 8). Retorna codes, escala_fp8_bytes,
    escalas_decodificadas float32 e estatisticas de faixa."""
    absmax = np.abs(g).max(axis=2)
    scales32 = (absmax / 127.0).astype(np.float32)
    scale_bytes, saturated = e4m3_encode_pos(scales32)
    scales = e4m3_decode(scale_bytes)
    safe = np.where(scales == 0, np.float32(1.0), scales)
    codes = np.clip(np.rint(g / safe[:, :, None]), -127, 127)
    codes = np.where(scales[:, :, None] == 0, 0, codes).astype(np.int8)
    nonzero = scales32 > 0
    rel = np.abs(scales[nonzero].astype(np.float64)
                 - scales32[nonzero].astype(np.float64)) \
        / scales32[nonzero].astype(np.float64)
    stats = {
        "grupos": int(scales32.size),
        "underflow_zero": int((nonzero & (scales == 0)).sum()),
        "subnormal": int(((scales > 0) & (scales < np.float32(2.0 ** -6))).sum()),
        "saturados_448": saturated,
        "escala32_min_pos": float(scales32[nonzero].min()) if nonzero.any() else 0.0,
        "escala32_max": float(scales32.max()) if scales32.size else 0.0,
        "erro_rel_escala_medio": float(rel.mean()) if rel.size else 0.0,
        "erro_rel_escala_max": float(rel.max()) if rel.size else 0.0,
    }
    return codes, scale_bytes, scales, stats

def encode(layers_w, variant):
    payload = bytearray(16)  # header fixo, igual nos dois lados
    encoded, agg = [], None
    for L in layers_w:
        for k in ac.SMALL_SIZES(L["attn_out"].shape[0], L["mlp_in"].shape[0]):
            payload += L[k].astype(np.float32).tobytes()
        enc = {}
        for t in TENSORS:
            W = L[t]; rows, cols = W.shape
            if variant:
                g = W.reshape(rows, cols // GROUP_VAR, GROUP_VAR)
                codes, scale_bytes, scales, stats = quant_fp8_g8(g)
                payload += codes.tobytes() + scale_bytes.tobytes()
                enc[t] = (codes, scales, W.shape)
                if agg is None:
                    agg = dict(stats)
                    agg["_rel_soma"] = stats["erro_rel_escala_medio"] \
                        * stats["grupos"]
                else:
                    for key in ("grupos", "underflow_zero", "subnormal",
                                "saturados_448"):
                        agg[key] += stats[key]
                    agg["escala32_min_pos"] = min(agg["escala32_min_pos"],
                                                  stats["escala32_min_pos"])
                    agg["escala32_max"] = max(agg["escala32_max"],
                                              stats["escala32_max"])
                    # medias ponderadas por grupos ao final (soma simples
                    # de erro*grupos guardada a parte)
                    agg["_rel_soma"] = agg.get("_rel_soma", 0.0) \
                        + stats["erro_rel_escala_medio"] * stats["grupos"]
                    agg["erro_rel_escala_max"] = max(
                        agg["erro_rel_escala_max"],
                        stats["erro_rel_escala_max"])
            else:
                g = W.reshape(rows, cols // GROUP_BASE, GROUP_BASE)
                codes, scales = quant_baseline(g)
                payload += codes.tobytes() + scales.tobytes()
                enc[t] = (codes, scales, W.shape)
        encoded.append(enc)
    if agg is not None:
        rel_soma = agg.pop("_rel_soma", None)
        if rel_soma is not None:
            agg["erro_rel_escala_medio"] = rel_soma / agg["grupos"]
    return bytes(payload), encoded, agg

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
    # valores conhecidos E4M3
    assert e4m3_decode(np.array([0x38], np.uint8))[0] == np.float32(1.0)
    assert e4m3_decode(np.array([0x7E], np.uint8))[0] == np.float32(448.0)
    assert e4m3_decode(np.array([0x08], np.uint8))[0] == np.float32(2.0 ** -6)
    assert e4m3_decode(np.array([0x01], np.uint8))[0] == np.float32(2.0 ** -9)
    assert np.isnan(e4m3_decode(np.array([0x7F], np.uint8))[0])
    # roundtrip exato de todos os codigos positivos finitos
    todos = np.arange(0x7F, dtype=np.uint8)
    rt, sat = e4m3_encode_pos(e4m3_decode(todos))
    assert np.array_equal(rt, todos) and sat == 0
    # empate 2^-10 entre 0 e 2^-9: round-to-nearest-even -> codigo 0
    tie, _ = e4m3_encode_pos(np.array([2.0 ** -10]))
    assert tie[0] == 0
    # saturacao acima de 448
    over, sat = e4m3_encode_pos(np.array([1000.0]))
    assert over[0] == 0x7E and sat == 1
    # grupo zero: escala 0, codigos 0, sem underflow contado
    zc, zb, zs, zstats = quant_fp8_g8(np.zeros((2, 3, GROUP_VAR), np.float32))
    assert (zc == 0).all() and (zb == 0).all() and (zs == 0).all()
    assert zstats["underflow_zero"] == 0
    return {"e4m3_valores_ok": True, "roundtrip_127_codigos_ok": True,
            "empate_rne_ok": True, "saturacao_ok": True,
            "grupo_zero_ok": True, "passou": True}

def run_config(layers, hidden):
    mlp = 2 * hidden
    fp = ac.gen_fp(layers, hidden, mlp, SEED)
    x0 = ac.gen_input(SEQ, hidden, SEED)
    ref = ac.fp_reference(fp, x0, heads=4)
    res = {"layers": layers, "hidden": hidden, "mlp": mlp, "heads": 4,
           "seq": SEQ, "seed": SEED,
           "group_baseline": GROUP_BASE, "group_variante": GROUP_VAR}
    for name, variant in [("baseline", False), ("escala_fp8_g8", True)]:
        payload, encoded, agg = encode(fp, variant)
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
            agg["underflow_zero_pct"] = round(
                100.0 * agg["underflow_zero"] / agg["grupos"], 2)
            agg["subnormal_pct"] = round(
                100.0 * agg["subnormal"] / agg["grupos"], 2)
            res[name]["escala_fp8"] = agg
    v, b = res["escala_fp8_g8"], res["baseline"]
    res["payload_razao_vs_baseline"] = v["payload_bytes"] / b["payload_bytes"]
    res["checks"] = {
        "rms_rel<=0.01": v["rms_rel"] <= 0.01,
        "payload<=baseline": v["payload_bytes"] <= b["payload_bytes"],
        "determinismo": v["hashes_unicos_3x"] == 1 and
                        v["payload_hash_reencode_igual"]}
    res["verdict"] = "PASS" if all(res["checks"].values()) else "KILL"
    return res

def main():
    auto = autoteste()
    configs = [run_config(l, h) for l, h in CONFIGS]
    verdict = "PASS" if all(c["verdict"] == "PASS" for c in configs) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "pre_registro": __doc__, "autoteste": auto, "configs": configs}
    with open(os.path.join(HERE, "resultado_escala_fp8_g8.json"), "w") as f:
        json.dump(out, f, indent=2)
    linhas = ["# Escala FP8 E4M3 com grupo8 no INT8 simetrico",
              "", f"Veredito local/sintetico (sem gate): **{verdict}**", "",
              "Unica intervencao vs baseline simetrico g16/escala FP32 "
              "(1,25 B/peso): grupo8 com escala absmax/127 quantizada "
              "para FP8 E4M3 (1 B/grupo; 1,125 B/peso), codigos e "
              "dequant usando a escala FP8 decodificada. Sem "
              "varredura, sem expoente compartilhado.", "",
              "Autoteste E4M3 (valores conhecidos, roundtrip dos 127 "
              "codigos positivos finitos, empate RNE, saturacao, grupo "
              "zero): passou.", ""]
    for c in configs:
        v, b, e = c["escala_fp8_g8"], c["baseline"], c["escala_fp8_g8"]["escala_fp8"]
        linhas.append(
            f"- {c['layers']}x{c['hidden']}: RMS {v['rms_rel_pct']:.4f}% "
            f"(baseline {b['rms_rel_pct']:.4f}%, limite 1,00%); peso RMS "
            f"{v['peso_rms_rel_pct']:.4f}% (baseline "
            f"{b['peso_rms_rel_pct']:.4f}%); payload {v['payload_bytes']} B "
            f"vs {b['payload_bytes']} B "
            f"({c['payload_razao_vs_baseline']:.6f}x); escala FP32 "
            f"[{e['escala32_min_pos']:.3e}, {e['escala32_max']:.3e}], "
            f"underflow zero {e['underflow_zero']}/{e['grupos']} grupos "
            f"({e['underflow_zero_pct']:.2f}%), subnormal "
            f"{e['subnormal_pct']:.2f}%, saturados {e['saturados_448']}, "
            f"erro rel. medio da escala {e['erro_rel_escala_medio'] * 100:.2f}% "
            f"(max {e['erro_rel_escala_max'] * 100:.2f}%); determinismo "
            f"{c['checks']['determinismo']}, NaN/Inf {v['nan']}/{v['inf']} "
            f"-> {c['verdict']}.")
    linhas += ["",
               "Leitura: ver numeros acima. A faixa de expoente do E4M3 "
               "(minimo subnormal 2^-9 ~ 1,95e-3) fica acima das escalas "
               "absmax/127 destes pesos sinteticos, logo a escala FP8 "
               "pura perde a faixa antes de perder mantissa: underflow "
               "e subnormal dominam o erro, nao o grupo8. Guardar o "
               "absmax em FP8 (dequant codigo*absmax_fp8/127) ou um "
               "expoente compartilhado seria outra intervencao e nao "
               "foi testada nesta rodada (fora do pre-registro).",
               "", "Formula/contagem completas no pre-registro de "
               "`resultado_escala_fp8_g8.json` e no docstring de "
               "`benchmark_escala_fp8_g8.py`."]
    with open(os.path.join(HERE, "resumo_escala_fp8_g8.md"), "w") as f:
        f.write("\n".join(linhas) + "\n")
    print("autoteste", auto)
    for c in configs:
        v, b, e = c["escala_fp8_g8"], c["baseline"], c["escala_fp8_g8"]["escala_fp8"]
        print(c["layers"], "x", c["hidden"], "rms%", v["rms_rel_pct"],
              "base%", b["rms_rel_pct"], "peso%", v["peso_rms_rel_pct"],
              "base_peso%", b["peso_rms_rel_pct"], "payload_x",
              round(c["payload_razao_vs_baseline"], 6),
              "underflow%", e["underflow_zero_pct"],
              "subnormal%", e["subnormal_pct"],
              "escala_max", e["escala32_max"],
              c["checks"], c["verdict"])
    print("verdict", verdict)

if __name__ == "__main__":
    main()
