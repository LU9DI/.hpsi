"""Predicao residual sequencial INT8 (ideia GPT 27/12 07:39 BRT), sem varredura.

PRE-REGISTRO (fixado antes de medir):
- Adaptacao minima a estrutura real: unidade sequencial = LINHA de cada
  tensor de peso, na ordem de armazenamento/streaming (layer, tensor,
  row0..). Sequencia reinicia por tensor. block_rows=32, logo cada bloco
  comeca numa ancora e o decode so precisa da linha anterior do bloco.
  Declaracao honesta: os pesos sinteticos de attention_core sao i.i.d.
  por linha (gen_fp, normal independente), sem correlacao sequencial
  exploravel por construcao; testa-se mesmo assim a formula proposta.
- Ancora: linhas row%32==0 em FP16 puro (2 B/peso, sem codigo/escala),
  reconstrucao = float32(float16(W)).
- Demais linhas: diff = W_i - recon_{i-1} (laco fechado, recon anterior);
  INT8 simetrico congelado grupo16, escala FP32 absmax(diff grupo)/127
  por linha/grupo (4 B/grupo, igual ao baseline), codigo
  clip(rint(diff/escala),-127,127); recon_i = recon_{i-1}+codigo*escala.
- Baseline: INT8 grupo16 direto em W_i, mesma escala/codigo, sem ancora.
- Payload contado por inteiro, construido em bytes: header fixo 16 B +
  vetores small FP32 + por linha ancora 2*cols B ou nao-ancora
  cols (codigos) + (cols/16)*4 (escalas). Baseline: header+small+
  todas as linhas cols+(cols/16)*4.
- Deriva: MSE relativo por linha mean(e^2)/mean(W^2), media por posicao
  row%32 (0..31); sem deriva cumulativa := media(pos 16..31) /
  media(pos 1..15) <= 1,25 em cada config (ancora pos0 fora da razao).
- Protocolo: configs 8x128, 4x256, 8x256 (layers x hidden), heads4,
  mlp=2*hidden, seq16, batch1, seed23, group16, block_rows32,
  referencia FP32 de attention_core; determinismo = 3 forwards
  bit-identicos + payload re-encodado com hash identico.
PASS: RMS rel <=1,00% E payload <= baseline*1,05 E determinismo E
sem deriva E NaN/Inf 0, simultaneo nas 3 configs. Senao KILL.
Local/sintetico, sem gate, sem download/push/merge.
"""
import hashlib, json, os
import numpy as np
import attention_core as ac

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP, ANCHOR_EVERY, SEQ, SEED = 16, 32, 16, 23
CONFIGS = [(8, 128), (4, 256), (8, 256)]
TENSORS = ["qkv", "attn_out", "mlp_in", "mlp_out"]

def quant_row(v):
    g = v.reshape(-1, GROUP)
    scales = (np.abs(g).max(axis=1) / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    codes = np.clip(np.rint(g / scales[:, None]), -127, 127).astype(np.int8)
    recon = (codes.astype(np.float32) * scales[:, None]).reshape(-1)
    return codes, scales, recon

def encode(layers_w, variant):
    """Retorna (payload_bytes, pesos_reconstruidos, stats_por_posicao)."""
    payload = bytearray(16)  # header fixo
    out, pos_rel_mse, pos_n = [], [0.0] * ANCHOR_EVERY, [0] * ANCHOR_EVERY
    corr_num = corr_den = 0.0
    for L in layers_w:
        for k in ac.SMALL_SIZES(L["attn_out"].shape[0], L["mlp_in"].shape[0]):
            payload += L[k].astype(np.float32).tobytes()
        R = dict(L)
        for t in TENSORS:
            W = L[t]; recon = np.empty_like(W); prev = None
            for i in range(W.shape[0]):
                if variant and i % ANCHOR_EVERY == 0:
                    a = W[i].astype(np.float16)
                    payload += a.tobytes(); recon[i] = a.astype(np.float32)
                elif variant:
                    codes, scales, dq = quant_row(W[i] - prev)
                    payload += codes.tobytes() + scales.tobytes()
                    recon[i] = prev + dq
                else:
                    codes, scales, dq = quant_row(W[i])
                    payload += codes.tobytes() + scales.tobytes()
                    recon[i] = dq
                if variant:
                    e = recon[i] - W[i]
                    pos_rel_mse[i % ANCHOR_EVERY] += float(
                        np.mean(e ** 2) / np.mean(W[i] ** 2))
                    pos_n[i % ANCHOR_EVERY] += 1
                    if prev is not None and i % ANCHOR_EVERY:
                        corr_num += float(W[i] @ W[i - 1])
                        corr_den += float(np.sqrt((W[i] @ W[i]) *
                                                  (W[i - 1] @ W[i - 1])))
                prev = recon[i]
            R[t] = recon
        out.append(R)
    stats = {"rel_mse_por_posicao": [pos_rel_mse[i] / pos_n[i]
                                     for i in range(ANCHOR_EVERY)],
             "correlacao_linhas_adjacentes": corr_num / corr_den} if variant else None
    return bytes(payload), out, stats

def run_config(layers, hidden):
    mlp = 2 * hidden
    fp = ac.gen_fp(layers, hidden, mlp, SEED)
    x0 = ac.gen_input(SEQ, hidden, SEED)
    ref = ac.fp_reference(fp, x0, heads=4)
    res = {"layers": layers, "hidden": hidden, "mlp": mlp, "heads": 4,
           "seq": SEQ, "seed": SEED, "group": GROUP,
           "anchor_every_rows": ANCHOR_EVERY}
    for name, variant in [("baseline", False), ("predicao_residual", True)]:
        payload, recon, stats = encode(fp, variant)
        payload2, _, _ = encode(fp, variant)
        hashes, y = set(), None
        for _ in range(3):
            y = ac.fp_reference(recon, x0, heads=4)
            hashes.add(hashlib.sha256(y.tobytes()).hexdigest())
        rms = float(np.sqrt(np.mean((y - ref) ** 2)) /
                    np.sqrt(np.mean(ref ** 2)))
        res[name] = {"rms_rel": rms, "rms_rel_pct": round(rms * 100, 4),
                     "max_abs_err": float(np.abs(y - ref).max()),
                     "payload_bytes": len(payload),
                     "nan": int(np.isnan(y).sum()), "inf": int(np.isinf(y).sum()),
                     "hashes_unicos_3x": len(hashes),
                     "payload_hash_reencode_igual":
                         hashlib.sha256(payload).hexdigest() ==
                         hashlib.sha256(payload2).hexdigest()}
        if stats:
            p = stats["rel_mse_por_posicao"]
            res[name]["rel_mse_por_posicao"] = p
            res[name]["correlacao_linhas_adjacentes"] = \
                stats["correlacao_linhas_adjacentes"]
            res[name]["deriva_razao_pos16_31_sobre_1_15"] = \
                float(np.mean(p[16:]) / np.mean(p[1:16]))
    v, b = res["predicao_residual"], res["baseline"]
    res["payload_razao_vs_baseline"] = v["payload_bytes"] / b["payload_bytes"]
    res["checks"] = {
        "rms_rel<=0.01": v["rms_rel"] <= 0.01,
        "payload<=baseline*1.05": res["payload_razao_vs_baseline"] <= 1.05,
        "determinismo": v["hashes_unicos_3x"] == 1 and
                        v["payload_hash_reencode_igual"],
        "sem_deriva_razao<=1.25":
            v["deriva_razao_pos16_31_sobre_1_15"] <= 1.25,
        "zero_nan_inf": v["nan"] == v["inf"] == 0}
    res["verdict"] = "PASS" if all(res["checks"].values()) else "KILL"
    return res

def main():
    configs = [run_config(l, h) for l, h in CONFIGS]
    verdict = "PASS" if all(c["verdict"] == "PASS" for c in configs) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "pre_registro": __doc__, "configs": configs}
    with open(os.path.join(HERE, "resultado_predicao_residual.json"), "w") as f:
        json.dump(out, f, indent=2)
    linhas = [f"# Predicao residual sequencial INT8 (ancora FP16/32 linhas)",
              "", f"Veredito local/sintetico (sem gate): **{verdict}**", "",
              "Adaptacao: unidade = linha do tensor (ordem de streaming), "
              "ancora FP16 a cada 32 linhas, demais INT8 grupo16 sobre "
              "W_i - recon_{i-1} (laco fechado). Pesos sinteticos i.i.d. "
              "por linha: sem correlacao sequencial exploravel.", ""]
    for c in configs:
        v, b = c["predicao_residual"], c["baseline"]
        linhas.append(
            f"- {c['layers']}x{c['hidden']}: RMS {v['rms_rel_pct']:.4f}% "
            f"(baseline {b['rms_rel_pct']:.4f}%, limite 1,00%); payload "
            f"{v['payload_bytes']} B vs {b['payload_bytes']} B "
            f"({c['payload_razao_vs_baseline']:.4f}x, limite 1,05x); "
            f"deriva pos16-31/pos1-15 "
            f"{v['deriva_razao_pos16_31_sobre_1_15']:.3f} (limite 1,25); "
            f"corr. linhas adjacentes "
            f"{v['correlacao_linhas_adjacentes']:+.4f}; determinismo "
            f"{c['checks']['determinismo']}, NaN/Inf {v['nan']}/{v['inf']} "
            f"-> {c['verdict']}.")
    linhas += ["", "Formula/contagem completas no pre-registro de "
               "`resultado_predicao_residual.json` e no docstring de "
               "`benchmark_predicao_residual.py`."]
    with open(os.path.join(HERE, "resumo_predicao_residual.md"), "w") as f:
        f.write("\n".join(linhas) + "\n")
    print(json.dumps({c["layers"]: c["verdict"] for c in configs}))
    for c in configs:
        v, b = c["predicao_residual"], c["baseline"]
        print(c["layers"], "x", c["hidden"], "rms%", v["rms_rel_pct"],
              "base%", b["rms_rel_pct"], "payload_x",
              round(c["payload_razao_vs_baseline"], 4), "deriva",
              round(v["deriva_razao_pos16_31_sobre_1_15"], 3), "corr",
              round(v["correlacao_linhas_adjacentes"], 4), c["checks"])
    print("verdict", verdict)

if __name__ == "__main__":
    main()
