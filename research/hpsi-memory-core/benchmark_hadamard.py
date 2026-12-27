"""Rotacao Hadamard aleatoria ortogonal por grupo antes do INT8
(ideia GPT 27/12 07:56 BRT), sem varredura.

PRE-REGISTRO (fixado antes de medir; uma unica variavel vs baseline):
- Baseline: INT8 simetrico congelado grupo16 direto em W: escala FP32
  absmax(grupo)/127 por linha/grupo (4 B/grupo), codigo
  clip(rint(W/escala),-127,127), recon = codigo*escala.
- Variante: por linha/grupo de 16, y = H (s . x)/4, onde H e a matriz
  de Hadamard de Sylvester 16x16 (entradas +-1, H=H^T, H^2=16 I, logo
  H/4 ortogonal) e s in {+-1}^16 sao sinais aleatorios independentes
  POR GRUPO. Quantiza y com a MESMA regra INT8 simetrica grupo16
  (escala FP32 absmax(y)/127, mesmos codigos/escalas por grupo).
  Decode: yhat = codigo*escala; xhat = s . (H yhat)/4.
- Seed fixa pre-registrada HADAMARD_SEED=202612270756. Sinais NAO sao
  armazenados: gerados por np.random.default_rng(seed) na ordem de
  streaming (layer, tensor qkv/attn_out/mlp_in/mlp_out, grupos
  row-major) no encode e REGENERADOS na mesma ordem no decode
  (decode sequencial; sem acesso aleatorio a bloco isolado sem
  avancar o RNG). Payload da variante conta a seed guardada uma vez
  (uint64, 8 B) alem do header fixo de 16 B; sinais = 0 B.
  (Se os sinais fossem guardados por grupo seriam 16 bit=2 B/grupo,
  +10% sobre os 20 B/grupo do baseline: fora do orcamento, nao usado.)
- Payload contado por inteiro, construido em bytes: header 16 B
  (+8 B seed na variante) + vetores small FP32 + codigos int8 +
  escalas FP32 por grupo, identico nos dois lados fora a seed.
- Protocolo: configs 8x128, 4x256, 8x256 (layers x hidden), heads4,
  mlp=2*hidden, seq16, batch1, seed23 dos pesos/entrada, group16,
  referencia FP32 de attention_core; determinismo = 3 forwards
  bit-identicos + payload re-encodado com hash identico + sinais
  regenerados identicos. Autoteste: ortogonalidade de H/4 e
  roundtrip sem quantizacao (erro ~1e-7) antes de medir.
PASS: RMS rel <=1,00% E payload <= baseline*1,05 E determinismo E
NaN/Inf 0, simultaneo nas 3 configs. Senao KILL.
Local/sintetico, sem gate, sem download/push/merge.
"""
import hashlib, json, os
import numpy as np
import attention_core as ac

HERE = os.path.dirname(os.path.abspath(__file__))
GROUP, SEQ, SEED = 16, 16, 23
HADAMARD_SEED = 202612270756
CONFIGS = [(8, 128), (4, 256), (8, 256)]
TENSORS = ["qkv", "attn_out", "mlp_in", "mlp_out"]

def hadamard16():
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < GROUP:
        h = np.block([[h, h], [h, -h]]).astype(np.float32)
    return h  # entradas +-1; ortogonal normalizada = h/4

H = hadamard16()

def draw_signs(rng, rows, cols):
    ng = cols // GROUP
    return (rng.integers(0, 2, size=(rows, ng, GROUP),
                         dtype=np.int8) * 2 - 1).astype(np.float32)

def quant_groups(g):
    """g (rows,ng,16) -> codes int8, scales FP32, dequant."""
    scales = (np.abs(g).max(axis=2) / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    codes = np.clip(np.rint(g / scales[:, :, None]),
                    -127, 127).astype(np.int8)
    return codes, scales, codes.astype(np.float32) * scales[:, :, None]

def encode(layers_w, variant):
    """Retorna (payload_bytes, lista de (codes,scales) por layer/tensor)."""
    payload = bytearray(16)  # header fixo
    if variant:
        payload += np.uint64(HADAMARD_SEED).tobytes()  # seed guardada 1x
    rng = np.random.default_rng(HADAMARD_SEED) if variant else None
    encoded = []
    for L in layers_w:
        for k in ac.SMALL_SIZES(L["attn_out"].shape[0], L["mlp_in"].shape[0]):
            payload += L[k].astype(np.float32).tobytes()
        enc = {}
        for t in TENSORS:
            W = L[t]; rows, cols = W.shape; ng = cols // GROUP
            g = W.reshape(rows, ng, GROUP)
            if variant:
                s = draw_signs(rng, rows, cols)
                g = (g * s) @ H.T / np.float32(4.0)  # y = H(s.x)/4
            codes, scales, _ = quant_groups(g)
            payload += codes.tobytes() + scales.tobytes()
            enc[t] = (codes, scales, W.shape)
        encoded.append(enc)
    return bytes(payload), encoded

def decode(layers_w, encoded, variant):
    """Reconstroi pesos; sinais regenerados da seed na mesma ordem."""
    rng = np.random.default_rng(HADAMARD_SEED) if variant else None
    out, sign_hashes = [], []
    for L, enc in zip(layers_w, encoded):
        R = dict(L)
        for t in TENSORS:
            codes, scales, shape = enc[t]
            rows, cols = shape; ng = cols // GROUP
            g = codes.astype(np.float32) * scales[:, :, None]
            if variant:
                s = draw_signs(rng, rows, cols)
                sign_hashes.append(hashlib.sha256(s.tobytes()).hexdigest())
                g = s * (g @ H.T / np.float32(4.0))  # xhat = s.(H yhat)/4
            R[t] = g.reshape(shape)
        out.append(R)
    return out, sign_hashes

def sign_hashes_encode(layers_w):
    rng = np.random.default_rng(HADAMARD_SEED)
    return [hashlib.sha256(
        draw_signs(rng, L[t].shape[0], L[t].shape[1]).tobytes()).hexdigest()
        for L in layers_w for t in TENSORS]

def autoteste():
    ortho = float(np.abs((H / 4.0) @ (H / 4.0).T
                         - np.eye(GROUP, dtype=np.float32)).max())
    rng = np.random.default_rng(1)
    x = rng.standard_normal((64, GROUP)).astype(np.float32)
    s = (rng.integers(0, 2, size=x.shape, dtype=np.int8) * 2 - 1
         ).astype(np.float32)
    y = (x * s) @ H.T / np.float32(4.0)
    x2 = s * (y @ H.T / np.float32(4.0))
    roundtrip = float(np.abs(x2 - x).max())
    assert ortho == 0.0 and roundtrip < 1e-6, (ortho, roundtrip)
    return {"ortogonalidade_max_erro": ortho,
            "roundtrip_sem_quant_max_erro": roundtrip, "passou": True}

def run_config(layers, hidden):
    mlp = 2 * hidden
    fp = ac.gen_fp(layers, hidden, mlp, SEED)
    x0 = ac.gen_input(SEQ, hidden, SEED)
    ref = ac.fp_reference(fp, x0, heads=4)
    res = {"layers": layers, "hidden": hidden, "mlp": mlp, "heads": 4,
           "seq": SEQ, "seed": SEED, "group": GROUP,
           "hadamard_seed": HADAMARD_SEED}
    for name, variant in [("baseline", False), ("hadamard", True)]:
        payload, encoded = encode(fp, variant)
        payload2, _ = encode(fp, variant)
        recon, hashes_dec = decode(fp, encoded, variant)
        hashes, y = set(), None
        for _ in range(3):
            y = ac.fp_reference(recon, x0, heads=4)
            hashes.add(hashlib.sha256(y.tobytes()).hexdigest())
        rms = float(np.sqrt(np.mean((y - ref) ** 2)) /
                    np.sqrt(np.mean(ref ** 2)))
        # diagnostico (nao entra no PASS): erro relativo dos pesos
        num = den = 0.0
        for L, R in zip(fp, recon):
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
            res[name]["sinais_regenerados_iguais"] = \
                hashes_dec == sign_hashes_encode(fp)
            res[name]["seed_bytes_guardados"] = 8
            res[name]["sinais_bytes_guardados"] = 0
    v, b = res["hadamard"], res["baseline"]
    res["payload_razao_vs_baseline"] = v["payload_bytes"] / b["payload_bytes"]
    res["checks"] = {
        "rms_rel<=0.01": v["rms_rel"] <= 0.01,
        "payload<=baseline*1.05": res["payload_razao_vs_baseline"] <= 1.05,
        "determinismo": v["hashes_unicos_3x"] == 1 and
                        v["payload_hash_reencode_igual"] and
                        v["sinais_regenerados_iguais"],
        "zero_nan_inf": v["nan"] == v["inf"] == 0}
    res["verdict"] = "PASS" if all(res["checks"].values()) else "KILL"
    return res

def main():
    auto = autoteste()
    configs = [run_config(l, h) for l, h in CONFIGS]
    verdict = "PASS" if all(c["verdict"] == "PASS" for c in configs) else "KILL"
    out = {"verdict": verdict, "escopo": "local/sintetico, sem gate",
           "pre_registro": __doc__, "autoteste": auto, "configs": configs}
    with open(os.path.join(HERE, "resultado_hadamard.json"), "w") as f:
        json.dump(out, f, indent=2)
    linhas = ["# Rotacao Hadamard aleatoria por grupo antes do INT8 (g16)",
              "", f"Veredito local/sintetico (sem gate): **{verdict}**", "",
              "Unica variavel vs baseline simetrico g16: y=H(s.x)/4 por "
              "grupo de 16 (H Sylvester, s sinais +-1 por grupo da seed "
              f"fixa {HADAMARD_SEED}, regenerados no decode, 0 B "
              "guardados; seed 8 B uma vez). Mesma regra INT8/escalas.", "",
              f"Autoteste: ortogonalidade erro "
              f"{auto['ortogonalidade_max_erro']}, roundtrip sem quant "
              f"{auto['roundtrip_sem_quant_max_erro']:.2e} -> passou.", ""]
    for c in configs:
        v, b = c["hadamard"], c["baseline"]
        linhas.append(
            f"- {c['layers']}x{c['hidden']}: RMS {v['rms_rel_pct']:.4f}% "
            f"(baseline {b['rms_rel_pct']:.4f}%, limite 1,00%); peso RMS "
            f"{v['peso_rms_rel_pct']:.4f}% (baseline "
            f"{b['peso_rms_rel_pct']:.4f}%); payload {v['payload_bytes']} B "
            f"vs {b['payload_bytes']} B "
            f"({c['payload_razao_vs_baseline']:.6f}x, limite 1,05x); "
            f"determinismo {c['checks']['determinismo']}, "
            f"NaN/Inf {v['nan']}/{v['inf']} -> {c['verdict']}.")
    linhas += ["", "Formula/contagem completas no pre-registro de "
               "`resultado_hadamard.json` e no docstring de "
               "`benchmark_hadamard.py`."]
    with open(os.path.join(HERE, "resumo_hadamard.md"), "w") as f:
        f.write("\n".join(linhas) + "\n")
    print("autoteste", auto)
    for c in configs:
        v, b = c["hadamard"], c["baseline"]
        print(c["layers"], "x", c["hidden"], "rms%", v["rms_rel_pct"],
              "base%", b["rms_rel_pct"], "peso%", v["peso_rms_rel_pct"],
              "base_peso%", b["peso_rms_rel_pct"], "payload_x",
              round(c["payload_razao_vs_baseline"], 6), c["checks"],
              c["verdict"])
    print("verdict", verdict)

if __name__ == "__main__":
    main()
