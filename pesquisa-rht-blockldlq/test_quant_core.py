# Teste local (numpy, sem GPU) do nucleo nova familia.
# Nao prova PPL de nenhum modelo: prova mecanica, contabilidade e
# que LDLQ+RHT bate RTN no proxy Hessiano em regime com outliers.
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import quant_core as qc

rng = np.random.default_rng(20261221)
res = {}

# 1) RHT inversa exata + ortogonalidade (norma preservada)
x = rng.standard_normal((37, 512)).astype(np.float32) * 0.02
signs = np.where(rng.random(512) < 0.5, -1.0, 1.0).astype(np.float32)
xr = qc.rht(np, x, signs)
back = qc.rht_inverse(np, xr, signs)
assert np.abs(back - x).max() < 1e-6, np.abs(back - x).max()
assert abs(np.linalg.norm(xr) - np.linalg.norm(x)) < 1e-4
res["rht_inverse_max_err"] = float(np.abs(back - x).max())

# 2) Hessiana rotacionada == Had D H D Had explicito (bloco 256, 512 cols)
#    e equivalencia de objetivo: tr(E H E^T) == tr(E_r H_r E_r^T)
A = rng.standard_normal((512, 512)).astype(np.float32)
H = (A.T @ A / 512 + 0.05 * np.eye(512)).astype(np.float32)
Hr = qc.rotate_hessian(np, H, signs)
E = rng.standard_normal((16, 512)).astype(np.float32) * 0.01
Er = qc.rht(np, E, signs)
obj = float(np.trace(E @ H @ E.T))
obj_r = float(np.trace(Er @ Hr @ Er.T))
assert abs(obj - obj_r) / obj < 1e-4, (obj, obj_r)
res["hessian_objective_rel_err"] = abs(obj - obj_r) / obj

# 3) LDLQ+RHT vs RTN+RHT vs RTN sem rotacao, proxy Hessiano.
#    Regime: ativacoes com canais outlier (diag H ate 100x) e pesos
#    gaussianos -- o regime em que rotacao+feedback tem que ganhar.
rows, cols = 256, 1024
W = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
act_scale = np.exp(rng.standard_normal(cols) * 1.2).astype(np.float32)
X = (rng.standard_normal((4096, cols)) * act_scale).astype(np.float32)
H = (X.T @ X / X.shape[0]).astype(np.float32)
signs = np.where(rng.random(cols) < 0.5, -1.0, 1.0).astype(np.float32)


def proxy_of(rec):
    E = (W - rec).astype(np.float64)
    return float(((E @ H.astype(np.float64)) * E).sum()
                 / ((W.astype(np.float64) @ H.astype(np.float64))
                    * W.astype(np.float64)).sum())


codes, scales, rec_ldlq, info = qc.block_ldlq_int4_rht(
    np, W.copy(), H.copy(), signs, want_proxy=True)
assert codes is not None and codes.min() >= -8 and codes.max() <= 7
_, _, rec_rtn_rht = qc.rtn_int4_rht(np, W.copy(), signs)
ones = np.ones(cols, dtype=np.float32)
_, _, rec_rtn_plain = qc.rtn_int4_rht(np, W.copy(), ones)
p_ldlq, p_rtn_rht, p_plain = proxy_of(rec_ldlq), proxy_of(rec_rtn_rht), \
    proxy_of(rec_rtn_plain)
# proxy interno (espaco rotacionado) == proxy externo (original)
assert abs(info["proxy"] - p_ldlq) / p_ldlq < 1e-3, (info["proxy"], p_ldlq)
assert p_ldlq < p_rtn_rht, (p_ldlq, p_rtn_rht)
assert p_ldlq < p_plain, (p_ldlq, p_plain)
res["proxy_ldlq_rht"] = p_ldlq
res["proxy_rtn_rht"] = p_rtn_rht
res["proxy_rtn_sem_rotacao"] = p_plain
res["ganho_ldlq_vs_rtn_rht_x"] = p_rtn_rht / p_ldlq
res["damp_used"] = info["damp_used"]

# 4) grade final idempotente: requantizar codes x escalas (rotacionado)
#    com as mesmas escalas devolve os mesmos codigos
s_col = np.repeat(scales, qc.GROUP, axis=1)
rec_rot = codes.astype(np.float32) * s_col
again = np.clip(np.round(rec_rot / s_col), -8, 7).astype(np.int8)
assert np.array_equal(again, codes)
# escalas sao fp16 exatas
assert np.array_equal(scales, scales.astype(np.float16).astype(np.float32))

# 5) pack/unpack round-trip exato
packed = qc.pack_codes(codes)
assert len(packed) == math.ceil(codes.size * 4 / 8)
assert np.array_equal(qc.unpack_codes(packed, rows, cols), codes)
res["pack_bytes"] = len(packed)

# 6) contabilidade dos 3 modelos do teste decisivo: bpw <= 4,25 e
#    compressao >= 3,50x (gate de bytes com folga, antes de rodar)
MODELS = {
    "Qwen/Qwen2.5-14B": dict(hidden=5120, inter=13824, layers=48,
                              vocab=152064, kv_dim=1024, qkv_bias=True),
    "meta-llama/Llama-3.1-8B": dict(hidden=4096, inter=14336, layers=32,
                                    vocab=128256, kv_dim=1024,
                                    qkv_bias=False),
    "meta-llama/Llama-2-13b-hf": dict(hidden=5120, inter=13824, layers=40,
                                      vocab=32000, kv_dim=5120,
                                      qkv_bias=False),
}
res["accounting"] = {}
for name, cfg in MODELS.items():
    acc = qc.model_accounting(**cfg)
    assert acc["bpw"] <= 4.25, (name, acc)
    assert acc["compression_vs_bf16"] >= 3.50, (name, acc)
    res["accounting"][name] = acc
    print(name, f"params={acc['params']/1e9:.3f}B",
          f"artefato={acc['artifact_bytes']/1e9:.3f}GB",
          f"bpw={acc['bpw']:.4f}",
          f"compressao={acc['compression_vs_bf16']:.4f}x")

# 7) determinismo: mesma entrada, mesmos codigos
c2, s2, _, _ = qc.block_ldlq_int4_rht(np, W.copy(), H.copy(), signs)
assert np.array_equal(c2, codes) and np.array_equal(s2, scales)

print(json.dumps(res, indent=1))
Path(__file__).with_name("results_local.json").write_text(
    json.dumps(res, indent=1))
print("OK test_quant_core")
