#!/usr/bin/env python3
"""Teste sintetico CPU do pacote bits-mistos. PASS/FAIL com numeros.
Sem GPU, sem rede, sem tocar nos pacotes originais."""
import json
import numpy as np
import alocador as al
import quant_misto as qm
import sensibilidade as sens

rng = np.random.default_rng(20261225)
res = {}

# 1) Contabilidade reproduz os totais conhecidos do v5 (sintetico PASS)
conta4 = al.contabilidade(al.alocacao_uniforme(4, 128))
res["params_total"] = conta4["params_total"]
res["uniforme_int4g128_bytes"] = conta4["bytes_quant_total"]
res["uniforme_int4g128_x"] = conta4["compressao_total"]
assert conta4["params_total"] == 14770033664
assert conta4["bytes_quant_total"] == 7847815168  # kaggle-v5 sintetico
assert abs(conta4["compressao_total"] - 3.7641135393264147) < 1e-9

# 2) Prior B1 fecha alvo >=3,55x com margem sobre o gate 3,50x
conta_b1 = al.contabilidade(al.alocacao_prior_b1())
res["b1_bytes"] = conta_b1["bytes_quant_total"]
res["b1_x"] = conta_b1["compressao_total"]
res["b1_bpw_total"] = conta_b1["bpw_total_equivalente"]
res["b1_margem_bytes_vs_gate"] = conta_b1["margem_bytes_vs_gate"]
assert conta_b1["gate_compressao_total"] and conta_b1["alvo_desenho_ok"]
assert conta_b1["margem_bytes_vs_gate"] > 100_000_000

# 3) Alocador por sensibilidade: dano concentrado -> protege o quente,
#    respeita teto do alvo e gate; dano ausente -> erro explicito
dano = {(l, p): 1e-4 for l in range(48) for p in al.PROJ}
for l in range(48):
    dano[(l, "down_proj")] = 5e-3
dano[(0, "down_proj")] = 5e-2
aloc_s, conta_s = al.alocar_por_sensibilidade(dano)
res["sens_x"] = conta_s["compressao_total"]
res["sens_down_l0"] = aloc_s[(0, "down_proj")]
res["sens_gate_l20"] = aloc_s[(20, "gate_proj")]
assert conta_s["compressao_total"] >= al.ALVO_X
assert aloc_s[(0, "down_proj")][0] >= 6  # componente quente protegido
assert aloc_s[(20, "gate_proj")][0] <= 4  # frio nao rouba bits
try:
    al.alocar_por_sensibilidade({(0, "q_proj"): 1.0})
    raise AssertionError("devia ter levantado por dano ausente")
except ValueError:
    res["dano_ausente_aborta"] = True

# 4) Pack/unpack bitstream roundtrip bits 3/4/6/8 + bytes exatos
for bits in (3, 4, 6, 8):
    codes = rng.integers(0, 2 ** bits, size=(16, 5120), dtype=np.uint8)
    packed = qm.empacotar(codes, bits)
    assert packed.nbytes == 16 * 5120 * bits // 8
    assert np.array_equal(qm.desempacotar(packed, 5120, bits), codes)
    res[f"pack_int{bits}_bytes_linha"] = packed.shape[1]

# 5) GPTQ+CD bits mistos bate RTN no proxy (sintetico com outlier)
out, inn, n = 256, 512, 4096
X = rng.standard_normal((n, inn)).astype(np.float32)
X[:, ::64] *= 8.0  # canais outlier, estilo down_proj
H = (X.T @ X) / n
W = (rng.standard_normal((out, inn)) * 0.02).astype(np.float32)
for bits, group in ((3, 128), (4, 128), (6, 128), (4, 32)):
    _, _, _, rec_rtn, = qm.quantizar_rtn(W, bits, group)
    _, _, _, rec_g, stats = qm.gptq_cd(W, H, bits, group)
    p_rtn = sens.metricas_projecao(W, rec_rtn, H)["proxy_hessiano"]
    p_g = sens.metricas_projecao(W, rec_g, H)["proxy_hessiano"]
    res[f"proxy_int{bits}g{group}"] = {"rtn": p_rtn, "gptq_cd": p_g,
                                       "razao": p_g / p_rtn}
    assert p_g < p_rtn, (bits, group, p_g, p_rtn)
# mais bits = menos erro (monotonia basica do formato)
assert (res["proxy_int6g128"]["gptq_cd"]
        < res["proxy_int4g128"]["gptq_cd"]
        < res["proxy_int3g128"]["gptq_cd"])

# 6) Instrumentacao: metricas + drift + ranking
m = sens.metricas_projecao(W, rec_g, H)
res["h_diag_max_sobre_media"] = m["h_diag_max_sobre_media"]
res["h_rank_efetivo"] = m["h_rank_efetivo"]
assert m["h_diag_max_sobre_media"] > 10  # outlier detectado
hb = rng.standard_normal((8, 128, 512)).astype(np.float32)
drift0 = sens.drift_hidden(hb, hb)
drift1 = sens.drift_hidden(hb, hb + 0.1 * rng.standard_normal(hb.shape))
assert drift0["rel_l2"] == 0.0 and abs(drift0["cosseno_medio"] - 1) < 1e-6
assert drift1["rel_l2"] > 0.05
res["drift_ruido_rel_l2"] = drift1["rel_l2"]

# 7) Triagem: mata cedo, nunca aprova
assert al.veredito_triagem("fatia", 3.0)[0] == "MATA"
assert al.veredito_triagem("fatia", 1.0)[0] == "SEGUE"
assert al.veredito_triagem("subconjunto", 12.0, 15.0)[0] == "MATA"
assert al.veredito_triagem("subconjunto", 4.0, 8.0)[0] == "COMPLETO"
assert al.veredito_triagem("subconjunto", 7.0, 15.0)[0] == "SEGUE"
# A0 v5 real (pooled +33,55 / pior +71,61) teria morrido na triagem
assert al.veredito_triagem("subconjunto", 33.55, 71.61)[0] == "MATA"
res["triagem_ok"] = True

res["status"] = "PASS_SINTETICO"
print(json.dumps(res, indent=1, default=str))
with open("resultado_sintetico.json", "w") as f:
    json.dump(res, f, indent=1, default=str)
