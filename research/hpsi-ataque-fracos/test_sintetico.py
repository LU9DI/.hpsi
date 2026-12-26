#!/usr/bin/env python3
"""Teste sintetico CPU do pacote ataque-fracos. PASS/FAIL com numeros.
Sem GPU, sem rede, sem tocar nos pacotes originais."""
import json
import numpy as np
import calibracao as cal
import contabilidade as ct
import quant_ataque as qa
import triagem as tr

rng = np.random.default_rng(20261225)
res = {}

# 1) Contabilidade reproduz os numeros conhecidos (v5 e B1)
tab = ct.tabela_cenarios()
assert tab["REF_UNIFORME_SEM_PERM"]["bytes_quant_total"] == 7_847_815_168
assert abs(tab["REF_UNIFORME_SEM_PERM"]["compressao_total"]
           - 3.7641135393264147) < 1e-9
assert tab["REF_B1_SEM_PERM"]["bytes_quant_total"] == 8_305_256_448
assert abs(tab["REF_B1_SEM_PERM"]["compressao_total"] - 3.5568) < 1e-4
res["uniforme_x"] = tab["REF_UNIFORME_SEM_PERM"]["compressao_total"]
res["b1_x"] = tab["REF_B1_SEM_PERM"]["compressao_total"]

# 2) S0-S5: fecham alvo >=3,55x COM permutacao contabilizada e
#    gate/up nunca abaixo de int4 (fortes intactos)
for nome in ("S0_CAL", "S1_DOWN5", "S2_BORDAS", "S3_EMBED_LM",
             "S4_GRUPO64", "S5_PATCH"):
    c = tab[nome]
    assert c["alvo_desenho_ok"] and c["gate_compressao_total"], nome
    assert c["gate_up_min_bits"] >= 4, nome
    assert c["permutacao_actorder_bytes"] == 4_276_224, nome
    res[nome] = {"x": c["compressao_total"],
                 "bytes": c["bytes_quant_total"],
                 "margem_gate": c["margem_bytes_vs_gate"],
                 "margem_alvo": c["margem_bytes_vs_alvo"]}
assert tab["S5_PATCH"]["patch_down"]["bytes"] == 31_463_424

# 3) Gemini literal julgado no papel: nao fecha o alvo; com down5
#    fura o gate; financiado so sacrificando gate/up (proibido)
g = tab["REF_GEMINI_LITERAL"]
assert not g["alvo_desenho_ok"] and g["margem_bytes_vs_alvo"] < 0
assert tab["REF_GEMINI_DOWN5"]["compressao_total"] < ct.GATE_X
assert tab["REF_GEMINI_FUNDED"]["gate_up_min_bits"] == 3
res["gemini_literal_x"] = g["compressao_total"]
res["gemini_literal_margem_gate"] = g["margem_bytes_vs_gate"]
res["gemini_down5_x"] = tab["REF_GEMINI_DOWN5"]["compressao_total"]

# 4) Calibracao: cotas somam 256/512, manifesto valido passa,
#    contaminado/duplicado/cota errada reprovam, split estratificado
assert sum(cal.COTAS_256.values()) == 256
assert sum(cal.COTAS_512.values()) == 512
seq_len = 64  # sintetico curto; desenho real 2048
seqs, base = [], 0
for dom, cota in cal.COTAS_256.items():
    for _ in range(cota):
        seqs.append({"dominio": dom, "fonte": "sintetico",
                     "licenca": "teste",
                     "ids": list(range(base, base + seq_len))})
        base += seq_len
ids_eval = [list(range(10_000_000, 10_000_000 + seq_len))]
ok, erros = cal.validar_manifesto(seqs, ids_eval, seq_len=seq_len)
assert ok, erros
contaminada = [dict(s) for s in seqs]
contaminada[0] = dict(seqs[0], ids=ids_eval[0])
ok, erros = cal.validar_manifesto(contaminada, ids_eval, seq_len=seq_len)
assert not ok and any("contaminada" in e for e in erros)
duplicada = [dict(s) for s in seqs]
duplicada[1] = dict(seqs[1], ids=list(seqs[0]["ids"]))
ok, erros = cal.validar_manifesto(duplicada, ids_eval, seq_len=seq_len)
assert not ok and any("duplicata" in e for e in erros)
idx_h, idx_v = cal.dividir_hessiano_heldout(seqs)
assert len(idx_h) == 224 and len(idx_v) == 32
assert not set(idx_h) & set(idx_v)
res["cal_split"] = [len(idx_h), len(idx_v)]
assert cal.gatilho_escalacao_512(1.0, 1.0)[0] is False
assert cal.gatilho_escalacao_512(1.5, 1.0)[0] is True
assert cal.selecionar_hiper(
    [{"nome": "damp_0.01", "proxy_heldout": 2.0},
     {"nome": "damp_0.001", "proxy_heldout": 1.0}])["nome"] == "damp_0.001"

# 5) Hessiano em chunks == direto
X = rng.standard_normal((5000, 128)).astype(np.float32)
H_chunk = cal.acumular_hessiano(X, chunk=777)
H_direto = ((X.T @ X) / X.shape[0]).astype(np.float32)
assert np.allclose(H_chunk, H_direto, rtol=1e-4, atol=1e-5)

# 6) Act-order + clip + patch + paridade de kernel (sintetico outlier)
out, inn, n = 256, 512, 8192
X = rng.standard_normal((n, inn)).astype(np.float32)
X[:, ::64] *= 8.0  # canais outlier, estilo down_proj
H = cal.acumular_hessiano(X)
W = (rng.standard_normal((out, inn)) * 0.02).astype(np.float32)
codes, scale, zero, perm, rec, stats = qa.gptq_cd_ataque(
    W, H, 4, 128, act_order=True, clip_search=True)
assert perm is not None and sorted(perm.tolist()) == list(range(inn))
# perm ordena por diag(H) decrescente
assert np.all(np.diff(np.diag(H)[perm]) <= 1e-6)
p_ataque = qa.proxy_hessiano(W, rec, H)
_, _, _, _, rec_sem, _ = qa.gptq_cd_ataque(
    W, H, 4, 128, act_order=False, clip_search=False)
p_sem = qa.proxy_hessiano(W, rec_sem, H)
res["proxy_ataque"] = p_ataque
res["proxy_sem_actorder_clip"] = p_sem
res["proxy_razao_ataque"] = p_ataque / p_sem
# clip search nunca piora o MSE de RTN (grade inclui 1,0)
s_clip, z_clip = qa.escalas_clip_search(W, 4, 128)
s_puro, z_puro = qa._escalas_brutas(W, 4, 128, 1.0)
def mse_rtn(scale, zero):
    niveis = 15
    g = W.reshape(out, -1, 128)
    q = np.round(g / scale[:, :, None] + zero[:, :, None]).clip(0, niveis)
    rec_ = (q - zero[:, :, None]) * scale[:, :, None]
    return float(np.sum((g - rec_) ** 2))
assert mse_rtn(s_clip, z_clip) <= mse_rtn(s_puro, z_puro) + 1e-12
res["clip_mse_razao"] = mse_rtn(s_clip, z_clip) / mse_rtn(s_puro, z_puro)
# patch das colunas quentes corta o proxy
idx, colunas, _ = qa.selecionar_patch(W, rec, H, 16)
rec_patch = qa.dequantizar_referencia(codes, scale, zero, 128,
                                      perm=perm, patch=(idx, colunas))
p_patch = qa.proxy_hessiano(W, rec_patch, H)
res["proxy_patch16"] = p_patch
res["patch_melhora_frac"] = 1 - p_patch / p_ataque
assert p_patch < p_ataque
# paridade: kernel-sim bit-igual a referencia, com perm+patch
sim = qa.dequantizar_kernel_sim(codes, scale, zero, 128, perm=perm,
                                patch=(idx, colunas), chunk_linhas=37)
assert np.array_equal(sim, rec_patch)
# pack/unpack roundtrip bits 3/4/5/6/8, bytes exatos
for bits in (3, 4, 5, 6, 8):
    c_ = rng.integers(0, 2 ** bits, size=(16, 5120), dtype=np.uint8)
    packed = qa.empacotar(c_, bits)
    assert packed.nbytes == 16 * 5120 * bits // 8
    assert np.array_equal(qa.desempacotar(packed, 5120, bits), c_)
res["paridade_kernel_ok"] = True

# 7) Triagem/kill: mata cedo, nunca aprova, orcamento aborta
assert tr.veredito_fatia(2.5)[0] == "MATA"
assert tr.veredito_fatia(1.0)[0] == "SEGUE"
assert tr.veredito_fatia_embed_lm(0.3, 0.1)[0] == "ALAVANCA_MORTA"
assert tr.veredito_fatia_embed_lm(3.0, 2.5)[0] == "MATA"
assert tr.veredito_fatia_embed_lm(3.0, 1.0)[0] == "SEGUE"
assert tr.veredito_subconjunto(33.55, 71.61)[0] == "MATA"  # A0 real
assert tr.veredito_subconjunto(4.0, 8.0)[0] == "COMPLETO"
assert tr.veredito_subconjunto(7.0, 15.0)[0] == "SEGUE"
assert tr.veredito_actorder(1.0, 1.5, 0.9, 1.0)[0] == "MANTER"
assert tr.veredito_actorder(1.49, 1.5, 0.99, 1.0)[0] == "DESCARTAR"
assert tr.orcamento_ok("fatia", 61, 61)[0] is False
assert tr.orcamento_ok("completo", 400, 601)[0] is False
assert tr.orcamento_ok("completo", 400, 590)[0] is True
assert len(tr.CAMADAS_SUBCONJUNTO) == 12
est = tr.estimativas_flops()
res["estimativas"] = est
assert est["tokens_cal"] == 524_288
assert tr.TETOS_MINUTOS["pacote_total"] == 600  # 10 h de 30 h

res["status"] = "PASS_SINTETICO"
print(json.dumps(res, indent=1, default=str))
with open("resultado_sintetico.json", "w") as f:
    json.dump(res, f, indent=1, default=str)
