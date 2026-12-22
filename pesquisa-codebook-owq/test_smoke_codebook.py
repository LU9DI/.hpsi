#!/usr/bin/env python3
"""Testes do smoke codebook HPSI. Rodar: python3 test_smoke_codebook.py
(tambem compativel com pytest). Sem rede, sem modelo pesado."""
import json, os, struct, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smoke_codebook as sc

BE = sc.Backend("cpu")


def test_fwht_inversa_e_ortogonal():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 512)).astype(np.float32)
    y = sc.fwht_blocks(x, 256)
    assert np.allclose(sc.fwht_blocks(y, 256), x, atol=1e-5)
    assert abs(np.linalg.norm(y) - np.linalg.norm(x)) < 1e-3
    s = sc.signs_for("0.q_proj", 512)
    assert np.allclose(sc.rht_inv(sc.rht(x, s), s), x, atol=1e-5)
    assert np.array_equal(s, sc.signs_for("0.q_proj", 512))  # deterministico
    assert not np.array_equal(s, sc.signs_for("0.k_proj", 512))


def test_orcamento_14b():
    a = sc.accounting_14b()
    assert 3.50 <= a["compressao_vs_bf16"] <= 3.60, a
    assert a["alvo_3_50_3_60x"] is True
    assert a["estoura_teto_4_25bpw"] is True  # tensao declarada, nao escondida
    assert 4.44 <= a["bpw"] <= 4.58
    soma = (a["indices_bytes"] + a["escalas_bytes"] + a["sinais_rht_bytes"]
            + a["codebooks_bytes"] + a["nao_quantizados_bytes"])
    assert soma == a["artifact_bytes"]


def test_rvq_erro_cai_com_stages():
    rng = np.random.default_rng(1)
    w = (rng.standard_normal((256, 256)) * 0.02).astype(np.float32)
    signs = sc.signs_for("t", 256)
    errs = []
    for stages in (1, 2, 4):
        rec, _ = sc.vq_quantize(w, signs, BE, np.random.default_rng(7),
                                stages=stages, train_vectors=20000, iters=10)
        errs.append(float(np.linalg.norm(w - rec) / np.linalg.norm(w)))
    assert errs[0] > errs[1] > errs[2], errs
    assert errs[2] < 0.15, errs  # 4 indices dim8 ~ rel_fro baixo


def test_ldlq_nao_piora_proxy_vs_rtn():
    rng = np.random.default_rng(1)
    a = np.eye(256, dtype=np.float32) \
        + 0.6 * rng.standard_normal((256, 256)).astype(np.float32) / 16
    x = (rng.standard_normal((4096, 256)) @ a).astype(np.float32)
    w = (rng.standard_normal((256, 256)) * 0.02).astype(np.float32)
    signs = sc.signs_for("t", 256)
    h_rot = sc.rotate_hessian(x.T @ x / len(x), signs)
    p_rtn = sc.metrics(w, sc.rtn_int4(w, signs), x, BE)["proxy_hessiano"]
    p_ldlq = sc.metrics(w, sc.ldlq_int4(w, signs, h_rot, BE), x,
                        BE)["proxy_hessiano"]
    assert p_ldlq <= p_rtn * 1.05, (p_rtn, p_ldlq)


def test_vq_feedback_identidade_igual_plain():
    rng = np.random.default_rng(2)
    w = (rng.standard_normal((128, 256)) * 0.02).astype(np.float32)
    signs = sc.signs_for("t", 256)
    h_rot = sc.rotate_hessian(np.eye(256, dtype=np.float32), signs)
    r1, _ = sc.vq_quantize(w, signs, BE, np.random.default_rng(3),
                           train_vectors=10000, iters=8)
    r2, _ = sc.vq_quantize(w, signs, BE, np.random.default_rng(3),
                           train_vectors=10000, iters=8,
                           h_rot=h_rot, ldlq_feedback=True)
    assert np.allclose(r1, r2, atol=1e-6)


def test_safetensors_roundtrip():
    w = (np.random.default_rng(0).standard_normal((4, 8)) * 0.1
         ).astype(np.float32)
    bf16 = (w.view(np.uint32) >> 16).astype(np.uint16)
    hdr = {"model.layers.0.self_attn.q_proj.weight":
           {"dtype": "BF16", "shape": [4, 8],
            "data_offsets": [0, bf16.nbytes]}}
    hb = json.dumps(hdr).encode()
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "model.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(hb)) + hb + bf16.tobytes())
        got = sc.SafeTensorsDir(d).tensor(
            "model.layers.0.self_attn.q_proj.weight")
    assert got.shape == (4, 8)
    assert np.allclose(got, w, atol=0.01)


def test_dry_run_json():
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.json")
        subprocess.run([sys.executable,
                        os.path.join(here, "smoke_codebook.py"),
                        "--dry-run", "--layers", "0", "--out", out],
                       check=True, capture_output=True, text=True,
                       timeout=300)
        r = json.load(open(out))
    assert r["modo"] == "dry_run_sintetico"
    assert len(r["projecoes"]) == 7
    assert r["erro_hidden_por_camada"] and \
        0 < r["erro_hidden_por_camada"][0]["erro_hidden_rel_fro"] < 1
    assert r["orcamento_14b"]["estoura_teto_4_25bpw"] is True
    assert r["dense_bytes_materialized_modelo_inteiro"] == 0
    for row in r["projecoes"]:
        assert row["vq"]["proxy_hessiano"] > 0
        assert "vantagem_proxy_vq_vs_ldlq_int4_x" in row


def test_orcamento_variantes_fecham_teto_4_25():
    # sweep_bpw.py 2026-12-22: escala e o desperdicio, nao os indices
    a = sc.accounting_14b(stages=4, dim=8, size=256, scale_block=128)
    assert a["bpw"] <= 4.25 and a["estoura_teto_4_25bpw"] is False, a
    assert abs(a["bpw"] - 4.1288) < 0.001, a
    b = sc.accounting_14b(stages=8, dim=16, size=256, scale_block=128)
    assert b["bpw"] <= 4.25 and abs(b["bpw"] - 4.1377) < 0.001, b


def test_scale_modes_fecham_teto_e_quantizam():
    for mode, sb, bpw in [("fp8", 64, 4.1288), ("hier4", 32, 4.1311)]:
        a = sc.accounting_14b(scale_block=sb, scale_mode=mode)
        assert a["bpw"] <= 4.25 and abs(a["bpw"] - bpw) < 0.001, a
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((256, 512)) * 0.02).astype(np.float32)
    s = sc.signs_for("t", 512)
    for mode, sb in [("fp8", 64), ("hier4", 32)]:
        rec, _ = sc.vq_quantize(w, s, BE, np.random.default_rng(1),
                                scale_block=sb, scale_mode=mode,
                                train_vectors=20000, iters=8)
        assert np.linalg.norm(w - rec) / np.linalg.norm(w) < 0.15, mode


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"OK {fn.__name__}")
    print(f"{len(fns)}/{len(fns)} testes passaram")

