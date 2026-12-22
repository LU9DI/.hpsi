#!/usr/bin/env python3
"""Testes gate OWQ+hier4. Rodar: python3 test_gate_owq.py (ou pytest).
Sem rede, sem modelo pesado, CPU."""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smoke_codebook as sc
import gate_owq as g

BE = sc.Backend("cpu")
ARGS = argparse.Namespace(train_vectors=8000, kmeans_iters=6,
                          owq_frac=0.005)


def test_accounting_exato_fecha_teto_e_gate():
    a = g.accounting_owq()
    soma = sum(a[k] for k in a if k.endswith("_bytes")
               and k != "artifact_bytes")
    assert soma == a["artifact_bytes"], (soma, a)
    assert abs(a["bpw"] - 4.2124) < 0.001, a["bpw"]  # nominal 4,211+metadados
    assert a["bpw"] <= 4.25 and a["fecha_teto"] is True
    assert a["compressao_vs_bf16"] >= 3.50 and a["fecha_compressao"] is True
    assert abs(a["compressao_vs_bf16"] - 3.798) < 0.01
    # 1% estoura o teto (proxy CPU): accounting tem que mostrar
    assert g.accounting_owq(0.01)["bpw"] > 4.25


def test_salientes_sao_top_score_e_exatas_no_decode():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((128, 512)) * 0.02).astype(np.float32)
    x = rng.standard_normal((512, 512)).astype(np.float32)
    x[:, 7] *= 20; w[:, 7] *= 5          # canal outlier plantado
    sal = g.salient_cols(w, x, 0.005)
    assert len(sal) == 3 and 7 in sal     # round(0,005*512)=3
    signs = sc.signs_for("t", 512)
    for mode in ("override", "residual"):
        art = g.encode_owq(w, signs, sal, BE, np.random.default_rng(1),
                           mode, 8000, 6)
        rec = g.decode_owq(art, signs)
        # salientes exatas a menos do arredondamento BF16
        assert np.allclose(rec[:, sal], w[:, sal], rtol=0.01), mode
        assert np.linalg.norm(w - rec) / np.linalg.norm(w) < 0.15, mode


def test_artefato_roundtrip_e_bytes():
    rng = np.random.default_rng(2)
    w = (rng.standard_normal((1024, 512)) * 0.02).astype(np.float32)
    signs = sc.signs_for("t", 512)
    sal = np.array([3, 100, 511])
    art = g.encode_owq(w, signs, sal, BE, np.random.default_rng(3),
                       "residual", 8000, 6)
    rec1 = g.decode_owq(art, signs)
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.npz")
        g._save_art(art, p)
        z = np.load(p)
        art2 = {k: z[k] for k in z.files}
        assert os.path.getsize(p) >= g.artifact_bytes(art)  # zip overhead
    rec2 = g.decode_owq(art2, signs)
    assert np.array_equal(rec1, rec2)
    # bytes da matriz ~ bpw local: indices 4,0 + hier4 ~0,13 + salientes
    bpw_local = g.artifact_bytes(art) * 8 / w.size
    assert 4.0 < bpw_local < 4.6, bpw_local


def test_hier4_pack_unpack_igual_rvq():
    rng = np.random.default_rng(4)
    wr = (rng.standard_normal((64, 512)) * 0.02).astype(np.float32)
    wr[:, :32] *= 8                       # bloco fora da faixa +-1,4 log2
    row16, packed = g._pack_hier4(wr)
    got = g._unpack_hier4(row16, packed, 512)
    want = sc.RVQ(scale_mode="hier4")._scales(wr)
    assert np.allclose(got, want, rtol=1e-6)


def test_owq_vence_hier4_em_outlier_sintetico():
    # mesmo desenho do proxy CPU: canais outlier amplificados
    rng = np.random.default_rng(5)
    w = (rng.standard_normal((128, 512)) * 0.02).astype(np.float32)
    x = rng.standard_normal((1024, 512)).astype(np.float32)
    sal_true = rng.choice(512, size=5, replace=False)
    x[:, sal_true] *= 8; w[:, sal_true] *= 3
    signs = sc.signs_for("t", 512)
    proxies = {}
    for m in ("hier4", "owq_override", "owq_residual"):
        rec, _, _ = g.quantize_method(w, x, signs, BE,
                                      np.random.default_rng(6), m, ARGS)
        proxies[m] = sc.metrics(w, rec, x, BE)["proxy_hessiano"]
    assert proxies["owq_override"] < proxies["hier4"], proxies
    assert proxies["owq_residual"] < proxies["hier4"], proxies


def test_ppl_identidade_e_penalidade():
    rng = np.random.default_rng(7)
    hidden = [rng.standard_normal((64, 32)).astype(np.float32)]
    ids = [rng.integers(0, 100, 64)]
    lm = (rng.standard_normal((100, 32)) * 0.1).astype(np.float32)
    norm = np.ones(32, np.float32)
    p1, n = g._ppl_from_hidden(hidden, ids, norm, lm, BE, 1e-6)
    p2, _ = g._ppl_from_hidden(hidden, ids, norm, lm * 0, BE, 1e-6)
    assert n == 63 and abs(p2 - 100.0) < 1.0   # logits zero -> PPL=vocab
    assert p1 > 0


def test_dry_run_json_schema_e_final_go_false():
    here = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "r.json")
        subprocess.run([sys.executable, os.path.join(here, "gate_owq.py"),
                        "--dry-run", "--out", out], check=True,
                       capture_output=True, text=True, timeout=900,
                       cwd=d)
        r = json.load(open(out))
    assert r["modo"] == "dry_run_sintetico_cpu"
    s, f = r["smoke"], r["full_mini"]
    assert len([x for x in s["projecoes"] if "metodos" in x]) == 14
    assert s["accounting_14b"]["bpw"] <= 4.25
    assert s["final_go"] is False and f["final_go"] is False
    assert f["gate"]["resultado"] in ("GATE_PASS", "GATE_FAIL")
    assert f["ppl_bf16"] > 0 and f["ppl_quantizado"] > 0
    assert len(f["camadas"]) == 2


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print(f"OK {fn.__name__}")
    print(f"{len(fns)}/{len(fns)} testes passaram")
