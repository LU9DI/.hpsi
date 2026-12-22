#!/usr/bin/env python3
"""Testes kernel direto OWQ+RVQ hier4 (dense=0). CPU, sem rede.
Rodar: python3 test_kernel_direto.py (ou pytest)."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import smoke_codebook as sc
import gate_owq as g
import kernel_direto as kd

BE = sc.Backend("cpu")


def _art(rows=128, cols=512, mode="residual", seed=0, outlier=True):
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((rows, cols)) * 0.02).astype(np.float32)
    x_cal = rng.standard_normal((512, cols)).astype(np.float32)
    if outlier:
        sal_true = rng.choice(cols, size=4, replace=False)
        x_cal[:, sal_true] *= 10; w[:, sal_true] *= 4
    sal = g.salient_cols(w, x_cal, 0.005)
    signs = sc.signs_for(f"t{seed}", cols)
    art = g.encode_owq(w, signs, sal, BE, np.random.default_rng(seed + 1),
                       mode, train_vectors=4000, iters=4)
    return w, art, signs


def test_matvec_direto_igual_decode_denso_override_e_residual():
    for mode in ("override", "residual"):
        _, art, signs = _art(mode=mode, seed=1)
        prep = kd.prepare(art, signs)
        rng = np.random.default_rng(9)
        x = rng.standard_normal(512).astype(np.float32)
        want = g.decode_owq(art, signs) @ x     # referência densa (teste)
        for got in (kd.matvec_numpy(prep, x),):
            rel = np.linalg.norm(got - want) / np.linalg.norm(want)
            assert rel < 1e-4, (mode, rel)


def test_matvec_c_igual_numpy_e_decode():
    _, art, signs = _art(rows=256, cols=1024, mode="override", seed=2)
    prep = kd.prepare(art, signs)
    x = np.random.default_rng(3).standard_normal(1024).astype(np.float32)
    with tempfile.TemporaryDirectory() as d:
        so = kd.build_c(os.path.join(d, "k.so"))
        kd._C_LIB = None
        got_c = kd.matvec_c(prep, x, threads=2, lib_path=so)
        kd._C_LIB = None
        got_cb = kd.matvec_c_cb(prep, x, threads=2, lib_path=so)
        kd._C_LIB = None
    want = g.decode_owq(art, signs) @ x
    got_np = kd.matvec_numpy(prep, x)
    for got in (got_c, got_cb, got_np):
        assert np.linalg.norm(got - want) / np.linalg.norm(want) < 1e-4
    assert np.allclose(got_c, got_np, rtol=1e-4, atol=1e-5)


def test_saliente_exata_e_x_zero():
    _, art, signs = _art(seed=4)
    prep = kd.prepare(art, signs)
    # x só numa coluna saliente: parte RVQ zera, sobra saliente exata
    j = int(prep["sal_ids"][0])
    x = np.zeros(512, np.float32); x[j] = 2.5
    want = g._from_bf16(prep["sal_vals_bf16"][:, [0]])[:, 0] * 2.5
    assert np.allclose(kd.matvec_numpy(prep, x), want, rtol=1e-6)
    assert np.allclose(kd.matvec_numpy(prep, np.zeros(512, np.float32)), 0)


def test_dense_zero_e_runtime_sem_array_denso():
    _, art, signs = _art(rows=512, cols=512, seed=5)
    prep = kd.prepare(art, signs)
    rows, cols = prep["shape"]
    assert prep["dense_weight_bytes"] == 0
    for k, v in prep.items():
        if isinstance(v, np.ndarray):
            assert v.size < rows * cols, (k, v.shape)  # nenhum denso
    stats = {}
    kd.matvec_numpy(prep, np.ones(cols, np.float32), stats=stats)
    assert stats["dense_weight_elements"] == 0
    assert stats["max_temp_elements"] < rows * cols
    # runtime ~ artefato (índices mesmos bytes; expansão fixa declarada:
    # codebooks FP32 + transpostos 64 KB/matriz, row_rms/signs — em
    # shape 14B isso é <0,1% do artefato; aqui a matriz é pequena)
    assert prep["runtime_bytes"] < prep["artifact_bytes"] + 80_000
    assert prep["runtime_bytes"] < rows * cols  # < 1 B/peso runtime


def test_batch_igual_matvecs_e_hier4_sem_salientes():
    _, art, signs = _art(rows=128, cols=256, mode="hier4", seed=6,
                         outlier=False)
    # hier4 via encode com salientes presentes ainda decodifica igual;
    # força sal vazio p/ o caminho k=0
    art = dict(art)
    art["sal_ids"] = np.empty(0, np.uint16)
    art["sal_vals_bf16"] = np.empty((128, 0), np.uint16)
    prep = kd.prepare(art, signs)
    X = np.random.default_rng(7).standard_normal((5, 256)).astype(np.float32)
    Y = kd.matmul_direct(prep, X)
    want = X @ g.decode_owq(art, signs).T
    assert Y.shape == (5, 128)
    assert np.linalg.norm(Y - want) / np.linalg.norm(want) < 1e-4


def test_shape_invalido_recusado():
    _, art, signs = _art(seed=8)
    bad = dict(art); bad["indices"] = art["indices"][:, :-8]
    try:
        kd.prepare(bad, signs)
        raise AssertionError("devia recusar indices truncados")
    except ValueError:
        pass
    prep = kd.prepare(art, signs)
    try:
        kd.matvec_numpy(prep, np.ones(128, np.float32))
        raise AssertionError("devia recusar x de tamanho errado")
    except ValueError:
        pass


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print(f"OK {fn.__name__}")
    print(f"{len(fns)}/{len(fns)} testes passaram")
