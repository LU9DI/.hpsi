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


def _args_full(resume_dir=None, stop_after=-1, seed=None, checkpoint=None,
               import_legacy=False, calib_rows=4096):
    return argparse.Namespace(
        method="owq_override", owq_frac=0.005, seed=seed or sc.SEED_DEFAULT,
        chunk_len=64, calib_rows=calib_rows, train_vectors=8000,
        kmeans_iters=6, save_artifact=None, checkpoint=checkpoint,
        max_hours=0, resume_dir=resume_dir, stop_after_layer=stop_after,
        checkpoint_every=1, hf_model=None, model_dir=None,
        import_legacy_checkpoint=import_legacy)


def _mini_full(args):
    a = argparse.Namespace(seed=sc.SEED_DEFAULT, seq_len=128,
                           layer_ids=[0, 1], dry_hidden=256, dry_inter=512)
    layers, embed, ids, cfg = sc.synthetic(a)
    rng = np.random.default_rng(sc.SEED_DEFAULT)
    lm_head = (rng.standard_normal(embed.shape) * 0.02).astype(np.float32)
    return g.run_full(lambda li: layers[li], embed, lm_head,
                      np.ones(embed.shape[1], np.float32), ids, ids,
                      cfg, BE, args, len(layers))


def test_checkpoint_resume_igual_ao_continuo():
    continuo = _mini_full(_args_full())
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        parcial = _mini_full(_args_full(rd, stop_after=0))
        assert parcial["status"] == "INCOMPLETO_CHECKPOINT"
        assert parcial["checkpoint"]["next_layer"] == 1
        assert parcial["ppl_quantizado"] is None
        assert parcial["final_go"] is False
        man = json.load(open(os.path.join(rd, "manifesto.json")))
        assert man["next_layer"] == 1 and man["stage"] == "camadas"
        assert os.path.exists(os.path.join(rd, "hidden_next01.npz"))
        assert os.path.exists(os.path.join(
            rd, "artefato", "layer00_q_proj.npz"))
        retomado = _mini_full(_args_full(rd))
    assert retomado["status"] == "COMPLETO"
    assert retomado["checkpoint"]["retomado_de_camada"] == 1
    assert retomado["checkpoint"]["sessoes"] == 2
    # resume exato: mesmos numeros do continuo (hidden/RNG float32/estado)
    assert retomado["ppl_bf16"] == continuo["ppl_bf16"]
    assert retomado["ppl_quantizado"] == continuo["ppl_quantizado"]
    assert retomado["artefato_bytes_somados_matrizes"] == \
        continuo["artefato_bytes_somados_matrizes"]
    assert [c["proxy_mediano"] for c in retomado["camadas"]] == \
        [c["proxy_mediano"] for c in continuo["camadas"]]


def test_checkpoint_fingerprint_diferente_recusa_resume():
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        _mini_full(_args_full(rd, stop_after=0))
        try:
            _mini_full(_args_full(rd, seed=sc.SEED_DEFAULT + 1))
        except SystemExit as e:
            assert "fingerprint" in str(e)
        else:
            raise AssertionError("resume com seed diferente nao recusou")


def test_checkpoint_hashchain_tamper_recusa_e_v1_legado_sobe():
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        _mini_full(_args_full(rd, stop_after=0))
        man_p = os.path.join(rd, "manifesto.json")
        man = json.load(open(man_p))
        assert man["schema"].endswith("/v2")
        assert man["integridade"] == "hash_chain_sha256"
        assert man["assinatura_pq"] == "nao_assinado"
        assert "hidden_next01.npz" in man["arquivos_sha256"]
        assert any(k.startswith("layer00_") for k in man["arquivos_sha256"])
        # artefato trocado (1 byte) -> resume recusa por hash
        art = os.path.join(rd, "artefato", "layer00_q_proj.npz")
        dados = bytearray(open(art, "rb").read()); dados[-1] ^= 1
        open(art, "wb").write(dados)
        try:
            _mini_full(_args_full(rd))
        except SystemExit as e:
            assert "hash" in str(e), e
        else:
            raise AssertionError("artefato trocado nao recusou resume")
    # v1 legado sem hashes (STOP7): aceito e sobe p/ v2 no commit
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        _mini_full(_args_full(rd, stop_after=0))
        man_p = os.path.join(rd, "manifesto.json")
        man = json.load(open(man_p))
        for k in ("arquivos_sha256", "manifesto_sha256", "integridade",
                  "assinatura_pq"):
            man.pop(k, None)
        man["schema"] = "hpsi_gate_owq_checkpoint/v1"
        json.dump(man, open(man_p, "w"))
        retomado = _mini_full(_args_full(rd))
        assert retomado["status"] == "COMPLETO"
        man2 = json.load(open(man_p))
        assert man2["schema"].endswith("/v2")
        assert man2["arquivos_sha256"]


def test_checkpoint_manifesto_e_hidden_adulterados_recusam():
    # manifesto editado (next_layer) sem refazer o hash -> recusa
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        _mini_full(_args_full(rd, stop_after=0))
        man_p = os.path.join(rd, "manifesto.json")
        man = json.load(open(man_p))
        man["next_layer"] = 2
        json.dump(man, open(man_p, "w"))
        try:
            _mini_full(_args_full(rd))
        except SystemExit as e:
            assert "manifesto" in str(e), e
        else:
            raise AssertionError("manifesto adulterado nao recusou resume")
    # hidden trocado (1 byte) -> recusa por hash, igual ao artefato
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        _mini_full(_args_full(rd, stop_after=0))
        hid = os.path.join(rd, "hidden_next01.npz")
        dados = bytearray(open(hid, "rb").read()); dados[-1] ^= 1
        open(hid, "wb").write(dados)
        try:
            _mini_full(_args_full(rd))
        except SystemExit as e:
            assert "hash" in str(e), e
        else:
            raise AssertionError("hidden trocado nao recusou resume")
def _legado_sem_manifesto(d, calib_rows=64):
    """Simula STOP7 pre-resume: artefato/*.npz + checkpoint_full.jsonl
    (com linha duplicada identica, como rerun que anexava), sem
    manifesto nem hidden. Devolve (resume_dir, jsonl, hashes_prontos)."""
    rd = os.path.join(d, "ckpt")
    jsonl = os.path.join(d, "checkpoint_full.jsonl")
    parcial = _mini_full(_args_full(rd, stop_after=0, checkpoint=jsonl,
                                    calib_rows=calib_rows))
    assert parcial["checkpoint"]["next_layer"] == 1
    os.remove(os.path.join(rd, "manifesto.json"))
    os.remove(os.path.join(rd, "hidden_next01.npz"))
    linhas = open(jsonl).read().strip().splitlines()
    assert len(linhas) == 1
    with open(jsonl, "a") as f:      # duplicata identica nao pode duplicar
        f.write(linhas[0] + "\n")
    # parcial nao-commitado da camada seguinte (crash no meio dela)
    import shutil
    shutil.copyfile(os.path.join(rd, "artefato", "layer00_q_proj.npz"),
                    os.path.join(rd, "artefato", "layer01_q_proj.npz"))
    prontos = {fn: g._sha256_file(os.path.join(rd, "artefato", fn))
               for fn in os.listdir(os.path.join(rd, "artefato"))
               if fn == "embed.npz" or fn.startswith("layer00_")}
    return rd, jsonl, prontos


def test_checkpoint_legado_sem_manifesto_importa_igual_continuo():
    continuo = _mini_full(_args_full(calib_rows=64))
    with tempfile.TemporaryDirectory() as d:
        rd, jsonl, prontos = _legado_sem_manifesto(d)
        retomado = _mini_full(_args_full(rd, checkpoint=jsonl,
                                         import_legacy=True,
                                         calib_rows=64))
        assert retomado["status"] == "COMPLETO"
        assert retomado["checkpoint"]["retomado_de_camada"] == 1
        assert retomado["final_go"] is False
        # pesos prontos preservados byte a byte (nao requantizou camada 0)
        for fn, h in prontos.items():
            assert g._sha256_file(os.path.join(rd, "artefato", fn)) == h, fn
        man = json.load(open(os.path.join(rd, "manifesto.json")))
        assert man["schema"].endswith("/v2") and man["next_layer"] == 2
        assert man["arquivos_sha256"]["layer00_q_proj.npz"] == \
            prontos["layer00_q_proj.npz"]
        # jsonl espelho sem duplicar: 1 linha por camada
        linhas = [json.loads(x) for x in open(jsonl) if x.strip()]
        assert [r["camada"] for r in linhas] == [0, 1]
        # fingerprint diferente depois do import recusa (manifesto existe)
        try:
            _mini_full(_args_full(rd, seed=sc.SEED_DEFAULT + 1,
                                  checkpoint=jsonl, calib_rows=64))
        except SystemExit as e:
            assert "fingerprint" in str(e)
        else:
            raise AssertionError("seed diferente apos import nao recusou")
    # resume real de pesos: identico ao continuo (hidden reconstruido
    # dos artefatos + replay do RNG de subamostra, calib_rows=64<128)
    assert retomado["ppl_bf16"] == continuo["ppl_bf16"]
    assert retomado["ppl_quantizado"] == continuo["ppl_quantizado"]
    assert retomado["artefato_bytes_somados_matrizes"] == \
        continuo["artefato_bytes_somados_matrizes"]
    assert [c["proxy_mediano"] for c in retomado["camadas"]] == \
        [c["proxy_mediano"] for c in continuo["camadas"]]


def test_checkpoint_legado_sem_flag_recusa_sem_sobrescrever():
    with tempfile.TemporaryDirectory() as d:
        rd, jsonl, prontos = _legado_sem_manifesto(d)
        antes = open(jsonl, "rb").read()
        try:
            _mini_full(_args_full(rd, checkpoint=jsonl, calib_rows=64))
        except SystemExit as e:
            assert "import-legacy" in str(e), e
        else:
            raise AssertionError("legado sem flag nao recusou")
        assert open(jsonl, "rb").read() == antes       # nada truncado
        assert not os.path.exists(os.path.join(rd, "manifesto.json"))
        for fn, h in prontos.items():
            assert g._sha256_file(os.path.join(rd, "artefato", fn)) == h


def test_checkpoint_manifesto_sem_hidden_reconstroi():
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        _mini_full(_args_full(rd, stop_after=0))
        os.remove(os.path.join(rd, "hidden_next01.npz"))
        retomado = _mini_full(_args_full(rd))
        assert retomado["status"] == "COMPLETO"
        assert retomado["checkpoint"]["retomado_de_camada"] == 1
        man = json.load(open(os.path.join(rd, "manifesto.json")))
        assert man["schema"].endswith("/v2") and man["next_layer"] == 2
        assert os.path.exists(os.path.join(rd, man["hidden_file"]))


def test_checkpoint_hashchain_ignora_parcial_nao_commitado():
    # artefato parcial de camada >= next_layer nao entra no hash-chain
    # nem trava o resume ao ser sobrescrito na refacao da camada
    with tempfile.TemporaryDirectory() as d:
        rd = os.path.join(d, "ckpt")
        _mini_full(_args_full(rd, stop_after=0))
        man = json.load(open(os.path.join(rd, "manifesto.json")))
        assert not any(k.startswith("layer01_")
                       for k in man["arquivos_sha256"])
        parcial = os.path.join(rd, "artefato", "layer01_q_proj.npz")
        with open(parcial, "wb") as f:
            f.write(b"parcial de crash, sera refeito")
        retomado = _mini_full(_args_full(rd))
        assert retomado["status"] == "COMPLETO"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print(f"OK {fn.__name__}")
    print(f"{len(fns)}/{len(fns)} testes passaram")
