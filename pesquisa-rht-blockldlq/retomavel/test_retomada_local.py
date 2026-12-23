# Testes locais (numpy, sem GPU) da infraestrutura de retomada.
# Simula desconexao no meio de segmento, cauda corrompida, retomada
# pulando segmentos validos, sync de snapshot interrompido e
# equivalencia decode(replay) == rec original.
import hashlib
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import quant_core as qc
import retomada as rt

rng = np.random.default_rng(20261221)


def write_quant_record_np(f, name, codes, scales, signs):
    rows, cols = codes.shape
    nb = name.encode()
    f.write(struct.pack("<H", len(nb)))
    f.write(nb)
    f.write(struct.pack("<IIBB", rows, cols, qc.BITS, 1))
    f.write(qc.pack_codes(codes))
    f.write(scales.astype(np.float16).tobytes())
    f.write(np.packbits(signs > 0).tobytes())


def decode_rec_np(path, index, name):
    rows, cols, kind, off = index[name]
    codes_len = math.ceil(rows * cols * qc.BITS / 8)
    scales_len = rows * math.ceil(cols / qc.GROUP) * 2
    with open(path, "rb") as f:
        f.seek(off)
        codes = qc.unpack_codes(f.read(codes_len), rows, cols)
        scales = np.frombuffer(f.read(scales_len), dtype="<f2") \
            .astype(np.float32).reshape(rows, cols // qc.GROUP)
        signs_bits = np.unpackbits(np.frombuffer(
            f.read(math.ceil(cols / 8)), dtype=np.uint8))[:cols]
    signs = np.where(signs_bits > 0, 1.0, -1.0).astype(np.float32)
    s_col = qc._scale_cols(np, scales, cols)
    return qc.rht_inverse(np, codes.astype(np.float32) * s_col, signs)


def make_layer_payload(li):
    """Payload deterministico de uma 'camada' (2 registros quant)."""
    out = []
    for proj, (r, c) in (("q_proj", (64, 256)), ("down_proj", (256, 512))):
        w = (rng.standard_normal((r, c)) * 0.02).astype(np.float32)
        signs = np.where(rng.random(c) < 0.5, -1.0, 1.0) \
            .astype(np.float32)
        codes, scales, rec = qc.rtn_int4_rht(np, w, signs)
        out.append((f"{li}.{proj}", codes, scales, signs, rec))
    return out


def run_session(art, manifest_path, layers_payload, kill_after=None,
                kill_mid=None):
    """Uma 'sessao': valida, trunca, pula concluidos, grava o resto.
    kill_after: morre apos fechar esse segmento; kill_mid: morre no
    meio da escrita desse segmento (cauda parcial sem manifest)."""
    manifest = rt.load_json(manifest_path, {"segments": []})
    valid, valid_len = rt.validate_segments(art, manifest["segments"])
    manifest["segments"] = valid
    rt.truncate_file(art, valid_len)
    done = {s["name"] for s in valid}
    f = open(art, "r+b" if Path(art).exists() else "w+b")
    f.seek(valid_len)
    w = rt.SegmentWriter(f, valid_len)
    try:
        if "magic" not in done:
            w.begin("magic")
            w.write(b"HPSINF01")
            manifest["segments"].append(w.end())
            rt.atomic_write_json(manifest_path, manifest)
            if kill_after == "magic":
                raise RuntimeError("desconexao simulada")
        for li, payload in enumerate(layers_payload):
            name = f"layer{li}"
            if name in done:
                continue
            w.begin(name)
            for rec_name, codes, scales, signs, _ in payload:
                write_quant_record_np(w, rec_name, codes, scales, signs)
                if kill_mid == name:
                    w.flush()
                    raise RuntimeError("desconexao no meio do segmento")
            manifest["segments"].append(w.end())
            rt.atomic_write_json(manifest_path, manifest)
            if kill_after == name:
                raise RuntimeError("desconexao simulada")
    finally:
        f.close()
    return manifest


def main():
    layers_payload = [make_layer_payload(li) for li in range(4)]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # referencia sem interrupcao
        ref_art, ref_man = td / "ref.packed", td / "ref.json"
        run_session(ref_art, ref_man, layers_payload)
        ref_bytes = ref_art.read_bytes()

        # sessao 1: morre apos layer1; sessao 2: morre no meio de
        # layer2; sessao 3: conclui pulando magic/layer0/layer1
        art, man = td / "art.packed", td / "manifest.json"
        for kill in ({"kill_after": "layer1"}, {"kill_mid": "layer2"}):
            try:
                run_session(art, man, layers_payload, **kill)
                raise AssertionError("deveria ter morrido")
            except RuntimeError:
                pass
        manifest = run_session(art, man, layers_payload)
        assert art.read_bytes() == ref_bytes, \
            "retomada divergiu da corrida sem interrupcao"
        assert [s["name"] for s in manifest["segments"]] == \
            ["magic", "layer0", "layer1", "layer2", "layer3"]

        # cauda corrompida: byte virado no ultimo segmento ->
        # validacao descarta so ele; retomada regrava identico
        data = bytearray(art.read_bytes())
        data[-5] ^= 0xFF
        art.write_bytes(bytes(data))
        valid, valid_len = rt.validate_segments(
            art, manifest["segments"])
        assert [s["name"] for s in valid] == \
            ["magic", "layer0", "layer1", "layer2"]
        run_session(art, man, layers_payload)
        assert art.read_bytes() == ref_bytes

        # replay: decode do artefato == rec original (exato)
        index = {n: (r, c, k, off) for n, r, c, b, k, off
                 in rt.iter_records(art)}
        for li, payload in enumerate(layers_payload):
            for rec_name, codes, scales, signs, rec in payload:
                back = decode_rec_np(art, index, rec_name)
                assert np.array_equal(back, rec), rec_name

        # sync generico de arquivos: copia, pula valido, recopias corrompido
        src, dst = td / "cache", td / "local"
        src.mkdir()
        expected = {}
        for name in ("config.json", "model-00001.safetensors",
                     "model-00002.safetensors"):
            blob = rng.bytes(100_000)
            (src / name).write_bytes(blob)
            expected[name] = len(blob)
        copied, skipped = rt.sync_files(src, dst, expected)
        assert len(copied) == 3 and not skipped
        copied, skipped = rt.sync_files(src, dst, expected)
        assert not copied and len(skipped) == 3
        (dst / "model-00002.safetensors").write_bytes(b"curto")
        copied, skipped = rt.sync_files(src, dst, expected)
        assert copied == ["model-00002.safetensors"] and len(skipped) == 2
        assert (dst / "model-00002.safetensors").read_bytes() == \
            (src / "model-00002.safetensors").read_bytes()
        # .part orfao de copia interrompida nao vira arquivo valido
        (dst / "config.json.part").write_bytes(b"lixo")
        assert rt.file_ok(dst / "config.json", expected["config.json"])

        # JSON atomico: sem .tmp residual, conteudo integro
        p = td / "results_partial.json"
        rt.atomic_write_json(p, {"phase": "camada_3_ok", "n": 3})
        assert json.loads(p.read_text())["n"] == 3
        assert not (td / "results_partial.json.tmp").exists()

    # regressao estatica: snapshot NUNCA no Drive (29,6 GB nao
    # cabe no gratuito de 15 GB); download local por sessao.
    here = Path(__file__).parent
    corrida = (here / "corrida_retomavel.py").read_text()
    assert "SNAP_CACHE" not in corrida
    assert 'local_dir=str(SNAP_LOCAL)' in corrida
    assert "snapshot nao pode ficar no Drive" in corrida
    # quant_core byte-identico ao original da nova familia
    assert (here / "quant_core.py").read_bytes() == \
        (here.parent / "quant_core.py").read_bytes()
    # notebook == fontes (celulas writefile + principal)
    nb = json.loads((here / "corrida_retomavel.ipynb").read_text())
    cells = ["".join(c.get("source", [])) for c in nb["cells"]]
    assert "%%writefile /content/quant_core.py\n" + \
        (here / "quant_core.py").read_text() in cells
    assert "%%writefile /content/retomada.py\n" + \
        (here / "retomada.py").read_text() in cells
    assert corrida in cells
    assert not any("SNAP_CACHE" in c for c in cells)

    print(json.dumps({
        "snapshot_fora_do_drive": True,
        "quant_core_byte_identico": True,
        "notebook_igual_fontes": True,
        "interrupcao_e_retomada_bytes_identicos": True,
        "cauda_corrompida_descartada_e_regravada": True,
        "replay_decode_igual_rec_original": True,
        "sync_arquivos_retomavel": True,
        "json_atomico_ok": True}, indent=1))
    print("OK test_retomada_local")


if __name__ == "__main__":
    main()
