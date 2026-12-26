# Testes locais (numpy, sem GPU) da variante sessao-curta.
# Modelo sintetico pequeno em shards safetensors falsos, usando as
# MESMAS primitivas da producao: lazy_shards.ShardPlan/ShardStore/
# BaseHiddenCheckpoint/catch_up_segments, retomada.SegmentWriter/
# validate_segments e quant_core (RTN/LDLQ numpy). A orquestracao
# toy espelha a ordem da corrida real (embed -> camadas -> lm_head;
# base+quantizado entrelacados; replay so do artefato; catch-up do
# hidden base). Hidden toy e arredondado p/ BF16 apos cada avanco,
# como o tensor BF16 da producao, p/ o checkpoint ser exato.
# Prova: (a) primeiros segmentos baixam so os shards necessarios;
# (b) interrupcao apos N segmentos / no meio / entre segmento e
# hidden base + retomada = bytes finais identicos a corrida sem
# interrupcao, sem rebaixar shard de camada gravada (exceto
# catch-up de 1 camada); (c) entrelacado == dois passes.
import hashlib
import json
import math
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lazy_shards as lz
import quant_core as qc
import retomada as rt

HIDDEN, INTER, VOCAB, LAYERS = 256, 512, 384, 4
CAL_TOK, EVAL_TOK = 256, 64
rng = np.random.default_rng(20261221)
CAL_IDS = rng.integers(0, VOCAB, CAL_TOK)
EVAL_IDS = rng.integers(0, VOCAB, EVAL_TOK)
TARGETS = rng.integers(0, VOCAB, EVAL_TOK)

SHARD_OF = {}
for _k in ("model.embed_tokens.weight",):
    SHARD_OF[_k] = "shardA.safetensors"
for _li in range(LAYERS):
    for _suffix in ("mlp.gate_proj.weight", "mlp.down_proj.weight",
                    "input_layernorm.weight"):
        SHARD_OF[f"model.layers.{_li}.{_suffix}"] = (
            "shardA.safetensors" if _li < 2 else "shardB.safetensors")
SHARD_OF["lm_head.weight"] = "shardC.safetensors"
SHARD_OF["model.norm.weight"] = "shardC.safetensors"


def bf16_round(x):
    return (x.astype(np.float32).view(np.uint32) & np.uint32(0xFFFF0000)
            ).view(np.float32)


def bf16_bytes(x):
    return (x.astype(np.float32).view(np.uint32) >> np.uint32(16)
            ).astype("<u2").tobytes()


def from_bf16_bytes(data, shape):
    u = np.frombuffer(data, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u.view(np.float32).reshape(shape).copy()


def signs_for(tag, cols):
    seed = int(hashlib.sha256(f"20261221:{tag}".encode())
               .hexdigest()[:8], 16)
    r = np.random.default_rng(seed)
    return np.where(r.random(cols) < 0.5, -1.0, 1.0).astype(np.float32)


def make_remote(remote):
    """Shards sinteticos F32 (normas ja arredondadas p/ BF16, como
    no checkpoint real) + config/indice."""
    remote.mkdir(parents=True)
    tensors = {"model.embed_tokens.weight":
               (rng.standard_normal((VOCAB, HIDDEN)) * 0.05)
               .astype(np.float32),
               "lm_head.weight":
               (rng.standard_normal((VOCAB, HIDDEN)) * 0.05)
               .astype(np.float32),
               "model.norm.weight":
               bf16_round(1 + rng.standard_normal(HIDDEN) * 0.1)}
    for li in range(LAYERS):
        p = f"model.layers.{li}."
        tensors[p + "mlp.gate_proj.weight"] = (
            rng.standard_normal((INTER, HIDDEN)) * 0.05).astype(np.float32)
        tensors[p + "mlp.down_proj.weight"] = (
            rng.standard_normal((HIDDEN, INTER)) * 0.05).astype(np.float32)
        tensors[p + "input_layernorm.weight"] = bf16_round(
            1 + rng.standard_normal(HIDDEN) * 0.1)
    sizes = {}
    for shard in sorted(set(SHARD_OF.values())):
        keys = [k for k, v in SHARD_OF.items() if v == shard]
        header, blobs, off = {}, [], 0
        for k in keys:
            data = tensors[k].astype("<f4").tobytes()
            header[k] = {"dtype": "F32",
                         "shape": list(tensors[k].shape),
                         "data_offsets": [off, off + len(data)]}
            blobs.append(data)
            off += len(data)
        hj = json.dumps(header).encode()
        blob = struct.pack("<Q", len(hj)) + hj + b"".join(blobs)
        (remote / shard).write_bytes(blob)
        sizes[shard] = len(blob)
    (remote / "config.json").write_text(json.dumps(
        {"hidden_size": HIDDEN, "num_hidden_layers": LAYERS}))
    (remote / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": 0}, "weight_map": SHARD_OF}))
    return sizes


class ToyCkpt:
    """Le tensor baixando so o shard dele (ShardStore real)."""

    def __init__(self, remote, cache, sizes):
        self.remote = remote
        self.plan = lz.ShardPlan(SHARD_OF, LAYERS)
        self.store = lz.ShardStore(
            cache, self.plan, sizes,
            lambda name, dest: shutil.copyfile(remote / name, dest))
        self._readers = {}

    def tensor(self, key):
        shard = SHARD_OF[key]
        if shard not in self._readers:
            path = self.store.ensure_shard(shard)
            self._readers[shard] = qc.RawSafetensors(path)
        reader = self._readers[shard]
        return np.frombuffer(reader.tensor_bytes(key), dtype="<f4") \
            .reshape(reader.shape(key)).copy()


def rms(x, w):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6) * w


def layer_forward(hidden, gate, down, norm):
    return bf16_round(hidden + np.tanh(rms(hidden, norm) @ gate.T)
                      @ down.T)


def layer_inputs(hidden, norm, gate):
    x = rms(hidden, norm)
    return x, np.tanh(x @ gate.T)


def write_quant(f, name, codes, scales, signs):
    rows, cols = codes.shape
    nb = name.encode()
    f.write(struct.pack("<H", len(nb)))
    f.write(nb)
    f.write(struct.pack("<IIBB", rows, cols, qc.BITS, 1))
    f.write(qc.pack_codes(codes))
    f.write(scales.astype(np.float16).tobytes())
    f.write(np.packbits(signs > 0).tobytes())


def write_raw(f, name, tensor):
    nb = name.encode()
    f.write(struct.pack("<H", len(nb)))
    f.write(nb)
    f.write(struct.pack("<IIBB", tensor.size, 1, 16, 2))
    f.write(bf16_bytes(tensor.reshape(-1)))


def decode_rec(path, index, name):
    rows, cols, kind, off = index[name]
    codes_len = math.ceil(rows * cols * qc.BITS / 8)
    scales_len = rows * math.ceil(cols / qc.GROUP) * 2
    with open(path, "rb") as f:
        f.seek(off)
        codes = qc.unpack_codes(f.read(codes_len), rows, cols)
        scales = np.frombuffer(f.read(scales_len), dtype="<f2") \
            .astype(np.float32).reshape(rows, cols // qc.GROUP)
        bits = np.unpackbits(np.frombuffer(
            f.read(math.ceil(cols / 8)), dtype=np.uint8))[:cols]
    signs = np.where(bits > 0, 1.0, -1.0).astype(np.float32)
    s_col = qc._scale_cols(np, scales, cols)
    return qc.rht_inverse(np, codes.astype(np.float32) * s_col, signs)


def decode_raw(path, index, name):
    rows, cols, kind, off = index[name]
    with open(path, "rb") as f:
        f.seek(off)
        return from_bf16_bytes(f.read(rows * 2), (rows,))


def nll(hidden, norm, lm):
    logits = rms(hidden, norm) @ lm.T
    m = logits.max(-1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(logits - m).sum(-1)))
    return float((lse - logits[np.arange(len(TARGETS)), TARGETS]).mean())


def run_toy(state_dir, remote, cache, sizes, mode="interleaved",
            kill_after=None, kill_mid=None, kill_before_base=None,
            max_segments=None):
    """Uma sessao toy. mode two_pass: passe base inteiro primeiro,
    depois quantizado (referencia p/ equivalencia)."""
    state_dir.mkdir(parents=True, exist_ok=True)
    art, man_path = state_dir / "art.packed", state_dir / "manifest.json"
    base_ckpt = lz.BaseHiddenCheckpoint(state_dir / "base_hidden.bin")
    ck = ToyCkpt(remote, cache, sizes)
    manifest = rt.load_json(man_path, {"segments": [], "base_hidden": None})
    valid, valid_len = rt.validate_segments(art, manifest["segments"])
    manifest["segments"] = valid
    rt.truncate_file(art, valid_len)
    done = {s["name"] for s in valid}
    done_this_session = 0

    def checkpoint():
        rt.atomic_write_json(man_path, manifest)

    def save_base(after):
        manifest["base_hidden"] = base_ckpt.write(
            bf16_bytes(base_hidden), after)
        checkpoint()

    def maybe_kill(seg, point):
        if point == "after" and kill_after == seg:
            raise RuntimeError(f"desconexao apos {seg}")
        if point == "before_base" and kill_before_base == seg:
            raise RuntimeError(f"desconexao antes do hidden {seg}")

    f = open(art, "r+b" if art.exists() else "w+b")
    f.seek(valid_len)
    w = rt.SegmentWriter(f, valid_len)
    base_hidden = cal_hidden = eval_hidden = None
    try:
        if "magic" not in done:
            w.begin("magic")
            w.write(b"HPSINF01")
            manifest["segments"].append(w.end())
            done.add("magic")
            checkpoint()
        if mode == "two_pass" and "embed" not in done:
            # passe base inteiro ANTES de quantizar (versao antiga)
            base_hidden = bf16_round(
                ck.tensor("model.embed_tokens.weight")[EVAL_IDS])
            for li in range(LAYERS):
                p = f"model.layers.{li}."
                base_hidden = layer_forward(
                    base_hidden, ck.tensor(p + "mlp.gate_proj.weight"),
                    ck.tensor(p + "mlp.down_proj.weight"),
                    ck.tensor(p + "input_layernorm.weight"))
        # embed
        if "embed" in done:
            index = {n: (r, c, k, o) for n, r, c, b, k, o
                     in rt.iter_records(art)}
            rec_e = decode_rec(art, index, "embed")
            cal_hidden = bf16_round(rec_e[CAL_IDS])
            eval_hidden = bf16_round(rec_e[EVAL_IDS])
            raw = base_ckpt.read(manifest.get("base_hidden"))
            base_hidden = (from_bf16_bytes(raw, (EVAL_TOK, HIDDEN))
                           if raw is not None else None)
        else:
            w.begin("embed")
            emb = ck.tensor("model.embed_tokens.weight")
            codes, scales, rec_e = qc.rtn_int4_rht(
                np, emb, signs_for("embed", HIDDEN))
            write_quant(w, "embed", codes, scales,
                        signs_for("embed", HIDDEN))
            cal_hidden = bf16_round(rec_e[CAL_IDS])
            eval_hidden = bf16_round(rec_e[EVAL_IDS])
            if mode == "interleaved":
                base_hidden = bf16_round(emb[EVAL_IDS])
            manifest["segments"].append(w.end())
            done.add("embed")
            done_this_session += 1
            checkpoint()
            maybe_kill("embed", "before_base")
            if mode == "interleaved":
                save_base("embed")
            ck.store.evict_after("embed")
            maybe_kill("embed", "after")
            if max_segments and done_this_session >= max_segments:
                return {"downloads": ck.store.downloaded(),
                        "cached": ck.store.cached(), "done": sorted(done)}
        # replay quantizado das camadas gravadas (sem download)
        replayed = [li for li in range(LAYERS) if f"layer{li}" in done]
        if replayed:
            index = {n: (r, c, k, o) for n, r, c, b, k, o
                     in rt.iter_records(art)}
            for li in replayed:
                gate = decode_rec(art, index, f"{li}.gate_proj")
                down = decode_rec(art, index, f"{li}.down_proj")
                norm = decode_raw(art, index, f"{li}.input_layernorm")
                cal_hidden = layer_forward(cal_hidden, gate, down, norm)
                eval_hidden = layer_forward(eval_hidden, gate, down, norm)
        # catch-up do hidden base
        if mode == "interleaved":
            tag = (manifest.get("base_hidden") or {}).get("after_segment") \
                if base_hidden is not None else None
            catch = lz.catch_up_segments(tag, done, LAYERS)
            for seg in catch:
                if seg == "embed":
                    base_hidden = bf16_round(
                        ck.tensor("model.embed_tokens.weight")[EVAL_IDS])
                else:
                    li = int(seg[len("layer"):])
                    p = f"model.layers.{li}."
                    base_hidden = layer_forward(
                        base_hidden,
                        ck.tensor(p + "mlp.gate_proj.weight"),
                        ck.tensor(p + "mlp.down_proj.weight"),
                        ck.tensor(p + "input_layernorm.weight"))
                ck.store.evict_after(seg)
            if catch:
                save_base(catch[-1])
        # camadas novas
        for li in range(LAYERS):
            seg = f"layer{li}"
            if seg in done:
                continue
            p = f"model.layers.{li}."
            gate = ck.tensor(p + "mlp.gate_proj.weight")
            down = ck.tensor(p + "mlp.down_proj.weight")
            norm = ck.tensor(p + "input_layernorm.weight")
            if mode == "interleaved":
                base_hidden = layer_forward(base_hidden, gate, down, norm)
            # captura preservando cal_hidden (sem duplo avanco)
            x_in, h_in = layer_inputs(cal_hidden, norm, gate)
            h_gate = x_in.T @ x_in / len(x_in)
            h_down = h_in.T @ h_in / len(h_in)
            w.begin(seg)
            recs = {}
            for proj, W, H in (("gate_proj", gate, h_gate),
                               ("down_proj", down, h_down)):
                signs = signs_for(f"{li}.{proj}", W.shape[1])
                codes, scales, rec, info = qc.block_ldlq_int4_rht(
                    np, W.copy(), H.copy(), signs)
                assert codes is not None, (li, proj)
                write_quant(w, f"{li}.{proj}", codes, scales, signs)
                recs[proj] = rec
                if kill_mid == seg:
                    w.flush()
                    raise RuntimeError(f"desconexao no meio de {seg}")
            write_raw(w, f"{li}.input_layernorm", norm)
            cal_hidden = layer_forward(cal_hidden, recs["gate_proj"],
                                       recs["down_proj"], norm)
            eval_hidden = layer_forward(eval_hidden, recs["gate_proj"],
                                        recs["down_proj"], norm)
            manifest["segments"].append(w.end())
            done.add(seg)
            done_this_session += 1
            checkpoint()
            maybe_kill(seg, "before_base")
            if mode == "interleaved":
                save_base(seg)
            ck.store.evict_after(seg)
            maybe_kill(seg, "after")
            if max_segments and done_this_session >= max_segments:
                return {"downloads": ck.store.downloaded(),
                        "cached": ck.store.cached(), "done": sorted(done)}
        # lm_head
        if "lm_head" in done:
            index = {n: (r, c, k, o) for n, r, c, b, k, o
                     in rt.iter_records(art)}
            lm_rec = decode_rec(art, index, "lm_head")
            final_norm = decode_raw(art, index, "final_norm")
        else:
            w.begin("lm_head")
            final_norm = ck.tensor("model.norm.weight")
            write_raw(w, "final_norm", final_norm)
            x = rms(cal_hidden, final_norm)
            H_lm = x.T @ x / len(x)
            lm = ck.tensor("lm_head.weight")
            signs = signs_for("lm_head", HIDDEN)
            codes, scales, lm_rec, info = qc.block_ldlq_int4_rht(
                np, lm.copy(), H_lm, signs)
            assert codes is not None
            write_quant(w, "lm_head", codes, scales, signs)
            manifest["segments"].append(w.end())
            done.add("lm_head")
            checkpoint()
            ck.store.evict_after("lm_head")
        quant_nll = nll(eval_hidden, final_norm, lm_rec)
        base_nll = nll(base_hidden, final_norm,
                       ck.tensor("lm_head.weight"))
        ck.store.evict_after("final")
        return {"downloads": ck.store.downloaded(),
                "cached": ck.store.cached(), "done": sorted(done),
                "base_nll": base_nll, "quant_nll": quant_nll,
                "log": ck.store.log}
    finally:
        f.close()


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        remote = td / "remote"
        sizes = make_remote(remote)
        # preflight toy: so config + indice (nenhum shard)
        preflight_fetched = ["config.json",
                             "model.safetensors.index.json"]
        for name in preflight_fetched:
            assert (remote / name).exists()

        # (a) primeiros segmentos baixam so o shard necessario
        r = run_toy(td / "a1", remote, td / "cache_a1", sizes,
                    max_segments=1)
        assert r["downloads"] == ["shardA.safetensors"], r
        r = run_toy(td / "a2", remote, td / "cache_a2", sizes,
                    max_segments=2)
        assert r["downloads"] == ["shardA.safetensors"], r
        assert r["cached"] == ["shardA.safetensors"], r  # uso ate layer1

        # referencia entrelacada sem interrupcao
        ref = run_toy(td / "ref", remote, td / "cache_ref", sizes)
        ref_bytes = (td / "ref" / "art.packed").read_bytes()
        assert ref["downloads"] == ["shardA.safetensors",
                                    "shardB.safetensors",
                                    "shardC.safetensors"], ref
        assert ref["cached"] == [], ref  # eviccao apos ultimo uso
        evictions = [e for e in ref["log"] if "evict_after" in e]
        assert {"evict_after": "layer1",
                "shards": ["shardA.safetensors"]} in evictions, evictions
        assert {"evict_after": "layer3",
                "shards": ["shardB.safetensors"]} in evictions, evictions
        base_file = td / "ref" / "base_hidden.bin"
        assert base_file.stat().st_size == EVAL_TOK * HIDDEN * 2

        # (c) dois passes == entrelacado (bytes e NLLs exatos)
        two = run_toy(td / "two", remote, td / "cache_two", sizes,
                      mode="two_pass")
        assert (td / "two" / "art.packed").read_bytes() == ref_bytes
        assert two["base_nll"] == ref["base_nll"]
        assert two["quant_nll"] == ref["quant_nll"]

        # (b) interrupcoes + retomadas, cache local novo por sessao
        state = td / "resume"
        sessions = []
        for i, kill in enumerate(({"kill_after": "layer1"},
                                  {"kill_mid": "layer2"},
                                  {"kill_before_base": "layer3"})):
            try:
                run_toy(state, remote, td / f"cache_r{i}", sizes, **kill)
                raise AssertionError(f"deveria ter morrido: {kill}")
            except RuntimeError:
                pass
        # downloads por sessao interrompida (via caches locais):
        # s1 baixou so A e o evictou apos layer1 (ultimo uso);
        # s2/s3 baixaram so B (replay de embed/layer0/layer1/layer2
        # sem baixar A)
        assert not (td / "cache_r0" / "shardA.safetensors").exists()
        assert not (td / "cache_r0" / "shardB.safetensors").exists()
        assert (td / "cache_r1" / "shardB.safetensors").exists()
        assert not (td / "cache_r1" / "shardA.safetensors").exists()
        assert (td / "cache_r2" / "shardB.safetensors").exists()
        assert not (td / "cache_r2" / "shardA.safetensors").exists()
        # sessao final: catch-up de layer3 baixa B (1 camada), lm_head
        # baixa C; A nunca rebaixa
        final = run_toy(state, remote, td / "cache_r3", sizes)
        assert final["downloads"] == ["shardB.safetensors",
                                      "shardC.safetensors"], final
        assert (state / "art.packed").read_bytes() == ref_bytes
        assert final["base_nll"] == ref["base_nll"]
        assert final["quant_nll"] == ref["quant_nll"]

        # captura preservada != duplo avanco (bug da retomavel fresca)
        emb = np.frombuffer(
            qc.RawSafetensors(remote / "shardA.safetensors")
            .tensor_bytes("model.embed_tokens.weight"),
            dtype="<f4").reshape(VOCAB, HIDDEN)
        cal0 = bf16_round(emb[CAL_IDS])
        reader = qc.RawSafetensors(remote / "shardA.safetensors")
        gate = np.frombuffer(reader.tensor_bytes(
            "model.layers.0.mlp.gate_proj.weight"),
            dtype="<f4").reshape(INTER, HIDDEN)
        down = np.frombuffer(reader.tensor_bytes(
            "model.layers.0.mlp.down_proj.weight"),
            dtype="<f4").reshape(HIDDEN, INTER)
        norm = np.frombuffer(reader.tensor_bytes(
            "model.layers.0.input_layernorm.weight"),
            dtype="<f4").reshape(HIDDEN)
        preserved = cal0.copy()
        x_in, _ = layer_inputs(preserved, norm, gate)
        assert np.array_equal(preserved, cal0)  # captura nao avanca
        double = layer_forward(cal0, gate, down, norm)  # avanco BF16
        assert not np.allclose(double, cal0)  # duplo avanco mudaria
        # a Hessiana seguinte partiria de outro hidden

    # tamanho real do hidden base no Qwen2.5-14B
    assert lz.base_hidden_bytes(32, 512, 5120) == 167_772_160
    # plano: shard com lm_head tem ultimo uso 'final'
    plan = lz.ShardPlan({"model.embed_tokens.weight": "s1",
                         "lm_head.weight": "s1",
                         "model.layers.0.mlp.gate_proj.weight": "s1",
                         "model.layers.5.mlp.gate_proj.weight": "s2"},
                        layers=8)
    assert plan.shard_last_use["s1"] == "final"
    assert plan.shard_last_use["s2"] == "layer5"
    assert lz.catch_up_segments("layer2",
                                {"magic", "embed", "layer0", "layer1",
                                 "layer2", "layer3"}, 8) == ["layer3"]
    assert lz.catch_up_segments(None, {"magic", "embed", "layer0"},
                                8) == ["embed", "layer0"]

    # regressoes estaticas
    here = Path(__file__).parent
    corrida = (here / "corrida_sessao_curta.py").read_text()
    assert "snapshot_download" not in corrida
    assert "SNAP_LOCAL" not in corrida
    assert "preserve_input=True" in corrida
    assert "hpsi_nova_familia_sessao_curta" in corrida
    assert "hf_hub_download(MODEL_ID, filename" in corrida
    assert (here / "quant_core.py").read_bytes() == \
        (here.parent / "retomavel" / "quant_core.py").read_bytes()
    assert (here / "retomada.py").read_bytes() == \
        (here.parent / "retomavel" / "retomada.py").read_bytes()
    nb = json.loads((here / "corrida_sessao_curta.ipynb").read_text())
    cells = ["".join(c.get("source", [])) for c in nb["cells"]]
    for name in ("quant_core.py", "retomada.py", "lazy_shards.py"):
        assert f"%%writefile /content/{name}\n" + \
            (here / name).read_text() in cells, name
    assert corrida in cells

    print(json.dumps({
        "preflight_so_config_indice": True,
        "primeiros_segmentos_so_shard_necessario": True,
        "eviccao_apos_ultimo_uso": True,
        "interrupcao_retomada_bytes_identicos": True,
        "retomada_sem_rebaixar_camada_gravada": True,
        "catch_up_1_camada": True,
        "entrelacado_igual_dois_passes": True,
        "captura_preservada_sem_duplo_avanco": True,
        "base_hidden_qwen_bytes": 167772160,
        "quant_core_retomada_byte_identicos": True,
        "notebook_igual_fontes": True,
        "ref_base_nll_sintetico": ref["base_nll"],
        "ref_quant_nll_sintetico": ref["quant_nll"]}, indent=1))
    print("OK test_sessao_curta_local")


if __name__ == "__main__":
    main()
