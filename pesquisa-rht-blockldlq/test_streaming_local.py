# Teste local do fix de RAM (sem GPU/torch): leitor safetensors
# raw sem mmap, packing INT4 em chunks, logsumexp online e
# regressoes estaticas contra os padroes que estouraram o Colab.
# Nao prova PPL: prova mecanica de streaming e memoria limitada.
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import quant_core as qc

rng = np.random.default_rng(20261221)
res = {}

# 1) RawSafetensors: shard sintetico BF16+F32, leitura por linhas
with tempfile.TemporaryDirectory() as td:
    bf16_bits = (rng.integers(0, 0x7F00, size=(1000, 64))
                 .astype("<u2"))
    f32 = rng.standard_normal((37, 128)).astype("<f4")
    norm = rng.standard_normal(64).astype("<f4")
    tensors = {
        "model.embed_tokens.weight": ("BF16", [1000, 64],
                                      bf16_bits.tobytes()),
        "model.layers.0.mlp.gate_proj.weight": ("F32", [37, 128],
                                                f32.tobytes()),
        "model.norm.weight": ("F32", [64], norm.tobytes()),
    }
    header, blob, offset = {}, b"", 0
    for key, (dtype, shape, raw) in tensors.items():
        header[key] = {"dtype": dtype, "shape": shape,
                       "data_offsets": [offset, offset + len(raw)]}
        blob += raw
        offset += len(raw)
    header["__metadata__"] = {"format": "pt"}
    hb = json.dumps(header).encode()
    path = Path(td) / "model-00001-of-00001.safetensors"
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + blob)

    reader = qc.RawSafetensors(path)
    assert reader.shape("model.embed_tokens.weight") == (1000, 64)
    assert reader.dtype("model.embed_tokens.weight") == "BF16"
    rows = np.frombuffer(
        reader.rows_bytes("model.embed_tokens.weight", 10, 25),
        dtype="<u2").reshape(15, 64)
    assert np.array_equal(rows, bf16_bits[10:25])
    rows32 = np.frombuffer(
        reader.rows_bytes("model.layers.0.mlp.gate_proj.weight", 3, 9),
        dtype="<f4").reshape(6, 128)
    assert np.array_equal(rows32, f32[3:9])
    whole = np.frombuffer(reader.tensor_bytes("model.norm.weight"),
                          dtype="<f4")
    assert np.array_equal(whole, norm)
    assert not hasattr(reader, "_handles")  # sem mmap/safe_open
    reader.close()
    res["raw_safetensors_rows_ok"] = True

# 2) pack/unpack em chunks == referencia ingenua, cruzando o chunk
#    de 1M e com total impar (padding do ultimo nibble)
for n in (1, 2, 3, 1023, (1 << 20) + 3, 2_100_001):
    codes = rng.integers(-8, 8, size=(1, n)).astype(np.int8)
    packed = qc.pack_codes(codes)
    assert len(packed) == math.ceil(n / 2), n
    flat = codes.reshape(-1).astype(np.int64) + 8
    if n % 2:
        flat = np.concatenate([flat, [8]])
    ref = (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8).tobytes()
    assert packed == ref[:len(packed)], n
    back = qc.unpack_codes(packed, 1, n)
    assert np.array_equal(back, codes), n
res["pack_chunked_ok"] = True

# 3) logsumexp online por chunks de vocab == logsumexp cheio
logits = (rng.standard_normal((257, 5000)) * 3).astype(np.float32)
run_max = np.full(257, -np.inf, dtype=np.float32)
run_sum = np.zeros(257, dtype=np.float32)
for i in range(0, 5000, 819):
    run_max, run_sum = qc.update_logsumexp(
        np, run_max, run_sum, logits[:, i:i + 819])
online = run_max + np.log(run_sum)
m = logits.max(axis=1)
full = m + np.log(np.exp(logits - m[:, None]).sum(axis=1))
assert np.abs(online - full).max() < 1e-4, np.abs(online - full).max()
res["logsumexp_online_max_err"] = float(np.abs(online - full).max())

# 4) regressoes estaticas: padroes do OOM fora, gate/metodo iguais
src = (HERE / "corrida_nova_familia.py").read_text()
for proibido in ("from safetensors import", "layer_tensors_bf16(",
                 "embed_rec =", "codes_all =",
                 'ckpt.tensor("model.embed_tokens.weight")',
                 'ckpt.tensor("lm_head.weight")', "rec.cpu()",
                 "hess[name] = h.cpu()"):
    assert proibido not in src, proibido
for obrigatorio in ("RawSafetensors", "embed_hidden_streaming",
                    "build_decoder_layer_streaming", "rows_gpu",
                    "update_logsumexp", "release_memory",
                    "base_rss_peak_gb"):
    assert obrigatorio in src, obrigatorio
assert "GATE_MIN_COMPRESSION, GATE_MAX_PPL_DELTA_PCT = 3.50, 5.0" in src
assert "BPW_BUDGET = 4.25" in src
assert "CAL_SEQS_PER_DOMAIN = 32" in src
assert "rht256_blockldlq_int4_sym_g128" in src
res["static_regressions_ok"] = True

# 5) notebook == fontes (apos build_notebook.py)
nb = json.loads((HERE / "corrida_nova_familia.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"]
         if c["cell_type"] == "code"]
core = (HERE / "quant_core.py").read_text()
assert any(c == "%%writefile /content/quant_core.py\n" + core
           for c in cells), "notebook quant_core desatualizado"
assert src in cells, "notebook corrida desatualizado"
res["notebook_matches_sources"] = True

print(json.dumps(res, indent=1))
print("OK test_streaming_local")
