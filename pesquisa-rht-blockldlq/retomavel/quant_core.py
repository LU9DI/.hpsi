# HPSI nova familia -- nucleo de quantizacao (21/12/2026)
# RHT bloco-256 + compensacao Hessiana BlockLDLQ/GPTQ, INT4 simetrico
# pos-rotacao, grupo 128, escala fp16 com clip MSE pre-fixada.
# Sem AWQ, sem descida de coordenadas, sem act-order (a rotacao
# homogeniza a diag da Hessiana; permutar colunas quebraria a
# localidade grupo/bloco e foi parte do desenho que morreu no 14B).
#
# Duck-typed numpy/torch: o MESMO codigo roda no teste local (numpy,
# sem GPU nesta VM) e na corrida Colab (torch CUDA). xp e o modulo
# (numpy ou torch); tensores sao float32 2D.
import json
import math
import struct

GROUP = 128
RHT_BLOCK = 256
BITS = 4
QMAX = 7            # codigos simetricos -8..7, escala = clip/7
CLIP_ALPHAS = (1.0, 0.95, 0.90, 0.85, 0.80)
DAMP = 0.01         # 1% da diag media (H normalizada p/ diag media 1)
LDLQ_BLOCK = 128


def _is_torch(xp):
    return xp.__name__ == "torch"


def _round_fp16(xp, x):
    if _is_torch(xp):
        return x.half().float()
    return x.astype("float16").astype("float32")


def _clamp(xp, x, lo=None, hi=None):
    """Clamp duck-typed: torch.maximum/minimum nao aceitam escalar."""
    if _is_torch(xp):
        return x.clamp(min=lo, max=hi)
    return xp.clip(x, lo, hi)


def _to_int8(xp, x):
    if _is_torch(xp):
        return x.to(xp.int8)
    return x.astype("int8")


def _eye(xp, ref, n):
    if _is_torch(xp):
        return xp.eye(n, device=ref.device, dtype=ref.dtype)
    return xp.eye(n, dtype=ref.dtype)


def hadamard_blocks(xp, x, block=RHT_BLOCK):
    """Hadamard normalizada bloco-diagonal (bloco=256) por linha.
    x: (rows, cols), cols multiplo de block. Nao muta a entrada."""
    rows, cols = x.shape
    assert cols % block == 0, (cols, block)
    y = x.reshape(rows, -1, block) * 1.0  # copia
    h = 1
    while h < block:
        v = y.reshape(rows, -1, block // (2 * h), 2, h)
        a, b = v[:, :, :, 0], v[:, :, :, 1]
        s, d = a + b, a - b
        v[:, :, :, 0] = s
        v[:, :, :, 1] = d
        h *= 2
    y = y / math.sqrt(block)
    return y.reshape(rows, cols)


def rht(xp, x, signs, block=RHT_BLOCK):
    """W -> W D Had (por linha). D=diag(signs), Had bloco-256."""
    return hadamard_blocks(xp, x * signs, block)


def rht_inverse(xp, x, signs, block=RHT_BLOCK):
    """Inversa exata de rht: W_r -> W_r Had D (Hadamard, DEPOIS sinais)."""
    return hadamard_blocks(xp, x, block) * signs


def rotate_hessian(xp, H, signs, block=RHT_BLOCK):
    """Hessiana no espaco rotacionado: H_r = Had D H D Had.
    (x_r = Had D x  =>  cov(x_r) = Had D cov(x) D Had.)"""
    A = H * signs[:, None] * signs[None, :]
    A = hadamard_blocks(xp, A, block)            # A @ Had
    A = hadamard_blocks(xp, A.T, block).T        # Had @ A
    return A


def choose_scales(xp, Wr, group=GROUP, alphas=CLIP_ALPHAS):
    """Escala simetrica por linha x grupo, clip MSE sobre Wr.
    Retorna escalas float32 ja arredondadas p/ fp16 (as do arquivo),
    shape (rows, cols//group)."""
    rows, cols = Wr.shape
    assert cols % group == 0, (cols, group)
    ng = cols // group
    scales = xp.empty((rows, ng), dtype=Wr.dtype) if not _is_torch(xp) \
        else xp.empty((rows, ng), dtype=Wr.dtype, device=Wr.device)
    for i in range(0, rows, 4096):
        g = Wr[i:i + 4096].reshape(-1, ng, group)
        amax = xp.abs(g).max(axis=2) if not _is_torch(xp) \
            else g.abs().amax(dim=2)
        best_err = None
        best_scale = None
        for alpha in alphas:
            s = (amax * (alpha / QMAX))
            s = _clamp(xp, s, lo=1e-12)
            c = _clamp(xp, xp.round(g / s[:, :, None]),
                       lo=-QMAX - 1, hi=QMAX)
            err = ((c * s[:, :, None] - g) ** 2).sum(axis=2) \
                if not _is_torch(xp) else \
                ((c * s.unsqueeze(2) - g) ** 2).sum(dim=2)
            if best_err is None:
                best_err, best_scale = err, s
            else:
                better = err < best_err
                best_err = xp.where(better, err, best_err)
                best_scale = xp.where(better, s, best_scale)
        scales[i:i + 4096] = _round_fp16(
            xp, _clamp(xp, best_scale, lo=1e-8))
    return scales


def _scale_cols(xp, scales, cols, group=GROUP):
    """Expande escalas (rows, ng) p/ (rows, cols)."""
    if _is_torch(xp):
        return scales.repeat_interleave(group, dim=1)
    return xp.repeat(scales, group, axis=1)


def rtn_int4_rht(xp, W, signs):
    """RTN INT4 simetrico pos-RHT (embed; fallback). Retorna
    (codes int8, scales fp16-como-f32, reconstrucao espaco original)."""
    Wr = rht(xp, W, signs)
    scales = choose_scales(xp, Wr)
    s_col = _scale_cols(xp, scales, W.shape[1])
    codes = _to_int8(xp, _clamp(
        xp, xp.round(Wr / s_col), lo=-QMAX - 1, hi=QMAX))
    # reconstrucao: (codes x escala) no rotacionado, inversa depois
    rec_rot = (codes.float() if _is_torch(xp)
               else codes.astype(W.dtype)) * s_col
    rec = rht_inverse(xp, rec_rot, signs)
    return codes, scales, rec


def block_ldlq_int4_rht(xp, W, H, signs, damp=DAMP, block=LDLQ_BLOCK,
                        want_proxy=False, row_chunk=16384):
    """BlockLDLQ/GPTQ INT4 simetrico pos-RHT, grade final unica.

    W (rows, cols) e H (cols, cols) float32. Escalas pre-fixadas
    (clip MSE sobre Wr, fp16) ANTES do feedback; codigos sao
    exatamente os do artefato. Sem act-order: colunas na ordem
    fisica, grupos/blocos alinhados. Linhas em chunks (lm_head
    152k linhas nao estoura a GPU; feedback e por linha, U comum).
    Retorna (codes, scales, rec_original, info) ou (None,None,None,info)
    se a fatoracao falhar em todos os damps (caller aborta, sem
    fallback silencioso: fallback esconderia falha da familia)."""
    rows, cols = W.shape
    assert H.shape == (cols, cols)
    Wr = rht(xp, W, signs)
    Hr = rotate_hessian(xp, H, signs)
    Hr = (Hr + Hr.T) * 0.5
    diag_mean = float(Hr.diagonal().mean())
    info = {"damp_used": None, "rel_fro": None, "proxy": None}
    if not math.isfinite(diag_mean) or diag_mean <= 0:
        return None, None, None, info
    Hr = Hr / diag_mean
    scales = choose_scales(xp, Wr)
    # U triangular superior com U^T U = Hr^{-1} (feedback GPTQ/LDLQ)
    U = None
    d = damp
    for _ in range(5):
        try:
            Hd = Hr + _eye(xp, Hr, cols) * d
            Hinv = xp.linalg.inv(Hd)
            Hinv = (Hinv + Hinv.T) * 0.5
            U = xp.linalg.cholesky(Hinv).T
            info["damp_used"] = d
            break
        except Exception:
            d *= 10.0
    if U is None:
        return None, None, None, info
    codes = xp.zeros((rows, cols), dtype="int8") if not _is_torch(xp) \
        else xp.zeros((rows, cols), dtype=xp.int8, device=Wr.device)
    rec = xp.zeros_like(Wr)
    err_sq = den_sq = 0.0
    num = den = 0.0
    for r0 in range(0, rows, row_chunk):
        r1 = min(r0 + row_chunk, rows)
        Wc = Wr[r0:r1]
        s_col = _scale_cols(xp, scales[r0:r1], cols)
        Q = xp.zeros_like(Wc)
        Wwork = Wc * 1.0
        for i in range(0, cols, block):
            j = min(i + block, cols)
            Wb = Wwork[:, i:j] * 1.0
            Ub = U[i:j, i:j]
            Qb = xp.zeros_like(Wb)
            Err = xp.zeros_like(Wb)
            for k in range(j - i):
                w = Wb[:, k]
                s = s_col[:, i + k]
                code = _clamp(xp, xp.round(w / s),
                              lo=-QMAX - 1, hi=QMAX)
                q = code * s
                Qb[:, k] = q
                codes[r0:r1, i + k] = _to_int8(xp, code)
                err = (w - q) / Ub[k, k]
                if k + 1 < j - i:
                    Wb[:, k + 1:] -= err[:, None] * Ub[k, k + 1:][None, :]
                Err[:, k] = err
            Q[:, i:j] = Qb
            if j < cols:
                Wwork[:, j:] -= Err @ U[i:j, j:]
        err_sq += float(((Wc - Q) ** 2).sum())
        den_sq += float((Wc ** 2).sum())
        if want_proxy:
            for i in range(0, r1 - r0, 512):
                E = (Wc[i:i + 512] - Q[i:i + 512])
                E = E.astype("float64") if not _is_torch(xp) else E.double()
                W64 = Wc[i:i + 512]
                W64 = W64.astype("float64") if not _is_torch(xp) \
                    else W64.double()
                H64 = Hr.astype("float64") if not _is_torch(xp) \
                    else Hr.double()
                num += float(((E @ H64) * E).sum())
                den += float(((W64 @ H64) * W64).sum())
        rec[r0:r1] = rht_inverse(xp, Q, signs)
    if want_proxy:
        info["proxy"] = num / max(den, 1e-30)
    info["rel_fro"] = (err_sq / max(den_sq, 1e-30)) ** 0.5
    return codes, scales, rec, info


# ---------- streaming numerico / checkpoint sem mmap ----------
def update_logsumexp(xp, running_max, running_sum, logits):
    """Atualiza logsumexp online por linha (numpy ou torch float32).

    Permite PPL com lm_head em chunks de vocabulario sem materializar
    logits (tokens x vocab) nem o lm_head inteiro em RAM/VRAM.
    running_max inicial = -inf, running_sum inicial = 0."""
    if _is_torch(xp):
        chunk_max = logits.amax(dim=1)
        new_max = xp.maximum(running_max, chunk_max)
        new_sum = (running_sum * xp.exp(running_max - new_max)
                   + xp.exp(logits - new_max[:, None]).sum(dim=1))
        return new_max, new_sum
    chunk_max = logits.max(axis=1)
    new_max = xp.maximum(running_max, chunk_max)
    new_sum = (running_sum * xp.exp(running_max - new_max)
               + xp.exp(logits - new_max[:, None]).sum(axis=1))
    return new_max, new_sum


class RawSafetensors:
    """Leitor safetensors por pread/seek+read, SEM mmap.

    O safe_open (mmap) fazia as paginas tocadas dos shards contarem
    como RSS e acumularem ao longo das 48 camadas no Colab (OOM de
    RAM no passe BF16). Aqui cada leitura aloca so o chunk pedido
    (bytearray exato) e o libera apos a copia p/ GPU; nenhum tensor
    inteiro de embed/lm_head/camada precisa existir em RAM.
    """

    _ITEMSIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8,
                 "I64": 8, "I32": 4, "I16": 2, "I8": 1,
                 "U8": 1, "BOOL": 1}

    def __init__(self, path):
        self.path = str(path)
        self._f = open(self.path, "rb")
        head = self._read_exact(0, 8)
        (header_len,) = struct.unpack("<Q", head)
        header = json.loads(self._read_exact(8, header_len))
        self._data_start = 8 + header_len
        self.entries = {}
        import os
        file_size = os.path.getsize(self.path)
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype = meta["dtype"]
            assert dtype in self._ITEMSIZE, (key, dtype)
            shape = tuple(int(x) for x in meta["shape"])
            start, end = (int(x) for x in meta["data_offsets"])
            numel = 1
            for x in shape:
                numel *= x
            assert end - start == numel * self._ITEMSIZE[dtype], key
            assert 0 <= start <= end <= file_size - self._data_start, key
            self.entries[key] = (dtype, shape, start, end)

    def _read_exact(self, offset, size):
        buf = bytearray(size)
        view = memoryview(buf)
        self._f.seek(offset)
        got = 0
        while got < size:
            n = self._f.readinto(view[got:])
            assert n, f"EOF inesperado em {self.path} @{offset}+{got}"
            got += n
        return buf

    def shape(self, key):
        return self.entries[key][1]

    def dtype(self, key):
        return self.entries[key][0]

    def tensor_bytes(self, key):
        _, _, start, end = self.entries[key]
        return self._read_exact(self._data_start + start, end - start)

    def rows_bytes(self, key, i, j):
        """Bytes das linhas [i:j) de tensor 2D (ou fatia 1D)."""
        dtype, shape, start, _ = self.entries[key]
        assert 0 <= i <= j <= shape[0], (key, i, j, shape)
        row_elems = shape[1] if len(shape) == 2 else 1
        assert len(shape) in (1, 2), (key, shape)
        row_bytes = row_elems * self._ITEMSIZE[dtype]
        return self._read_exact(self._data_start + start + i * row_bytes,
                                (j - i) * row_bytes)

    def close(self):
        self._f.close()


# ---------- packing / contabilidade (numpy, formato do artefato) ----------
def pack_codes(codes):
    """INT4 nibbles LSB-first: byte = (c0+8) | (c1+8)<<4.

    Em chunks de 1M codigos: a versao anterior convertia o tensor
    inteiro p/ int64 (gate_proj: 70M codigos = 560 MB so na copia,
    varias copias vivas = GBs de RAM)."""
    import numpy as np
    flat = codes.reshape(-1)
    out = bytearray(math.ceil(flat.size * BITS / 8))
    chunk = 1 << 20                      # par: nao quebra nibble
    for s in range(0, flat.size, chunk):
        part = flat[s:s + chunk].astype(np.int16) + 8
        assert part.min() >= 0 and part.max() <= 15
        if len(part) % 2:
            part = np.concatenate([part, [8]])
        packed = (part[0::2] | (part[1::2] << 4)).astype(np.uint8)
        out[s // 2:s // 2 + len(packed)] = packed.tobytes()
    return bytes(out)


def unpack_codes(data, rows, cols):
    import numpy as np
    out = np.empty(rows * cols, dtype=np.int8)
    chunk = 1 << 20
    for s in range(0, len(data), chunk):
        raw = np.frombuffer(data[s:s + chunk], dtype=np.uint8)
        flat = np.empty(len(raw) * 2, dtype=np.int16)
        flat[0::2] = raw & 15
        flat[1::2] = raw >> 4
        take = min(len(flat), len(out) - 2 * s)
        out[2 * s:2 * s + take] = (flat[:take] - 8).astype(np.int8)
    return out.reshape(rows, cols)


def record_bytes(name, rows, cols):
    """Bytes exatos de um registro quantizado no artefato:
    header + codigos INT4 + escalas fp16 g128 + sinais RHT (1 bit/col)."""
    return (2 + len(name.encode()) + 10
            + math.ceil(rows * cols * BITS / 8)
            + rows * math.ceil(cols / GROUP) * 2
            + math.ceil(cols / 8))


def proj_shapes(hidden, inter, kv_dim):
    return {"q_proj": (hidden, hidden), "k_proj": (kv_dim, hidden),
            "v_proj": (kv_dim, hidden), "o_proj": (hidden, hidden),
            "gate_proj": (inter, hidden), "up_proj": (inter, hidden),
            "down_proj": (hidden, inter)}


def model_accounting(hidden, inter, layers, vocab, kv_dim, qkv_bias):
    """Contabilidade exata prevista do artefato (sem headers de shard).
    Retorna params, bytes, bpw, compressao vs BF16 (2 B/param)."""
    shapes = proj_shapes(hidden, inter, kv_dim)
    art = 8  # magic
    qparams = 0
    for li in range(layers):
        for p, (r, c) in shapes.items():
            art += record_bytes(f"{li}.{p}", r, c)
            qparams += r * c
    for nm in ("embed", "lm_head"):
        art += record_bytes(nm, vocab, hidden)
        qparams += vocab * hidden
    nonq = (2 * layers + 1) * hidden
    if qkv_bias:
        nonq += layers * (hidden + 2 * kv_dim)
    art += 2 * nonq  # normas/biases BF16 crus no artefato
    # headers dos registros crus (mesmos nomes da corrida)
    raw_names = []
    for li in range(layers):
        raw_names += [f"{li}.input_layernorm",
                      f"{li}.post_attention_layernorm"]
        if qkv_bias:
            raw_names += [f"{li}.q_bias", f"{li}.k_bias", f"{li}.v_bias"]
    raw_names.append("final_norm")
    art += sum(2 + len(n.encode()) + 10 for n in raw_names)
    total = qparams + nonq
    return {"params": total, "quant_params": qparams, "nonq_params": nonq,
            "artifact_bytes": art, "bpw": art * 8 / total,
            "compression_vs_bf16": 2 * total / art}
