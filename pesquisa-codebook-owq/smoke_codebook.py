#!/usr/bin/env python3
"""HPSI codebook QuIP#/VQ — smoke executavel (2 camadas), GPU/CPU.

Desenho (orcamento.json): RHT bloco-256 + sinais 1 bit/coluna, vetores
dim-8 no espaco rotacionado, residual VQ com 4 indices de 8 bits
(4,0 bpw) + escala FP16 por bloco de 32 pesos (0,5 bpw) + codebooks
por projecao + sinais + nao-quantizados  =>  ~4,50 bpw / ~3,55x vs BF16
no Qwen2.5-14B.  TENSAO DECLARADA: 4,50 bpw estoura o teto de gate de
4,25 bpw; este smoke mede se o ganho de proxy justifica gastar o
orcamento ate 3,50-3,60x, nao aprova PPL nem FINAL_GO.

Gate do smoke (trava Lucas 2026-12-21): proxy Hessiano
trace(E H E^T)/trace(W H W^T) + erro de hidden da camada vs BF16.
rel_fro e so diagnostico (LDLQ o sacrifica de proposito).
Baselines escalares no mesmo RHT: RTN INT4 g128 e BlockLDLQ/GPTQ
INT4 g128 (4,125 bpw — menos bits que o VQ; comparacao declarada).

Backends: numpy sempre (CPU). Se torch estiver instalado e houver
device, usa torch para matmuls grandes/cholesky/forward. Nenhum
`cuda` hardcoded alem da API do torch: build ROCm do PyTorch expoe
AMD via torch.cuda, entao o mesmo script roda em Nebius (NVIDIA) e
AMD ROCm sem alteracao. Sem torch, cai para numpy/CPU.

Uso:
  python3 smoke_codebook.py --dry-run --out resultado_dryrun.json
  python3 smoke_codebook.py --model-dir /path/Qwen2.5-14B \
      --layers 0,1 --calib-file tokens.npy --out resultado_smoke.json
  python3 smoke_codebook.py --hf-model Qwen/Qwen2.5-14B ...  (requer
      huggingface_hub; baixa shards — nunca no dry-run)
"""
import argparse, hashlib, json, math, os, struct, sys, time
import numpy as np

SEED_DEFAULT = 20261221
GATE_TETO_BPW = 4.25
ALVO_COMPRESSAO = (3.50, 3.60)
PROJS = ["q_proj", "k_proj", "v_proj", "o_proj",
         "gate_proj", "up_proj", "down_proj"]
PROJ_PATH = {"q_proj": "self_attn.q_proj", "k_proj": "self_attn.k_proj",
             "v_proj": "self_attn.v_proj", "o_proj": "self_attn.o_proj",
             "gate_proj": "mlp.gate_proj", "up_proj": "mlp.up_proj",
             "down_proj": "mlp.down_proj"}


# ---------------------------------------------------------------- backend
class Backend:
    """numpy ou torch (CUDA/ROCm via API torch.cuda). Tensores do core
    sao numpy; torch acelera operacoes grandes pontuais."""

    def __init__(self, device="auto"):
        self.torch = None
        self.device = "cpu"
        self.name = "numpy-cpu"
        if device in ("auto", "cuda", "gpu"):
            try:
                import torch
                if torch.cuda.is_available():
                    self.torch = torch
                    self.device = "cuda"
                    self.name = f"torch-{torch.cuda.get_device_name(0)}"
                    # ROCm tambem reporta aqui; hip version distingue.
                    hip = getattr(torch.version, "hip", None)
                    if hip:
                        self.name += f" (ROCm/HIP {hip})"
                elif device in ("cuda", "gpu"):
                    raise RuntimeError("device cuda/gpu pedido mas "
                                       "torch.cuda indisponivel")
            except ImportError:
                if device in ("cuda", "gpu"):
                    raise RuntimeError("device cuda/gpu pedido mas torch "
                                       "nao instalado")
        elif device != "cpu":
            raise ValueError(f"device desconhecido: {device}")

    def matmul(self, a, b):
        """a (m,k) float32 numpy, b (k,n) -> (m,n) numpy, via GPU se houver
        e o tamanho justificar a transferencia."""
        if self.torch is not None and a.size + b.size > 4_000_000:
            t = self.torch
            with t.no_grad():
                x = t.from_numpy(np.ascontiguousarray(a)).to(self.device)
                y = t.from_numpy(np.ascontiguousarray(b)).to(self.device)
                return (x @ y).cpu().numpy()
        return a @ b

    def cholesky(self, a):
        if self.torch is not None and a.size > 4_000_000:
            t = self.torch
            with t.no_grad():
                x = t.from_numpy(np.ascontiguousarray(a)).to(self.device)
                return t.linalg.cholesky(x).cpu().numpy()
        return np.linalg.cholesky(a)


# ------------------------------------------------------------------- RHT
def signs_for(tag, cols, seed=SEED_DEFAULT):
    s = int(hashlib.sha256(f"{seed}:{tag}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(s)
    return np.where(rng.random(cols) < 0.5, -1.0, 1.0).astype(np.float32)


def fwht_blocks(x, block=256):
    """Hadamard normalizada por blocos ao longo do ultimo eixo.
    cols deve ser multiplo de block (5120, 13824, 1024 sao de 256? nao:
    13824/256=54, 5120/256=20, 1024/256=4 — sim). Auto-inversa."""
    cols = x.shape[-1]
    if cols % block:
        raise ValueError(f"cols {cols} nao multiplo do bloco RHT {block}")
    y = x.reshape(x.shape[:-1] + (cols // block, block)).astype(np.float32).copy()
    h = 1
    while h < block:
        y = y.reshape(y.shape[:-1] + (block // (2 * h), 2, h))
        a, b = y[..., 0, :].copy(), y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(x.shape[:-1] + (cols // block, block))
        h *= 2
    return (y.reshape(x.shape) / math.sqrt(block)).astype(np.float32)


def rht(w, signs, block=256):
    return fwht_blocks(w * signs, block)


def rht_inv(wr, signs, block=256):
    return fwht_blocks(wr, block) * signs


def rotate_hessian(h, signs, block=256):
    """H_rot = R^T H R com R = diag(signs) * Hadamard-bloco (ortogonal)."""
    return fwht_blocks(fwht_blocks(h * signs[None, :], block).T
                       * signs[None, :], block).T.copy()


# ------------------------------------------------------------- codebook VQ
def _assign(x, centers, backend, chunk=8192):
    """Indice do centroide mais proximo para cada vetor de x (n,dim).

    argmin de ||x-c||^2 == argmin de (||c||^2 - 2 x.c): o termo ||x||^2 e
    constante por linha e sai da conta. Buffer reutilizado, chunk menor
    p/ cache. Medido 2026-12-22 (sintetico 120k x dim8, k=256): assign
    0,240s->0,175s labels identicos; kmeans 20 iters 6,70s->3,85s (1,74x)
    com o update por bincount abaixo, inercia final identica. Sem mudar
    matematica/bytes/bpw; associacao float pode diferir ~1e-6.
    Nota: chunk antigo (65536) nunca cruzava o limiar de 4M elementos do
    Backend.matmul, ou seja, assign sempre rodou em CPU mesmo com GPU;
    backend mantido na assinatura por compatibilidade. Variante GPU
    (chunk grande/torch) fica p/ depois do checkpoint STOP7, com A/B."""
    ct = np.ascontiguousarray(centers.T)
    c2 = (centers ** 2).sum(1)
    out = np.empty(len(x), dtype=np.int64)
    buf = np.empty((min(chunk, len(x)), len(centers)), np.float32)
    for i in range(0, len(x), chunk):
        xb = x[i:i + chunk]
        b = buf[:len(xb)]
        np.matmul(xb, ct, out=b)
        b *= -2.0
        b += c2
        out[i:i + chunk] = b.argmin(1)
    return out


def kmeans(x, k, iters, rng, backend):
    if len(x) < k:
        raise ValueError(f"amostra {len(x)} < codebook {k}")
    centers = x[rng.choice(len(x), k, replace=False)].copy()
    for _ in range(iters):
        lab = _assign(x, centers, backend)
        cnt = np.bincount(lab, minlength=k).astype(np.float32)
        sums = np.zeros((k, x.shape[1]), np.float32)
        for d_ in range(x.shape[1]):
            sums[:, d_] = np.bincount(lab, weights=x[:, d_], minlength=k)
        empty = cnt == 0
        centers = np.where(empty[:, None], centers,
                           sums / np.maximum(cnt, 1)[:, None]
                           ).astype(np.float32)
        for j in np.flatnonzero(empty):  # vazio: pior ponto, como antes
            d = ((x - centers[lab]) ** 2).sum(1)
            centers[j] = x[int(d.argmax())]
    return centers.astype(np.float32)


def _fp8_e4m3(x):
    """Arredonda positivos para FP8 e4m3 (mantissa 3 bits), vetorizado."""
    x = np.maximum(x.astype(np.float64), 1e-12)
    e = np.floor(np.log2(x))
    m_q = np.round(x / 2.0 ** e * 8) / 8
    carry = m_q >= 2.0
    return (np.where(carry, 1.0, m_q)
            * 2.0 ** np.where(carry, e + 1, e)).astype(np.float32)


class RVQ:
    """Residual VQ dim-8: `stages` codebooks de 256 entradas.
    Escala por bloco de `scale_block` pesos (linha, espaco rotacionado);
    vetores normalizados pela RMS do bloco antes do VQ.
    scale_mode: 'fp16' (2B/bloco), 'fp8' (1B/bloco e4m3) ou 'hier4'
    (RMS da linha FP16 + razao log2 do bloco em 4 bits, passo 0,2,
    +-1,4 — sweep_bpw.py 2026-12-22: fecha <=4,25bpw sem colapsar)."""

    def __init__(self, dim=8, stages=4, size=256, scale_block=32,
                 scale_mode="fp16"):
        if scale_mode not in ("fp16", "fp8", "hier4"):
            raise ValueError(f"scale_mode desconhecido: {scale_mode}")
        self.dim, self.stages, self.size = dim, stages, size
        self.scale_block, self.scale_mode = scale_block, scale_mode
        self.codebooks = None  # (stages, size, dim) float32

    def _scales(self, wr):
        rows, cols = wr.shape
        b = wr.reshape(rows, cols // self.scale_block, self.scale_block)
        s = np.maximum(np.sqrt((b ** 2).mean(2)), 1e-12).astype(np.float32)
        if self.scale_mode == "fp16":
            return s.astype(np.float16).astype(np.float32)
        if self.scale_mode == "fp8":
            return _fp8_e4m3(s)
        row = np.maximum(np.sqrt((wr ** 2).mean(1, keepdims=True)), 1e-12)
        row = row.astype(np.float16).astype(np.float32)
        q = np.clip(np.round(np.log2(s / row) / 0.2), -7, 7) * 0.2
        return (row * 2.0 ** q).astype(np.float32)

    def _vectors(self, wr, scales):
        rows, cols = wr.shape
        v = wr.reshape(rows, cols // self.dim, self.dim)
        s = np.repeat(scales, self.scale_block // self.dim, axis=1)
        return (v / s[:, :, None]).reshape(-1, self.dim), s

    def train(self, wr, rng, backend, train_vectors=120000, iters=20):
        scales = self._scales(wr)
        vecs, _ = self._vectors(wr, scales)
        if len(vecs) > train_vectors:
            vecs = vecs[rng.choice(len(vecs), train_vectors, replace=False)]
        resid = vecs
        books = []
        for _ in range(self.stages):
            c = kmeans(resid, self.size, iters, rng, backend)
            books.append(c)
            resid = resid - c[_assign(resid, c, backend)]
        self.codebooks = np.stack(books)
        return self

    def encode_decode(self, wr, backend):
        """Quantiza matriz rotacionada completa; devolve reconstrucao."""
        rows, cols = wr.shape
        scales = self._scales(wr)
        vecs, s = self._vectors(wr, scales)
        recon = np.zeros_like(vecs)
        resid = vecs
        for st in range(self.stages):
            c = self.codebooks[st]
            recon += c[_assign(resid, c, backend)]
            resid = vecs - recon
        out = (recon.reshape(rows, cols // self.dim, self.dim)
               * s[:, :, None]).reshape(rows, cols)
        return out.astype(np.float32)

    def encode_decode_block(self, wb, scales_b, backend):
        """Bloco de colunas (rows, b) com escalas ja fixadas (p/ feedback
        LDLQ): b multiplo de dim e de scale_block nao e exigido; escala
        por vetor derivada de scales_b (rows, b//scale_block) ou, se o
        bloco cruza fronteira, o chamador passa escala por vetor."""
        rows, b = wb.shape
        v = wb.reshape(rows, b // self.dim, self.dim)
        s = scales_b.reshape(rows, b // self.dim, 1)
        vecs = (v / s).reshape(-1, self.dim)
        recon = np.zeros_like(vecs)
        resid = vecs
        for st in range(self.stages):
            c = self.codebooks[st]
            recon += c[_assign(resid, c, backend)]
            resid = vecs - recon
        return (recon.reshape(rows, b // self.dim, self.dim) * s
                ).reshape(rows, b).astype(np.float32)


def vq_quantize(w, signs, backend, rng, dim=8, stages=4, size=256,
                scale_block=32, scale_mode="fp16", train_vectors=120000,
                iters=20, h_rot=None, ldlq_feedback=False, damp_frac=0.1):
    """W -> reconstrucao no espaco original via RHT+RVQ.
    Com ldlq_feedback e h_rot: feedback de erro em super-colunas de
    `dim` colunas (block-GPTQ): Err=(Wb-Qb)@inv(Ubb), W_rest -= Err@U[b,rest],
    U = Cholesky superior de inv(H_rot+damp)."""
    wr = rht(w, signs)
    rvq = RVQ(dim, stages, size, scale_block, scale_mode).train(
        wr, rng, backend, train_vectors, iters)
    if not ldlq_feedback:
        return rht_inv(rvq.encode_decode(wr, backend), signs), rvq
    if scale_mode != "fp16":
        raise ValueError("ldlq_feedback so com scale_mode=fp16 "
                         "(escala dinamica nao modela fp8/hier4)")
    if h_rot is None:
        raise ValueError("ldlq_feedback exige h_rot")
    u = _chol_inv_upper(h_rot, backend, damp_frac=damp_frac)
    rows, cols = wr.shape
    scales = rvq._scales(wr)
    s_vec = np.repeat(scales, scale_block // dim, axis=1)  # por vetor
    work = wr.copy()
    out = np.empty_like(wr)
    for j in range(0, cols, dim):
        if j % scale_block == 0:  # escala dinamica do bloco corrigido
            blk = work[:, j:j + scale_block]
            s_new = np.maximum(np.sqrt((blk ** 2).mean(1)), 1e-12)
            s_vec[:, j // dim:(j + scale_block) // dim] = \
                s_new.astype(np.float16).astype(np.float32)[:, None]
        wb = work[:, j:j + dim]
        qb = rvq.encode_decode_block(wb, s_vec[:, j // dim:j // dim + 1],
                                     backend)
        out[:, j:j + dim] = qb
        if j + dim < cols:
            ubb = u[j:j + dim, j:j + dim]
            err = np.linalg.solve(ubb.T, (wb - qb).T).T  # (wb-qb)@inv(ubb)
            work[:, j + dim:] -= backend.matmul(err, u[j:j + dim, j + dim:])
    return rht_inv(out, signs), rvq


# --------------------------------------------------------- baselines INT4
def _chol_inv_upper(h, backend, damp_frac=0.01):
    """U superior com U^T U = inv(H + damp I) (convencao GPTQ)."""
    damp = damp_frac * float(np.mean(np.diag(h)))
    for _ in range(6):
        try:
            chol = backend.cholesky(
                (h + damp * np.eye(len(h), dtype=np.float32)).astype(np.float32))
            inv = np.linalg.inv(chol)
            return np.linalg.cholesky(inv @ inv.T).T.astype(np.float32)
        except np.linalg.LinAlgError:
            damp *= 10
    raise np.linalg.LinAlgError("Hessiana nao-definida mesmo com damp")


def _int4_scales(wr, group=128):
    rows, cols = wr.shape
    b = wr.reshape(rows, cols // group, group)
    s = np.maximum(np.abs(b).max(2) / 7.0, 1e-12)
    return s.astype(np.float16).astype(np.float32)


def rtn_int4(w, signs, group=128):
    wr = rht(w, signs)
    rows, cols = wr.shape
    s = np.repeat(_int4_scales(wr, group), group, axis=1)
    q = np.clip(np.round(wr / s), -8, 7) * s
    return rht_inv(q.astype(np.float32), signs)


def ldlq_int4(w, signs, h_rot, backend, group=128, block=128,
              damp_frac=0.1):
    """BlockLDLQ/GPTQ escalar INT4 g128 no espaco rotacionado.
    Escala recomputada ao entrar em cada grupo a partir dos pesos ja
    corrigidos pelo feedback (escala estatica estoura o range INT4
    com Hessiana mal-condicionada e reprova o baseline injustamente)."""
    wr = rht(w, signs)
    rows, cols = wr.shape
    u = _chol_inv_upper(h_rot, backend, damp_frac=damp_frac)
    work = wr.copy()
    out = np.empty_like(wr)
    for j0 in range(0, cols, block):
        j1 = min(j0 + block, cols)
        wb = work[:, j0:j1].copy()
        s = np.repeat(_int4_scales(wb, group), group, axis=1) \
            if j1 - j0 == group else np.repeat(
                _int4_scales(work[:, j0:j0 + group], group), group, axis=1)
        s = np.pad(s, ((0, 0), (0, max(0, (j1 - j0) - s.shape[1]))),
                   mode="edge")[:, :j1 - j0]
        qb = np.empty_like(wb)
        for j in range(j1 - j0):
            col = wb[:, j]
            q = np.clip(np.round(col / s[:, j]), -8, 7) * s[:, j]
            qb[:, j] = q
            if j + 1 < j1 - j0:
                err = (col - q) / u[j0 + j, j0 + j]
                wb[:, j + 1:] -= np.outer(err, u[j0 + j, j0 + j + 1:j1])
        out[:, j0:j1] = qb
        if j1 < cols:
            err = (wb - qb) / np.diag(u[j0:j1, j0:j1])[None, :]
            work[:, j1:] -= backend.matmul(err, u[j0:j1, j1:])
    return rht_inv(out, signs)


# ---------------------------------------------------------------- metricas
def metrics(w, rec, x, backend):
    """proxy Hessiano = ||X E^T||_F^2/||X W^T||_F^2 (=trace(EHE^T)/trace(WHW^T)
    com H=X^TX/n); erro de saida/hidden da projecao = sqrt(proxy)."""
    e = (w - rec).astype(np.float32)
    num = float((backend.matmul(x, e.T) ** 2).sum())
    den = float((backend.matmul(x, w.T) ** 2).sum())
    proxy = num / max(den, 1e-30)
    return {"rel_fro": float(np.sqrt((e ** 2).sum() / (w ** 2).sum())),
            "proxy_hessiano": proxy,
            "erro_saida_rel": math.sqrt(proxy)}


def accounting_14b(stages=4, dim=8, size=256, scale_block=32,
                   scale_mode="fp16", layers=48, projs_por_camada=7):
    """Conta itemizada do artefato 14B (params de orcamento_bytes.json)."""
    total, quant, nonq = 14770033664, 14769192960, 840704
    idx_bytes = quant * stages * math.log2(size) / dim / 8
    if scale_mode == "fp16":
        scale_bytes = quant / scale_block * 2
    elif scale_mode == "fp8":
        scale_bytes = quant / scale_block * 1
    elif scale_mode == "hier4":  # 4 bits/bloco + RMS de linha FP16
        rows_14b = layers * (5120 + 1024 + 1024 + 5120 + 13824 + 13824 + 5120)
        scale_bytes = quant / scale_block * 0.5 + rows_14b * 2
    else:
        raise ValueError(f"scale_mode desconhecido: {scale_mode}")
    signs_bytes = 268544
    codebook_bytes = layers * projs_por_camada * stages * size * dim * 2
    nonq_bytes = nonq * 2
    art = idx_bytes + scale_bytes + signs_bytes + codebook_bytes + nonq_bytes
    bpw = art * 8 / total
    return {"params": total, "quant_params": quant, "nonq_params": nonq,
            "indices_bytes": int(idx_bytes), "escalas_bytes": int(scale_bytes),
            "sinais_rht_bytes": signs_bytes,
            "codebooks_bytes": int(codebook_bytes),
            "nao_quantizados_bytes": int(nonq_bytes),
            "artifact_bytes": int(art), "bpw": bpw,
            "compressao_vs_bf16": 2 * total / art,
            "alvo_3_50_3_60x": ALVO_COMPRESSAO[0] <= 2 * total / art
            <= ALVO_COMPRESSAO[1],
            "teto_gate_bpw": GATE_TETO_BPW,
            "estoura_teto_4_25bpw": bpw > GATE_TETO_BPW,
            "nota": "4,50bpw mira 3,50-3,60x e ESTOURA o teto declarado "
                    "de 4,25bpw do gate; decisao de orcamento, nao escondida"}


# ------------------------------------------------------------- safetensors
class SafeTensorsDir:
    """Leitor minimo de shards safetensors (BF16/F16/F32), sem dependencias.
    So le os tensores pedidos (seek por offset)."""

    def __init__(self, model_dir):
        self.dir = model_dir
        idx = os.path.join(model_dir, "model.safetensors.index.json")
        self.map = {}
        if os.path.exists(idx):
            with open(idx) as f:
                self.map = json.load(f)["weight_map"]
        self._headers = {}

    def _header(self, fname):
        if fname not in self._headers:
            with open(os.path.join(self.dir, fname), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            self._headers[fname] = (8 + n, hdr)
        return self._headers[fname]

    def tensor(self, key):
        fname = self.map.get(key, "model.safetensors")
        base, hdr = self._header(fname)
        if key not in hdr:
            raise KeyError(f"{key} nao esta em {fname}")
        m = hdr[key]
        a, b = m["data_offsets"]
        with open(os.path.join(self.dir, fname), "rb") as f:
            f.seek(base + a)
            raw = f.read(b - a)
        if m["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            arr = u.view(np.float32)
        elif m["dtype"] == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif m["dtype"] == "F32":
            arr = np.frombuffer(raw, dtype=np.float32)
        else:
            raise ValueError(f"dtype nao suportado: {m['dtype']}")
        return arr.reshape(m["shape"]).copy()


# ------------------------------------------------------------ forward Qwen
def rmsnorm(x, w, eps=1e-6):
    return (x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w
            ).astype(np.float32)


def _rope(x, cos, sin):
    # x: (seq, heads, head_dim); rotacao half-split (padrao Qwen/HF)
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    rot = np.concatenate([-x2, x1], axis=-1)
    return x * cos[:, None, :] + rot * sin[:, None, :]


def layer_forward(h, wts, cfg, backend, capture=None):
    """Uma camada decoder Qwen2 (pre-norm, GQA, RoPE, SwiGLU), float32.
    h: (seq, hidden). capture: dict proj->lista de entradas (calibracao)."""
    seq, hidden = h.shape
    nh, nkv, hd = cfg["heads"], cfg["kv_heads"], cfg["head_dim"]
    xn = rmsnorm(h, wts["input_layernorm"], cfg["eps"])
    if capture is not None:
        for p in ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
            capture.setdefault(p, []).append(xn)
    q = backend.matmul(xn, wts["q_proj"].T) + wts.get("q_bias", 0)
    k = backend.matmul(xn, wts["k_proj"].T) + wts.get("k_bias", 0)
    v = backend.matmul(xn, wts["v_proj"].T) + wts.get("v_bias", 0)
    q = q.reshape(seq, nh, hd)
    k = k.reshape(seq, nkv, hd)
    v = v.reshape(seq, nkv, hd)
    pos = np.arange(seq)
    freqs = 1.0 / (cfg["rope_theta"] ** (np.arange(0, hd, 2) / hd))
    ang = np.outer(pos, freqs)
    cos = np.concatenate([np.cos(ang)] * 2, axis=-1).astype(np.float32)
    sin = np.concatenate([np.sin(ang)] * 2, axis=-1).astype(np.float32)
    q, k = _rope(q, cos, sin), _rope(k, cos, sin)
    rep = nh // nkv
    k = np.repeat(k, rep, axis=1)
    v = np.repeat(v, rep, axis=1)
    att = np.einsum("shd,thd->hst", q, k) / math.sqrt(hd)
    mask = np.triu(np.full((seq, seq), -1e30, dtype=np.float32), 1)
    att = att + mask[None]
    att = np.exp(att - att.max(-1, keepdims=True))
    att = (att / att.sum(-1, keepdims=True)).astype(np.float32)
    ctx = np.einsum("hst,thd->shd", att, v).reshape(seq, nh * hd)
    if capture is not None:
        capture.setdefault("o_proj", []).append(ctx)
    h = h + backend.matmul(ctx, wts["o_proj"].T)
    xn2 = rmsnorm(h, wts["post_attention_layernorm"], cfg["eps"])
    # gate/up capturam xn2 (nao xn): corrige o registro acima
    if capture is not None:
        capture["gate_proj"][-1] = xn2
        capture["up_proj"][-1] = xn2
    g = backend.matmul(xn2, wts["gate_proj"].T)
    up = backend.matmul(xn2, wts["up_proj"].T)
    act = (g / (1 + np.exp(-g)) * up).astype(np.float32)
    if capture is not None:
        capture.setdefault("down_proj", []).append(act)
    return (h + backend.matmul(act, wts["down_proj"].T)).astype(np.float32)


# ------------------------------------------------------------------- smoke
def run_smoke(layers_wts, embed, token_ids, cfg, backend, args):
    """layers_wts: lista de dicts por camada (pesos + norms/bias).
    Devolve dict resultado (JSON-serializavel)."""
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    # Forward BF16 de referencia + captura de calibracao por projecao.
    capture = {li: {} for li in range(len(layers_wts))}
    chunks = [token_ids[i:i + args.chunk_len]
              for i in range(0, len(token_ids), args.chunk_len)]
    h_refs = [embed[c].astype(np.float32) for c in chunks]
    hidden_ref = []  # por camada: lista de hidden por chunk
    hs = h_refs
    for li, wts in enumerate(layers_wts):
        hs = [layer_forward(h, wts, cfg, backend, capture[li]) for h in hs]
        hidden_ref.append(hs)
    rows, quant_wts = [], []
    max_dense = 0
    for li, wts in enumerate(layers_wts):
        qw = dict(wts)
        for proj in PROJS:
            tp = time.time()
            w = wts[proj]
            max_dense = max(max_dense, w.nbytes)
            x = np.concatenate(capture[li][proj], axis=0)
            if len(x) > args.calib_rows:
                x = x[rng.choice(len(x), args.calib_rows, replace=False)]
            x = x.astype(np.float32)
            tag = f"{args.layer_ids[li]}.{proj}"
            signs = signs_for(tag, w.shape[1], args.seed)
            h_rot = None
            if args.ldlq_feedback or "ldlq" in args.baselines:
                hess = backend.matmul(x.T, x) / len(x)
                h_rot = rotate_hessian(hess, signs, args.rht_block)
            rec, _ = vq_quantize(
                w, signs, backend, rng, dim=args.dim, stages=args.stages,
                size=args.codebook_size, scale_block=args.scale_block,
                scale_mode=args.scale_mode,
                train_vectors=args.train_vectors, iters=args.kmeans_iters,
                h_rot=h_rot, ldlq_feedback=args.ldlq_feedback,
                damp_frac=args.damp_frac)
            row = {"camada": args.layer_ids[li], "proj": proj,
                   "shape": list(w.shape), "vq": metrics(w, rec, x, backend)}
            qw[proj] = rec
            if "rtn" in args.baselines:
                row["rtn_int4"] = metrics(w, rtn_int4(w, signs), x, backend)
            if "ldlq" in args.baselines:
                row["ldlq_int4"] = metrics(
                    w, ldlq_int4(w, signs, h_rot, backend,
                              damp_frac=args.damp_frac), x, backend)
            for base in ("rtn_int4", "ldlq_int4"):
                if base in row:
                    row[f"vantagem_proxy_vq_vs_{base}_x"] = (
                        row[base]["proxy_hessiano"]
                        / max(row["vq"]["proxy_hessiano"], 1e-30))
            row["tempo_s"] = round(time.time() - tp, 2)
            rows.append(row)
            print(json.dumps({"camada": row["camada"], "proj": proj,
                              "proxy_vq": row["vq"]["proxy_hessiano"],
                              "vantagem_vs_ldlq": row.get(
                                  "vantagem_proxy_vq_vs_ldlq_int4_x")}),
                  flush=True)
            if args.early_abort and len(rows) >= 4:
                ratios = [r.get("vantagem_proxy_vq_vs_ldlq_int4_x",
                                 r.get("vantagem_proxy_vq_vs_rtn_int4_x", 0))
                           for r in rows]
                if float(np.median(ratios)) < 1.0:
                    row["aborto_cedo"] = ("mediana vantagem proxy VQ < 1x "
                                          "vs baseline escalar")
                    break
        quant_wts.append(qw)
        if rows and "aborto_cedo" in rows[-1]:
            break
    # Erro de hidden: forward com pesos VQ vs referencia BF16.
    hidden_err = []
    if len(quant_wts) == len(layers_wts):
        hs = h_refs
        for li, qw in enumerate(quant_wts):
            hs = [layer_forward(h, qw, cfg, backend) for h in hs]
            err2 = sum(float(((h - r) ** 2).sum())
                       for h, r in zip(hs, hidden_ref[li]))
            ref2 = sum(float((r ** 2).sum()) for r in hidden_ref[li])
            dot = sum(float((h * r).sum())
                      for h, r in zip(hs, hidden_ref[li]))
            h2 = sum(float((h ** 2).sum()) for h in hs)
            hidden_err.append({
                "camada": args.layer_ids[li],
                "erro_hidden_rel_fro": float(np.sqrt(err2 / ref2)),
                "cosseno": float(dot / np.sqrt(h2 * ref2))})
    ratios_ldlq = [r["vantagem_proxy_vq_vs_ldlq_int4_x"] for r in rows
                   if "vantagem_proxy_vq_vs_ldlq_int4_x" in r]
    ratios_rtn = [r["vantagem_proxy_vq_vs_rtn_int4_x"] for r in rows
                  if "vantagem_proxy_vq_vs_rtn_int4_x" in r]
    med = lambda v: float(np.median(v)) if v else None
    veredito = "INCONCLUSIVO"
    if ratios_ldlq:
        veredito = ("VQ_VENCE_PROXY_SMOKE" if med(ratios_ldlq) > 1.0
                    else "VQ_NAO_VENCE_PROXY_ABORTAR_OU_REDESENHAR")
    return {
        "scope": "SMOKE_CODEBOOK_PROXY_E_HIDDEN_NAO_APROVA_PPL_NEM_FINAL_GO",
        "backend": backend.name, "device": backend.device,
        "seed": args.seed, "camadas": args.layer_ids,
        "desenho": {"rht_block": args.rht_block, "vq_dim": args.dim,
                    "stages_indices_8bit": args.stages,
                    "codebook_size": args.codebook_size,
                    "scale_block": args.scale_block, "scale_mode": args.scale_mode,
                    "ldlq_feedback_vq": args.ldlq_feedback,
                    "damp_frac": args.damp_frac,
                    "baselines": args.baselines,
                    "bpw_baseline_escalar": 4.125},
        "orcamento_14b": accounting_14b(args.stages, args.dim,
                                        args.codebook_size, args.scale_block, args.scale_mode),
        "projecoes": rows,
        "vantagem_mediana_proxy_vq_vs_ldlq_x": med(ratios_ldlq),
        "vantagem_mediana_proxy_vq_vs_rtn_x": med(ratios_rtn),
        "erro_hidden_por_camada": hidden_err,
        "veredito_smoke": veredito,
        "dense_bytes_materialized_modelo_inteiro": 0,
        "dense_bytes_max_uma_projecao": int(max_dense),
        "tempo_total_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ fontes
def synthetic(args):
    """Modelo miniatura estruturado (low-rank + outliers) p/ dry-run:
    exercita o caminho inteiro sem baixar nada."""
    rng = np.random.default_rng(args.seed)
    hidden, inter = args.dry_hidden, args.dry_inter
    cfg = {"heads": 4, "kv_heads": 2, "head_dim": hidden // 4,
           "eps": 1e-6, "rope_theta": 1000000.0}
    vocab = 512

    def wmat(rows, cols, scale=0.02):
        low = rng.standard_normal((rows, 16)).astype(np.float32) \
            @ rng.standard_normal((16, cols)).astype(np.float32) / 4
        w = (rng.standard_normal((rows, cols)).astype(np.float32)
             + 0.7 * low) * scale
        w[rng.random(w.shape) < 0.001] *= 6  # outliers residuais
        return w.astype(np.float32)

    embed = (rng.standard_normal((vocab, hidden)) * 0.05).astype(np.float32)
    # estrutura no embedding => ativacoes correlacionadas (Hessiana realista)
    embed += (rng.standard_normal((vocab, 8)) @
              rng.standard_normal((8, hidden)) * 0.03).astype(np.float32)
    layers = []
    for _ in args.layer_ids:
        layers.append({
            "input_layernorm": np.ones(hidden, np.float32),
            "post_attention_layernorm": np.ones(hidden, np.float32),
            "q_proj": wmat(hidden, hidden), "k_proj": wmat(hidden // 2, hidden),
            "v_proj": wmat(hidden // 2, hidden), "o_proj": wmat(hidden, hidden),
            "gate_proj": wmat(inter, hidden), "up_proj": wmat(inter, hidden),
            "down_proj": wmat(hidden, inter),
            "q_bias": np.zeros(hidden, np.float32),
            "k_bias": np.zeros(hidden // 2, np.float32),
            "v_bias": np.zeros(hidden // 2, np.float32)})
    ids = rng.integers(0, vocab, args.seq_len)
    return layers, embed, ids, cfg


def load_real(args):
    model_dir = args.model_dir
    if args.hf_model:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise SystemExit("--hf-model requer huggingface_hub "
                             "(pip install huggingface_hub) ou use --model-dir")
        model_dir = snapshot_download(
            args.hf_model,
            allow_patterns=["*.safetensors", "*.json"])
    if not model_dir:
        raise SystemExit("informe --dry-run, --model-dir ou --hf-model")
    cfg = {"heads": 40, "kv_heads": 8, "head_dim": 128, "eps": 1e-6,
           "rope_theta": 1000000.0}
    cpath = os.path.join(model_dir, "config.json")
    if os.path.exists(cpath):
        with open(cpath) as f:
            c = json.load(f)
        cfg.update(heads=c.get("num_attention_heads", 40),
                   kv_heads=c.get("num_key_value_heads", 8),
                   head_dim=c.get("hidden_size", 5120)
                   // c.get("num_attention_heads", 40),
                   eps=c.get("rms_norm_eps", 1e-6),
                   rope_theta=c.get("rope_theta", 1000000.0))
    st = SafeTensorsDir(model_dir)
    embed = st.tensor("model.embed_tokens.weight")
    layers = []
    for li in args.layer_ids:
        p = f"model.layers.{li}."
        wts = {"input_layernorm": st.tensor(p + "input_layernorm.weight"),
               "post_attention_layernorm":
                   st.tensor(p + "post_attention_layernorm.weight")}
        for proj in PROJS:
            wts[proj] = st.tensor(p + PROJ_PATH[proj] + ".weight")
        for b in ("q", "k", "v"):
            try:
                wts[b + "_bias"] = st.tensor(p + f"self_attn.{b}_proj.bias")
            except KeyError:
                pass
        layers.append(wts)
    if args.calib_file:
        if args.calib_file.endswith(".npy"):
            ids = np.load(args.calib_file).reshape(-1)[:args.seq_len]
        else:
            ids = np.loadtxt(args.calib_file, dtype=np.int64).reshape(-1)
            ids = ids[:args.seq_len]
    else:
        rng = np.random.default_rng(args.seed)
        ids = rng.integers(0, len(embed), args.seq_len)
        print("AVISO: calibracao com ids aleatorios (proxy); para smoke "
              "real passe --calib-file com tokens WikiText2 train",
              file=sys.stderr)
    return layers, embed, ids.astype(np.int64), cfg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="sintetico local, sem download")
    ap.add_argument("--model-dir")
    ap.add_argument("--hf-model", help="ex.: Qwen/Qwen2.5-14B")
    ap.add_argument("--layers", default="0,1")
    ap.add_argument("--calib-file", help=".npy/.txt com token ids")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--chunk-len", type=int, default=512,
                    help="calibracao em chunks (16x512 = seq-len 8192)")
    ap.add_argument("--calib-rows", type=int, default=4096)
    ap.add_argument("--device", default="auto",
                    choices=["auto", "cpu", "cuda", "gpu"])
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT)
    ap.add_argument("--dim", type=int, default=8)
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--codebook-size", type=int, default=256)
    ap.add_argument("--scale-block", type=int, default=32)
    ap.add_argument("--scale-mode", default="fp16",
                    choices=["fp16", "fp8", "hier4"],
                    help="fp16/bloco, fp8/bloco ou hier4 (linha FP16 + "
                         "razao 4bit/bloco; fecha <=4,25bpw)")
    ap.add_argument("--rht-block", type=int, default=256)
    ap.add_argument("--train-vectors", type=int, default=120000)
    ap.add_argument("--kmeans-iters", type=int, default=20)
    ap.add_argument("--ldlq-feedback", action="store_true",
                    help="feedback de erro block-GPTQ sobre o VQ (lento "
                         "em CPU p/ down_proj; recomendado em GPU)")
    ap.add_argument("--baselines", default="rtn,ldlq")
    ap.add_argument("--damp-frac", type=float, default=0.1)
    ap.add_argument("--early-abort", action="store_true")
    ap.add_argument("--dry-hidden", type=int, default=256)
    ap.add_argument("--dry-inter", type=int, default=512)
    ap.add_argument("--out", default="resultado_smoke.json")
    args = ap.parse_args(argv)
    args.layer_ids = [int(v) for v in args.layers.split(",") if v.strip()]
    args.baselines = [b for b in args.baselines.split(",") if b.strip()]
    if args.dry_run:
        args.seq_len = min(args.seq_len, 128)
        args.train_vectors = min(args.train_vectors, 40000)
        args.kmeans_iters = min(args.kmeans_iters, 15)
    backend = Backend(args.device)
    layers, embed, ids, cfg = (synthetic(args) if args.dry_run
                               else load_real(args))
    result = run_smoke(layers, embed, ids, cfg, backend, args)
    result["modo"] = "dry_run_sintetico" if args.dry_run else "real"
    result["seq_len"] = int(len(ids))
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in
                      ("modo", "backend", "veredito_smoke",
                       "vantagem_mediana_proxy_vq_vs_ldlq_x",
                       "vantagem_mediana_proxy_vq_vs_rtn_x",
                       "erro_hidden_por_camada", "tempo_total_s")}, indent=1))
    print(f"JSON completo: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
