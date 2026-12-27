"""Atencao multicamada sintetica quantizada com streaming (antes cold-cache).

Stdlib+numpy, local/sintetico, sem claim de gate. 4 camadas Transformer
pre-LN (LN -> QKV -> atencao causal multi-head -> proj -> residual;
LN -> MLP GELU -> residual), pesos INT8 simetricos por linha/grupo em
arquivo local; streaming double buffering: produtor carrega bloco
(preadv), verifica SHA256 (fail-closed) e dequantiza enquanto o
consumidor executa o bloco anterior. Baseline comparavel: pesos FP32
integrais residentes, mesma matematica/buffers de ativacao, sem
streaming. Referencia FP32: mesma matematica integral em memoria.

Residente streaming limitado e declarado (resident_budget): 2 slots
(raw int8+scales + dequantizado FP32 do maior bloco) + buffers de
ativacao de UMA camada reutilizados (x/LN/Q/K/V/atencao/y, h do MLP,
scores de UMA head, mascara causal, scratch de um bloco) + vetores
pequenos (LN/bias). Pesos nunca integrais; scores nunca de todas as
heads; intermediarios de outras camadas nao sao retidos.
Ordem de blocos validada (sem perda/duplicacao/reordenacao).
Variante opt-in residual_topk=1: indice uint8 + residuo FP16 do maior
erro de cada grupo, streamado no bloco e somado ao dequant; residente
declarado inclui os 2 slots maiores + arange(ngroups).
Variante opt-in asymmetric=1: INT8 afim por linha/grupo (codigo
-128..127, escala FP32 (max-min)/255 + min FP32 por grupo, 8 B/grupo);
dequant min + (codigo+128)*escala. Sem residuo/escala de camada.
Variante opt-in shared_zp=1 (g16): unidade-base FP32 compartilhada
por bloco u=(max_bloco-min_bloco)/(255*254) (4 B/bloco); por grupo
2 B: k uint8 (escala efetiva s=k*u, k=ceil((max_g-min_g)/(255*u)))
e zp uint8 (zp=clip(floor(-min_g/s),0,255)). Min nao guardado:
min_implicito=-zp*s; dequant W=(codigo_uint8-zp)*s.
Layout/bloco: codigos + k + zp + u. Metadado 2*rows*ng+4 B.
Variante opt-in stochastic_feedback=0/1: arredondamento estocastico
no encode (seed fixa STOCHASTIC_SEED, sorteio por bloco na ordem do
manifesto), mesmas escalas/layout do baseline simetrico; 1 soma o
residuo FP16 do passo anterior dentro do grupo (cadeia nas posicoes
do grupo, reset por bloco, 1 buffer FP16 reutilizado), 0 nao soma.
Payload/dequant/residente de inferencia identicos ao baseline.
"""
from __future__ import annotations
import argparse, hashlib, json, os, queue, resource, threading, time
import numpy as np
from .execution_core import _dequant, _gelu, _ln
from .pressure_stream import RssSampler, malloc_trim, rss_bytes

from .config import ATTENTION as _CFG

LAYERS, HIDDEN, HEADS = _CFG.layers, _CFG.hidden, _CFG.heads
MLP, SEQ = _CFG.mlp, _CFG.seq
BLOCK_ROWS, GROUP, SEED = _CFG.block_rows, _CFG.group, _CFG.seed
STOCHASTIC_SEED = _CFG.stochastic_seed
RSS_BUDGET = _CFG.rss_budget
SMALL_SIZES = lambda h, mlp: {"ln1_w": h, "ln1_b": h, "qkv_b": 3 * h,
                              "attn_b": h, "ln2_w": h, "ln2_b": h,
                              "mlp_in_b": mlp, "mlp_out_b": h}

def _specs(c):
    h, mlp = c["hidden"], c["mlp"]
    return [("qkv", 3 * h, h), ("attn_out", h, h),
            ("mlp_in", mlp, h), ("mlp_out", h, mlp)]

def _max_block(c):
    raw = deq = 0
    for _, rows, cols in _specs(c):
        r = min(c["block_rows"], rows)
        meta = 8 if c.get("asymmetric") else 4  # escala(+min) FP32/grupo
        b = r * cols + r * (cols // c["group"]) * meta
        if c.get("shared_zp"):
            b = r * cols + 2 * r * (cols // c["group"]) + 4
        if c.get("residual_topk"):
            # por grupo: indice uint8 + residuo FP16 (k=1 pre-fixado)
            b += r * (cols // c["group"]) * 3
        raw = max(raw, b)
        deq = max(deq, r * cols * 4)
    return raw, deq

def resident_budget(c, seq=SEQ):
    """Bytes residentes declarados do streaming (slots+ativacoes+small)."""
    raw, deq = _max_block(c)
    h, mlp, br = c["hidden"], c["mlp"], c["block_rows"]
    activations = (7 * seq * h + seq * mlp + 2 * seq * seq + seq * br) * 4
    small = c["layers"] * sum(SMALL_SIZES(h, mlp).values()) * 4
    alphas = c["layers"] * 4 if c.get("layer_alphas") else 0
    # arange(ngroups) reutilizado ao aplicar o residuo (int64)
    arange = (max(cols for _, _, cols in _specs(c)) // c["group"]) * 8 \
        if c.get("residual_topk") else 0
    return 2 * (raw + deq) + activations + small + alphas + arange

def fp32_weight_bytes(c):
    return c["layers"] * sum(r * col for _, r, col in _specs(c)) * 4

def gen_fp(layers=LAYERS, hidden=HIDDEN, mlp=MLP, seed=SEED):
    rng = np.random.default_rng(seed)
    n = lambda *s: rng.standard_normal(s).astype(np.float32)
    out = []
    for _ in range(layers):
        out.append({
            "ln1_w": 1 + 0.05 * n(hidden), "ln1_b": 0.02 * n(hidden),
            "qkv": (1.0 / np.sqrt(hidden) * n(3 * hidden, hidden)),
            "qkv_b": 0.01 * n(3 * hidden),
            "attn_out": (0.7 / np.sqrt(hidden) * n(hidden, hidden)),
            "attn_b": 0.01 * n(hidden),
            "ln2_w": 1 + 0.05 * n(hidden), "ln2_b": 0.02 * n(hidden),
            "mlp_in": (1.0 / np.sqrt(hidden) * n(mlp, hidden)),
            "mlp_in_b": 0.01 * n(mlp),
            "mlp_out": (0.7 / np.sqrt(mlp) * n(hidden, mlp)),
            "mlp_out_b": 0.01 * n(hidden)})
    return [{k: v.astype(np.float32) for k, v in L.items()} for L in out]

def gen_input(seq=SEQ, hidden=HIDDEN, seed=SEED):
    rng = np.random.default_rng(seed + 999)
    return (0.5 * rng.standard_normal((seq, hidden))).astype(np.float32)

def _attention(q, k, v, heads, out, scores, mask):
    seq, hidden = q.shape; hd = hidden // heads
    for i in range(heads):
        s = slice(i * hd, (i + 1) * hd)
        np.matmul(q[:, s], k[:, s].T, out=scores)
        scores *= np.float32(1.0 / np.sqrt(hd)); scores += mask
        scores -= scores.max(axis=1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=1, keepdims=True)
        np.matmul(scores, v[:, s], out=out[:, s])
    return out

def fp_reference(layers_w, x0, heads=HEADS):
    x = x0.copy(); seq = x.shape[0]
    mask = np.triu(np.full((seq, seq), -np.inf, dtype=np.float32), 1)
    for L in layers_w:
        h = _ln(x, L["ln1_w"], L["ln1_b"]) @ L["qkv"].T + L["qkv_b"]
        q, k, v = np.split(h, 3, axis=1)
        attn = _attention(q, k, v, heads, np.empty_like(x),
                          np.empty((seq, seq), dtype=np.float32), mask)
        x = x + attn @ L["attn_out"].T + L["attn_b"]
        h = _gelu(_ln(x, L["ln2_w"], L["ln2_b"]) @ L["mlp_in"].T + L["mlp_in_b"])
        x = x + h @ L["mlp_out"].T + L["mlp_out_b"]
    return x

def write_dataset(directory, layers=LAYERS, hidden=HIDDEN, heads=HEADS,
                  mlp=MLP, block_rows=BLOCK_ROWS, group=GROUP, seed=SEED,
                  layer_alphas=None, residual_topk=None, asymmetric=None,
                  shared_zp=None, stochastic_feedback=None,
                  encode_stats=None):
    """layer_alphas (opcional): multiplicador da escala INT8 por camada,
    aplicado as escalas absmax/127 de linha/grupo antes do arredondamento
    (clip em +-127). None = baseline absmax, manifesto inalterado.
    residual_topk (opcional, so 1): apos codigos+escalas de cada bloco,
    indice uint8 + residuo FP16 (W - dequant INT8) do maior erro
    absoluto de cada grupo linha/grupo; codigos/escalas identicos ao
    baseline. None = sem residuo, manifesto inalterado.
    asymmetric (opcional, so 1): quantizacao afim por linha/grupo,
    escala FP32 (max-min)/255 + min FP32 apos os codigos (8 B/grupo),
    codigo clip(rint((W-min)/escala)-128, -128, 127). Incompativel
    com layer_alphas/residual_topk. None = simetrico, inalterado.
    shared_zp (opcional, so 1, group16): ver docstring do modulo;
    incompativel com layer_alphas/residual_topk/asymmetric.
    stochastic_feedback (opcional, 0/1): ver docstring do modulo;
    incompativel com as demais variantes. encode_stats (opcional,
    dict): recebe estatisticas do acumulador FP16 do encode."""
    if hidden % heads or hidden % block_rows or mlp % block_rows \
            or hidden % group or mlp % group:
        raise ValueError("config nao divisivel")
    if layer_alphas is not None and (len(layer_alphas) != layers or any(
            not np.isfinite(a) or a <= 0 for a in layer_alphas)):
        raise ValueError("layer_alphas invalido")
    if residual_topk is not None and residual_topk != 1:
        raise ValueError("residual_topk so aceita 1 (k pre-fixado)")
    if asymmetric is not None and asymmetric != 1:
        raise ValueError("asymmetric so aceita 1")
    if asymmetric is not None and (layer_alphas is not None
                                   or residual_topk is not None):
        raise ValueError("asymmetric incompativel com alphas/residuo")
    if shared_zp is not None and shared_zp != 1:
        raise ValueError("shared_zp so aceita 1")
    if shared_zp is not None and (group != 16 or layer_alphas is not None
                                  or residual_topk is not None
                                  or asymmetric is not None):
        raise ValueError("shared_zp exige group16, sem alphas/residuo/asym")
    if stochastic_feedback is not None and stochastic_feedback not in (0, 1):
        raise ValueError("stochastic_feedback so aceita 0 ou 1")
    if stochastic_feedback is not None and (layer_alphas is not None
                                            or residual_topk is not None
                                            or asymmetric is not None
                                            or shared_zp is not None):
        raise ValueError("stochastic_feedback incompativel com variantes")
    os.makedirs(directory, exist_ok=True)
    cfg = {"layers": layers, "hidden": hidden, "heads": heads, "mlp": mlp,
           "block_rows": block_rows, "group": group, "seed": seed}
    if layer_alphas is not None:
        cfg["layer_alphas"] = [float(a) for a in layer_alphas]
    if residual_topk is not None:
        cfg["residual_topk"] = 1
    if asymmetric is not None:
        cfg["asymmetric"] = 1
    if shared_zp is not None:
        cfg["shared_zp"] = 1
    if stochastic_feedback is not None:
        cfg["stochastic_feedback"] = int(stochastic_feedback)
    fp = gen_fp(layers, hidden, mlp, seed)
    # encode streaming SR: RNG de seed fixa + 1 acumulador FP16
    # (block_rows x max_ngroups) reutilizado bloco a bloco
    sr_rng = np.random.default_rng(STOCHASTIC_SEED) \
        if stochastic_feedback is not None else None
    max_ng = max(cols for _, _, cols in _specs(cfg)) // group
    acc_buf = np.zeros((block_rows, max_ng), dtype=np.float16) \
        if stochastic_feedback is not None else None
    st_max = st_final = 0.0
    st_ss = [0.0, 0.0]; st_n = [0, 0]
    blocks, payload, small = [], bytearray(), []
    for li, L in enumerate(fp):
        small.append({k: L[k].tolist() for k in SMALL_SIZES(hidden, mlp)})
        for tensor, rows, cols in _specs(cfg):
            W = L[tensor]
            for row0 in range(0, rows, block_rows):
                r = min(block_rows, rows - row0)
                g = W[row0:row0 + r].reshape(r, cols // group, group)
                if shared_zp is not None:
                    Wb = W[row0:row0 + r]
                    u = np.float32((float(Wb.max()) - float(Wb.min()))
                                   / (255.0 * 254.0))
                    if u == 0: u = np.float32(1.0)
                    mins, maxs = g.min(axis=2), g.max(axis=2)
                    k = np.clip(np.ceil((maxs - mins)
                                        / (255.0 * float(u))), 1, 255)
                    s_g = (k * float(u)).astype(np.float32)
                    zp = np.clip(np.floor(-mins / s_g), 0, 255)
                    codes = np.clip(np.rint(g / s_g[:, :, None])
                                    + zp[:, :, None], 0, 255).astype(np.uint8)
                    raw = (codes.tobytes() + k.astype(np.uint8).tobytes()
                           + zp.astype(np.uint8).tobytes()
                           + np.float32(u).tobytes())
                elif asymmetric is not None:
                    mins = g.min(axis=2).astype(np.float32)
                    scales = ((g.max(axis=2) - mins) / 255.0).astype(np.float32)
                    scales[scales == 0] = 1.0
                    codes = np.clip(
                        np.rint((g - mins[:, :, None]) / scales[:, :, None]) - 128,
                        -128, 127).astype(np.int8)
                    raw = codes.tobytes() + scales.tobytes() + mins.tobytes()
                else:
                    scales = (np.abs(g).max(axis=2) / 127.0).astype(np.float32)
                    if layer_alphas is not None:
                        scales = (scales * np.float32(layer_alphas[li])).astype(np.float32)
                    scales[scales == 0] = 1.0
                    if stochastic_feedback is not None:
                        ng = cols // group
                        u = sr_rng.random((r, cols), dtype=np.float32) \
                            .reshape(r, ng, group)
                        acc = acc_buf[:r, :ng]; acc[:] = 0
                        codes = np.empty((r, ng, group), dtype=np.int8)
                        for j in range(group):
                            v = g[:, :, j] + (acc.astype(np.float32)
                                              if stochastic_feedback else 0)
                            x = v / scales
                            fl = np.floor(x)
                            code = np.clip(fl + (u[:, :, j] < x - fl),
                                           -127, 127)
                            codes[:, :, j] = code.astype(np.int8)
                            acc[:] = (v - code * scales).astype(np.float16)
                            ratio = acc.astype(np.float32) / scales
                            st_max = max(st_max, float(np.abs(ratio).max()))
                            half = 0 if j < group // 2 else 1
                            st_ss[half] += float((ratio ** 2).sum())
                            st_n[half] += ratio.size
                            if j == group - 1:
                                st_final = max(st_final,
                                               float(np.abs(ratio).max()))
                    else:
                        codes = np.clip(np.rint(g / scales[:, :, None]),
                                        -127, 127).astype(np.int8)
                    raw = codes.tobytes() + scales.tobytes()
                if residual_topk is not None:
                    err = g - codes.astype(np.float32) * scales[:, :, None]
                    idx = np.argmax(np.abs(err), axis=2).astype(np.uint8)
                    resid = np.take_along_axis(
                        err, idx[:, :, None].astype(np.int64),
                        axis=2)[:, :, 0].astype(np.float16)
                    raw += idx.tobytes() + resid.tobytes()
                blocks.append({"idx": len(blocks), "layer": li, "tensor": tensor,
                               "row0": row0, "rows": r, "cols": cols,
                               "offset": len(payload), "bytes": len(raw),
                               "sha256": hashlib.sha256(raw).hexdigest()})
                payload += raw
    manifest = {"config": cfg, "payload_bytes": len(payload),
                "blocks": blocks, "small": small}
    with open(os.path.join(directory, "payload.bin"), "wb") as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    with open(os.path.join(directory, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    if encode_stats is not None:
        encode_stats.update({
            "stochastic_seed": STOCHASTIC_SEED
            if stochastic_feedback is not None else None,
            "acumulador_bytes": int(acc_buf.nbytes) if acc_buf is not None else 0,
            "max_abs_acc_sobre_escala": st_max,
            "max_abs_acc_final_sobre_escala": st_final,
            "rms_acc_sobre_escala_1a_metade":
                float(np.sqrt(st_ss[0] / st_n[0])) if st_n[0] else 0.0,
            "rms_acc_sobre_escala_2a_metade":
                float(np.sqrt(st_ss[1] / st_n[1])) if st_n[1] else 0.0})
    return manifest

def load_manifest(directory):
    m = json.load(open(os.path.join(directory, "manifest.json")))
    c = m["config"]; br = c["block_rows"]
    if c["hidden"] % c["heads"]:
        raise ValueError("hidden nao divisivel por heads")
    alphas = c.get("layer_alphas")
    if alphas is not None and (len(alphas) != c["layers"] or any(
            not np.isfinite(a) or a <= 0 for a in alphas)):
        raise ValueError("layer_alphas invalido")
    if c.get("residual_topk") not in (None, 1):
        raise ValueError("residual_topk invalido")
    if c.get("asymmetric") not in (None, 1):
        raise ValueError("asymmetric invalido")
    if c.get("asymmetric") and (alphas is not None
                                or c.get("residual_topk")):
        raise ValueError("asymmetric incompativel com alphas/residuo")
    if c.get("shared_zp") not in (None, 1):
        raise ValueError("shared_zp invalido")
    if c.get("shared_zp") and (c["group"] != 16 or alphas is not None
                               or c.get("residual_topk")
                               or c.get("asymmetric")):
        raise ValueError("shared_zp incompativel")
    if c.get("stochastic_feedback") not in (None, 0, 1):
        raise ValueError("stochastic_feedback invalido")
    if c.get("stochastic_feedback") is not None and (
            alphas is not None or c.get("residual_topk")
            or c.get("asymmetric") or c.get("shared_zp")):
        raise ValueError("stochastic_feedback incompativel")
    expect, offset = [], 0
    for li in range(c["layers"]):
        for tensor, rows, cols in _specs(c):
            for row0 in range(0, rows, br):
                expect.append((li, tensor, row0, min(br, rows - row0), cols))
    if len(m["blocks"]) != len(expect):
        raise ValueError(f"block count {len(m['blocks'])} != {len(expect)}")
    for i, (b, (li, tensor, row0, rows, cols)) in enumerate(zip(m["blocks"], expect)):
        meta = 8 if c.get("asymmetric") else 4
        nbytes = rows * cols + rows * (cols // c["group"]) * meta
        if c.get("shared_zp"):
            nbytes = rows * cols + 2 * rows * (cols // c["group"]) + 4
        if c.get("residual_topk"):
            nbytes += rows * (cols // c["group"]) * 3
        if (b["idx"], b["layer"], b["tensor"], b["row0"], b["rows"], b["cols"]) != \
           (i, li, tensor, row0, rows, cols):
            raise ValueError(f"block order/shape mismatch at {i}")
        if b["offset"] != offset or b["bytes"] != nbytes:
            raise ValueError(f"block offset/size mismatch at {i}")
        offset += nbytes
    if offset != m["payload_bytes"]:
        raise ValueError("payload_bytes mismatch")
    size = os.path.getsize(os.path.join(directory, "payload.bin"))
    if size != m["payload_bytes"]:
        raise ValueError(f"payload size {size} != {m['payload_bytes']}")
    sizes = SMALL_SIZES(c["hidden"], c["mlp"])
    if len(m["small"]) != c["layers"] or any(
            set(s) != set(sizes) or any(len(s[k]) != n for k, n in sizes.items())
            for s in m["small"]):
        raise ValueError("small vectors mismatch")
    m["small"] = [{k: np.asarray(v, dtype=np.float32) for k, v in s.items()}
                  for s in m["small"]]
    return m

def _gelu_inplace(x, scratch):
    t = scratch[:, :x.shape[1]]
    np.power(x, 3, out=t); t *= np.float32(0.044715); t += x
    t *= np.float32(0.7978845608028654); np.tanh(t, out=t)
    t += np.float32(1.0); t *= np.float32(0.5); x *= t

class _Buffers:
    """Ativacoes de uma camada, prealocadas e reutilizadas entre camadas."""
    def __init__(self, c, seq, scratch_cols):
        h, mlp = c["hidden"], c["mlp"]
        f = lambda *s: np.empty(s, dtype=np.float32)
        self.x, self.ln = f(seq, h), f(seq, h)
        self.q, self.k, self.v, self.attn, self.y = (f(seq, h) for _ in range(5))
        self.h, self.scores = f(seq, mlp), f(seq, seq)
        self.scratch = f(seq, scratch_cols)
        self.mask = np.triu(np.full((seq, seq), -np.inf, dtype=np.float32), 1)

class _State:
    def __init__(self, manifest, buffers):
        self.m, self.b = manifest, buffers
        self.layer = 0; self.consumed = 0
    def begin(self, x0):
        self.b.x[:] = x0; self.layer = 0; self.consumed = 0
    def _ln_into(self, w, bias):
        x = self.b.x
        mu = x.mean(axis=1, keepdims=True); var = x.var(axis=1, keepdims=True)
        np.subtract(x, mu, out=self.b.ln)
        self.b.ln /= np.sqrt(var + np.float32(1e-5))
        self.b.ln *= w; self.b.ln += bias
    def consume(self, block, W):
        c, b = self.m["config"], self.b
        if block["layer"] != self.layer:
            raise ValueError(f"layer order: got {block['layer']} want {self.layer}")
        s = self.m["small"][self.layer]
        r0, r1, h = block["row0"], block["row0"] + block["rows"], c["hidden"]
        t = block["tensor"]
        if t == "qkv":
            if r0 == 0: self._ln_into(s["ln1_w"], s["ln1_b"])
            dst = (b.q, b.k, b.v)[r0 // h][:, r0 % h:r1 % h or h]
            np.matmul(b.ln, W.T, out=dst); dst += s["qkv_b"][r0:r1]
            if r1 == 3 * h:
                _attention(b.q, b.k, b.v, c["heads"], b.attn, b.scores, b.mask)
        elif t == "attn_out":
            if r0 == 0: b.y[:] = b.x; b.y += s["attn_b"]
            tmp = b.scratch[:, :block["rows"]]
            np.matmul(b.attn, W.T, out=tmp); b.y[:, r0:r1] += tmp
            if r1 == h: b.x[:] = b.y
        elif t == "mlp_in":
            if r0 == 0: self._ln_into(s["ln2_w"], s["ln2_b"])
            dst = b.h[:, r0:r1]
            np.matmul(b.ln, W.T, out=dst); dst += s["mlp_in_b"][r0:r1]
            _gelu_inplace(dst, b.scratch)
        elif t == "mlp_out":
            if r0 == 0: b.y[:] = b.x; b.y += s["mlp_out_b"]
            tmp = b.scratch[:, :block["rows"]]
            np.matmul(b.h, W.T, out=tmp); b.y[:, r0:r1] += tmp
            if r1 == h: b.x[:] = b.y; self.layer += 1
        else:
            raise ValueError(f"tensor desconhecido {t}")
        self.consumed += 1
    def finish(self, expected_blocks):
        if self.layer != self.m["config"]["layers"] or self.consumed != expected_blocks:
            raise ValueError(f"incomplete: layers {self.layer} "
                             f"blocks {self.consumed}/{expected_blocks}")
        return self.b.x.copy()

def _apply_residual_topk(view, rows, cols, group, W, arange_ng):
    """Soma in-place o residuo FP16 do maior erro de cada grupo.
    Layout apos codigos+escalas: indices uint8 (rows x ngroups),
    residuos FP16 (rows x ngroups)."""
    ng = cols // group
    base = rows * cols + rows * ng * 4
    idx = np.frombuffer(view, dtype=np.uint8, count=rows * ng,
                        offset=base).reshape(rows, ng)
    resid = np.frombuffer(view, dtype=np.float16, count=rows * ng,
                          offset=base + rows * ng).reshape(rows, ng)
    Wg = W.reshape(rows, ng, group)
    for i in range(rows):
        Wg[i, arange_ng[:ng], idx[i]] += resid[i].astype(np.float32)
    return W

def _dequant_asym(view, rows, cols, group, out):
    """Layout: codigos int8, escalas FP32, mins FP32 (por linha/grupo).
    W = min + (codigo + 128) * escala."""
    ng = cols // group
    codes = np.frombuffer(view, dtype=np.int8, count=rows * cols).reshape(rows, cols)
    scales = np.frombuffer(view, dtype=np.float32, count=rows * ng,
                           offset=rows * cols).reshape(rows, ng, 1)
    mins = np.frombuffer(view, dtype=np.float32, count=rows * ng,
                         offset=rows * cols + rows * ng * 4).reshape(rows, ng, 1)
    w = out[:rows, :cols]
    np.copyto(w, codes); w += np.float32(128.0)
    wg = w.reshape(rows, ng, group)
    wg *= scales; wg += mins
    return w

def _dequant_shared_zp(view, rows, cols, group, out):
    """Layout: codigos uint8, k uint8, zp uint8 (por linha/grupo),
    u FP32 do bloco. s=k*u; min_implicito=-zp*s (nao guardado);
    W=(codigo-zp)*s."""
    ng = cols // group
    codes = np.frombuffer(view, dtype=np.uint8,
                          count=rows * cols).reshape(rows, ng, group)
    k = np.frombuffer(view, dtype=np.uint8, count=rows * ng,
                      offset=rows * cols).reshape(rows, ng, 1)
    zp = np.frombuffer(view, dtype=np.uint8, count=rows * ng,
                       offset=rows * cols + rows * ng).reshape(rows, ng, 1)
    u = np.frombuffer(view, dtype=np.float32, count=1,
                      offset=rows * cols + 2 * rows * ng)[0]
    w = out[:rows, :cols]
    wg = w.reshape(rows, ng, group)
    np.copyto(wg, codes); wg -= zp.astype(np.float32)
    wg *= k.astype(np.float32) * u
    return w

class StreamingExecutor:
    def __init__(self, directory):
        self.dir = directory; self.m = load_manifest(directory)
        self.fd = os.open(os.path.join(directory, "payload.bin"), os.O_RDONLY)
        c = self.m["config"]
        self.raw_bytes, _ = _max_block(c)
        self.max_cols = max(cols for _, _, cols in _specs(c))
        self.wait_s = self.compute_s = self.load_s = 0.0
        self.peak_slots = 0; self.buffers = None
        self.arange_ng = np.arange(self.max_cols // c["group"]) \
            if c.get("residual_topk") else None
    def close(self): os.close(self.fd)
    def run(self, x0):
        c = self.m["config"]
        if x0.ndim != 2 or x0.shape[1] != c["hidden"]:
            raise ValueError(f"input shape {x0.shape}")
        if self.buffers is None or self.buffers.x.shape != x0.shape:
            self.buffers = _Buffers(c, x0.shape[0], c["block_rows"])
        blocks = self.m["blocks"]
        free, ready, stop = queue.Queue(), queue.Queue(maxsize=1), threading.Event()
        for _ in range(2):
            free.put({"raw": bytearray(self.raw_bytes),
                      "w": np.empty((c["block_rows"], self.max_cols), dtype=np.float32)})
            self.peak_slots = max(self.peak_slots, 2)
        def producer():
            try:
                for seq_i, b in enumerate(blocks):
                    slot = None
                    while slot is None and not stop.is_set():
                        try: slot = free.get(timeout=0.05)
                        except queue.Empty: pass
                    if slot is None: return
                    t0 = time.perf_counter()
                    view = memoryview(slot["raw"])[:b["bytes"]]
                    n = os.preadv(self.fd, [view], b["offset"])
                    if n != b["bytes"]:
                        raise IOError(f"short read block {b['idx']}: {n}")
                    if hashlib.sha256(view).hexdigest() != b["sha256"]:
                        raise ValueError(f"integrity mismatch block {b['idx']}")
                    if c.get("shared_zp"):
                        W = _dequant_shared_zp(view, b["rows"], b["cols"],
                                               c["group"], slot["w"])
                    elif c.get("asymmetric"):
                        W = _dequant_asym(view, b["rows"], b["cols"],
                                          c["group"], slot["w"])
                    else:
                        W = _dequant(view, b["rows"], b["cols"],
                                     c["group"], slot["w"])
                    if c.get("residual_topk"):
                        _apply_residual_topk(view, b["rows"], b["cols"],
                                             c["group"], W, self.arange_ng)
                    self.load_s += time.perf_counter() - t0
                    ready.put((seq_i, b, slot, W))
                ready.put((len(blocks), None, None, None))
            except BaseException as e:
                ready.put((-1, e, None, None))
        th = threading.Thread(target=producer, daemon=True); th.start()
        st = _State(self.m, self.buffers); st.begin(x0)
        try:
            for expect in range(len(blocks) + 1):
                t0 = time.perf_counter(); seq_i, b, slot, W = ready.get()
                self.wait_s += time.perf_counter() - t0
                if seq_i == -1: raise b
                if seq_i != expect:
                    raise ValueError(f"block sequence {seq_i} != expected {expect}")
                if b is None:
                    if expect != len(blocks): raise IOError("stream ended early")
                    break
                t0 = time.perf_counter(); st.consume(b, W)
                self.compute_s += time.perf_counter() - t0
                free.put(slot)
            return st.finish(len(blocks))
        finally:
            stop.set(); th.join(timeout=5)

class ResidentFP32Executor:
    """Baseline comparavel sem streaming: pesos FP32 integrais residentes,
    mesma matematica e buffers de ativacao, matmuls integrais seriais."""
    def __init__(self, directory):
        self.m = load_manifest(directory); c = self.m["config"]
        self.weights = gen_fp(c["layers"], c["hidden"], c["mlp"], c["seed"])
        self.compute_s = 0.0; self.buffers = None
    def run(self, x0):
        c = self.m["config"]; h = c["hidden"]
        if x0.ndim != 2 or x0.shape[1] != h:
            raise ValueError(f"input shape {x0.shape}")
        if self.buffers is None or self.buffers.x.shape != x0.shape:
            self.buffers = _Buffers(c, x0.shape[0], max(h, c["mlp"]))
        b = self.buffers; b.x[:] = x0
        t0 = time.perf_counter()
        st = _State(self.m, b)  # reusa LN/atencao identicos
        for li, L in enumerate(self.weights):
            st.layer = li
            st._ln_into(L["ln1_w"], L["ln1_b"])
            for dst, rows in ((b.q, slice(0, h)), (b.k, slice(h, 2 * h)),
                              (b.v, slice(2 * h, 3 * h))):
                np.matmul(b.ln, L["qkv"][rows].T, out=dst); dst += L["qkv_b"][rows]
            _attention(b.q, b.k, b.v, c["heads"], b.attn, b.scores, b.mask)
            b.y[:] = b.x; b.y += L["attn_b"]
            tmp = b.scratch[:, :h]
            np.matmul(b.attn, L["attn_out"].T, out=tmp); b.y += tmp; b.x[:] = b.y
            st._ln_into(L["ln2_w"], L["ln2_b"])
            np.matmul(b.ln, L["mlp_in"].T, out=b.h); b.h += L["mlp_in_b"]
            _gelu_inplace(b.h, b.scratch)
            b.y[:] = b.x; b.y += L["mlp_out_b"]
            np.matmul(b.h, L["mlp_out"].T, out=tmp); b.y += tmp; b.x[:] = b.y
        self.compute_s += time.perf_counter() - t0
        return b.x.copy()

def _child(mode, directory, out_path, passes):
    m = load_manifest(directory); c = m["config"]
    x0 = gen_input(SEQ, c["hidden"], c["seed"])
    ex = StreamingExecutor(directory) if mode == "stream" \
        else ResidentFP32Executor(directory)
    ex.run(x0); ex.run(x0)  # warmup: page cache/alocadores, fora do tempo
    malloc_trim(); base_rss = rss_bytes()
    ex.wait_s = ex.compute_s = ex.load_s = 0.0 if mode == "stream" else 0.0
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    sampler = RssSampler(); sampler.start()
    y, lat = None, []
    t0 = time.perf_counter()
    for _ in range(passes):
        tp = time.perf_counter(); y = ex.run(x0); lat.append(time.perf_counter() - tp)
    wall = time.perf_counter() - t0
    peak_rss, mean_rss = sampler.finish()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    if out_path: y.tofile(out_path)
    moved = m["payload_bytes"] if mode == "stream" else fp32_weight_bytes(c)
    result = {"mode": mode, "passes": passes, "wall_s": round(wall, 4),
              "tokens_per_s": round(passes * SEQ / wall, 1),
              "weights_mib_s": round(passes * moved / wall / 2**20, 2),
              "bytes_per_token": round(moved / SEQ, 3),
              "pass_latency_p50_s": round(sorted(lat)[len(lat) // 2], 5),
              "pass_latency_p95_s": round(sorted(lat)[int(0.95 * (len(lat) - 1) + 0.5)], 5),
              "pass_latency_p99_s": round(sorted(lat)[int(0.99 * (len(lat) - 1) + 0.5)], 5),
              "pass_latency_max_s": round(max(lat, default=0.0), 5),
              "pass_latency_samples": len(lat),
              "base_rss_bytes": base_rss, "peak_rss_bytes": peak_rss,
              "mean_rss_bytes": int(mean_rss), "ru_maxrss_bytes": ru1.ru_maxrss * 1024,
              "page_faults_minor": ru1.ru_minflt - ru0.ru_minflt,
              "page_faults_major": ru1.ru_majflt - ru0.ru_majflt,
              "compute_s": round(ex.compute_s, 4),
              "output_hash": hashlib.sha256(y.tobytes()).hexdigest(),
              "rss_budget_bytes": RSS_BUDGET,
              "resident_budget_bytes": resident_budget(c)}
    if mode == "stream":
        result.update({"io_wait_s": round(ex.wait_s, 4),
                       "load_dequant_s": round(ex.load_s, 4),
                       "peak_slots": ex.peak_slots,
                       "peak_resident_bytes": resident_budget(c)})
        ex.close()
    return result

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stream", "baseline"])
    ap.add_argument("directory"); ap.add_argument("--out", default="")
    ap.add_argument("--passes", type=int, default=30)
    a = ap.parse_args()
    print(json.dumps(_child(a.mode, a.directory, a.out, a.passes)))
