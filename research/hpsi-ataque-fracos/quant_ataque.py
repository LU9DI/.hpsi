#!/usr/bin/env python3
"""Quantizacao do ataque aos fracos (numpy/CPU, referencia de formato).

Tres alavancas anti-outlier/metodo, sem enfraquecer gate/up:
  1. act-order (GPT): colunas quantizadas em ordem decrescente de
     diag(H); grupos formados na ordem permutada; codes armazenados
     NA ordem permutada + permutacao uint16 (contabilizada em
     contabilidade.py). Dequant espalha de volta (scatter) — paridade
     de kernel e testada contra esta referencia.
  2. clip search por grupo: razoes de corte do intervalo [min,max]
     escolhidas por MSE de RTN no grupo (grade inclui 1,0, logo nunca
     pior que o min/max puro no criterio declarado). Sem bytes extras:
     so muda scale/zero armazenados.
  3. patch de colunas (Gemini "patching"): apos quantizar, as P
     colunas de maior contribuicao ao proxy (H_ii * ||erro_col||^2)
     sao substituidas pela coluna original fp16 armazenada a parte.

Formato congelado: scale/zero sao arredondados para fp16 ANTES de
GPTQ/CD/dequant — o rec de referencia e exatamente o que o arquivo
reconstrói (paridade de kernel, pedido do GPT). AWQ/RHT/SmoothQuant
ficam fora: AWQ ja morreu (v9) e AWQ+RHT piorou no sintetico do
Plano A; reabrir exige pre-registro proprio.
"""
import math
import numpy as np

CLIP_GRID = (1.0, 0.975, 0.95, 0.925, 0.90, 0.85, 0.80)


def _escalas_brutas(W, bits, group, clip=1.0):
    out, inn = W.shape
    niveis = 2 ** bits - 1
    g = W.reshape(out, inn // group, group)
    mn, mx = g.min(-1), g.max(-1)
    if clip < 1.0:
        centro = 0.5 * (mn + mx)
        mn = centro + (mn - centro) * clip
        mx = centro + (mx - centro) * clip
    scale = np.maximum((mx - mn) / niveis, np.finfo(np.float16).tiny)
    zero = np.round(-mn / scale).clip(0, niveis)
    # formato: scale/zero vivem em fp16 no arquivo
    return (scale.astype(np.float16).astype(np.float32),
            zero.astype(np.float16).astype(np.float32))


def escalas_clip_search(W, bits, group, grid=CLIP_GRID):
    """Por grupo, o clip de menor MSE de RTN. Deterministico."""
    out, inn = W.shape
    niveis = 2 ** bits - 1
    g = W.reshape(out, inn // group, group)
    melhor_mse = None
    melhor = None
    for clip in grid:
        scale, zero = _escalas_brutas(W, bits, group, clip)
        q = np.round(g / scale[:, :, None] + zero[:, :, None]).clip(0, niveis)
        rec = (q - zero[:, :, None]) * scale[:, :, None]
        mse = np.sum((g - rec) ** 2, axis=-1)
        if melhor_mse is None:
            melhor_mse, melhor = mse, (scale.copy(), zero.copy())
        else:
            troca = mse < melhor_mse
            if np.any(troca):
                melhor[0][troca] = scale[troca]
                melhor[1][troca] = zero[troca]
                melhor_mse = np.where(troca, mse, melhor_mse)
    return melhor


def dequantizar_referencia(codes, scale, zero, group, perm=None,
                           patch=None):
    """Referencia de formato. codes na ordem armazenada (permutada se
    perm dado); patch=(indices_coluna_original, colunas_fp16)."""
    g = codes.reshape(codes.shape[0], -1, group).astype(np.float32)
    rec = ((g - zero[:, :, None]) * scale[:, :, None]).reshape(codes.shape)
    if perm is not None:
        inversa = np.empty_like(perm)
        inversa[perm] = np.arange(len(perm))
        rec = rec[:, inversa]
    if patch is not None:
        idx, colunas = patch
        rec = rec.copy()
        rec[:, idx] = colunas.astype(np.float16).astype(np.float32)
    return np.ascontiguousarray(rec, dtype=np.float32)


def dequantizar_kernel_sim(codes, scale, zero, group, perm=None,
                           patch=None, chunk_linhas=64):
    """Simulacao do kernel em blocos de linhas (o que a celula GPU
    implementa em torch). Tem que ser BIT-IGUAL a referencia."""
    partes = []
    for i in range(0, codes.shape[0], chunk_linhas):
        partes.append(dequantizar_referencia(
            codes[i:i + chunk_linhas], scale[i:i + chunk_linhas],
            zero[i:i + chunk_linhas], group, perm=perm, patch=None))
    rec = np.concatenate(partes, axis=0)
    if patch is not None:
        idx, colunas = patch
        rec = rec.copy()
        rec[:, idx] = colunas.astype(np.float16).astype(np.float32)
    return rec


def _cholesky_hinv(H, damp):
    inn = H.shape[0]
    H = ((H + H.T) * 0.5).astype(np.float32)
    media = float(np.mean(np.diag(H)))
    if not np.isfinite(media) or media <= 0:
        raise ValueError("H: diag media invalida")
    for k in range(6):
        Hj = H.copy()
        Hj[np.diag_indices(inn)] += (damp * media + 1e-12) * (10 ** k)
        try:
            Hinv = np.linalg.inv(Hj)
            L = np.linalg.cholesky(
                ((Hinv + Hinv.T) * 0.5).astype(np.float32)).T
            return np.ascontiguousarray(L, dtype=np.float32), k
        except np.linalg.LinAlgError:
            continue
    raise ValueError("H: cholesky falhou com jitter x1e5 (fail-closed)")


def gptq_cd_ataque(W, H, bits, group, act_order=True, clip_search=True,
                   damp=0.01, block=128, cd_passes=2):
    """GPTQ em blocos + CD, bits genericos, act-order opcional.

    Retorna codes (ordem armazenada), scale, zero, perm (ou None),
    rec (dequant de referencia, ordem original), stats. A matematica
    roda no espaco permutado quando act_order; o CD idem (H permutado).
    """
    W = np.asarray(W, dtype=np.float32)
    H = np.asarray(H, dtype=np.float32)
    out, inn = W.shape
    assert H.shape == (inn, inn) and inn % group == 0
    if not (np.isfinite(W).all() and np.isfinite(H).all()):
        raise ValueError("W/H nao-finito (fail-closed)")
    perm = (np.argsort(-np.diag(H)).astype(np.int64)
            if act_order else None)
    Wp = W[:, perm] if perm is not None else W.copy()
    Hp = H[np.ix_(perm, perm)] if perm is not None else H.copy()
    niveis = 2 ** bits - 1
    if clip_search:
        scale, zero = escalas_clip_search(Wp, bits, group)
    else:
        scale, zero = _escalas_brutas(Wp, bits, group, 1.0)
    L, jitter_k = _cholesky_hinv(Hp, damp)
    Wq = Wp.copy()
    codes = np.zeros((out, inn), np.uint8)
    for i1 in range(0, inn, block):
        i2 = min(i1 + block, inn); cnt = i2 - i1
        W1 = Wq[:, i1:i2].copy(); Err1 = np.zeros((out, cnt), np.float32)
        for i in range(cnt):
            gi = (i1 + i) // group
            s, z = scale[:, gi], zero[:, gi]
            c = np.round(W1[:, i] / s + z).clip(0, niveis)
            codes[:, i1 + i] = c.astype(np.uint8)
            err = (W1[:, i] - (c - z) * s) / L[i1 + i, i1 + i]
            Err1[:, i] = err
            if i + 1 < cnt:
                W1[:, i + 1:] -= np.outer(err, L[i1 + i, i1 + i + 1:i2])
        if i2 < inn:
            Wq[:, i2:] -= Err1 @ L[i1:i2, i2:]
    del Wq, L
    # CD no espaco armazenado/permutado
    rec_p = dequantizar_referencia(codes, scale, zero, group)
    R = (Wp - rec_p).astype(np.float32)
    diagH = np.diag(Hp).copy()
    mudancas = []
    for _ in range(cd_passes):
        G = R @ Hp
        mudou = 0
        for i1 in range(0, inn, block):
            i2 = min(i1 + block, inn)
            D = np.zeros((out, i2 - i1), np.float32)
            for i in range(i1, i2):
                s = scale[:, i // group]
                sinal = np.where(G[:, i] >= 0, 1.0, -1.0).astype(np.float32)
                novo = codes[:, i].astype(np.float32) + sinal
                valido = (novo >= 0) & (novo <= niveis)
                d = np.where(valido, sinal * s, 0).astype(np.float32)
                d = np.where(-2 * d * G[:, i] + d * d * diagH[i] < 0,
                             d, 0).astype(np.float32)
                if np.any(d):
                    codes[:, i] = (codes[:, i].astype(np.float32)
                                   + np.where(d != 0, sinal, 0)).astype(np.uint8)
                    R[:, i] -= d
                    D[:, i - i1] = d
                    G[:, i1:i2] -= np.outer(d, Hp[i, i1:i2])
                    mudou += int(np.count_nonzero(d))
            if i2 < inn and np.any(D):
                G[:, i2:] -= D @ Hp[i1:i2, i2:]
        mudancas.append(mudou)
        if not mudou:
            break
    rec = dequantizar_referencia(codes, scale, zero, group, perm=perm)
    if not np.isfinite(rec).all():
        raise ValueError("rec nao-finito")
    return codes, scale, zero, perm, rec, {
        "jitter_k": jitter_k, "cd_mudancas": mudancas, "bits": bits,
        "group": group, "act_order": bool(act_order),
        "clip_search": bool(clip_search), "damp": damp}


def selecionar_patch(W, rec, H, p_colunas):
    """Top-P colunas por contribuicao diagonal ao proxy:
    score_i = H_ii * sum_out (W-rec)^2_i. Retorna (idx, colunas_fp16)
    com idx ordenado; bytes em contabilidade.bytes_patch_down."""
    E = (np.asarray(W, np.float32) - np.asarray(rec, np.float32))
    score = np.diag(H).astype(np.float64) * np.sum(
        E.astype(np.float64) ** 2, axis=0)
    idx = np.argsort(-score)[:p_colunas]
    idx = np.sort(idx)
    colunas = np.asarray(W, np.float32)[:, idx].astype(np.float16)
    return idx.astype(np.int64), colunas, score[idx]


def proxy_hessiano(W, rec, H):
    E = (np.asarray(W, np.float64) - np.asarray(rec, np.float64))
    W64 = np.asarray(W, np.float64)
    num = float(np.sum(E * (E @ H.astype(np.float64))))
    den = float(np.sum(W64 * (W64 @ H.astype(np.float64))))
    if den <= 0:
        raise ValueError("proxy: denominador <= 0")
    return num / den


def empacotar(codes, bits):
    """Bitstream LSB-first por linha (mesmo formato bits-mistos)."""
    out, inn = codes.shape
    assert codes.max() < 2 ** bits
    bytes_linha = math.ceil(inn * bits / 8)
    packed = np.zeros((out, bytes_linha), np.uint8)
    for r in range(out):
        acc = 0; nbits = 0; pos = 0
        for c in codes[r]:
            acc |= int(c) << nbits; nbits += bits
            while nbits >= 8:
                packed[r, pos] = acc & 0xFF; pos += 1
                acc >>= 8; nbits -= 8
        if nbits:
            packed[r, pos] = acc & 0xFF
    return packed


def desempacotar(packed, inn, bits):
    out = packed.shape[0]
    codes = np.empty((out, inn), np.uint8)
    mascara = (1 << bits) - 1
    for r in range(out):
        acc = 0; nbits = 0; pos = 0
        for i in range(inn):
            while nbits < bits:
                acc |= int(packed[r, pos]) << nbits; pos += 1; nbits += 8
            codes[r, i] = acc & mascara
            acc >>= bits; nbits -= bits
    return codes
