#!/usr/bin/env python3
"""Quantizacao de bits mistos (numpy/CPU): RTN + GPTQ+CD generalizados
para bits em {3,4,5,6,8} e grupo arbitrario, com empacotamento
bitstream exato (ceil(params*bits/8) bytes, igual a contabilidade do
alocador). Generaliza hpsi_quant5.py (int4 fixo, clip 15) sem tocar
no original: niveis = 2^bits-1, clip [0, niveis], CD idem.

Uso: validacao sintetica local e referencia de formato p/ a celula
GPU (que implementa o mesmo em torch). NAO e o caminho de producao
14B em CPU.
"""
import math
import numpy as np


def escalas_grupo(W, bits, group):
    out, inn = W.shape
    assert inn % group == 0, (inn, group)
    niveis = 2 ** bits - 1
    g = W.reshape(out, inn // group, group)
    mn, mx = g.min(-1), g.max(-1)
    scale = np.maximum((mx - mn) / niveis, np.finfo(np.float16).tiny)
    zero = np.round(-mn / scale).clip(0, niveis)
    return scale.astype(np.float32), zero.astype(np.float32)


def dequantizar(codes, scale, zero, group):
    g = codes.reshape(codes.shape[0], -1, group).astype(np.float32)
    return ((g - zero[:, :, None]) * scale[:, :, None]).reshape(codes.shape)


def quantizar_rtn(W, bits, group):
    scale, zero = escalas_grupo(W, bits, group)
    niveis = 2 ** bits - 1
    g = W.reshape(W.shape[0], -1, group)
    q = np.round(g / scale[:, :, None] + zero[:, :, None]).clip(0, niveis)
    codes = q.reshape(W.shape).astype(np.uint8)
    return codes, scale, zero, dequantizar(codes, scale, zero, group)


def _cholesky_hinv(H, damp=0.01):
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


def gptq_cd(W, H, bits, group, block=128, damp=0.01, cd_passes=2):
    """GPTQ em blocos + CD, mesmas decisoes do v5, bits genericos."""
    W_orig = W.astype(np.float32).copy()
    W = W_orig.copy()
    out, inn = W.shape
    niveis = 2 ** bits - 1
    scale, zero = escalas_grupo(W, bits, group)
    H32 = H.astype(np.float32)
    L, jitter_k = _cholesky_hinv(H32, damp)
    codes = np.zeros((out, inn), np.uint8)
    for i1 in range(0, inn, block):
        i2 = min(i1 + block, inn); cnt = i2 - i1
        W1 = W[:, i1:i2].copy(); Err1 = np.zeros((out, cnt), np.float32)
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
            W[:, i2:] -= Err1 @ L[i1:i2, i2:]
    del W, L
    rec = dequantizar(codes, scale, zero, group)
    R = (W_orig - rec).astype(np.float32)
    diagH = np.diag(H32).copy()
    mudancas = []
    for _ in range(cd_passes):
        G = R @ H32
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
                    G[:, i1:i2] -= np.outer(d, H32[i, i1:i2])
                    mudou += int(np.count_nonzero(d))
            if i2 < inn and np.any(D):
                G[:, i2:] -= D @ H32[i1:i2, i2:]
        mudancas.append(mudou)
        if not mudou:
            break
    rec = dequantizar(codes, scale, zero, group)
    if not np.isfinite(rec).all():
        raise ValueError("rec nao-finito")
    return codes, scale, zero, rec, {"jitter_k": jitter_k,
                                     "cd_mudancas": mudancas,
                                     "bits": bits, "group": group}


def empacotar(codes, bits):
    """Bitstream LSB-first, linha a linha: ceil(inn*bits/8) bytes/linha.
    Para os shapes do 14B, inn*bits e divisivel por 8 em bits 3..8
    (inn 5120/13824), entao bytes == ceil(params*bits/8) exato."""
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
