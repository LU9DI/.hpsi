"""VQ dim=2/K=256 de lineares: grupo/escala e AWQ por canal (opt-in).

Replica o codec do sweep Qwen (escala por (linha, grupo), momentos
diagonais ``a = sqrt(E[x^2])`` sem clipping, k-means ponderado por
``a``, escalas LS ponderadas) generalizando grupo, dtype da escala e
escala por canal tipo AWQ, para o experimento pre-registrado em
``docs/decisions/2026-12-18-vq-group64-fp16-awq-preregistration.md``.
Nada importa este modulo por padrao; codec de producao inalterado.
Fail-closed em entrada invalida ou resultado nao-finito.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DIM, K = 2, 256
AWQ_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


class VqGroupScaleError(ValueError):
    """Entrada invalida ou encode nao-finito (fail-closed)."""


@dataclass(frozen=True)
class Encoded:
    codes: np.ndarray      # uint8 (m, n//2)
    centers: np.ndarray    # float32 (K, 2)
    scales: np.ndarray     # float32/float16 (m, n//group)
    group: int
    channel_scale: np.ndarray | None  # float16 (n,) AWQ, ou None
    weighted_rel_mse: float           # objetivo de calibracao (ponderado por a)

    def byte_plan(self) -> dict:
        m, half_n = self.codes.shape
        n = half_n * DIM
        parts = {
            "codes": int(self.codes.nbytes),
            "centers_fp32": int(self.centers.nbytes),
            "scales": int(self.scales.nbytes),
            "channel_scale_fp16": int(self.channel_scale.nbytes)
            if self.channel_scale is not None else 0,
        }
        total = sum(parts.values())
        return {**parts, "total_bytes": total,
                "bits_per_weight": 8.0 * total / (m * n)}


def _validate(w: np.ndarray, a: np.ndarray, group: int) -> None:
    if w.ndim != 2 or a.ndim != 1 or a.shape[0] != w.shape[1]:
        raise VqGroupScaleError("formas incompativeis")
    if w.shape[1] % group or w.shape[1] % DIM or group % DIM:
        raise VqGroupScaleError("grupo/dim nao dividem as colunas")
    if not (np.isfinite(w).all() and np.isfinite(a).all() and (a > 0).all()):
        raise VqGroupScaleError("w/a nao-finito ou a <= 0")


def _weighted_kmeans(sample, sample_w, rng, iters):
    idx = rng.choice(len(sample), size=min(K, len(sample)), replace=False)
    centers = sample[idx].astype(np.float32).copy()
    if len(centers) < K:
        centers = np.concatenate(
            [centers, np.zeros((K - len(centers), DIM), np.float32)])
    for _ in range(iters):
        d = (sample_w[:, 0:1] * (sample[:, 0:1] - centers[None, :, 0]) ** 2
             + sample_w[:, 1:2] * (sample[:, 1:2] - centers[None, :, 1]) ** 2)
        labels = np.argmin(d, axis=1)
        new = centers.copy()
        for j in range(DIM):
            num = np.bincount(labels, weights=sample_w[:, j] * sample[:, j],
                              minlength=K)
            den = np.bincount(labels, weights=sample_w[:, j], minlength=K)
            new[:, j] = np.where(den > 0, num / np.maximum(den, 1e-30),
                                 centers[:, j])
        if np.array_equal(new, centers):
            break
        centers = new
    return centers


def _encode(w, a, group, scale_dtype, rng, sample_subvectors, iters):
    """Encode direto (sem AWQ). a ja normalizado p/ media 1 pelo chamador."""
    m, n = w.shape
    grouped = w.reshape(m, n // group, group)
    a_g = a.reshape(n // group, group)
    rms = np.sqrt((a_g * grouped ** 2).sum(axis=2)
                  / np.maximum(a_g.sum(axis=1), 1e-30))
    wn = (grouped / np.maximum(rms, 1e-30)[:, :, None]).reshape(m, n)
    sub = wn.reshape(-1, DIM)
    pair_w = a.reshape(-1, DIM)
    sample_idx = rng.choice(len(sub), size=min(sample_subvectors, len(sub)),
                            replace=False)
    centers = _weighted_kmeans(sub[sample_idx],
                               pair_w[sample_idx % len(pair_w)], rng, iters)
    codes = np.empty((m, n // DIM), np.uint8)
    rows_per_chunk = max(1, (1 << 15) // (n // DIM))
    for r0 in range(0, m, rows_per_chunk):
        chunk = wn[r0:r0 + rows_per_chunk].reshape(-1, DIM)
        w_pair = np.tile(pair_w, (len(chunk) // len(pair_w) + 1, 1))[:len(chunk)]
        d = (w_pair[:, 0:1] * (chunk[:, 0:1] - centers[None, :, 0]) ** 2
             + w_pair[:, 1:2] * (chunk[:, 1:2] - centers[None, :, 1]) ** 2)
        codes[r0:r0 + rows_per_chunk] = np.argmin(
            d, axis=1).astype(np.uint8).reshape(-1, n // DIM)
    what = centers[codes].reshape(m, n)
    hg = what.reshape(m, n // group, group)
    num = (a_g * grouped * hg).sum(axis=2)
    den = (a_g * hg * hg).sum(axis=2)
    scales = np.where(den > 0, num / np.maximum(den, 1e-30), 1.0)
    scales = scales.astype(scale_dtype)
    if not (np.isfinite(centers).all() and np.isfinite(scales).all()):
        raise VqGroupScaleError("centros/escalas nao-finitos")
    recon = (hg * scales.astype(np.float32)[:, :, None]).reshape(m, n)
    werr = float((a[None, :] * (w - recon) ** 2).sum(dtype=np.float64))
    wden = float((a[None, :] * w ** 2).sum(dtype=np.float64))
    return codes, centers.astype(np.float32), scales, werr / max(wden, 1e-30)


def encode(w: np.ndarray, a_raw: np.ndarray, *, group: int = 128,
           scale_dtype=np.float32, awq: bool = False,
           seed: int = 20261218, sample_subvectors: int = 16384,
           kmeans_iters: int = 12) -> Encoded:
    """Encoda ``w`` (fp32) com momentos ``a_raw``; AWQ escolhe alpha no grid."""
    w = np.asarray(w, dtype=np.float32)
    a_raw = np.asarray(a_raw, dtype=np.float64)
    _validate(w, a_raw, group)
    a = (a_raw / a_raw.mean()).astype(np.float32)
    if not awq:
        codes, centers, scales, obj = _encode(
            w, a, group, scale_dtype, np.random.default_rng(seed),
            sample_subvectors, kmeans_iters)
        return Encoded(codes, centers, scales, group, None, obj)
    geo = math.exp(float(np.log(a_raw).mean()))
    best = None
    for alpha in AWQ_ALPHAS:
        s = (a_raw / geo) ** alpha
        s = (s / s.mean()).astype(np.float32)
        a_adj = (a_raw / s) / np.mean(a_raw / s)
        codes, centers, scales, _ = _encode(
            (w * s[None, :]).astype(np.float32), a_adj.astype(np.float32),
            group, scale_dtype, np.random.default_rng(seed),
            sample_subvectors, kmeans_iters)
        enc = Encoded(codes, centers, scales, group,
                      s.astype(np.float16), math.inf)
        # Objetivo comparavel entre alphas: erro ponderado no espaco
        # original, com s ja quantizado em fp16 (como ficaria no artefato).
        recon = decode(enc, w.shape)
        obj = float((a[None, :] * (w - recon) ** 2).sum(dtype=np.float64)
                    / max(float((a[None, :] * w ** 2).sum(dtype=np.float64)),
                          1e-30))
        enc = Encoded(codes, centers, scales, group, enc.channel_scale, obj)
        if best is None or obj < best.weighted_rel_mse:
            best = enc
    return best


def decode(enc: Encoded, shape: tuple) -> np.ndarray:
    m, n = shape
    if enc.codes.shape != (m, n // DIM):
        raise VqGroupScaleError("forma incompativel com os codes")
    what = enc.centers[enc.codes].reshape(m, n)
    s = np.repeat(enc.scales.astype(np.float32), enc.group, axis=1)
    out = what * s
    if enc.channel_scale is not None:
        out = out / enc.channel_scale.astype(np.float32)[None, :]
    if not np.isfinite(out).all():
        raise VqGroupScaleError("decode nao-finito")
    return out
