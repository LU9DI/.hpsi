"""KL / PV-tuning style codebook fine-tuning (encoder-side only).

Pre-registered slice (docs/decisions/2026-12-16-compression-beyond-3.5x.md
item 3, on the PR #137 branch; gate restated in
docs/decisions/2026-12-16-kl-pv-tuning-preregistration.md): freeze the
additive codes, tune only the codebook centers by gradient descent on
``mean KL(teacher_T || student_T)`` over calibration inputs, where the
student logits come from the direct-compute lookup kernel. Codes and
center shapes never change, so artifact bytes are identical before and
after; inference is unchanged (same kernel, dense=0).

Gradient without dense reconstruction: with ``dz = (p_student -
p_teacher) / (batch * T)`` (gradient of the mean KL w.r.t. student
logits), each center gradient is a sum over the rows/groups assigned
that code of ``dz[:, row]^T @ x[:, group]`` -- an ``m x dim`` slab per
group, never an ``m x n`` matrix. This is calibration-time work; the
inference path gains no new allocation.

Safety: the best-on-calibration centers (evaluated after fp16
rounding, exactly as stored) are returned, so calibration KL can
never regress versus the input representation. Held-out quality is
the caller's measurement, not a guarantee of this function.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .codec import AdditiveRepresentation, additive_lookup_kernel


@dataclass(frozen=True)
class KlTuningStats:
    initial_kl: float      # calibration KL of input rep (as stored)
    final_kl: float        # calibration KL of returned rep (as stored)
    steps_run: int
    bytes_before: int      # codes + codebooks payload bytes
    bytes_after: int
    codes_unchanged: bool


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def mean_kl(teacher_logits: np.ndarray, student_logits: np.ndarray,
            temperature: float = 1.0) -> float:
    """Mean KL(teacher_T || student_T) over rows, fp64 accumulation."""
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    t = np.asarray(teacher_logits, dtype=np.float64)
    s = np.asarray(student_logits, dtype=np.float64)
    if t.shape != s.shape or t.ndim != 2 or t.shape[0] < 1:
        raise ValueError("teacher/student logits must share (batch, m)")
    if not (np.isfinite(t).all() and np.isfinite(s).all()):
        raise ValueError("logits must be finite")
    log_pt = _log_softmax(t / temperature)
    log_ps = _log_softmax(s / temperature)
    return float(np.mean(np.sum(np.exp(log_pt) * (log_pt - log_ps),
                                 axis=1)))


def _rep_with_centers(rep: AdditiveRepresentation,
                      centers: np.ndarray) -> AdditiveRepresentation:
    return AdditiveRepresentation(
        np.array(rep.codes, copy=True),
        centers.astype(np.float16), rep.shape, rep.dim)


def tune_codebooks_kl(rep: AdditiveRepresentation, x_cal: np.ndarray,
                      teacher_logits: np.ndarray, *, steps: int = 200,
                      lr: float = 1e-3, temperature: float = 1.0,
                      anchor_weight: float = 0.0
                      ) -> tuple[AdditiveRepresentation, KlTuningStats]:
    """Tune centers (Adam, deterministic full-batch) with codes frozen.

    ``anchor_weight`` adds ``anchor_weight * mean((c - c0)^2)`` prox
    toward the trained centers. Returns the best calibration-KL rep
    seen (fp16-rounded, as stored); never worse than the input.
    """
    rep._validate()
    m, n = rep.shape
    x = np.asarray(x_cal)
    if x.ndim != 2 or x.shape[1] != n or x.shape[0] < 1:
        raise ValueError(f"x_cal must have shape (batch, {n})")
    if x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("x_cal must be finite float32")
    teacher = np.asarray(teacher_logits)
    if teacher.shape != (x.shape[0], m) or not np.isfinite(teacher).all():
        raise ValueError(f"teacher_logits must be finite ({x.shape[0]}, {m})")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
        raise ValueError("steps must be a positive int")
    for name, val, lo in (("lr", lr, 0.0), ("temperature", temperature, 0.0),
                          ("anchor_weight", anchor_weight, -1e-12)):
        if not np.isfinite(val) or val <= lo:
            raise ValueError(f"{name} out of range")

    batch, dim = x.shape[0], rep.dim
    codes = np.ascontiguousarray(rep.codes)          # (stages, m, groups)
    centers0 = rep.codebooks.astype(np.float64)      # (stages, K, dim)
    centers = centers0.copy()
    log_pt = _log_softmax(teacher.astype(np.float64) / temperature)
    p_teacher = np.exp(log_pt)

    best_kl = float("inf")
    initial_kl = float("inf")
    best = centers.copy()
    mt = np.zeros_like(centers)
    vt = np.zeros_like(centers)
    for step in range(1, steps + 2):
        student = additive_lookup_kernel(
            x, _rep_with_centers(rep, centers)).astype(np.float64)
        kl = mean_kl(teacher, student, temperature)
        if step == 1:
            initial_kl = kl
        if kl < best_kl:
            best_kl, best = kl, centers.copy()
        if step > steps:
            break
        p_student = np.exp(_log_softmax(student / temperature))
        dz = (p_student - p_teacher) / (batch * temperature)  # (batch, m)
        grad = np.zeros_like(centers)
        for g in range(n // dim):
            slab = dz.T @ x[:, g * dim:(g + 1) * dim].astype(np.float64)
            for s in range(rep.stages):              # m x dim slab only
                np.add.at(grad[s], codes[s, :, g], slab)
        if anchor_weight:
            grad += anchor_weight * 2.0 * (centers - centers0) / centers.size
        mt = 0.9 * mt + 0.1 * grad
        vt = 0.999 * vt + 0.001 * grad * grad
        centers = centers - lr * (mt / (1 - 0.9 ** step)) / (
            np.sqrt(vt / (1 - 0.999 ** step)) + 1e-8)
        if not np.isfinite(centers).all():
            break

    tuned = _rep_with_centers(rep, best)
    final_kl = mean_kl(teacher, additive_lookup_kernel(x, tuned),
                       temperature)
    if final_kl > initial_kl:  # fp16 rounding guard; return input as-is
        tuned, final_kl = rep, initial_kl
    stats = KlTuningStats(
        initial_kl=initial_kl, final_kl=final_kl, steps_run=steps,
        bytes_before=int(rep.codes.nbytes + rep.codebooks.nbytes),
        bytes_after=int(tuned.codes.nbytes + tuned.codebooks.nbytes),
        codes_unchanged=bool(np.array_equal(tuned.codes, rep.codes)))
    return tuned, stats
