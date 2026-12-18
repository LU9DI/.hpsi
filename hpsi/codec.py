"""Feature 002/003 encoded matrix operator (NumPy CPU reference).

Representations for Y = X W^T:
- FP16 dense reference (fp32 accumulation)
- INT4 / INT2 groupwise symmetric quantization, bit-packed (baselines;
  chunked dequantization is allowed for baselines)
- Codebook (vector quantization, subvector dim 8 or 4, K=256) with a
  direct-compute kernel that never materializes the complete dense W:
  it decodes one m x dim slab per input group and accumulates.
- Additive/residual codebook (Feature 003): several dim-8 codebook stages
  whose decoded slabs sum; same direct-compute slab discipline.
- Lookup kernel (Feature 004): per group, a K x batch partial-product
  table over the codebook centers; output rows gather their contribution
  by code instead of decoding a slab. Same representation, no dense W.
- Additive lookup kernel (Feature 005): the same table trick per stage
  of the additive representation; one K x batch table at a time.
- Per-group scales on VQ (Feature 006): one fp16 scale per (row,
  128-column group), fitted by least squares (post-hoc) or with the
  codebook trained on RMS-normalized groups; lookup kernel applies
  each scale once per scale group via grouped accumulation.
- Jointly trained additive quantization (Feature 008): block
  coordinate descent over centers and codes, MSE-guarded.
- Activation-aware calibration (Feature 009): diagonal moments from
  a calibration split weight VQ/additive training and encoding.
- Opt-in kernel allocation limits (Feature 010) and transposed
  codes layout in memory (artifact bytes unchanged).
- Scaled additive codebook (Feature 027): per-(row, group) fp16
  scales on the additive representation, trained on RMS-normalized
  groups, optional moment weighting/clipping; grouped lookup kernel.
- Feature 028: smoothed calibration moments (``moments_power``,
  0.5 measured best), a faster encoder (same representation/rate)
  and a hybrid slab/lookup scaled-additive kernel. At 4 bits/weight
  dim 2 / 1 stage beat dim 8 / 4 stages on real Pythia-70m tensors.
- Beam-search additive encoding (Feature 011): wider encoder-side
  search over the same additive representation, distortion-guarded
  against the greedy encoder.
- Beam-aware joint additive training (Feature 012): alternates beam
  encoding with centroid refits for the beam-chosen codes, guarded
  against both the input representation and the pure beam encode.
- Pairwise additive refinement (Feature 013): 2-opt over stage pairs
  with shortlists on fixed centers, guarded per pass.
- Multi-restart additive training (Feature 014): several seeded
  greedy trainings, greedy-distortion finalist, beam+pair pipeline
  guarded against the single-restart baseline.
- Feature 032: fast encoder-side weighted labelling (dim=2 grid
  candidate shortlist + exact rescore, ratio-bucketed) and no
  matrix-sized weight tiles; representation/rate unchanged, the
  shortlist approximation is declared and distortion-tested.

NumPy is an optional dependency (``bench``/``codec`` extras in
pyproject.toml); the container core in format/writer/reader remains
stdlib-only and importable without NumPy.
"""

from __future__ import annotations

import os
import tracemalloc
import weakref
from dataclasses import dataclass, field

try:
    import numpy as np
except ImportError as exc:  # NumPy is an optional extra, not core
    raise ImportError(
        "hpsi.codec requires NumPy, which is an optional dependency: "
        "install it with `pip install 'hpsi[bench]'` (or 'hpsi[codec]'). "
        "The container core (hpsi.format/reader/writer/cli) is "
        "stdlib-only and works without NumPy."
    ) from exc

SEED_MATRIX = 20261208
SEED_CALIBRATION = 101
SEED_VALIDATION = 202
SEED_HELD_OUT = 303
SEED_CODEBOOK = 404

INT_GROUP = 128
CODEBOOK_DIM = 8
CODEBOOK_K = 256


# Codes are uint8, so a codebook can hold at most 256 centers. Larger
# codebooks must be rejected explicitly: argmin results cast to uint8
# would otherwise wrap silently (center 299 stored as code 43).
MAX_CODEBOOK_K = 256


def _require_int(value: object, name: str) -> int:
    """Deterministic int check: bool/float/str are not silently coerced."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return int(value)


def _require_array(value: object, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array, got {type(value).__name__}")
    return value


def _check_finite(arr: np.ndarray, name: str) -> None:
    """Reject NaN/Inf. Chunked so the boolean mask stays bounded even
    when a kernel validates a large input batch."""
    flat = arr.reshape(-1)
    for start in range(0, flat.size, 65536):
        if not np.isfinite(flat[start:start + 65536]).all():
            raise ValueError(f"{name} must contain only finite values")


def _check_fp16(arr: np.ndarray, name: str) -> None:
    _require_array(arr, name)
    if arr.dtype != np.float16:
        raise ValueError(f"{name} must be float16, got {arr.dtype}")
    _check_finite(arr, name)


def _freeze(arr: np.ndarray) -> np.ndarray:
    """Own a read-only copy: later mutation of the caller's array (or of
    the representation's array) cannot change a validated representation
    into an invalid one behind the kernels' backs (audit M-05)."""
    owned = np.array(arr, copy=True)
    owned.flags.writeable = False
    return owned


def _freeze_codes_transposed(codes: np.ndarray,
                             axes: tuple[int, ...]) -> np.ndarray:
    """Own the codes in transposed layout, returned as a logical view.

    Origin: converge reports 004/005 disclose a codes transpose rebuilt
    (and paid) inside every lookup-kernel call; the ideas inventory
    (``docs/ideas-inventory-2026-12-11.md``) lists a transposed codes
    layout as the high-viability kernel follow-up. This is the in-memory
    half of that idea only: the single owned buffer is the contiguous
    transpose (``(n/dim, m)``, or ``(stages, n/dim, m)`` additive), and
    ``codes`` is its read-only transposed view, so shape, values,
    ``nbytes`` and ``tobytes()`` (logical C order) are exactly what they
    were — artifact bytes and format are unchanged, and resident codes
    memory stays one copy. Lookup kernels then gather from the
    contiguous buffer with no per-call transpose copy; the transpose is
    paid once, at representation construction (load/encode time), and
    benchmark disclosures must say so. Storing the transposed layout
    *in the artifact* would change payload byte order and remains a
    format/descriptor decision (spec 007), not done here.
    """
    buffer = np.ascontiguousarray(np.transpose(codes, axes))
    buffer.flags.writeable = False
    inverse = tuple(int(a) for a in np.argsort(axes))
    return np.transpose(buffer, inverse)


def _check_codebook(centers: np.ndarray, dim: int) -> int:
    dim = _require_int(dim, "dim")
    if dim < 1:
        # Feature 057: dim=0 with a (K, 0) codebook passed the shape
        # check and crashed later with ZeroDivisionError on n % dim.
        raise ValueError("dim must be >= 1")
    _require_array(centers, "codebook")
    if centers.ndim != 2 or centers.shape[1] != dim:
        raise ValueError(f"codebook must have shape (K, {dim})")
    _check_fp16(centers, "codebook")
    k = int(centers.shape[0])
    if not 1 <= k <= MAX_CODEBOOK_K:
        raise ValueError(f"codebook K={k} outside 1..{MAX_CODEBOOK_K} (uint8 codes)")
    return k


def _check_codes(codes: np.ndarray, k: int) -> None:
    _require_array(codes, "codes")
    if codes.dtype != np.uint8:
        raise ValueError("codes must be uint8")
    if codes.size and int(codes.max()) >= k:
        raise ValueError(f"code {int(codes.max())} outside codebook K={k}")


def _check_rep_shape(shape: tuple[int, int], dim: int) -> tuple[int, int]:
    dim = _require_int(dim, "dim")
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError("shape must be a (m, n) pair")
    m = _require_int(shape[0], "shape[0]")
    n = _require_int(shape[1], "shape[1]")
    if m < 1 or n < 1 or dim < 1 or n % dim:
        raise ValueError("shape (m, n) must be positive with n divisible by dim")
    return m, n


def _check_input(x: np.ndarray, n: int) -> None:
    """Kernel input contract: float32, finite, shape exactly (batch, n).

    A wider x used to be silently truncated to the first n columns by
    every kernel (audit M-05); an integration error must fail loudly.
    """
    _require_array(x, "x")
    if x.ndim != 2 or x.shape[1] != n:
        raise ValueError(f"x must have shape (batch, {n}), got {x.shape}")
    if x.dtype != np.float32:
        raise ValueError(f"x must be float32, got {x.dtype}")
    _check_finite(x, "x")


@dataclass(frozen=True)
class KernelLimits:
    """Opt-in allocation caps for kernels (audit M-06, remainder).

    Kernels allocate an ``m x batch`` fp32 accumulator (plus slabs /
    lookup tables), so a loader/service accepting untrusted shapes
    needs caps on ``m``, ``n``, ``batch`` and additive ``stages``
    before that allocation. Passing ``limits=None`` (the default)
    keeps the historical uncapped behaviour exactly; pass
    :data:`STRICT_KERNEL_LIMITS` or a custom profile to enforce.
    """

    max_m: int
    max_n: int
    max_batch: int
    max_stages: int
    max_accumulator_bytes: int

    def __post_init__(self) -> None:
        for name in ("max_m", "max_n", "max_batch", "max_stages",
                     "max_accumulator_bytes"):
            value = _require_int(getattr(self, name), name)
            if value < 1:
                raise ValueError(f"{name} must be >= 1")
            object.__setattr__(self, name, value)


# Sized to admit every recorded benchmark (4096x4096, batch 64,
# 4 stages, 1 MiB accumulator) with headroom, while refusing shapes
# whose accumulator alone would be a memory DoS.
STRICT_KERNEL_LIMITS = KernelLimits(
    max_m=16384,
    max_n=16384,
    max_batch=1024,
    max_stages=8,
    max_accumulator_bytes=64 * 1024**2,
)


def _check_kernel_limits(limits: KernelLimits | None, m: int, n: int,
                         batch: int, stages: int = 1) -> None:
    if limits is None:
        return
    if type(limits) is not KernelLimits:  # round 34: subclass caps
        raise TypeError("limits must be a KernelLimits or None")
    for name, value, cap in (
        ("m", m, limits.max_m),
        ("n", n, limits.max_n),
        ("batch", batch, limits.max_batch),
        ("stages", stages, limits.max_stages),
    ):
        if value > cap:
            raise ValueError(f"kernel {name}={value} exceeds limit {cap}")
    accumulator = m * batch * 4  # fp32 m x batch
    if accumulator > limits.max_accumulator_bytes:
        raise ValueError(
            f"kernel accumulator {accumulator} bytes exceeds limit "
            f"{limits.max_accumulator_bytes}")


def _check_weight_matrix(w: np.ndarray, name: str = "w") -> tuple[int, int]:
    _require_array(w, name)
    if w.ndim != 2 or w.shape[0] < 1 or w.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2-D matrix, got {w.shape}")
    if w.dtype != np.float32:
        raise ValueError(f"{name} must be float32, got {w.dtype}")
    _check_finite(w, name)
    return int(w.shape[0]), int(w.shape[1])


# -- deterministic data ---------------------------------------------------

def generate_matrix(m: int, n: int, seed: int = SEED_MATRIX) -> np.ndarray:
    m, n = _require_int(m, "m"), _require_int(n, "n")
    if m < 1 or n < 1:
        raise ValueError("m and n must be >= 1")
    rng = np.random.default_rng(_require_int(seed, "seed"))
    return (rng.standard_normal((m, n), dtype=np.float32) / np.sqrt(n)).astype(np.float32)


def generate_inputs(batch: int, n: int, seed: int) -> np.ndarray:
    batch, n = _require_int(batch, "batch"), _require_int(n, "n")
    if batch < 1 or n < 1:
        raise ValueError("batch and n must be >= 1")
    rng = np.random.default_rng(_require_int(seed, "seed"))
    return rng.standard_normal((batch, n), dtype=np.float32)


def input_splits(batch: int, n: int) -> dict[str, np.ndarray]:
    return {
        "calibration": generate_inputs(batch, n, SEED_CALIBRATION),
        "validation": generate_inputs(batch, n, SEED_VALIDATION),
        "held_out": generate_inputs(batch, n, SEED_HELD_OUT),
    }


# -- FP16 reference --------------------------------------------------------

def fp16_kernel(x: np.ndarray, w16: np.ndarray, *,
                limits: KernelLimits | None = None) -> np.ndarray:
    _require_array(w16, "w16")
    if w16.ndim != 2 or w16.shape[0] < 1 or w16.shape[1] < 1:
        raise ValueError(f"w16 must be a non-empty 2-D matrix, got {w16.shape}")
    _check_fp16(w16, "w16")
    _check_input(x, int(w16.shape[1]))
    _check_kernel_limits(limits, int(w16.shape[0]), int(w16.shape[1]),
                         int(x.shape[0]))
    return x @ w16.astype(np.float32).T


# -- INT4 / INT2 baselines -------------------------------------------------

@dataclass(frozen=True, eq=False)
class IntRepresentation:
    bits: int
    packed: np.ndarray          # uint8, (m, n * bits / 8)
    scales: np.ndarray          # float16, (m, n / group)
    shape: tuple[int, int]
    group: int = INT_GROUP

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "bits", _require_int(self.bits, "bits"))
        object.__setattr__(self, "group", _require_int(self.group, "group"))
        object.__setattr__(self, "shape", _check_rep_shape(self.shape, 1))
        object.__setattr__(self, "packed", _freeze(self.packed))
        object.__setattr__(self, "scales", _freeze(self.scales))

    def _validate(self) -> None:
        """Re-checked by kernels: a representation mutated through
        object.__setattr__ must still fail deterministically."""
        m, n = _check_rep_shape(self.shape, 1)
        bits = _require_int(self.bits, "bits")
        group = _require_int(self.group, "group")
        if bits not in (2, 4):
            raise ValueError("bits must be 2 or 4")
        if group < 1 or n % group or (n * bits) % 8:
            raise ValueError("group must divide n and n*bits must pack evenly")
        _require_array(self.packed, "packed")
        if self.packed.dtype != np.uint8:
            raise ValueError(f"packed must be uint8, got {self.packed.dtype}")
        if self.packed.shape != (m, n * bits // 8):
            raise ValueError("packed shape must be (m, n * bits / 8)")
        _check_fp16(self.scales, "scales")
        if self.scales.shape != (m, n // group):
            raise ValueError("scales shape must be (m, n / group)")


def _quantize_int_impl(w: np.ndarray, bits: int, group: int,
                       col_weights: np.ndarray | None) -> IntRepresentation:
    bits = _require_int(bits, "bits")
    group = _require_int(group, "group")
    if bits not in (2, 4):
        raise ValueError("bits must be 2 or 4")
    m, n = _check_weight_matrix(w)
    if group < 1 or n % group or (n * bits) % 8:
        raise ValueError("n must be divisible by group and pack evenly")
    weights = None
    if col_weights is not None:
        weights = _check_moments(col_weights, n).reshape(n // group, group)
    qmax = 2 ** (bits - 1) - 1
    grouped = w.reshape(m, n // group, group)
    maxabs = np.abs(grouped).max(axis=2)
    # MSE-optimal scale per group: search alpha * maxabs/qmax. A naive
    # maxabs scale is especially poor at INT2 (step = group max).
    # With activation moments (Feature 009) the search minimises
    # moment-weighted MSE instead of plain MSE.
    alphas = np.linspace(0.2, 1.0, 41, dtype=np.float32)
    base = np.where(maxabs > 0, maxabs / qmax, 1.0).astype(np.float32)
    scales = base.copy()
    for s in range(0, m, 64):
        chunk = grouped[s:s + 64]                                # r,g,group
        cand = base[s:s + 64][:, :, None] * alphas               # r,g,a
        q = np.clip(np.rint(chunk[:, :, None, :] / cand[:, :, :, None]),
                    -qmax - 1, qmax)
        err = (q * cand[:, :, :, None] - chunk[:, :, None, :]) ** 2
        if weights is None:
            mse = err.mean(axis=3)
        else:
            mse = ((err * weights[None, :, None, :]).sum(axis=3)
                   / np.maximum(weights.sum(axis=1), 1e-30)[None, :, None])
        best = np.argmin(mse, axis=2)
        scales[s:s + 64] = np.take_along_axis(
            cand, best[:, :, None], axis=2)[:, :, 0]
    q = np.rint(grouped / scales[:, :, None])
    q = np.clip(q, -qmax - 1, qmax).astype(np.int8).reshape(m, n)
    # offset to unsigned for packing
    u = (q.astype(np.int16) + (qmax + 1)).astype(np.uint8)
    per_byte = 8 // bits
    packed = np.zeros((m, n // per_byte), dtype=np.uint8)
    for i in range(per_byte):
        packed |= (u[:, i::per_byte] & ((1 << bits) - 1)) << (i * bits)
    return IntRepresentation(bits, packed, scales.astype(np.float16), (m, n), group)


def quantize_int(w: np.ndarray, bits: int, group: int = INT_GROUP) -> IntRepresentation:
    """Groupwise symmetric INT2/INT4 with MSE-optimal group scales."""
    return _quantize_int_impl(w, bits, group, None)


def quantize_int_weighted(w: np.ndarray, bits: int, moments: np.ndarray,
                          group: int = INT_GROUP) -> IntRepresentation:
    """INT2/INT4 with group scales chosen by moment-weighted MSE (009).

    Same representation/rate as :func:`quantize_int`; only the scale
    search objective changes, concentrating accuracy on columns the
    calibration activations amplify.
    """
    return _quantize_int_impl(w, bits, group, moments)


def _unpack_int(rep: IntRepresentation, row_slice: slice) -> np.ndarray:
    bits, (m, n) = rep.bits, rep.shape
    per_byte = 8 // bits
    packed = rep.packed[row_slice]
    rows = packed.shape[0]
    u = np.empty((rows, n), dtype=np.uint8)
    for i in range(per_byte):
        u[:, i::per_byte] = (packed >> (i * bits)) & ((1 << bits) - 1)
    q = u.astype(np.float32) - (2 ** (bits - 1))
    scales = np.repeat(rep.scales[row_slice].astype(np.float32), rep.group, axis=1)
    return q * scales


def int_kernel(x: np.ndarray, rep: IntRepresentation, row_chunk: int = 256,
               *, limits: KernelLimits | None = None) -> np.ndarray:
    rep._validate()
    row_chunk = _require_int(row_chunk, "row_chunk")
    if row_chunk < 1:
        raise ValueError("row_chunk must be >= 1")
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]))
    y = np.empty((x.shape[0], m), dtype=np.float32)
    for start in range(0, m, row_chunk):
        slab = _unpack_int(rep, slice(start, min(start + row_chunk, m)))
        y[:, start:start + slab.shape[0]] = x @ slab.T
    return y


# -- Codebook representation + direct-compute kernel -----------------------

@dataclass(frozen=True, eq=False)
class CodebookRepresentation:
    codes: np.ndarray           # uint8, (m, n / dim)
    codebook: np.ndarray        # float16, (K, dim)
    shape: tuple[int, int]
    dim: int = CODEBOOK_DIM

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "dim", _require_int(self.dim, "dim"))
        object.__setattr__(self, "shape", _check_rep_shape(self.shape, self.dim))
        object.__setattr__(self, "codes",
                           _freeze_codes_transposed(self.codes, (1, 0)))
        object.__setattr__(self, "codebook", _freeze(self.codebook))

    def _validate(self) -> None:
        m, n = _check_rep_shape(self.shape, self.dim)
        k = _check_codebook(self.codebook, self.dim)
        _require_array(self.codes, "codes")
        if self.codes.shape != (m, n // self.dim):
            raise ValueError("codes shape must be (m, n / dim)")
        _check_codes(self.codes, k)


def _check_init(init: str) -> str:
    if init not in ("forgy", "kmeans++"):
        raise ValueError(f'init must be "forgy" or "kmeans++", got {init!r}')
    return init


def _initial_centers(sample: np.ndarray, k: int, rng: np.random.Generator,
                     init: str,
                     weights: np.ndarray | None = None) -> np.ndarray:
    """Initial Lloyd centers from the training sample (Feature 019).

    ``forgy`` is the historical behaviour: k sample points uniformly
    without replacement (same RNG calls, so default training is
    bit-identical). ``kmeans++`` (Arthur & Vassilvitskii, 2007)
    picks the first center uniformly and each next one with
    probability proportional to its squared distortion to the
    nearest center already chosen -- moment-weighted when *weights*
    are given (Feature 009) -- spreading the initialisation so Lloyd
    is less likely to settle in a poor local optimum. A degenerate
    sample (zero total distortion) falls back to uniform picks.
    Encoder-side only; cost O(k * sample * dim), sequential in k.
    """
    if k > sample.shape[0]:
        raise ValueError(
            f"k={k} exceeds training sample of {sample.shape[0]}")
    if init == "forgy":
        init_idx = rng.choice(sample.shape[0], size=k, replace=False)
        return sample[init_idx].copy()
    centers = np.empty((k, sample.shape[1]), dtype=np.float32)
    centers[0] = sample[rng.integers(sample.shape[0])]
    # Feature 028: distortion via the quadratic expansion and the
    # D^2 pick via cumsum+searchsorted. Same sampling distribution
    # as rng.choice(p=nearest/total), deterministic, but the RNG
    # stream differs from the pre-028 implementation, so k-means++
    # centers for a given seed are not bit-identical to historical
    # runs. Forgy (the default) is untouched.
    if weights is None:
        base = (sample.astype(np.float64) ** 2).sum(axis=1)
        linear = sample.astype(np.float64)
        quad = None
    else:
        w64 = weights.astype(np.float64)
        base = (w64 * sample.astype(np.float64) ** 2).sum(axis=1)
        linear = w64 * sample
        quad = w64

    def distortion(center: np.ndarray) -> np.ndarray:
        c = center.astype(np.float64)
        tail = float((c ** 2).sum()) if quad is None else quad @ (c ** 2)
        return np.maximum(base - 2.0 * (linear @ c) + tail, 0.0)

    nearest = distortion(centers[0])
    for j in range(1, k):
        total = float(nearest.sum())
        if total > 0.0:
            pick = int(np.searchsorted(
                np.cumsum(nearest), rng.random() * total, side="right"))
            pick = min(pick, sample.shape[0] - 1)
        else:
            pick = rng.integers(sample.shape[0])
        centers[j] = sample[pick]
        nearest = np.minimum(nearest, distortion(centers[j]))
    return centers


def _nearest_labels(sub: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Nearest center per subvector; dim=2 broadcasts (Feature 046).

    Same expansion as the matmul path (row term dropped), evaluated
    into reused buffers: skinny BLAS loses to broadcasting on the
    target VM (Feature 032). Argmin identical up to fp32 ties.
    """
    labels = np.empty(sub.shape[0], dtype=np.int32)
    if sub.shape[1] == 2:
        c0, c1 = centers[:, 0], centers[:, 1]
        q0, q1 = c0 * c0, c1 * c1
        buf = np.empty((8192, centers.shape[0]), dtype=np.float32)
        tmp = np.empty_like(buf)
        for s in range(0, sub.shape[0], 8192):
            chunk = sub[s:s + 8192]
            b, t = buf[:len(chunk)], tmp[:len(chunk)]
            np.multiply(chunk[:, 0:1], (-2.0 * c0)[None, :], out=b)
            b += q0
            np.multiply(chunk[:, 1:2], (-2.0 * c1)[None, :], out=t)
            t += q1
            b += t
            labels[s:s + 8192] = np.argmin(b, axis=1)
        return labels
    center_sq = (centers ** 2).sum(axis=1)
    for s in range(0, sub.shape[0], 16384):
        chunk = sub[s:s + 16384]
        dist = center_sq - 2.0 * chunk @ centers.T
        labels[s:s + 16384] = np.argmin(dist, axis=1)
    return labels


def train_codebook(
    w: np.ndarray,
    k: int = CODEBOOK_K,
    dim: int = CODEBOOK_DIM,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
    init: str = "forgy",
) -> np.ndarray:
    """Deterministic seeded Lloyd k-means on weight subvectors.

    ``init="kmeans++"`` (Feature 019) spreads the initial centers
    by D^2 sampling instead of Forgy uniform picks; the default
    reproduces the historical training exactly. Whether it buys
    distortion at equal iterations is measured
    (benchmarks/feature019.py), not assumed -- it can lose.
    """
    k = _require_int(k, "k")
    dim = _require_int(dim, "dim")
    sample_size = _require_int(sample_size, "sample_size")
    iterations = _require_int(iterations, "iterations")
    seed = _require_int(seed, "seed")
    if not 1 <= k <= MAX_CODEBOOK_K:
        raise ValueError(f"k={k} outside 1..{MAX_CODEBOOK_K} (uint8 codes)")
    if dim < 1 or sample_size < 1 or iterations < 0:
        raise ValueError("dim/sample_size must be >= 1 and iterations >= 0")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    sub = w.reshape(m, n // dim, dim).reshape(-1, dim)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(sub.shape[0], size=min(sample_size, sub.shape[0]),
                             replace=False)
    sample = sub[sample_idx]
    centers = _initial_centers(sample, k, rng, _check_init(init))
    for _ in range(iterations):
        labels = _nearest_labels(sample, centers)
        # Center update by bincount per coordinate (Feature 028;
        # np.add.at was the Lloyd bottleneck). Summation order can
        # differ ~1e-9 fp32 from members.mean(); deterministic here.
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([
            np.bincount(labels, weights=sample[:, j], minlength=k)
            for j in range(dim)], axis=1).astype(np.float32)
        new = np.where(counts[:, None] > 0,
                       sums / np.maximum(counts, 1)[:, None], centers)
        empty = np.flatnonzero(counts == 0)
        if len(empty):
            # deterministic reseed: sample point farthest from its center;
            # distance depends only on centers/labels, compute once (047)
            d = ((sample - centers[labels]) ** 2).sum(axis=1)
            new[empty] = sample[int(np.argmax(d))]
        if np.array_equal(new, centers):
            centers = new
            break
        centers = new
    return centers.astype(np.float16)


def encode_codebook(w: np.ndarray, codebook16: np.ndarray,
                    dim: int = CODEBOOK_DIM) -> CodebookRepresentation:
    dim = _require_int(dim, "dim")
    _check_codebook(codebook16, dim)
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    centers = codebook16.astype(np.float32)
    sub = w.reshape(m, n // dim, dim).reshape(-1, dim)
    codes = _nearest_labels(sub, centers).astype(np.uint8)
    return CodebookRepresentation(codes.reshape(m, n // dim), codebook16, (m, n), dim)

def diagonal_moments(x_cal: np.ndarray) -> np.ndarray:
    """Diagonal second moments ``E[x_j^2]`` from calibration inputs.

    Returned float64, normalised to mean 1 so a global activation
    scale does not change weighted training/encoding (Feature 009).
    Estimate these on a calibration split only; report error on a
    disjoint held-out split.
    """
    _require_array(x_cal, "x_cal")
    if x_cal.ndim != 2 or x_cal.shape[0] < 1 or x_cal.shape[1] < 1:
        raise ValueError("x_cal must be a non-empty 2-D array")
    if x_cal.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError(f"x_cal must be a float array, got {x_cal.dtype}")
    _check_finite(x_cal, "x_cal")
    # Chunked accumulation: no float64 copy of the whole calibration
    # set (it can be far larger than the weight matrix).
    # Feature 052: moments are normalised to mean 1, hence scale
    # invariant; tiny finite inputs (e.g. 1e-200) square to 0 and were
    # misreported as all-zero. Rescale by the peak only in that range,
    # keeping the normal path bit-identical. Overflow still fails
    # closed below (Feature 051).
    peak = max(abs(float(x_cal.min())), abs(float(x_cal.max())))
    scale = peak if 0.0 < peak < 1e-150 else 1.0
    total = np.zeros(x_cal.shape[1], dtype=np.float64)
    # Feature 050: reuse the column-sum buffer and normalise in place;
    # identical arithmetic and summation order, bit-identical result.
    col_sum = np.empty(x_cal.shape[1], dtype=np.float64)
    col_nonzero = np.zeros(x_cal.shape[1], dtype=bool)
    for start in range(0, x_cal.shape[0], 1024):
        chunk = x_cal[start:start + 1024].astype(np.float64) / scale
        col_nonzero |= (chunk != 0).any(axis=0)
        # Feature 049: square in place on the float64 copy; identical
        # arithmetic and summation order, one less chunk allocation.
        np.multiply(chunk, chunk, out=chunk)
        chunk.sum(axis=0, out=col_sum)
        total += col_sum
    total /= x_cal.shape[0]
    mean = float(total.mean())
    if mean == 0.0:
        raise ValueError("calibration inputs are all zero; moments undefined")
    if bool((col_nonzero & (total == 0)).any()):
        # Feature 055: a non-zero column whose square underflows
        # (e.g. 1e-200 beside 1.0) silently got zero weight while
        # other columns survived; fail closed like 054.
        raise ValueError("calibration column moment underflows float64; rescale inputs")
    if not np.isfinite(total).all() or not np.isfinite(mean):
        # Finite inputs can still overflow float64 when squared
        # (e.g. 1e200): fail closed instead of returning NaN moments.
        raise ValueError("calibration moments overflow float64; rescale inputs")
    total /= mean
    if bool((col_nonzero & (total == 0)).any()):
        # Feature 056: normalising by a huge mean can underflow a
        # non-zero column's moment to 0 (e.g. [1e154, 1e-10] ->
        # [2, 0]), silently dropping its weight; fail closed.
        raise ValueError("calibration column moment underflows float64; rescale inputs")
    return total


def _check_moments(moments: np.ndarray, n: int) -> np.ndarray:
    """Validate diagonal moments for a width-*n* matrix; return float32."""
    _require_array(moments, "moments")
    if moments.ndim != 1 or moments.shape[0] != n:
        raise ValueError(f"moments must have shape ({n},)")
    if moments.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError(f"moments must be a float array, got {moments.dtype}")
    _check_finite(moments, "moments")
    if bool((moments < 0).any()):
        raise ValueError("moments must be >= 0")
    if not bool((moments > 0).any()):
        raise ValueError("moments must not be all zero")
    # Feature 053: finite float64 moments can still underflow to all
    # zero (1e-320) or overflow to inf (1e300) in the float32 cast;
    # fail closed instead of silently returning useless weights.
    cast = moments.astype(np.float32)
    # Feature 054: a single positive moment underflowing to 0 in
    # float32 (e.g. [1.0, 1e-320]) silently dropped that column's
    # weight even though other columns survived; fail closed too.
    if not np.isfinite(cast).all() or bool(((moments > 0) & (cast == 0)).any()):
        raise ValueError("moments are not representable in float32; rescale")
    return cast


def _weighted_labels(sub: np.ndarray, weights: np.ndarray,
                     centers: np.ndarray) -> np.ndarray:
    """Nearest center per subvector under per-coordinate weights.

    Distortion ``sum_j a_ij (x_ij - c_kj)^2`` expanded as
    ``sum a x^2 - 2 (a x) C^T + a (C^2)^T``, chunked over rows.
    Feature 032: at dim=2 the expansion is evaluated by
    broadcasting into a reused buffer instead of two skinny
    matmuls -- the reference BLAS in the target VM runs those at
    a fraction of the broadcasting rate; same expansion, same
    argmin up to fp32 rounding ties.
    """
    labels = np.empty(sub.shape[0], dtype=np.int32)
    if sub.shape[1] == 2:
        c0, c1 = centers[:, 0], centers[:, 1]
        q0, q1 = c0 * c0, c1 * c1
        buf = np.empty((8192, centers.shape[0]), dtype=np.float32)
        tmp = np.empty_like(buf)
        for s in range(0, sub.shape[0], 8192):
            chunk, a = sub[s:s + 8192], weights[s:s + 8192]
            b, t = buf[:len(chunk)], tmp[:len(chunk)]
            np.multiply(chunk[:, 0:1], (-2.0 * c0)[None, :], out=b)
            b += q0
            b *= a[:, 0:1]
            np.multiply(chunk[:, 1:2], (-2.0 * c1)[None, :], out=t)
            t += q1
            t *= a[:, 1:2]
            b += t
            labels[s:s + 8192] = np.argmin(b, axis=1)
        return labels
    centers_sq_t = (centers ** 2).T
    for s in range(0, sub.shape[0], 16384):
        chunk, a = sub[s:s + 16384], weights[s:s + 16384]
        # sum_j a_ij x_ij^2 is constant per row: dropped from argmin.
        dist = a @ centers_sq_t - 2.0 * (a * chunk) @ centers.T
        labels[s:s + 16384] = np.argmin(dist, axis=1)
    return labels


# Feature 032 fast labelling: exact labelling costs O(N*K) element
# operations through a (chunk, K) distance block, which dominated
# whole-model encode (874 s dim2 vs 332 s INT4 on Pythia-1.4b,
# Feature 031). At dim=2 the nearest center is a 2-D spatial
# query: a grid lookup table over the (ratio-scaled) plane stores
# the _FAST_CANDIDATES nearest centers per cell, each query is
# rescored exactly over its shortlist only. Declared
# approximation: a query whose true nearest center falls outside
# its cell shortlist gets the best shortlist center instead;
# measured label agreement >= 99.99% and weighted-distortion
# delta ~1e-5 relative on real Pythia tensors (benchmarks/
# feature032.py, tests/test_feature032.py). Queries with a zero
# weight coordinate, small inputs, dim != 2 and small codebooks
# take the exact path. Representation/rate are unchanged.
_FAST_LABELS_MIN = 131072
_FAST_GRID = 96
_FAST_CANDIDATES = 12


def _weighted_labels_fast(sub: np.ndarray, weights: np.ndarray,
                          centers: np.ndarray) -> np.ndarray:
    """Shortlist labelling for large dim=2 encodes (Feature 032).

    The weighted nearest center depends on the weight ratio
    ``a0/a1`` only (overall scale cancels), so queries are
    bucketed by log2 ratio (1/4/8 buckets by observed span, each
    with its own grid table built at the bucket's representative
    ratio) and rescored with their true weights.
    """
    n, dim = sub.shape
    k = centers.shape[0]
    if dim != 2 or k < 32 or n < _FAST_LABELS_MIN:
        return _weighted_labels(sub, weights, centers)
    labels = np.empty(n, dtype=np.int32)
    degenerate = (weights[:, 0] <= 0) | (weights[:, 1] <= 0)
    if degenerate.any():
        idx = np.flatnonzero(degenerate)
        labels[idx] = _weighted_labels(sub[idx], weights[idx], centers)
    normal = np.flatnonzero(~degenerate)
    if len(normal) == 0:
        return labels
    lr = np.log2(np.clip(weights[normal, 0] / weights[normal, 1],
                         2.0 ** -8, 2.0 ** 8))
    # Robust span (outlier ratios clip into the edge bucket; the
    # exact rescore still uses true weights) and one grid table
    # per 4 units of log2 ratio -- table builds dominate if
    # buckets multiply, and a representative ratio within 4x of
    # the true one shortlists as well in measurement.
    sample_lr = lr[::8] if len(lr) > 8192 else lr
    lo_lr, hi_lr = (float(v) for v in
                    np.percentile(sample_lr, [0.5, 99.5]))
    buckets = int(np.clip(np.ceil((hi_lr - lo_lr) / 4.0), 1, 4))
    mid_lr = 0.5 * (lo_lr + hi_lr)
    lo_lr, hi_lr = mid_lr - 2.0 * buckets, mid_lr + 2.0 * buckets
    bucket_of = np.clip(
        ((lr - lo_lr) / 4.0).astype(np.int32), 0, buckets - 1)
    grid, top = _FAST_GRID, _FAST_CANDIDATES
    c0, c1 = centers[:, 0], centers[:, 1]
    for b in range(buckets):
        sel = normal[bucket_of == b]
        if len(sel) == 0:
            continue
        rep_lr = lo_lr + 4.0 * (b + 0.5)
        sr = float(np.sqrt(2.0 ** rep_lr))
        # Grid over u = (sr*x0, x1); range from the scaled centers,
        # expanded so boundary cells still shortlist sensibly for
        # queries outside the center hull (indices clip to edge).
        v0, v1 = sr * c0, c1
        lo = np.array([v0.min(), v1.min()], dtype=np.float32)
        hi = np.array([v0.max(), v1.max()], dtype=np.float32)
        pad = 0.25 * (hi - lo) + 1e-6
        lo, hi = lo - pad, hi + pad
        edges = [np.linspace(lo[j], hi[j], grid + 1, dtype=np.float32)
                 for j in range(2)]
        ctr = [(e[:-1] + e[1:]) / 2.0 for e in edges]
        gx, gy = np.meshgrid(ctr[0], ctr[1])
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        vsq = v0 * v0 + v1 * v1
        lut = np.empty((len(pts), top), dtype=np.uint8)
        for s in range(0, len(pts), 8192):
            p = pts[s:s + 8192]
            dist = (vsq[None, :]
                    - 2.0 * (p[:, 0:1] * v0[None, :]
                             + p[:, 1:2] * v1[None, :]))
            lut[s:s + 8192] = np.argpartition(dist, top, axis=1)[:, :top]
        scale = grid / (hi - lo)
        for s in range(0, len(sel), 262144):
            idx = sel[s:s + 262144]
            chunk, a = sub[idx], weights[idx]
            ix = np.clip(((sr * chunk[:, 0] - lo[0]) * scale[0])
                         .astype(np.int32), 0, grid - 1)
            iy = np.clip(((chunk[:, 1] - lo[1]) * scale[1])
                         .astype(np.int32), 0, grid - 1)
            cand = lut[iy * grid + ix]
            d0 = chunk[:, 0:1] - c0[cand]
            d1 = chunk[:, 1:2] - c1[cand]
            dist = a[:, 0:1] * d0 * d0 + a[:, 1:2] * d1 * d1
            labels[idx] = cand[np.arange(len(idx)),
                               np.argmin(dist, axis=1)]
    return labels


def train_codebook_weighted(
    w: np.ndarray,
    moments: np.ndarray,
    k: int = CODEBOOK_K,
    dim: int = CODEBOOK_DIM,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
    init: str = "forgy",
) -> np.ndarray:
    """Activation-weighted Lloyd k-means on weight subvectors (009).

    Same sampling/seeding as :func:`train_codebook`; assignment and
    center updates minimise the moment-weighted distortion
    ``sum_j E[x_j^2] (w_j - ŵ_j)^2`` instead of plain weight MSE, so
    rate concentrates on columns calibration activations amplify.
    Weight MSE may get worse -- that is the trade, report both.
    Encoder-side only; representation/rate unchanged.
    """
    k = _require_int(k, "k")
    dim = _require_int(dim, "dim")
    sample_size = _require_int(sample_size, "sample_size")
    iterations = _require_int(iterations, "iterations")
    seed = _require_int(seed, "seed")
    if not 1 <= k <= MAX_CODEBOOK_K:
        raise ValueError(f"k={k} outside 1..{MAX_CODEBOOK_K} (uint8 codes)")
    if dim < 1 or sample_size < 1 or iterations < 0:
        raise ValueError("dim/sample_size must be >= 1 and iterations >= 0")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    col_weights = _check_moments(moments, n).reshape(n // dim, dim)
    sub = w.reshape(m, n // dim, dim).reshape(-1, dim)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(sub.shape[0], size=min(sample_size, sub.shape[0]),
                             replace=False)
    # Feature 032: sample weights by column index, no (m, n) tile.
    sample = sub[sample_idx]
    sample_a = col_weights[sample_idx % (n // dim)]
    centers = _initial_centers(sample, k, rng, _check_init(init),
                               weights=sample_a)
    weighted = sample_a * sample  # loop invariant (Feature 047)
    for _ in range(iterations):
        labels = _weighted_labels(sample, sample_a, centers)
        # Vectorised weighted center update, as in train_codebook.
        # A coordinate with zero total weight keeps its center:
        # calibration never activates it, so it earns no rate.
        sums = np.stack([
            np.bincount(labels, weights=weighted[:, j], minlength=k)
            for j in range(dim)], axis=1).astype(np.float32)
        denom = np.stack([
            np.bincount(labels, weights=sample_a[:, j], minlength=k)
            for j in range(dim)], axis=1).astype(np.float32)
        new = np.where(denom > 0, sums / np.maximum(denom, 1e-30), centers)
        counts = np.bincount(labels, minlength=k)
        empty = np.flatnonzero(counts == 0)
        if len(empty):
            # deterministic reseed: largest weighted distortion;
            # distance depends only on centers/labels, compute once (047)
            d = (sample_a * (sample - centers[labels]) ** 2).sum(axis=1)
            new[empty] = sample[int(np.argmax(d))]
        if np.array_equal(new, centers):
            centers = new
            break
        centers = new
    return centers.astype(np.float16)


def encode_codebook_weighted(w: np.ndarray, codebook16: np.ndarray,
                             moments: np.ndarray,
                             dim: int = CODEBOOK_DIM) -> CodebookRepresentation:
    """Encode subvectors by moment-weighted nearest center (009)."""
    dim = _require_int(dim, "dim")
    _check_codebook(codebook16, dim)
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    col_weights = _check_moments(moments, n).reshape(n // dim, dim)
    centers = codebook16.astype(np.float32)
    codes = np.empty((m, n // dim), dtype=np.uint8)
    block_rows = max(1, 1048576 // (n // dim))
    for r0 in range(0, m, block_rows):
        rows = slice(r0, min(r0 + block_rows, m))
        sub = w[rows].reshape(-1, dim)
        weights = np.broadcast_to(
            col_weights[None], (rows.stop - rows.start, n // dim, dim)
        ).reshape(-1, dim)
        codes[rows] = _weighted_labels_fast(
            sub, weights, centers).reshape(-1, n // dim)
    return CodebookRepresentation(codes, codebook16, (m, n), dim)


@dataclass
class KernelStats:
    dense_weight_bytes_materialized: int = 0
    max_decoded_slab_bytes: int = 0
    groups_processed: int = 0
    # Net growth of tracemalloc-traced memory during the kernel
    # (reset_peak + baseline; caller traces are preserved, audit
    # I-04). 0 when stats were not requested or tracing was off.
    # Historical benchmark artifacts used clear_traces() accounting;
    # values are comparable in magnitude, not bit-identical.
    peak_incremental_bytes: int = 0
    max_lookup_table_bytes: int = 0


def _start_peak(stats: KernelStats | None) -> int | None:
    """Begin peak-incremental accounting without erasing caller traces.

    The kernels used to call ``tracemalloc.clear_traces()`` (audit
    I-04), which destroyed the caller's tracing state even when no
    stats were requested. Now accounting only runs when *stats* is
    given and tracing is on: ``reset_peak`` plus a baseline snapshot
    leaves every existing trace intact, and the reported peak is the
    net growth of traced memory during the kernel.
    """
    if stats is None or not tracemalloc.is_tracing():
        return None
    baseline, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    return baseline


def _finish_peak(stats: KernelStats | None, baseline: int | None) -> None:
    if stats is not None and baseline is not None:
        _, peak = tracemalloc.get_traced_memory()
        stats.peak_incremental_bytes = max(0, peak - baseline)


def codebook_kernel(x: np.ndarray, rep: CodebookRepresentation,
                    stats: KernelStats | None = None,
                    *, limits: KernelLimits | None = None) -> np.ndarray:
    """Direct compute: decode one m x dim slab per input group, accumulate.

    Never allocates an m x n array. ``stats`` records the largest decoded
    slab and tracemalloc peak incremental allocation during the kernel.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]))
    dim = rep.dim
    centers = rep.codebook.astype(np.float32)  # K x dim, small
    y = np.zeros((x.shape[0], m), dtype=np.float32)
    _peak_baseline = _start_peak(stats)
    for g in range(n // dim):
        slab = centers[rep.codes[:, g]]              # m x dim decoded slab
        if stats is not None:
            stats.max_decoded_slab_bytes = max(stats.max_decoded_slab_bytes, slab.nbytes)
            stats.groups_processed += 1
        y += x[:, g * dim:(g + 1) * dim] @ slab.T
    _finish_peak(stats, _peak_baseline)
    return y


def codebook_lookup_kernel(x: np.ndarray, rep: CodebookRepresentation,
                           stats: KernelStats | None = None,
                    *, limits: KernelLimits | None = None) -> np.ndarray:
    """Lookup-accelerated direct compute (Feature 004).

    For each input group ``g`` the only arithmetic over the codebook is the
    partial-product table ``T = centers @ x_g.T`` of shape ``K x batch``:
    ``T[k, b]`` is the contribution center ``k`` would make to output row
    ``b`` for this group. Each output row then *gathers* its contribution
    by code, ``yt[:, b] += T[codes[:, g], b]``, instead of decoding an
    ``m x dim`` slab and multiplying. Accumulation is fp32 in ``yt``
    (``m x batch``); the result is returned as ``batch x m``.

    Never allocates an ``m x n`` array and never decodes a weight slab:
    the largest per-group structure is the ``K x batch`` table. Codes are
    stored in transposed layout by the representation (see
    ``_freeze_codes_transposed``), so each group's codes are already
    contiguous and no transpose copy is built per call; that cost is
    paid once at representation construction and benchmark disclosures
    must state it is outside the kernel timing. ``stats`` records the
    largest lookup table and tracemalloc peak incremental allocation
    during the kernel (which therefore excludes the codes transpose).
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]))
    dim = rep.dim
    _peak_baseline = _start_peak(stats)
    centers = rep.codebook.astype(np.float32)  # K x dim, small
    codes_t = np.ascontiguousarray(rep.codes.T)  # stored layout: no copy
    yt = np.zeros((m, x.shape[0]), dtype=np.float32)
    for g in range(n // dim):
        table = centers @ x[:, g * dim:(g + 1) * dim].T  # K x batch
        if stats is not None:
            stats.max_lookup_table_bytes = max(
                stats.max_lookup_table_bytes, table.nbytes)
            stats.groups_processed += 1
        yt += table[codes_t[g]]
    _finish_peak(stats, _peak_baseline)
    return np.ascontiguousarray(yt.T)


def decode_codebook_reference(rep: CodebookRepresentation) -> np.ndarray:
    """Test-only full decode. Never used on the HPSI kernel path."""
    rep._validate()
    m, n = rep.shape
    centers = rep.codebook.astype(np.float32)
    return centers[rep.codes].reshape(m, n)


# -- Per-group scales on VQ (Feature 006) ----------------------------------

SCALE_GROUP = 128


@dataclass(frozen=True, eq=False)
class ScaledCodebookRepresentation:
    codes: np.ndarray           # uint8, (m, n / dim)
    codebook: np.ndarray        # float16, (K, dim)
    scales: np.ndarray          # float16, (m, n / group)
    shape: tuple[int, int]
    dim: int = 4
    group: int = SCALE_GROUP

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "dim", _require_int(self.dim, "dim"))
        object.__setattr__(self, "group", _require_int(self.group, "group"))
        object.__setattr__(self, "shape", _check_rep_shape(self.shape, self.dim))
        object.__setattr__(self, "codes",
                           _freeze_codes_transposed(self.codes, (1, 0)))
        object.__setattr__(self, "codebook", _freeze(self.codebook))
        object.__setattr__(self, "scales", _freeze(self.scales))

    def _validate(self) -> None:
        m, n = _check_rep_shape(self.shape, self.dim)
        _check_scale_group(n, self.dim, self.group)
        k = _check_codebook(self.codebook, self.dim)
        _require_array(self.codes, "codes")
        if self.codes.shape != (m, n // self.dim):
            raise ValueError("codes shape must be (m, n / dim)")
        _check_fp16(self.scales, "scales")
        if self.scales.shape != (m, n // self.group):
            raise ValueError("scales shape must be (m, n / group)")
        _check_codes(self.codes, k)


def _check_scale_group(n: int, dim: int, group: int) -> None:
    dim = _require_int(dim, "dim")
    group = _require_int(group, "group")
    if dim < 1 or group < dim or group % dim or n % group:
        raise ValueError("group must be a multiple of dim and divide n")


def normalize_groups(w: np.ndarray, group: int = SCALE_GROUP,
                     moments: np.ndarray | None = None) -> np.ndarray:
    """Divide each (row, group) of ``w`` by its RMS; zero groups stay zero.

    Encoder-side only. The normalized matrix has per-group RMS 1, so a
    codebook trained on it specializes on subvector shape rather than
    magnitude; magnitudes are restored by fitted scales (FR-002/003).
    With *moments* (Feature 009) the RMS is moment-weighted, so
    groups are normalised by the magnitude activations actually see;
    ``moments=None`` is the original path, bit-identical.
    """
    group = _require_int(group, "group")
    m, n = _check_weight_matrix(w)
    if group < 1 or n % group:
        raise ValueError("group must be >= 1 and divide n")
    grouped = w.reshape(m, n // group, group)
    # Feature 032: fp32 accumulation (pairwise sum over <= group
    # terms); the float64 whole-matrix copies cost more than the
    # RMS itself. Declared rounding change ~1e-6 relative.
    if moments is None:
        rms = np.sqrt((grouped ** 2).mean(axis=2))
    else:
        col = _check_moments(moments, n).reshape(n // group, group)
        rms = np.sqrt(
            (col * grouped ** 2).sum(axis=2)
            / np.maximum(col.sum(axis=1), np.float32(1e-30)))
    safe = np.where(rms > 0, rms, np.float32(1.0))
    return (grouped / safe[:, :, None]).reshape(m, n)


def fit_group_scales(w: np.ndarray, rep: CodebookRepresentation,
                     group: int = SCALE_GROUP,
                     moments: np.ndarray | None = None,
                     ) -> ScaledCodebookRepresentation:
    """Least-squares optimal per-(row, group) scale for a codebook rep.

    ``s = <w, ŵ> / <ŵ, ŵ>`` per group over the unscaled decode ŵ, so
    fitted scales never increase per-group weight MSE before fp16
    storage rounding (s=1 is feasible); a zero denominator (ŵ group
    all zero) yields the neutral scale 1.0. Decodes in row chunks, so
    no dense ``m x n`` decode exists even encoder-side. With
    *moments* (Feature 009) both inner products are moment-weighted,
    ``s = <a w, ŵ> / <a ŵ, ŵ>``, minimising weighted distortion;
    ``moments=None`` is the original path, bit-identical.
    """
    rep._validate()
    group = _require_int(group, "group")
    m, n = rep.shape
    _check_weight_matrix(w)
    if w.shape != (m, n):
        raise ValueError("w shape must match representation shape")
    _check_scale_group(n, rep.dim, group)
    col_weights = None
    if moments is not None:
        col_weights = _check_moments(moments, n).reshape(
            n // group, group).astype(np.float64)
    centers = rep.codebook.astype(np.float32)
    scales = np.ones((m, n // group), dtype=np.float32)
    for start in range(0, m, 256):
        rows = slice(start, min(start + 256, m))
        decoded = centers[rep.codes[rows]].reshape(-1, n)
        wg = w[rows].reshape(-1, n // group, group).astype(np.float64)
        dg = decoded.reshape(-1, n // group, group).astype(np.float64)
        if col_weights is None:
            denom = (dg * dg).sum(axis=2)
            numer = (wg * dg).sum(axis=2)
        else:
            denom = (col_weights * dg * dg).sum(axis=2)
            numer = (col_weights * wg * dg).sum(axis=2)
        scales[rows] = np.where(denom > 0, numer / np.where(denom > 0, denom, 1.0),
                                1.0).astype(np.float32)
    return ScaledCodebookRepresentation(
        rep.codes, rep.codebook, scales.astype(np.float16), (m, n),
        dim=rep.dim, group=group)


def scaled_codebook_lookup_kernel(
        x: np.ndarray, rep: ScaledCodebookRepresentation,
        stats: KernelStats | None = None,
                    *, limits: KernelLimits | None = None) -> np.ndarray:
    """Lookup direct compute with per-group scales (Feature 006).

    Like ``codebook_lookup_kernel``, but the ``group/dim`` subvector
    groups sharing one scale are accumulated into an ``m x batch``
    fp32 buffer first and the per-row scale is applied once per scale
    group (``yt += buffer * scale[:, None]``) instead of multiplying
    every subvector gather. Never allocates an ``m x n`` array and
    never decodes a weight slab. Codes are stored in transposed layout
    by the representation (see ``_freeze_codes_transposed``): no
    transpose copy per call, its cost paid once at construction and
    disclosed as outside kernel timing.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]))
    dim, group = rep.dim, rep.group
    _peak_baseline = _start_peak(stats)
    centers = rep.codebook.astype(np.float32)  # K x dim, small
    scales = rep.scales.astype(np.float32)     # m x n/group
    codes_t = np.ascontiguousarray(rep.codes.T)  # stored layout: no copy
    yt = np.zeros((m, x.shape[0]), dtype=np.float32)
    buffer = np.zeros((m, x.shape[0]), dtype=np.float32)
    per_group = group // dim
    for sg in range(n // group):
        buffer.fill(0.0)
        for j in range(per_group):
            g = sg * per_group + j
            table = centers @ x[:, g * dim:(g + 1) * dim].T  # K x batch
            if stats is not None:
                stats.max_lookup_table_bytes = max(
                    stats.max_lookup_table_bytes, table.nbytes)
                stats.groups_processed += 1
            buffer += table[codes_t[g]]
        yt += buffer * scales[:, sg][:, None]
    _finish_peak(stats, _peak_baseline)
    return np.ascontiguousarray(yt.T)


def decode_scaled_reference(rep: ScaledCodebookRepresentation) -> np.ndarray:
    """Test-only full decode. Never used on the HPSI kernel path."""
    rep._validate()
    m, n = rep.shape
    centers = rep.codebook.astype(np.float32)
    decoded = centers[rep.codes].reshape(m, n // rep.group, rep.group)
    scales = rep.scales.astype(np.float32)
    return (decoded * scales[:, :, None]).reshape(m, n)


# -- Additive/residual codebook (Feature 003) ------------------------------

ADDITIVE_DIM = 8
ADDITIVE_REFINEMENT_PASSES = 2


@dataclass(frozen=True, eq=False)
class AdditiveRepresentation:
    codes: np.ndarray           # uint8, (stages, m, n / dim)
    codebooks: np.ndarray       # float16, (stages, K, dim)
    shape: tuple[int, int]
    dim: int = ADDITIVE_DIM

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "dim", _require_int(self.dim, "dim"))
        object.__setattr__(self, "shape", _check_rep_shape(self.shape, self.dim))
        object.__setattr__(self, "codes",
                           _freeze_codes_transposed(self.codes, (0, 2, 1)))
        object.__setattr__(self, "codebooks", _freeze(self.codebooks))

    def _validate(self) -> None:
        m, n = _check_rep_shape(self.shape, self.dim)
        _require_array(self.codebooks, "codebooks")
        if self.codebooks.ndim != 3 or self.codebooks.shape[2] != self.dim:
            raise ValueError("codebooks must have shape (stages, K, dim)")
        stages = int(self.codebooks.shape[0])
        if stages < 1:
            raise ValueError("stages must be >= 1")
        _check_fp16(self.codebooks, "codebooks")
        k = _check_codebook(self.codebooks[0], self.dim)
        if any(int(cb.shape[0]) != k for cb in self.codebooks):
            raise ValueError("all stages must share the same K")
        _require_array(self.codes, "codes")
        if self.codes.shape != (stages, m, n // self.dim):
            raise ValueError("codes shape must be (stages, m, n / dim)")
        _check_codes(self.codes, k)

    @property
    def stages(self) -> int:
        return int(self.codes.shape[0])


def _nearest_codes(sub: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Nearest-center index per row of ``sub`` (fp32), chunked."""
    _require_array(sub, "sub")
    _require_array(centers, "centers")
    if centers.ndim != 2 or not 1 <= centers.shape[0] <= MAX_CODEBOOK_K:
        raise ValueError(f"centers must have shape (K, dim) with K <= {MAX_CODEBOOK_K}")
    if sub.ndim != 2 or sub.shape[1] != centers.shape[1]:
        raise ValueError("sub must have shape (rows, dim) matching centers")
    if sub.dtype != np.float32 or centers.dtype != np.float32:
        raise ValueError("sub and centers must be float32")
    _check_finite(sub, "sub")
    _check_finite(centers, "centers")
    codes = np.empty(sub.shape[0], dtype=np.uint8)
    center_sq = (centers ** 2).sum(axis=1)
    for s in range(0, sub.shape[0], 16384):  # bounded distance block
        chunk = sub[s:s + 16384]
        dist = center_sq - 2.0 * chunk @ centers.T  # row term dropped
        codes[s:s + 16384] = np.argmin(dist, axis=1).astype(np.uint8)
    return codes


def train_additive_codebooks(
    w: np.ndarray,
    stages: int,
    dim: int = ADDITIVE_DIM,
    k: int = CODEBOOK_K,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
    init: str = "forgy",
) -> np.ndarray:
    """Greedy residual training: stage s fits the residual of stages < s.

    Encoder-side only; holds one dense fp32 residual copy. Returns fp16
    codebooks of shape (stages, K, dim). Stage seeds are ``seed + stage``.
    ``init`` is forwarded to every stage's :func:`train_codebook`
    (Feature 019); the default reproduces historical training.
    """
    stages = _require_int(stages, "stages")
    dim = _require_int(dim, "dim")
    if stages < 1:
        raise ValueError("stages must be >= 1")
    if dim < 1:
        raise ValueError("dim must be >= 1")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    residual = w.astype(np.float32, copy=True)
    codebooks = []
    for stage in range(stages):
        codebook16 = train_codebook(residual, k=k, dim=dim,
                                    sample_size=sample_size,
                                    iterations=iterations, seed=seed + stage,
                                    init=_check_init(init))
        codebooks.append(codebook16)
        if stage + 1 < stages:
            rep = encode_codebook(residual, codebook16, dim=dim)
            centers = codebook16.astype(np.float32)
            for g in range(n // dim):
                residual[:, g * dim:(g + 1) * dim] -= centers[rep.codes[:, g]]
    return np.stack(codebooks)


def encode_additive(
    w: np.ndarray,
    codebooks16: np.ndarray,
    dim: int = ADDITIVE_DIM,
    refinement_passes: int = ADDITIVE_REFINEMENT_PASSES,
) -> AdditiveRepresentation:
    """Greedy stage encoding + deterministic coordinate refinement.

    Each refinement pass re-chooses every stage's code as the nearest
    center to the residual left by the other stages, which never increases
    per-subvector squared error. Encoder-side only; chunked over subvectors.
    """
    refinement_passes = _require_int(refinement_passes, "refinement_passes")
    dim = _require_int(dim, "dim")
    if refinement_passes < 0:
        raise ValueError("refinement_passes must be >= 0")
    if dim < 1:
        raise ValueError("dim must be >= 1")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    _require_array(codebooks16, "codebooks")
    if codebooks16.ndim != 3 or codebooks16.shape[0] < 1 or codebooks16.shape[2] != dim:
        raise ValueError("codebooks must have shape (stages, K, dim)")
    _check_fp16(codebooks16, "codebooks")
    _check_codebook(codebooks16[0], dim)
    stages = int(codebooks16.shape[0])
    centers = [codebooks16[s].astype(np.float32) for s in range(stages)]
    sub = w.reshape(m, n // dim, dim).reshape(-1, dim)
    codes = np.empty((stages, sub.shape[0]), dtype=np.uint8)
    for start in range(0, sub.shape[0], 262144):
        chunk = sub[start:start + 262144]
        approx = np.zeros_like(chunk)
        chunk_codes = np.empty((stages, chunk.shape[0]), dtype=np.uint8)
        for s in range(stages):
            chunk_codes[s] = _nearest_codes(chunk - approx, centers[s])
            approx += centers[s][chunk_codes[s]]
        # With one stage refinement re-picks the same nearest center
        # (exact identity); skipping it is bit-identical (028).
        for _ in range(refinement_passes if stages > 1 else 0):
            for s in range(stages):
                approx -= centers[s][chunk_codes[s]]
                chunk_codes[s] = _nearest_codes(chunk - approx, centers[s])
                approx += centers[s][chunk_codes[s]]
        codes[:, start:start + chunk.shape[0]] = chunk_codes
    return AdditiveRepresentation(
        codes.reshape(stages, m, n // dim), codebooks16, (m, n), dim)
def train_additive_codebooks_weighted(
    w: np.ndarray,
    moments: np.ndarray,
    stages: int,
    dim: int = ADDITIVE_DIM,
    k: int = CODEBOOK_K,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
    init: str = "forgy",
) -> np.ndarray:
    """Greedy residual additive training, moment-weighted (009 follow-up).

    Each stage is :func:`train_codebook_weighted` on the residual of
    the previous stages (encoded with the same weighted criterion).
    Same rate/representation as :func:`train_additive_codebooks`.
    """
    stages = _require_int(stages, "stages")
    dim = _require_int(dim, "dim")
    if stages < 1:
        raise ValueError("stages must be >= 1")
    if dim < 1:
        raise ValueError("dim must be >= 1")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    _check_moments(moments, n)
    residual = w.astype(np.float32, copy=True)
    codebooks = []
    for stage in range(stages):
        codebook16 = train_codebook_weighted(
            residual, moments, k=k, dim=dim, sample_size=sample_size,
            iterations=iterations, seed=seed + stage,
            init=_check_init(init))
        codebooks.append(codebook16)
        if stage + 1 < stages:
            rep = encode_codebook_weighted(
                residual, codebook16, moments, dim=dim)
            centers = codebook16.astype(np.float32)
            for g in range(n // dim):
                residual[:, g * dim:(g + 1) * dim] -= centers[rep.codes[:, g]]
    return np.stack(codebooks)


def encode_additive_weighted(
    w: np.ndarray,
    codebooks16: np.ndarray,
    moments: np.ndarray,
    dim: int = ADDITIVE_DIM,
    refinement_passes: int = ADDITIVE_REFINEMENT_PASSES,
) -> AdditiveRepresentation:
    """Additive encode + coordinate refinement, moment-weighted (009).

    Identical structure to :func:`encode_additive`; every nearest-
    center choice minimises moment-weighted distortion instead of
    plain squared error. Refinement never increases weighted
    distortion. Encoder-side only, chunked over subvectors.
    """
    refinement_passes = _require_int(refinement_passes, "refinement_passes")
    dim = _require_int(dim, "dim")
    if refinement_passes < 0:
        raise ValueError("refinement_passes must be >= 0")
    if dim < 1:
        raise ValueError("dim must be >= 1")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    _require_array(codebooks16, "codebooks")
    if codebooks16.ndim != 3 or codebooks16.shape[0] < 1 or codebooks16.shape[2] != dim:
        raise ValueError("codebooks must have shape (stages, K, dim)")
    _check_fp16(codebooks16, "codebooks")
    _check_codebook(codebooks16[0], dim)
    col_weights = _check_moments(moments, n).reshape(n // dim, dim)
    stages = int(codebooks16.shape[0])
    centers = [codebooks16[s].astype(np.float32) for s in range(stages)]
    codes = np.empty((stages, m, n // dim), dtype=np.uint8)
    # Feature 032: row blocks (no matrix-sized weight tile) sized
    # so the fast shortlist labeller engages on large encodes.
    block_rows = max(1, 1048576 // (n // dim))
    for r0 in range(0, m, block_rows):
        rows = slice(r0, min(r0 + block_rows, m))
        chunk = w[rows].reshape(-1, dim)
        chunk_a = np.broadcast_to(
            col_weights[None], (rows.stop - rows.start, n // dim, dim)
        ).reshape(-1, dim)
        approx = np.zeros_like(chunk)
        chunk_codes = np.empty((stages, chunk.shape[0]), dtype=np.uint8)
        for s in range(stages):
            chunk_codes[s] = _weighted_labels_fast(
                chunk - approx, chunk_a, centers[s]).astype(np.uint8)
            approx += centers[s][chunk_codes[s]]
        for _ in range(refinement_passes if stages > 1 else 0):
            for s in range(stages):
                approx -= centers[s][chunk_codes[s]]
                chunk_codes[s] = _weighted_labels_fast(
                    chunk - approx, chunk_a, centers[s]).astype(np.uint8)
                approx += centers[s][chunk_codes[s]]
        codes[:, rows] = chunk_codes.reshape(stages, -1, n // dim)
    return AdditiveRepresentation(codes, codebooks16, (m, n), dim)


MAX_BEAM_WIDTH = 1024


def encode_additive_beam(
    w: np.ndarray,
    codebooks16: np.ndarray,
    dim: int = ADDITIVE_DIM,
    beam_width: int = 8,
    refinement_passes: int = ADDITIVE_REFINEMENT_PASSES,
    moments: np.ndarray | None = None,
) -> AdditiveRepresentation:
    """Beam-search additive encoding over existing codebooks (011).

    Greedy encoding (:func:`encode_additive`) commits to the nearest
    center at each stage and coordinate refinement only swaps one
    code at a time, so a locally optimal prefix can block better
    combinations. Here each subvector keeps the ``beam_width`` best
    partial prefixes per stage: every state is expanded by all ``K``
    centers of the next stage, scored by partial squared error (or
    moment-weighted distortion with *moments*, Feature 009), and
    pruned to the best survivors, ordered by (error, parent, code).
    The best final state then gets the same coordinate refinement as
    the greedy encoder.

    The returned representation is distortion-guarded: beam pruning
    alone does not guarantee beating the greedy+refinement local
    optimum, so the candidate is only returned if its measured
    distortion (weight MSE, or weighted distortion with *moments*)
    is no worse than the greedy encoder's on the same codebooks;
    otherwise the greedy representation is returned. Rate is
    unchanged (same stages/K/dim, same codes/codebooks bytes) and
    kernels consume the result without change.

    Encoder-side only. Cost is
    ``O(stages * (m*n/dim) * beam_width * K * dim)`` expansion and
    scoring plus partition/selection of ``beam_width*K`` candidates
    per subvector and stage, on top of one full greedy encode for the
    guard and the refinement passes. The score buffer is bounded by
    an adaptive subvector chunk (~4M fp32 elements) regardless of
    ``beam_width``/``K`` within the validated caps.
    """
    beam_width = _require_int(beam_width, "beam_width")
    refinement_passes = _require_int(refinement_passes, "refinement_passes")
    dim = _require_int(dim, "dim")
    if not 1 <= beam_width <= MAX_BEAM_WIDTH:
        raise ValueError(
            f"beam_width must be in 1..{MAX_BEAM_WIDTH}, got {beam_width}")
    if refinement_passes < 0:
        raise ValueError("refinement_passes must be >= 0")
    if dim < 1:
        raise ValueError("dim must be >= 1")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    _require_array(codebooks16, "codebooks")
    if codebooks16.ndim != 3 or codebooks16.shape[0] < 1 or codebooks16.shape[2] != dim:
        raise ValueError("codebooks must have shape (stages, K, dim)")
    _check_fp16(codebooks16, "codebooks")
    k = _check_codebook(codebooks16[0], dim)
    stages = int(codebooks16.shape[0])
    centers = [codebooks16[s].astype(np.float32) for s in range(stages)]
    weights = None
    if moments is not None:
        col_weights = _check_moments(moments, n).reshape(n // dim, dim)
        weights = np.broadcast_to(
            col_weights[None], (m, n // dim, dim)).reshape(-1, dim)
    sub = w.reshape(-1, dim)
    codes = np.empty((stages, sub.shape[0]), dtype=np.uint8)
    # Bound the (chunk, beam, K) score buffer to ~4M fp32 elements
    # (16 MiB) whatever beam/K the caller validated.
    chunk_size = max(1, min(262144, (1 << 22) // (beam_width * k)))
    for start in range(0, sub.shape[0], chunk_size):
        chunk = sub[start:start + chunk_size]
        chunk_a = None if weights is None else weights[start:start + chunk_size]
        rows = np.arange(chunk.shape[0])[:, None]
        approx = np.zeros((chunk.shape[0], 1, dim), dtype=np.float32)
        prefix = np.empty((chunk.shape[0], 1, 0), dtype=np.uint8)
        for s in range(stages):
            # Partial distortion of every (state, center) pair via the
            # same expansion as _nearest_codes/_weighted_labels:
            # sum a (r - c)^2 = sum a r^2 - 2 (a r) C^T + a (C^2)^T,
            # with r the per-state residual. No (beam, K, dim) tensor.
            residual = chunk[:, None, :] - approx
            if chunk_a is None:
                score = ((residual ** 2).sum(axis=-1)[:, :, None]
                         - 2.0 * residual @ centers[s].T
                         + (centers[s] ** 2).sum(axis=1))
            else:
                weighted = chunk_a[:, None, :] * residual
                score = ((weighted * residual).sum(axis=-1)[:, :, None]
                         - 2.0 * weighted @ centers[s].T
                         + (chunk_a @ (centers[s] ** 2).T)[:, None, :])
            score = score.reshape(chunk.shape[0], -1)
            take = min(beam_width, score.shape[1])
            # Partition to the survivors (a full stable sort of
            # beam*K candidates per subvector dominated encode time),
            # then order survivors by (score, parent, code): sorting
            # indices first makes the stable score sort break ties by
            # (parent, code). Equal-score candidates at the partition
            # boundary may swap survivors; distortion is identical
            # either way and the result is deterministic per platform.
            idx = np.argpartition(score, take - 1, axis=1)[:, :take]
            idx = np.sort(idx, axis=1)
            order = np.argsort(
                np.take_along_axis(score, idx, axis=1),
                axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, axis=1)
            parent, code = idx // k, (idx % k).astype(np.uint8)
            approx = approx[rows, parent] + centers[s][code]
            prefix = np.concatenate(
                [prefix[rows, parent], code[:, :, None]], axis=2)
        chunk_codes = np.ascontiguousarray(prefix[:, 0, :].T)
        approx = approx[:, 0, :].copy()
        for _ in range(refinement_passes):
            for s in range(stages):
                approx -= centers[s][chunk_codes[s]]
                if chunk_a is None:
                    chunk_codes[s] = _nearest_codes(chunk - approx, centers[s])
                else:
                    chunk_codes[s] = _weighted_labels(
                        chunk - approx, chunk_a, centers[s]).astype(np.uint8)
                approx += centers[s][chunk_codes[s]]
        codes[:, start:start + chunk.shape[0]] = chunk_codes
    candidate = AdditiveRepresentation(
        codes.reshape(stages, m, n // dim), codebooks16, (m, n), dim)
    if moments is None:
        baseline = encode_additive(
            w, codebooks16, dim=dim, refinement_passes=refinement_passes)
        if _additive_mse(w, candidate) <= _additive_mse(w, baseline):
            return candidate
        return baseline
    baseline = encode_additive_weighted(
        w, codebooks16, moments, dim=dim,
        refinement_passes=refinement_passes)
    if (_additive_weighted_distortion(w, candidate, moments)
            <= _additive_weighted_distortion(w, baseline, moments)):
        return candidate
    return baseline


def _additive_mse(w: np.ndarray, rep: AdditiveRepresentation) -> float:
    """Weight MSE of *rep* vs *w*, chunked over rows (encoder-side)."""
    total = 0.0
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    for start in range(0, rep.shape[0], 512):
        rows = slice(start, start + 512)
        approx = np.zeros(
            (len(range(*rows.indices(rep.shape[0]))), rep.shape[1] // rep.dim,
             rep.dim), dtype=np.float32)
        for s in range(rep.stages):
            approx += centers[s][rep.codes[s, rows]]
        diff = approx.reshape(-1, rep.shape[1]) - w[rows]
        total += float((diff.astype(np.float64) ** 2).sum())
    return total / float(rep.shape[0] * rep.shape[1])


def _additive_weighted_distortion(w: np.ndarray, rep: AdditiveRepresentation,
                                  moments: np.ndarray) -> float:
    """Mean moment-weighted squared error (009 objective), chunked."""
    col = _check_moments(moments, rep.shape[1]).astype(np.float64)
    total = 0.0
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    for start in range(0, rep.shape[0], 512):
        rows = slice(start, start + 512)
        approx = np.zeros(
            (len(range(*rows.indices(rep.shape[0]))), rep.shape[1] // rep.dim,
             rep.dim), dtype=np.float32)
        for s in range(rep.stages):
            approx += centers[s][rep.codes[s, rows]]
        diff = approx.reshape(-1, rep.shape[1]).astype(np.float64) - w[rows]
        total += float((col * diff ** 2).sum())
    return total / float(rep.shape[0] * rep.shape[1])


def refine_additive_joint(
    w: np.ndarray,
    rep: AdditiveRepresentation,
    passes: int = 3,
    moments: np.ndarray | None = None,
) -> AdditiveRepresentation:
    """Jointly refine codebooks *and* codes by block coordinate descent.

    Greedy training (Feature 003) fits each stage to the residual of
    the previous stages and then freezes the codebooks; only codes are
    refined at encode time. Here every pass re-fits each stage's
    centers as the mean of ``subvector - other stages' contribution``
    over its assigned subvectors (empty clusters keep their center),
    then reassigns that stage's codes to the nearest new center. Each
    half-step is optimal for the other block, so weight MSE never
    increases in fp32; the fp16-rounded result is re-encoded and only
    returned if its measured MSE is no worse than the input
    representation's, so the guarantee holds for the returned object
    too. Deterministic (no RNG). Encoder-side only: holds dense fp32
    subvector/target copies of ``w``; cost is
    ``O(passes * stages * (m*n/dim) * K * dim)`` nearest-center work,
    the same shape as one ``encode_additive`` per pass. Rate is
    unchanged: same stages/K/dim, same codes/codebooks byte counts.

    With *moments* (Feature 009 diagonal activation moments) every
    half-step minimises moment-weighted distortion instead: centers
    are weighted means and reassignment uses the weighted criterion;
    the fp16 guard then compares weighted distortion. ``moments=None``
    is the original plain-MSE path, bit-identical to before.
    """
    passes = _require_int(passes, "passes")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    dim, stages = rep.dim, rep.stages
    weights = None
    if moments is not None:
        col_weights = _check_moments(moments, n).reshape(n // dim, dim)
        weights = np.broadcast_to(
            col_weights[None], (m, n // dim, dim)).reshape(-1, dim)
    sub = np.ascontiguousarray(w.reshape(-1, dim), dtype=np.float32)
    codes = np.ascontiguousarray(rep.codes.reshape(stages, -1))
    centers = [rep.codebooks[s].astype(np.float32) for s in range(stages)]
    approx = np.zeros_like(sub)
    for s in range(stages):
        approx += centers[s][codes[s]]
    for _ in range(passes):
        for s in range(stages):
            # What stage s alone must explain given the other stages.
            target = sub - (approx - centers[s][codes[s]])
            new = centers[s].copy()
            sums = np.zeros_like(new)
            if weights is None:
                counts = np.zeros(len(new), dtype=np.int64)
                np.add.at(sums, codes[s], target)
                np.add.at(counts, codes[s], 1)
                nonempty = counts > 0
                new[nonempty] = sums[nonempty] / counts[nonempty, None]
            else:
                denom = np.zeros_like(new)
                np.add.at(sums, codes[s], weights * target)
                np.add.at(denom, codes[s], weights)
                # Zero total weight on a coordinate keeps its center.
                new = np.where(
                    denom > 0, sums / np.maximum(denom, 1e-30), new)
            centers[s] = new
            if weights is None:
                codes[s] = _nearest_codes(target, new)
            else:
                codes[s] = _weighted_labels(
                    target, weights, new).astype(np.uint8)
            approx = sub - target + new[codes[s]]
    codebooks16 = np.stack(centers).astype(np.float16)
    if moments is None:
        candidate = encode_additive(w, codebooks16, dim=dim)
        # fp16 rounding of the jointly fitted centers can in principle
        # give back the gain; never return a worse representation.
        if _additive_mse(w, candidate) <= _additive_mse(w, rep):
            return candidate
        return rep
    candidate = encode_additive_weighted(w, codebooks16, moments, dim=dim)
    if (_additive_weighted_distortion(w, candidate, moments)
            <= _additive_weighted_distortion(w, rep, moments)):
        return candidate
    return rep


def train_additive_joint(
    w: np.ndarray,
    stages: int,
    dim: int = ADDITIVE_DIM,
    k: int = CODEBOOK_K,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
    joint_passes: int = 3,
) -> AdditiveRepresentation:
    """Greedy residual training + encode + joint refinement (Feature 008).

    Same rate and representation as ``train_additive_codebooks`` +
    ``encode_additive``; the extra encoder-side cost is
    ``joint_passes`` block-coordinate-descent passes (see
    :func:`refine_additive_joint`). Weight MSE is guaranteed no worse
    than the greedy representation it starts from.
    """
    codebooks16 = train_additive_codebooks(
        w, stages=stages, dim=dim, k=k, sample_size=sample_size,
        iterations=iterations, seed=seed)
    rep = encode_additive(w, codebooks16, dim=dim)
    return refine_additive_joint(w, rep, passes=joint_passes)


def _refit_additive_centers(w: np.ndarray, rep: AdditiveRepresentation,
                            moments: np.ndarray | None) -> np.ndarray:
    """Refit every stage's centers for *rep*'s codes; return fp16 books.

    Sequential by stage: stage ``s`` centers become the mean (moment-
    weighted mean with *moments*, Feature 009 criterion) of
    ``subvector - other stages' contribution`` over assigned
    subvectors, with already-refit stages contributing their new
    centers. Empty clusters -- and, weighted, coordinates whose total
    weight is zero -- keep their center. Codes are not reassigned
    here; in Feature 012 the beam reassigns all stages at once.
    Encoder-side only: dense fp32 subvector/approximation copies.
    """
    m, n = rep.shape
    dim, stages = rep.dim, rep.stages
    weights = None
    if moments is not None:
        col_weights = _check_moments(moments, n).reshape(n // dim, dim)
        weights = np.broadcast_to(
            col_weights[None], (m, n // dim, dim)).reshape(-1, dim)
    sub = np.ascontiguousarray(w.reshape(-1, dim), dtype=np.float32)
    codes = np.ascontiguousarray(rep.codes.reshape(stages, -1))
    centers = [rep.codebooks[s].astype(np.float32) for s in range(stages)]
    approx = np.zeros_like(sub)
    for s in range(stages):
        approx += centers[s][codes[s]]
    for s in range(stages):
        # What stage s alone must explain given the other stages.
        target = sub - (approx - centers[s][codes[s]])
        new = centers[s].copy()
        sums = np.zeros_like(new)
        if weights is None:
            counts = np.zeros(len(new), dtype=np.int64)
            np.add.at(sums, codes[s], target)
            np.add.at(counts, codes[s], 1)
            nonempty = counts > 0
            new[nonempty] = sums[nonempty] / counts[nonempty, None]
        else:
            denom = np.zeros_like(new)
            np.add.at(sums, codes[s], weights * target)
            np.add.at(denom, codes[s], weights)
            # Zero total weight on a coordinate keeps its center.
            new = np.where(
                denom > 0, sums / np.maximum(denom, 1e-30), new)
        approx = approx - centers[s][codes[s]] + new[codes[s]]
        centers[s] = new
    return np.stack(centers).astype(np.float16)


def refine_additive_beam_joint(
    w: np.ndarray,
    rep: AdditiveRepresentation,
    passes: int = 2,
    beam_width: int = 8,
    refinement_passes: int = ADDITIVE_REFINEMENT_PASSES,
    moments: np.ndarray | None = None,
) -> AdditiveRepresentation:
    """Beam-aware joint training: alternate beam encode + center refit.

    Feature 008 refits centers but reassigns codes one stage at a
    time and re-encodes greedily, so starting from a beam-encoded
    representation its candidate can lose the beam gain and the guard
    returns the input unchanged. Feature 011 searches codes over
    frozen codebooks trained for greedy assignments. Here the loop
    closes: beam chooses codes, centers are refit for *those* codes
    (:func:`_refit_additive_centers`), beam re-encodes over the new
    centers, and so on.

    Guarded (Feature 012 FR-002): the starting point is the better of
    *rep* and the pure beam encode over its codebooks, and a pass is
    only accepted if its measured distortion (weight MSE, or moment-
    weighted distortion with *moments*) is strictly lower than the
    incumbent's; otherwise the alternation stops, since the next pass
    would start from the same point and reproduce the candidate. The
    result is therefore never worse than the input or than beam alone
    on the input codebooks. Rate is unchanged (same stages/K/dim,
    same codes/codebooks bytes) and kernels consume it without change.

    Encoder-side only. Cost is up to ``passes + 1`` full beam encodes
    (each already including the greedy encode of Feature 011's guard)
    plus one ``O(stages * m * n)`` dense-fp32 center refit per pass.
    Deterministic (no RNG).
    """
    passes = _require_int(passes, "passes")
    beam_width = _require_int(beam_width, "beam_width")
    refinement_passes = _require_int(refinement_passes, "refinement_passes")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if not 1 <= beam_width <= MAX_BEAM_WIDTH:
        raise ValueError(
            f"beam_width must be in 1..{MAX_BEAM_WIDTH}, got {beam_width}")
    if refinement_passes < 0:
        raise ValueError("refinement_passes must be >= 0")
    m, n = _check_weight_matrix(w)
    if not isinstance(rep, AdditiveRepresentation):
        raise TypeError("rep must be an AdditiveRepresentation")
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    if moments is not None:
        _check_moments(moments, n)

    def distortion(candidate: AdditiveRepresentation) -> float:
        if moments is None:
            return _additive_mse(w, candidate)
        return _additive_weighted_distortion(w, candidate, moments)

    def beam(codebooks16: np.ndarray) -> AdditiveRepresentation:
        return encode_additive_beam(
            w, codebooks16, dim=rep.dim, beam_width=beam_width,
            refinement_passes=refinement_passes, moments=moments)

    best = rep
    best_distortion = distortion(rep)
    beam_rep = beam(rep.codebooks)
    beam_distortion = distortion(beam_rep)
    if beam_distortion < best_distortion:
        best, best_distortion = beam_rep, beam_distortion
    for _ in range(passes):
        candidate = beam(_refit_additive_centers(w, best, moments))
        candidate_distortion = distortion(candidate)
        if candidate_distortion >= best_distortion:
            break
        best, best_distortion = candidate, candidate_distortion
    return best


def train_additive_beam_joint(
    w: np.ndarray,
    stages: int,
    dim: int = ADDITIVE_DIM,
    k: int = CODEBOOK_K,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
    joint_passes: int = 2,
    beam_width: int = 8,
    moments: np.ndarray | None = None,
) -> AdditiveRepresentation:
    """Greedy training + beam encode + beam-joint refinement (012).

    Same rate and representation as ``train_additive_codebooks`` +
    ``encode_additive``; the extra encoder-side cost is the beam
    encodes of :func:`refine_additive_beam_joint`. With *moments*
    (Feature 009) training, beam and refits all use the moment-
    weighted criterion; ``moments=None`` is the plain-MSE path. The
    result is distortion-guarded against the beam encode over the
    greedily trained codebooks.
    """
    if moments is None:
        codebooks16 = train_additive_codebooks(
            w, stages=stages, dim=dim, k=k, sample_size=sample_size,
            iterations=iterations, seed=seed)
    else:
        codebooks16 = train_additive_codebooks_weighted(
            w, moments, stages=stages, dim=dim, k=k,
            sample_size=sample_size, iterations=iterations, seed=seed)
    rep = encode_additive_beam(
        w, codebooks16, dim=dim, beam_width=beam_width, moments=moments)
    return refine_additive_beam_joint(
        w, rep, passes=joint_passes, beam_width=beam_width,
        moments=moments)


def refine_additive_pairs(
    w: np.ndarray,
    rep: AdditiveRepresentation,
    passes: int = 1,
    shortlist: int = 16,
    moments: np.ndarray | None = None,
    adaptive: bool = False,
) -> AdditiveRepresentation:
    """Pairwise (2-opt) code refinement over fixed centers (Feature 013).

    Coordinate refinement (003) swaps one stage's code at a time, the
    beam (011) searches prefixes and beam-joint (012) refits centers;
    none re-optimises two stages jointly given the others. Here each
    pass visits every stage pair ``(s, t)`` and, per subvector, picks
    the exact best pair inside the product of two shortlists: the
    ``shortlist`` centers of each stage with the lowest individual
    distortion against ``subvector - other stages' contribution``,
    plus the incumbent code (always a candidate, so no step can make
    a subvector worse in exact arithmetic). ``shortlist >= K`` is the
    exact pair optimum. Centers are never touched.

    Guarded per pass (FR-002): a pass is only accepted if its
    measured distortion (weight MSE, or moment-weighted distortion
    with *moments*, Feature 009) is no worse than the incumbent's;
    otherwise refinement stops and returns the incumbent. The result
    is therefore never worse than the input and extra passes never
    hurt. Rate is unchanged (same stages/K/dim, same codes/codebooks
    bytes) and kernels consume it without change. A single-stage
    representation has no pair and is returned unchanged.

    With ``adaptive=True`` (Feature 018) *shortlist* is a mean
    candidate budget instead of a fixed width, mirroring Feature
    017's triple tiers: per pair visit the quartile of subvectors
    with the largest current residual distortion gets a wider
    shortlist and the rest a narrower one, sized so the mean
    candidate count per subvector never exceeds the fixed
    ``(shortlist + 1) ** 2`` (incumbent included). The guard, rate
    and determinism are unchanged; whether the reallocation buys
    distortion at equal budget is a measured question
    (benchmarks/feature018.py), not assumed.

    Encoder-side only. Cost per pass and pair is
    ``O((m*n/dim) * (K*dim + shortlist**2))`` plus dense fp32
    subvector/approximation copies of ``w`` (the 008/012 encoder
    discipline); score buffers are bounded by an adaptive subvector
    chunk (~4M fp32 elements). Deterministic (no RNG); ties go to the
    first candidate in (sorted shortlist, incumbent last) order.
    """
    passes = _require_int(passes, "passes")
    shortlist = _require_int(shortlist, "shortlist")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if not 1 <= shortlist <= MAX_CODEBOOK_K:
        raise ValueError(
            f"shortlist must be in 1..{MAX_CODEBOOK_K}, got {shortlist}")
    m, n = _check_weight_matrix(w)
    if not isinstance(rep, AdditiveRepresentation):
        raise TypeError("rep must be an AdditiveRepresentation")
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    if moments is not None:
        _check_moments(moments, n)
    if not isinstance(adaptive, bool):
        raise TypeError("adaptive must be a bool")
    if rep.stages < 2:
        return rep

    def distortion(candidate: AdditiveRepresentation) -> float:
        if moments is None:
            return _additive_mse(w, candidate)
        return _additive_weighted_distortion(w, candidate, moments)

    dim, stages = rep.dim, rep.stages
    k = int(rep.codebooks.shape[1])
    take = min(shortlist, k)
    weights = None
    if moments is not None:
        col_weights = _check_moments(moments, n).reshape(n // dim, dim)
        weights = np.broadcast_to(
            col_weights[None], (m, n // dim, dim)).reshape(-1, dim)
    sub = np.ascontiguousarray(w.reshape(-1, dim), dtype=np.float32)
    centers = [rep.codebooks[s].astype(np.float32) for s in range(stages)]
    if adaptive:
        # Feature 018 tiers: top residual quartile wide, rest narrow,
        # mean candidates <= fixed (take + 1) ** 2. take=16 -> 24/12
        # (mean 283 <= 289); take=12 -> 18/9 (mean 165 <= 169);
        # take=1 degenerates to fixed.
        take_lo = max(1, take - max(2, take // 4))
        take_hi = take
        while (0.25 * (take_hi + 2) ** 2
               + 0.75 * (take_lo + 1) ** 2) <= (take + 1) ** 2:
            take_hi += 1
        take_hi = min(take_hi, k)
        take_lo = min(take_lo, k)
    else:
        take_hi = take_lo = take
    # Bound the (chunk, K) and (chunk, take_hi+1, take_hi+1) score
    # buffers to ~4M fp32 elements (16 MiB) whatever shortlist/K.
    chunk_size = max(1, min(8192, (1 << 22) // max(k, (take_hi + 1) ** 2)))

    def shortlist_idx(target: np.ndarray, a: np.ndarray | None,
                      cent: np.ndarray, current: np.ndarray,
                      width: int) -> np.ndarray:
        """Lowest-distortion centers per row, incumbent appended last."""
        if a is None:
            dist = ((target ** 2).sum(axis=1)[:, None]
                    - 2.0 * target @ cent.T + (cent ** 2).sum(axis=1))
        else:
            dist = ((a * target ** 2).sum(axis=1)[:, None]
                    - 2.0 * (a * target) @ cent.T
                    + a @ (cent ** 2).T)
        idx = np.argpartition(dist, width - 1, axis=1)[:, :width]
        idx = np.sort(idx, axis=1)
        return np.concatenate([idx, current[:, None]], axis=1)

    best = rep
    best_distortion = distortion(rep)
    for _ in range(passes):
        codes = np.ascontiguousarray(best.codes.reshape(stages, -1)).copy()
        approx = np.zeros_like(sub)
        for s in range(stages):
            approx += centers[s][codes[s]]
        for s in range(stages):
            for t in range(s + 1, stages):
                if adaptive and take_hi > take_lo:
                    resid_all = sub - approx
                    if weights is None:
                        row_dist = (resid_all ** 2).sum(axis=1)
                    else:
                        row_dist = (weights * resid_all ** 2).sum(axis=1)
                    n_hi = -(-sub.shape[0] // 4)
                    order = np.argpartition(
                        row_dist, sub.shape[0] - n_hi)
                    tiers = ((np.sort(order[-n_hi:]), take_hi),
                             (np.sort(order[:-n_hi]), take_lo))
                else:
                    tiers = ((np.arange(sub.shape[0]), take),)
                for tier_rows, width_take in tiers:
                 for start in range(0, len(tier_rows), chunk_size):
                    rows = tier_rows[start:start + chunk_size]
                    target = (sub[rows] - (approx[rows]
                                            - centers[s][codes[s, rows]]
                                            - centers[t][codes[t, rows]]))
                    a = None if weights is None else weights[rows]
                    idx_s = shortlist_idx(target, a, centers[s],
                                          codes[s, rows].astype(np.int64),
                                          width_take)
                    idx_t = shortlist_idx(target, a, centers[t],
                                          codes[t, rows].astype(np.int64),
                                          width_take)
                    cand_s = centers[s][idx_s]      # (chunk, take+1, dim)
                    cand_t = centers[t][idx_t]
                    resid = target[:, None, :] - cand_s
                    if a is None:
                        score = ((resid ** 2).sum(axis=-1)[:, :, None]
                                 - 2.0 * resid @ cand_t.transpose(0, 2, 1)
                                 + (cand_t ** 2).sum(axis=-1)[:, None, :])
                    else:
                        weighted = a[:, None, :] * resid
                        score = ((weighted * resid).sum(axis=-1)[:, :, None]
                                 - 2.0 * weighted @ cand_t.transpose(0, 2, 1)
                                 + np.einsum("rd,rjd->rj", a,
                                             cand_t ** 2)[:, None, :])
                    flat = np.argmin(
                        score.reshape(score.shape[0], -1), axis=1)
                    pick_s, pick_t = flat // score.shape[2], flat % score.shape[2]
                    chunk_rows = np.arange(target.shape[0])
                    codes[s, rows] = idx_s[chunk_rows, pick_s].astype(np.uint8)
                    codes[t, rows] = idx_t[chunk_rows, pick_t].astype(np.uint8)
                    approx[rows] = (sub[rows] - target
                                    + centers[s][codes[s, rows]]
                                    + centers[t][codes[t, rows]])
        candidate = AdditiveRepresentation(
            codes.reshape(stages, m, n // dim), best.codebooks, (m, n), dim)
        candidate_distortion = distortion(candidate)
        if candidate_distortion > best_distortion:
            break
        if candidate_distortion == best_distortion:
            # Saturated (or fp32 score rounding): another pass from
            # the same codes would reproduce this candidate.
            best = candidate
            break
        best, best_distortion = candidate, candidate_distortion
    return best



def refine_additive_triples(
    w: np.ndarray,
    rep: AdditiveRepresentation,
    passes: int = 1,
    shortlist: int = 8,
    moments: np.ndarray | None = None,
    adaptive: bool = False,
) -> AdditiveRepresentation:
    """Triple (3-opt) code refinement over fixed centers (Feature 015).

    Pair refinement (013) re-optimises two stages at a time and
    saturates: a second pair pass measured ~-0.01% MSE on synthetic
    512x512/4 stages. Here each pass visits every stage triple
    ``(s, t, u)`` and, per subvector, picks the exact best triple
    inside the product of three shortlists: the ``shortlist`` centers
    of each stage with the lowest individual distortion against
    ``subvector - other stages' contribution``, plus the incumbent
    code (always a candidate, so no step can make a subvector worse
    in exact arithmetic). ``shortlist >= K`` is the exact triple
    optimum. Centers are never touched.

    Guarded per pass (FR-002): a pass is only accepted if its
    measured distortion (weight MSE, or moment-weighted distortion
    with *moments*, Feature 009) is no worse than the incumbent's;
    otherwise refinement stops and returns the incumbent. The result
    is therefore never worse than the input and extra passes never
    hurt. Rate is unchanged and kernels consume it without change.
    A representation with fewer than three stages has no triple and
    is returned unchanged.

    With ``adaptive=True`` (Feature 017) *shortlist* is a mean
    candidate budget instead of a fixed width: per triple visit the
    quartile of subvectors with the largest current residual
    distortion gets a wider shortlist and the rest a narrower one,
    sized so the mean candidate count per subvector never exceeds
    the fixed ``(shortlist + 1) ** 3`` (incumbent included). The
    guard, rate and determinism are unchanged; whether the
    reallocation buys distortion at equal budget is a measured
    question (benchmarks/feature017.py), not assumed.

    Encoder-side only. Cost per pass and triple is
    ``O((m*n/dim) * (K*dim + shortlist**3))`` plus dense fp32
    subvector/approximation copies of ``w`` (the 008/012/013 encoder
    discipline); the default ``shortlist=8`` keeps the cubic term at
    729 candidates per subvector. Score buffers are bounded by an
    adaptive subvector chunk (~4M fp32 elements). Deterministic (no
    RNG); ties go to the first candidate in (sorted shortlist,
    incumbent last) order per stage.
    """
    passes = _require_int(passes, "passes")
    shortlist = _require_int(shortlist, "shortlist")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if not 1 <= shortlist <= MAX_CODEBOOK_K:
        raise ValueError(
            f"shortlist must be in 1..{MAX_CODEBOOK_K}, got {shortlist}")
    m, n = _check_weight_matrix(w)
    if not isinstance(rep, AdditiveRepresentation):
        raise TypeError("rep must be an AdditiveRepresentation")
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    if moments is not None:
        _check_moments(moments, n)
    if not isinstance(adaptive, bool):
        raise TypeError("adaptive must be a bool")
    if rep.stages < 3:
        return rep

    def distortion(candidate: AdditiveRepresentation) -> float:
        if moments is None:
            return _additive_mse(w, candidate)
        return _additive_weighted_distortion(w, candidate, moments)

    dim, stages = rep.dim, rep.stages
    k = int(rep.codebooks.shape[1])
    take = min(shortlist, k)
    weights = None
    if moments is not None:
        col_weights = _check_moments(moments, n).reshape(n // dim, dim)
        weights = np.broadcast_to(
            col_weights[None], (m, n // dim, dim)).reshape(-1, dim)
    sub = np.ascontiguousarray(w.reshape(-1, dim), dtype=np.float32)
    centers = [rep.codebooks[s].astype(np.float32) for s in range(stages)]
    # Bound the (chunk, K) and (chunk, take+1, take+1, take+1) score
    # buffers to ~4M fp32 elements (16 MiB) whatever shortlist/K
    # validated.
    if adaptive:
        # Feature 017 tiers: top residual quartile wide, rest narrow,
        # mean candidates <= fixed (take + 1) ** 3. take=8 -> 11/6
        # (mean 689 <= 729); take=1 degenerates to fixed.
        take_lo = max(1, take - 2)
        take_hi = take
        while (0.25 * (take_hi + 2) ** 3
               + 0.75 * (take_lo + 1) ** 3) <= (take + 1) ** 3:
            take_hi += 1
        take_hi = min(take_hi, k)
        take_lo = min(take_lo, k)
    else:
        take_hi = take_lo = take
    chunk_size = max(1, min(8192, (1 << 22) // max(k, (take_hi + 1) ** 3)))

    def shortlist_idx(target: np.ndarray, a: np.ndarray | None,
                      cent: np.ndarray, current: np.ndarray,
                      width: int) -> np.ndarray:
        """Lowest-distortion centers per row, incumbent appended last."""
        if a is None:
            dist = ((target ** 2).sum(axis=1)[:, None]
                    - 2.0 * target @ cent.T + (cent ** 2).sum(axis=1))
        else:
            dist = ((a * target ** 2).sum(axis=1)[:, None]
                    - 2.0 * (a * target) @ cent.T
                    + a @ (cent ** 2).T)
        idx = np.argpartition(dist, width - 1, axis=1)[:, :width]
        idx = np.sort(idx, axis=1)
        return np.concatenate([idx, current[:, None]], axis=1)

    best = rep
    best_distortion = distortion(rep)
    for _ in range(passes):
        codes = np.ascontiguousarray(best.codes.reshape(stages, -1)).copy()
        approx = np.zeros_like(sub)
        for s in range(stages):
            approx += centers[s][codes[s]]
        for s in range(stages):
            for t in range(s + 1, stages):
                for u in range(t + 1, stages):
                    if adaptive and take_hi > take_lo:
                        resid_all = sub - approx
                        if weights is None:
                            row_dist = (resid_all ** 2).sum(axis=1)
                        else:
                            row_dist = (weights
                                        * resid_all ** 2).sum(axis=1)
                        n_hi = -(-sub.shape[0] // 4)
                        order = np.argpartition(
                            row_dist, sub.shape[0] - n_hi)
                        tiers = ((np.sort(order[-n_hi:]), take_hi),
                                 (np.sort(order[:-n_hi]), take_lo))
                    else:
                        tiers = ((np.arange(sub.shape[0]), take),)
                    for tier_rows, width_take in tiers:
                     for start in range(0, len(tier_rows), chunk_size):
                        rows = tier_rows[start:start + chunk_size]
                        target = (sub[rows] - (approx[rows]
                                                - centers[s][codes[s, rows]]
                                                - centers[t][codes[t, rows]]
                                                - centers[u][codes[u, rows]]))
                        a = None if weights is None else weights[rows]
                        idx = [shortlist_idx(target, a, centers[stage],
                                             codes[stage, rows].astype(
                                                 np.int64), width_take)
                               for stage in (s, t, u)]
                        cand = [centers[stage][idx[i]]
                                for i, stage in enumerate((s, t, u))]
                        # Residual after the first two candidates,
                        # scored against the third without
                        # materialising summed candidates.
                        resid = (target[:, None, None, :]
                                 - cand[0][:, :, None, :]
                                 - cand[1][:, None, :, :])
                        if a is None:
                            score = ((resid ** 2).sum(axis=-1)[:, :, :, None]
                                     - 2.0 * np.einsum(
                                         "rabd,rjd->rabj", resid, cand[2])
                                     + (cand[2] ** 2).sum(axis=-1)
                                     [:, None, None, :])
                        else:
                            weighted = a[:, None, None, :] * resid
                            score = ((weighted * resid).sum(axis=-1)
                                     [:, :, :, None]
                                     - 2.0 * np.einsum(
                                         "rabd,rjd->rabj", weighted, cand[2])
                                     + np.einsum("rd,rjd->rj", a,
                                                 cand[2] ** 2)
                                     [:, None, None, :])
                        flat = np.argmin(
                            score.reshape(score.shape[0], -1), axis=1)
                        width = score.shape[2]
                        picks = (flat // (width * width),
                                 (flat // width) % width,
                                 flat % width)
                        chunk_rows = np.arange(target.shape[0])
                        for i, stage in enumerate((s, t, u)):
                            codes[stage, rows] = idx[i][
                                chunk_rows, picks[i]].astype(np.uint8)
                        approx[rows] = (sub[rows] - target
                                        + centers[s][codes[s, rows]]
                                        + centers[t][codes[t, rows]]
                                        + centers[u][codes[u, rows]])
        candidate = AdditiveRepresentation(
            codes.reshape(stages, m, n // dim), best.codebooks, (m, n), dim)
        candidate_distortion = distortion(candidate)
        if candidate_distortion > best_distortion:
            break
        if candidate_distortion == best_distortion:
            # Saturated (or fp32 score rounding): another pass from
            # the same codes would reproduce this candidate.
            best = candidate
            break
        best, best_distortion = candidate, candidate_distortion
    return best


def refine_additive_triple_joint(
    w: np.ndarray,
    rep: AdditiveRepresentation,
    passes: int = 1,
    shortlist: int = 8,
    moments: np.ndarray | None = None,
) -> AdditiveRepresentation:
    """Triple refinement alternated with center refits (Feature 017).

    Beam-joint (012) refits centers for beam codes and re-encodes
    with the beam; triple refinement (015) re-optimises codes over
    frozen centers. Neither refits centers for codes already refined
    by pair/triple steps, so those centers stay tuned to earlier
    assignments. Each pass here runs triple refinement on the
    incumbent, refits every stage's centers for the resulting codes
    (:func:`_refit_additive_centers`, moment-weighted with *moments*,
    Feature 009), then runs triple refinement again over the refit
    centers. The intermediate refit-only candidate (triple codes,
    refit centers) is also measured: on synthetic 512x512/4 stages
    it captured nearly all of the pass gain (-1.79% relative MSE
    over beam-joint+pair+triple, vs -1.85% for the full pass).

    Guarded per pass (FR-002): a pass is only accepted if its best
    measured candidate (weight MSE, or moment-weighted distortion
    with *moments*) is strictly lower than the incumbent's;
    otherwise refinement stops and returns the incumbent. The result
    is therefore never worse than the input and extra passes never
    hurt; the default ``passes=1`` reflects measured saturation of
    the second pass (-0.10% relative). Rate is unchanged (same
    stages/K/dim, same codes/codebooks bytes; center values change)
    and kernels consume it without change. A representation with
    fewer than three stages has no triple and is returned unchanged.

    Encoder-side only. Cost per pass is twice the triple refinement
    of Feature 015 plus one ``O(stages * m * n)`` dense-fp32 center
    refit (the 008/012/015 encoder discipline). Deterministic
    (no RNG).
    """
    passes = _require_int(passes, "passes")
    shortlist = _require_int(shortlist, "shortlist")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if not 1 <= shortlist <= MAX_CODEBOOK_K:
        raise ValueError(
            f"shortlist must be in 1..{MAX_CODEBOOK_K}, got {shortlist}")
    m, n = _check_weight_matrix(w)
    if not isinstance(rep, AdditiveRepresentation):
        raise TypeError("rep must be an AdditiveRepresentation")
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    if moments is not None:
        _check_moments(moments, n)
    if rep.stages < 3:
        return rep

    def distortion(candidate: AdditiveRepresentation) -> float:
        if moments is None:
            return _additive_mse(w, candidate)
        return _additive_weighted_distortion(w, candidate, moments)

    best = rep
    best_distortion = distortion(rep)
    for _ in range(passes):
        tripled = refine_additive_triples(
            w, best, passes=1, shortlist=shortlist, moments=moments)
        refit = AdditiveRepresentation(
            tripled.codes,
            _refit_additive_centers(w, tripled, moments),
            tripled.shape, tripled.dim)
        candidate = refine_additive_triples(
            w, refit, passes=1, shortlist=shortlist, moments=moments)
        # The refit-only candidate can beat the second triple step
        # under fp16 center rounding; keep whichever measures best.
        if distortion(refit) < distortion(candidate):
            candidate = refit
        candidate_distortion = distortion(candidate)
        if candidate_distortion >= best_distortion:
            break
        best, best_distortion = candidate, candidate_distortion
    return best


def refine_additive_pair_joint(
    w: np.ndarray,
    rep: AdditiveRepresentation,
    passes: int = 1,
    shortlist: int = 16,
    moments: np.ndarray | None = None,
) -> AdditiveRepresentation:
    """Pair refinement alternated with center refits (Feature 018).

    The 1-2 stage counterpart of triple-joint (Feature 016), which
    returns its input unchanged below three stages. Beam-joint (012)
    refits centers for beam codes; pair refinement (013) re-optimises
    codes over frozen centers; joint refinement (008) refits centers
    but re-encodes greedily, so starting from a pair-refined
    representation its guard can return the input unchanged. Each
    pass here runs pair refinement on the incumbent, refits every
    stage's centers for the resulting codes
    (:func:`_refit_additive_centers`, moment-weighted with *moments*,
    Feature 009), then runs pair refinement again over the refit
    centers. The intermediate refit-only candidate is also measured.
    With a single stage there is no pair: the code step is exact
    re-encoding (nearest center, moment-weighted with *moments*)
    over the refit centers, i.e. a Lloyd iteration on all of *w*
    rather than the training sample.

    Guarded per pass (FR-002): a pass is only accepted if its best
    measured candidate (weight MSE, or moment-weighted distortion
    with *moments*) is strictly lower than the incumbent's;
    otherwise refinement stops and returns the incumbent. The result
    is therefore never worse than the input and extra passes never
    hurt. Rate is unchanged (same stages/K/dim, same codes/codebooks
    bytes; center values change) and kernels consume it without
    change. Works for any stage count; at three or more stages
    triple-joint (016) remains the stronger measured alternation.

    Encoder-side only. Cost per pass is twice the pair refinement of
    Feature 013 (twice an exact re-encode at one stage) plus one
    ``O(stages * m * n)`` dense-fp32 center refit (the
    008/012/013/016 encoder discipline). Deterministic (no RNG).
    """
    passes = _require_int(passes, "passes")
    shortlist = _require_int(shortlist, "shortlist")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if not 1 <= shortlist <= MAX_CODEBOOK_K:
        raise ValueError(
            f"shortlist must be in 1..{MAX_CODEBOOK_K}, got {shortlist}")
    m, n = _check_weight_matrix(w)
    if not isinstance(rep, AdditiveRepresentation):
        raise TypeError("rep must be an AdditiveRepresentation")
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    if moments is not None:
        _check_moments(moments, n)

    def distortion(candidate: AdditiveRepresentation) -> float:
        if moments is None:
            return _additive_mse(w, candidate)
        return _additive_weighted_distortion(w, candidate, moments)

    def refine_codes(
            incumbent: AdditiveRepresentation) -> AdditiveRepresentation:
        if incumbent.stages >= 2:
            return refine_additive_pairs(
                w, incumbent, passes=1, shortlist=shortlist,
                moments=moments)
        if moments is None:
            return encode_additive(
                w, incumbent.codebooks, dim=incumbent.dim)
        return encode_additive_weighted(
            w, incumbent.codebooks, moments, dim=incumbent.dim)

    best = rep
    best_distortion = distortion(rep)
    for _ in range(passes):
        paired = refine_codes(best)
        refit = AdditiveRepresentation(
            paired.codes,
            _refit_additive_centers(w, paired, moments),
            paired.shape, paired.dim)
        candidate = refine_codes(refit)
        # The refit-only candidate can beat the second code step
        # under fp16 center rounding; keep whichever measures best.
        if distortion(refit) < distortion(candidate):
            candidate = refit
        candidate_distortion = distortion(candidate)
        if candidate_distortion >= best_distortion:
            break
        best, best_distortion = candidate, candidate_distortion
    return best


MAX_RESTARTS = 32


def train_additive_multirestart(
    w: np.ndarray,
    stages: int,
    dim: int = ADDITIVE_DIM,
    k: int = CODEBOOK_K,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
    restarts: int = 4,
    beam_width: int = 8,
    pair_passes: int = 1,
    pair_shortlist: int = 16,
    moments: np.ndarray | None = None,
    init: str = "forgy",
    joint_passes: int = 0,
    triple_joint_passes: int = 0,
    triple_shortlist: int = 8,
) -> AdditiveRepresentation:
    """Multi-restart greedy training with a guarded finalist (014).

    Greedy residual training (003) depends on the seeded k-means
    initialisation of every stage, so one restart can land in a worse
    local optimum than another with the same configuration. This
    trains ``restarts`` codebook sets with deterministic seeds
    ``seed + r * 10007`` (restart 0 is exactly the standard
    ``train_additive_codebooks`` run), greedily encodes each and
    measures its distortion, then runs the final beam (011) + pair
    (013) pipeline on two candidates only: the baseline restart 0 and
    the best greedy restart. The lower measured distortion wins
    (ties: baseline), so the result is never worse than the
    single-restart beam+pair pipeline with the same configuration;
    ``restarts=1`` returns exactly that pipeline. Extra restarts may
    not improve -- greedy selection is a heuristic and can miss the
    best final pipeline among non-finalists -- but they never hurt.
    ``pair_passes=0`` skips the pair refinement. With *moments*
    (Feature 009) training, greedy encode, beam and pair all use the
    moment-weighted criterion and the guard compares weighted
    distortion. ``init`` (Feature 020) is forwarded to every
    restart's training, baseline included, so the guard compares
    against the single-restart pipeline with the same ``init``;
    the default ``init="forgy"`` reproduces Feature 014 exactly.
    Whether k-means++ restarts buy distortion, or fewer of them
    match more Forgy restarts, is measured
    (benchmarks/feature020.py), not assumed. ``init="mixed"``
    (Feature 021) alternates instead: even restarts train with
    Forgy, odd restarts with k-means++, so the baseline restart 0
    is Forgy and the guard compares against the single-restart
    Forgy pipeline (``restarts=1`` mixed is exactly that pipeline);
    no guard against pure k-means++ is promised -- alternating may
    dilute the better init, which benchmarks/feature021.py
    measures. ``"mixed"`` is a policy between restarts, not a
    center initialisation, so the single-codebook trainers keep
    rejecting it. ``joint_passes >= 1`` (Feature 022) inserts
    beam-joint refinement (012: beam encode alternated with center
    refits for the beam codes) between the beam encode and the pair
    refinement in the final pipeline of both final candidates --
    baseline and greedy finalist only, never every restart, so
    finalist selection stays greedy (014) and non-finalists pay no
    joint cost. Baseline and finalist share the same
    ``joint_passes``, so the guard still compares against the
    single-restart pipeline with the same configuration (mixed
    still guards against single-restart Forgy, now with joint);
    ``joint_passes=0`` (default) reproduces Feature 021 exactly.
    Beam-joint and pair are each guarded, but the pair step starts
    from a different point with joint on, so beating the
    ``joint_passes=0`` final result is measured
    (benchmarks/feature022.py), not promised.
    ``triple_joint_passes >= 1`` (Feature 025) appends triple-joint
    refinement (016: triple refinement alternated with center
    refits for the refined codes, shortlist ``triple_shortlist``)
    after the pair step in the final pipeline of both final
    candidates -- again baseline and greedy finalist only, so
    selection stays greedy and non-finalists pay no triple cost.
    Triple-joint is guarded per pass and is the last step, so each
    final candidate never worsens versus its pre-triple result and
    the outcome is therefore never worse than the same
    multi-restart run with ``triple_joint_passes=0`` (promised,
    unlike the joint comparison above), nor than the single-restart
    pipeline with the same configuration. Below three stages there
    is no triple and triple-joint returns its input unchanged
    (016), so the parameter is a no-op there. ``triple_joint_passes=0``
    (default) reproduces Feature 022 exactly. Rate is unchanged
    (same stages/K/dim, same codes/codebooks bytes) and kernels
    consume it without change.

    Encoder-side only. Cost is ``restarts`` x (greedy training +
    greedy encode + distortion measurement) + up to 2 x (beam +
    pair), plus with ``joint_passes >= 1`` up to ``joint_passes + 1``
    extra beam encodes and ``O(stages * m * n)`` center refits per
    final candidate (Feature 012 cost), plus with
    ``triple_joint_passes >= 1`` twice the triple refinement of
    Feature 015 and one ``O(stages * m * n)`` center refit per pass
    per final candidate (Feature 016 cost; zero below three
    stages); at most two codebook sets are retained between phases, on
    top of the dense fp32 copies already disclosed for 003/011/013.
    Deterministic given the seeds. All parameters are validated
    before any training starts.
    """
    stages = _require_int(stages, "stages")
    dim = _require_int(dim, "dim")
    k = _require_int(k, "k")
    sample_size = _require_int(sample_size, "sample_size")
    iterations = _require_int(iterations, "iterations")
    seed = _require_int(seed, "seed")
    restarts = _require_int(restarts, "restarts")
    beam_width = _require_int(beam_width, "beam_width")
    pair_passes = _require_int(pair_passes, "pair_passes")
    pair_shortlist = _require_int(pair_shortlist, "pair_shortlist")
    joint_passes = _require_int(joint_passes, "joint_passes")
    triple_joint_passes = _require_int(
        triple_joint_passes, "triple_joint_passes")
    triple_shortlist = _require_int(triple_shortlist, "triple_shortlist")
    if stages < 1:
        raise ValueError("stages must be >= 1")
    if dim < 1:
        raise ValueError("dim must be >= 1")
    if not 1 <= k <= MAX_CODEBOOK_K:
        raise ValueError(f"k={k} outside 1..{MAX_CODEBOOK_K} (uint8 codes)")
    if sample_size < 1 or iterations < 0:
        raise ValueError("sample_size must be >= 1 and iterations >= 0")
    if not 1 <= restarts <= MAX_RESTARTS:
        raise ValueError(
            f"restarts must be in 1..{MAX_RESTARTS}, got {restarts}")
    if not 1 <= beam_width <= MAX_BEAM_WIDTH:
        raise ValueError(
            f"beam_width must be in 1..{MAX_BEAM_WIDTH}, got {beam_width}")
    if pair_passes < 0:
        raise ValueError("pair_passes must be >= 0")
    if not 1 <= pair_shortlist <= MAX_CODEBOOK_K:
        raise ValueError(
            f"pair_shortlist must be in 1..{MAX_CODEBOOK_K}, "
            f"got {pair_shortlist}")
    m, n = _check_weight_matrix(w)
    if n % dim:
        raise ValueError("n must be divisible by subvector dim")
    if moments is not None:
        _check_moments(moments, n)
    if joint_passes < 0:
        raise ValueError("joint_passes must be >= 0")
    if triple_joint_passes < 0:
        raise ValueError("triple_joint_passes must be >= 0")
    if not 1 <= triple_shortlist <= MAX_CODEBOOK_K:
        raise ValueError(
            f"triple_shortlist must be in 1..{MAX_CODEBOOK_K}, "
            f"got {triple_shortlist}")
    if init not in ("forgy", "kmeans++", "mixed"):
        raise ValueError(
            f'init must be "forgy", "kmeans++" or "mixed", got {init!r}')

    def distortion(candidate: AdditiveRepresentation) -> float:
        if moments is None:
            return _additive_mse(w, candidate)
        return _additive_weighted_distortion(w, candidate, moments)

    def train(restart_seed: int, restart_init: str) -> np.ndarray:
        if moments is None:
            return train_additive_codebooks(
                w, stages=stages, dim=dim, k=k, sample_size=sample_size,
                iterations=iterations, seed=restart_seed,
                init=restart_init)
        return train_additive_codebooks_weighted(
            w, moments, stages=stages, dim=dim, k=k,
            sample_size=sample_size, iterations=iterations,
            seed=restart_seed, init=restart_init)

    def greedy(codebooks16: np.ndarray) -> AdditiveRepresentation:
        if moments is None:
            return encode_additive(w, codebooks16, dim=dim)
        return encode_additive_weighted(w, codebooks16, moments, dim=dim)

    def final(codebooks16: np.ndarray) -> AdditiveRepresentation:
        rep = encode_additive_beam(
            w, codebooks16, dim=dim, beam_width=beam_width,
            moments=moments)
        if joint_passes >= 1:
            rep = refine_additive_beam_joint(
                w, rep, passes=joint_passes, beam_width=beam_width,
                moments=moments)
        if pair_passes >= 1:
            rep = refine_additive_pairs(
                w, rep, passes=pair_passes, shortlist=pair_shortlist,
                moments=moments)
        if triple_joint_passes >= 1:
            rep = refine_additive_triple_joint(
                w, rep, passes=triple_joint_passes,
                shortlist=triple_shortlist, moments=moments)
        return rep

    # Phase 1: greedy distortion per restart; retain only the
    # baseline codebooks and the best greedy restart's.
    baseline_codebooks = None
    finalist_codebooks = None
    finalist_is_baseline = True
    best_greedy = None
    for r in range(restarts):
        restart_init = init
        if init == "mixed":
            restart_init = "forgy" if r % 2 == 0 else "kmeans++"
        codebooks16 = train(seed + r * 10007, restart_init)
        greedy_distortion = distortion(greedy(codebooks16))
        if r == 0:
            baseline_codebooks = codebooks16
        if best_greedy is None or greedy_distortion < best_greedy:
            best_greedy = greedy_distortion
            finalist_codebooks = codebooks16
            finalist_is_baseline = r == 0
    # Phase 2: final pipeline on the baseline (the guard) and on the
    # greedy finalist when it is a different restart.
    best = final(baseline_codebooks)
    if not finalist_is_baseline:
        candidate = final(finalist_codebooks)
        if distortion(candidate) < distortion(best):
            best = candidate
    return best


def additive_kernel(x: np.ndarray, rep: AdditiveRepresentation,
                    stats: KernelStats | None = None,
                    *, limits: KernelLimits | None = None) -> np.ndarray:
    """Direct compute: sum stage slabs per input group, accumulate.

    Never allocates an m x n array; the largest decoded slab is m x dim.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]), stages=rep.stages)
    dim = rep.dim
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    y = np.zeros((x.shape[0], m), dtype=np.float32)
    _peak_baseline = _start_peak(stats)
    for g in range(n // dim):
        slab = centers[0][rep.codes[0, :, g]].copy()   # m x dim decoded slab
        for s in range(1, rep.stages):
            slab += centers[s][rep.codes[s, :, g]]
        if stats is not None:
            stats.max_decoded_slab_bytes = max(stats.max_decoded_slab_bytes, slab.nbytes)
            stats.groups_processed += 1
        y += x[:, g * dim:(g + 1) * dim] @ slab.T
    _finish_peak(stats, _peak_baseline)
    return y


def additive_lookup_kernel(x: np.ndarray, rep: AdditiveRepresentation,
                           stats: KernelStats | None = None,
                    *, limits: KernelLimits | None = None) -> np.ndarray:
    """Lookup-accelerated direct compute for additive codes (Feature 005).

    For each input group ``g`` and stage ``s`` the only arithmetic over
    that stage's codebook is the partial-product table
    ``T_s = centers_s @ x_g.T`` of shape ``K x batch``; each output row
    then *gathers* its stage contribution by code,
    ``yt += T_s[codes[s, :, g]]``, instead of decoding a summed
    ``m x dim`` slab and multiplying. Stage tables cannot be merged
    before the gather (each row selects a different code per stage), so
    there is one gather-add per stage per group and one table alive at
    a time. Accumulation is fp32 in ``yt`` (``m x batch``); the result
    is returned as ``batch x m``.

    Never allocates an ``m x n`` array and never decodes a weight slab:
    the largest per-group structure is the ``K x batch`` table. Codes are
    stored in transposed layout by the representation (see
    ``_freeze_codes_transposed``), so each stage/group code row is
    already contiguous and no transpose copy is built per call; that
    cost is paid once at representation construction and benchmark
    disclosures must state it is outside the kernel timing. ``stats``
    records the largest lookup table and tracemalloc peak incremental
    allocation during the kernel (excluding the codes transpose);
    ``groups_processed`` counts input groups, as in ``additive_kernel``.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]), stages=rep.stages)
    dim = rep.dim
    _peak_baseline = _start_peak(stats)
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    codes_t = np.ascontiguousarray(rep.codes.transpose(0, 2, 1))  # no copy
    yt = np.zeros((m, x.shape[0]), dtype=np.float32)
    for g in range(n // dim):
        x_g_t = x[:, g * dim:(g + 1) * dim].T  # dim x batch
        for s in range(rep.stages):
            table = centers[s] @ x_g_t  # K x batch
            if stats is not None:
                stats.max_lookup_table_bytes = max(
                    stats.max_lookup_table_bytes, table.nbytes)
            yt += table[codes_t[s, g]]
        if stats is not None:
            stats.groups_processed += 1
    _finish_peak(stats, _peak_baseline)
    return np.ascontiguousarray(yt.T)


def decode_additive_reference(rep: AdditiveRepresentation) -> np.ndarray:
    """Test-only full decode. Never used on the HPSI kernel path."""
    rep._validate()
    m, n = rep.shape
    out = np.zeros((m, n // rep.dim, rep.dim), dtype=np.float32)
    for s in range(rep.stages):
        out += rep.codebooks[s].astype(np.float32)[rep.codes[s]]
    return out.reshape(m, n)


# -- Scaled additive codebook (Feature 027) --------------------------------
#
# Diagnosis (whole-model Pythia-70m perplexity, 2026-12-12): the plain
# additive representation trains one global codebook per matrix with no
# per-group magnitude, so rows/groups whose RMS differs from the matrix
# average are represented at the wrong scale; weight MSE on one tensor
# looked competitive while model perplexity was ~43x worse than INT4 at
# the same rate. INT baselines carry one fp16 scale per (row, 128-col
# group). This section gives the additive representation the same
# per-group scales (Feature 006 extended from VQ to additive), trained
# on RMS-normalized groups, with optional activation-moment weighting
# (Feature 009) and optional clipping of normalized outliers before
# training. Rate: stages bits/weight for codes (dim 8, K 256) plus
# 16/group bits/weight for scales -- exactly the INT scale overhead at
# group=128 -- plus codebooks, which callers must count in bpw.


@dataclass(frozen=True, eq=False)
class ScaledAdditiveRepresentation:
    codes: np.ndarray           # uint8, (stages, m, n / dim)
    codebooks: np.ndarray       # float16, (stages, K, dim)
    scales: np.ndarray          # float16, (m, n / group)
    shape: tuple[int, int]
    dim: int = ADDITIVE_DIM
    group: int = SCALE_GROUP

    def __post_init__(self) -> None:
        self._validate()
        object.__setattr__(self, "dim", _require_int(self.dim, "dim"))
        object.__setattr__(self, "group", _require_int(self.group, "group"))
        object.__setattr__(self, "shape", _check_rep_shape(self.shape, self.dim))
        object.__setattr__(self, "codes",
                           _freeze_codes_transposed(self.codes, (0, 2, 1)))
        object.__setattr__(self, "codebooks", _freeze(self.codebooks))
        object.__setattr__(self, "scales", _freeze(self.scales))

    def _validate(self) -> None:
        m, n = _check_rep_shape(self.shape, self.dim)
        _check_scale_group(n, self.dim, self.group)
        _require_array(self.codebooks, "codebooks")
        if self.codebooks.ndim != 3 or self.codebooks.shape[2] != self.dim:
            raise ValueError("codebooks must have shape (stages, K, dim)")
        stages = int(self.codebooks.shape[0])
        if stages < 1:
            raise ValueError("stages must be >= 1")
        _check_fp16(self.codebooks, "codebooks")
        k = _check_codebook(self.codebooks[0], self.dim)
        if any(int(cb.shape[0]) != k for cb in self.codebooks):
            raise ValueError("all stages must share the same K")
        _require_array(self.codes, "codes")
        if self.codes.shape != (stages, m, n // self.dim):
            raise ValueError("codes shape must be (stages, m, n / dim)")
        _check_codes(self.codes, k)
        _check_fp16(self.scales, "scales")
        if self.scales.shape != (m, n // self.group):
            raise ValueError("scales shape must be (m, n / group)")

    @property
    def stages(self) -> int:
        return int(self.codes.shape[0])

    @property
    def artifact_bytes(self) -> int:
        """Codes + codebooks + scales; the honest numerator for bpw."""
        return int(self.codes.nbytes + self.codebooks.nbytes
                   + self.scales.nbytes)


def fit_additive_group_scales(
        w: np.ndarray, rep: AdditiveRepresentation,
        group: int = SCALE_GROUP,
        moments: np.ndarray | None = None) -> ScaledAdditiveRepresentation:
    """Least-squares per-(row, group) scales for an additive rep.

    ``s = <w, ŵ> / <ŵ, ŵ>`` per group over the unscaled additive decode
    ŵ (moment-weighted with *moments*, Feature 009), so fitted scales
    never increase per-group (weighted) distortion before fp16 storage
    rounding; a zero denominator yields the neutral scale 1.0. Decodes
    in row chunks; no dense ``m x n`` decode.
    """
    rep._validate()
    group = _require_int(group, "group")
    m, n = rep.shape
    _check_weight_matrix(w)
    if w.shape != (m, n):
        raise ValueError("w shape must match representation shape")
    _check_scale_group(n, rep.dim, group)
    col_weights = None
    if moments is not None:
        col_weights = _check_moments(moments, n).reshape(
            n // group, group).astype(np.float64)
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    scales = np.ones((m, n // group), dtype=np.float32)
    for start in range(0, m, 256):
        rows = slice(start, min(start + 256, m))
        decoded = np.zeros((rows.stop - rows.start, n // rep.dim, rep.dim),
                           dtype=np.float32)
        for s in range(rep.stages):
            decoded += centers[s][rep.codes[s][rows]]
        wg = w[rows].reshape(-1, n // group, group).astype(np.float64)
        dg = decoded.reshape(-1, n // group, group).astype(np.float64)
        if col_weights is None:
            denom = (dg * dg).sum(axis=2)
            numer = (wg * dg).sum(axis=2)
        else:
            denom = (col_weights * dg * dg).sum(axis=2)
            numer = (col_weights * wg * dg).sum(axis=2)
        scales[rows] = np.where(
            denom > 0, numer / np.where(denom > 0, denom, 1.0),
            1.0).astype(np.float32)
    return ScaledAdditiveRepresentation(
        rep.codes, rep.codebooks, scales.astype(np.float16), (m, n),
        dim=rep.dim, group=group)


def train_scaled_additive(
        w: np.ndarray, stages: int, group: int = SCALE_GROUP,
        moments: np.ndarray | None = None, moments_power: float = 1.0,
        clip: float | None = None,
        dim: int = ADDITIVE_DIM, k: int = CODEBOOK_K,
        sample_size: int = 65536, iterations: int = 25,
        seed: int = SEED_CODEBOOK, init: str = "forgy",
        refinement_passes: int = ADDITIVE_REFINEMENT_PASSES,
        ) -> ScaledAdditiveRepresentation:
    """Additive training on RMS-normalized groups + fitted scales.

    Groups are divided by their (moment-weighted, if *moments*) RMS so
    codebooks specialize on subvector shape; magnitudes return through
    least-squares fitted fp16 scales. *clip*, when given, clips the
    normalized matrix to ``[-clip, clip]`` (RMS units) before training
    and encoding, so a few outlier weights cannot capture codebook
    centers; scales are still fitted against the unclipped ``w``.
    With *moments*, training/encoding/scale-fitting all minimise the
    moment-weighted distortion (Feature 009). *moments_power*
    (Feature 028) first maps moments to ``m**power`` renormalised to
    mean 1: raw diagonal moments span orders of magnitude and capture
    training; power 0.5 measured better on real tensors and whole-
    model PPL. Encoder-side only.
    """
    stages = _require_int(stages, "stages")
    group = _require_int(group, "group")
    dim = _require_int(dim, "dim")
    if stages < 1:
        raise ValueError("stages must be >= 1")
    m, n = _check_weight_matrix(w)
    _check_scale_group(n, dim, group)
    if isinstance(moments_power, bool) or not isinstance(
            moments_power, (int, float, np.integer, np.floating)):
        raise TypeError("moments_power must be a number")
    moments_power = float(moments_power)
    if not np.isfinite(moments_power) or moments_power <= 0:
        raise ValueError("moments_power must be finite and > 0")
    if moments is None and moments_power != 1.0:
        raise ValueError("moments_power requires moments")
    if moments is not None:
        _check_moments(moments, n)
        if moments_power != 1.0:
            powered = moments.astype(np.float64) ** moments_power
            moments = powered / powered.mean()
    if clip is not None:
        if isinstance(clip, bool) or not isinstance(
                clip, (int, float, np.integer, np.floating)):
            raise TypeError("clip must be a number or None")
        clip = float(clip)
        if not np.isfinite(clip) or clip <= 0:
            raise ValueError("clip must be finite and > 0")
    w_norm = normalize_groups(w, group=group, moments=moments)
    if clip is not None:
        w_norm = np.clip(w_norm, -clip, clip).astype(np.float32)
    if moments is None:
        codebooks = train_additive_codebooks(
            w_norm, stages=stages, dim=dim, k=k, sample_size=sample_size,
            iterations=iterations, seed=seed, init=init)
        rep = encode_additive(w_norm, codebooks, dim=dim,
                              refinement_passes=refinement_passes)
    else:
        codebooks = train_additive_codebooks_weighted(
            w_norm, moments, stages=stages, dim=dim, k=k,
            sample_size=sample_size, iterations=iterations, seed=seed,
            init=init)
        rep = encode_additive_weighted(
            w_norm, codebooks, moments, dim=dim,
            refinement_passes=refinement_passes)
    return fit_additive_group_scales(w, rep, group=group, moments=moments)


def _scaled_subvector_setup(w, rep, moments):
    """Normalized target + per-subvector weights for scaled BCD/RD.

    Distortion is measured in original weight space:
    ``sum_j a_j (w_j - scale * approx_j)^2`` equals, per subvector,
    ``scale^2 * sum_j a_j (t_j - approx_j)^2`` with ``t = w / scale``,
    so subvector weights carry the ``scale^2`` factor. Returns
    ``(t, weights)`` flattened to ``(m * n / dim, dim)`` float32, or
    ``None`` when a stored scale is zero (normalization undefined).
    """
    m, n = rep.shape
    scales = rep.scales.astype(np.float32)
    if not np.isfinite(scales).all() or (scales == 0).any():
        return None
    per_group = rep.group // rep.dim
    scale_sub = np.repeat(scales, per_group, axis=1)  # (m, n/dim)
    t = (w.reshape(m, n // rep.dim, rep.dim)
         / scale_sub[:, :, None]).reshape(-1, rep.dim)
    a = (np.ones(n, np.float32) if moments is None
         else _check_moments(moments, n)).reshape(n // rep.dim, rep.dim)
    weights = (a[None] * (scale_sub ** 2)[:, :, None]).reshape(-1, rep.dim)
    return (np.ascontiguousarray(t, np.float32),
            np.ascontiguousarray(weights, np.float32))


def _assign_subvectors(target, weights, centers, extra_cost=None,
                       anchor=None, prox_weight=0.0):
    """argmin_k sum_j weights_j (target_j - centers_kj)^2 + extra_k,
    plus ``prox_weight`` whenever k differs from ``anchor`` (the
    originally trained code): flips must pay for themselves."""
    centers_sq_t = np.ascontiguousarray((centers ** 2).T)
    labels = np.empty(target.shape[0], dtype=np.uint8)
    k = centers.shape[0]
    for s in range(0, target.shape[0], 32768):
        chunk, a = target[s:s + 32768], weights[s:s + 32768]
        dist = a @ centers_sq_t - 2.0 * (a * chunk) @ centers.T
        if extra_cost is not None:
            dist = dist + extra_cost[None, :]
        if anchor is not None and prox_weight:
            dist = dist + prox_weight * (
                np.arange(k)[None, :] != anchor[s:s + 32768][:, None])
        labels[s:s + 32768] = np.argmin(dist, axis=1).astype(np.uint8)
    return labels


def _scaled_weighted_distortion(w, rep, moments) -> float:
    """Mean moment-weighted squared error of *rep* vs *w* (chunked)."""
    m, n = rep.shape
    a = (np.ones(n, np.float64) if moments is None
         else _check_moments(moments, n).astype(np.float64))
    centers = [rep.codebooks[s].astype(np.float32)
               for s in range(rep.stages)]
    total = 0.0
    for start in range(0, m, 256):
        rows = slice(start, min(start + 256, m))
        approx = np.zeros((rows.stop - rows.start, n // rep.dim, rep.dim),
                          dtype=np.float32)
        for s in range(rep.stages):
            approx += centers[s][rep.codes[s][rows]]
        grouped = approx.reshape(-1, n // rep.group, rep.group)
        grouped *= rep.scales[rows].astype(np.float32)[:, :, None]
        diff = grouped.reshape(-1, n).astype(np.float64) - w[rows]
        total += float((a * diff ** 2).sum())
    return total / float(m * n)


def refine_scaled_additive_joint(w, rep, moments=None, passes=2):
    """Joint BCD over codes, codebooks AND scales of a scaled rep.

    ``train_scaled_additive`` trains codebooks greedily on the
    RMS-normalized matrix, refines only codes, then fits scales once;
    the three blocks never see each other again. Here each pass
    re-fits every stage's centers as the weighted mean of the
    residual target left by the other stages, reassigns that stage's
    codes, and finally re-fits the per-group scales by least squares
    -- all minimising the same moment-weighted distortion in
    original weight space (subvector weights carry ``scale^2``).
    Rate is unchanged (same stages/K/dim/group, same byte counts).
    The best pass is kept and the input is returned unchanged if no
    pass beats its measured distortion, so the result is never
    worse than the input under the stated objective. Deterministic,
    encoder-side only.
    """
    passes = _require_int(passes, "passes")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    if moments is not None:
        _check_moments(moments, n)
    best, best_dist = rep, _scaled_weighted_distortion(w, rep, moments)
    cur = rep
    for _ in range(passes):
        setup = _scaled_subvector_setup(w, cur, moments)
        if setup is None:
            break
        t, weights = setup
        centers = [cur.codebooks[s].astype(np.float32)
                   for s in range(cur.stages)]
        codes = np.ascontiguousarray(
            cur.codes.reshape(cur.stages, -1)).copy()
        approx = np.zeros_like(t)
        for s in range(cur.stages):
            approx += centers[s][codes[s]]
        for s in range(cur.stages):
            target = t - (approx - centers[s][codes[s]])
            k = centers[s].shape[0]
            new = centers[s].copy()
            for j in range(rep.dim):
                denom = np.bincount(codes[s], weights=weights[:, j],
                                    minlength=k)
                numer = np.bincount(
                    codes[s], weights=weights[:, j] * target[:, j],
                    minlength=k)
                nz = denom > 0
                new[nz, j] = (numer[nz] / denom[nz]).astype(np.float32)
            centers[s] = new
            codes[s] = _assign_subvectors(target, weights, new)
            approx = t - target + new[codes[s]]
        candidate = fit_additive_group_scales(
            w,
            AdditiveRepresentation(
                codes.reshape(cur.stages, m, n // rep.dim),
                np.stack(centers).astype(np.float16), (m, n), dim=rep.dim),
            group=rep.group, moments=moments)
        dist = _scaled_weighted_distortion(w, candidate, moments)
        cur = candidate
        if dist < best_dist:
            best, best_dist = candidate, dist
        else:
            break
    return best


def rd_reassign_scaled(w, rep, moments=None, rate_weight=0.0, passes=2,
                       prox_weight=0.0):
    """Entropy-constrained code reassignment (rate-distortion).

    Coordinate descent over stages where each code choice minimises
    ``weighted distortion + rate_weight * (-log2 p_s(code))`` with
    ``p_s`` the stage plane's empirical code distribution (smoothed,
    refreshed after each pass) -- the same distribution the rANS
    coder prices. ``rate_weight`` is in per-subvector distortion
    units per bit; 0 reproduces distortion-only reassignment.
    Codebooks stay frozen; scales are re-fitted at the end. Rate in
    stages/K/dim is unchanged, but the code histogram skews toward
    cheap symbols, so entropy-coded payload shrinks at a controlled
    distortion cost. ``prox_weight`` (same distortion units) is
    charged for every code that differs from the originally trained
    one: the diagonal-moment objective is only a proxy for model
    loss, and unanchored reassignment churns codes for proxy gains
    that measured catastrophic on whole-model PPL (alloc41); the
    proximal term makes flips pay for themselves in entropy.
    Deterministic, encoder-side only.
    """
    passes = _require_int(passes, "passes")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    if isinstance(rate_weight, bool) or not isinstance(
            rate_weight, (int, float, np.integer, np.floating)):
        raise TypeError("rate_weight must be a number")
    rate_weight = float(rate_weight)
    if not np.isfinite(rate_weight) or rate_weight < 0:
        raise ValueError("rate_weight must be finite and >= 0")
    if isinstance(prox_weight, bool) or not isinstance(
            prox_weight, (int, float, np.integer, np.floating)):
        raise TypeError("prox_weight must be a number")
    prox_weight = float(prox_weight)
    if not np.isfinite(prox_weight) or prox_weight < 0:
        raise ValueError("prox_weight must be finite and >= 0")
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    if moments is not None:
        _check_moments(moments, n)
    setup = _scaled_subvector_setup(w, rep, moments)
    if setup is None:
        return rep
    t, weights = setup
    centers = [rep.codebooks[s].astype(np.float32)
               for s in range(rep.stages)]
    codes = np.ascontiguousarray(rep.codes.reshape(rep.stages, -1)).copy()
    anchor = codes.copy()
    approx = np.zeros_like(t)
    for s in range(rep.stages):
        approx += centers[s][codes[s]]
    for _ in range(passes):
        for s in range(rep.stages):
            k = centers[s].shape[0]
            counts = np.bincount(codes[s], minlength=k).astype(np.float64)
            p = (counts + 1.0) / (counts.sum() + k)
            extra = (rate_weight * -np.log2(p)).astype(np.float32)
            target = t - (approx - centers[s][codes[s]])
            codes[s] = _assign_subvectors(
                target, weights, centers[s], extra_cost=extra,
                anchor=anchor[s], prox_weight=prox_weight)
            approx = t - target + centers[s][codes[s]]
    return fit_additive_group_scales(
        w,
        AdditiveRepresentation(
            codes.reshape(rep.stages, m, n // rep.dim),
            rep.codebooks, (m, n), dim=rep.dim),
        group=rep.group, moments=moments)


def _check_cal_inputs(x, n):
    _require_array(x, "x_cal")
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != n:
        raise ValueError(f"x_cal must have shape (batch, {n})")
    if x.dtype not in (np.float16, np.float32, np.float64):
        raise ValueError(f"x_cal must be a float array, got {x.dtype}")
    _check_finite(x, "x_cal")
    return np.ascontiguousarray(x, np.float32)


def _check_nonneg_number(value, name):
    if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return value


def scaled_output_mse(w, rep, x) -> float:
    """Mean squared layer-output error ``E||(W - What) x||^2 / m``.

    Exact empirical output matching on the supplied inputs (dense
    target vs coded kernel, same inputs, bias cancels). Fit on a
    calibration split and gate on a disjoint split; encoder-side.
    """
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    x = _check_cal_inputs(x, n)
    yh = scaled_additive_kernel(x, rep)
    y = x @ w.T
    return float(((y - yh).astype(np.float64) ** 2).mean())


def scaled_hessian_distortion(w, rep, x) -> float:
    """Output MSE per weight, Hessian-normalised (mean diag = 1).

    ``E||(W-What)x||^2 / (m * n * mean_j E[x_j^2])``: comparable in
    magnitude to a per-weight MSE, but priced by the full input
    second-moment matrix, not its diagonal.
    """
    x = _check_cal_inputs(x, rep.shape[1])
    mean_diag = float((x.astype(np.float64) ** 2).mean())
    if mean_diag <= 0:
        raise ValueError("calibration inputs are all zero")
    return scaled_output_mse(w, rep, x) / (rep.shape[1] * mean_diag)


def fit_scales_output_matching(w, rep, x, ridge=0.01):
    """Per-row joint least-squares group scales on calibration inputs.

    For each row the group scales ``s_g`` minimise the exact layer
    output error ``||y - sum_g s_g A_g||^2`` with
    ``A_g[t] = <decode_g, x_t[g]>`` and ``y[t] = <w_row, x_t>`` --
    full-Hessian output matching, jointly across groups, instead of
    the diagonal-moment per-group fit. ``ridge`` shrinks toward the
    stored scales (``ridge * mean-diag(A^T A / T) * ||s - s0||^2``).
    Non-positive/non-finite solutions keep the stored scale. Codes,
    codebooks and byte counts are unchanged. Encoder-side only.
    """
    ridge = _check_nonneg_number(ridge, "ridge")
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    x = _check_cal_inputs(x, n)
    groups = n // rep.group
    xg = x.reshape(-1, groups, rep.group)
    centers = [rep.codebooks[s].astype(np.float32)
               for s in range(rep.stages)]
    old = rep.scales.astype(np.float64)
    scales = old.copy()
    for start in range(0, m, 128):
        rows = slice(start, min(start + 128, m))
        r = rows.stop - rows.start
        dec = np.zeros((r, n // rep.dim, rep.dim), np.float32)
        for s in range(rep.stages):
            dec += centers[s][rep.codes[s][rows]]
        decg = dec.reshape(r, groups, rep.group)
        a = np.empty((r, x.shape[0], groups), np.float64)
        for g in range(groups):
            a[:, :, g] = decg[:, g] @ xg[:, g].T
        y = (x @ w[rows].T).T.astype(np.float64)
        gram = np.einsum("rtg,rth->rgh", a, a) / x.shape[0]
        vec = np.einsum("rtg,rt->rg", a, y) / x.shape[0]
        lam = ridge * np.trace(gram, axis1=1, axis2=2) / groups
        lam = np.maximum(lam, 1e-12)
        reg = gram + lam[:, None, None] * np.eye(groups)[None]
        rhs = vec + lam[:, None] * old[rows]
        try:
            sol = np.linalg.solve(reg, rhs[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            continue
        ok = np.isfinite(sol) & (sol > 0)
        scales[rows] = np.where(ok, sol, old[rows])
    return ScaledAdditiveRepresentation(
        rep.codes, rep.codebooks, scales.astype(np.float16), (m, n),
        dim=rep.dim, group=rep.group)


def _snap_fp16_mantissa(values, keep_bits):
    drop = 10 - keep_bits
    bits = values.view(np.uint16).astype(np.uint32)
    snapped = ((bits + (1 << (drop - 1)))
               & ~np.uint32((1 << drop) - 1)).astype(np.uint16)
    out = snapped.view(np.float16)
    bad = (~np.isfinite(out) | (out == 0)) & (values != 0)
    if bad.any():
        out = np.where(bad, values, out).astype(np.float16)
    return np.ascontiguousarray(out)


def _check_snap_keep_bits(keep_bits):
    keep_bits = _require_int(keep_bits, "keep_bits")
    if not 1 <= keep_bits <= 10:
        raise ValueError("keep_bits must be in [1, 10]")
    return keep_bits


def snap_scales_mantissa(rep, keep_bits=6):
    """Round stored scales to a coarser fp16 mantissa grid.

    Keeps ``keep_bits`` of the 10 fp16 mantissa bits (round-to-nearest
    on the magnitude bits, so sign is preserved); the dropped low
    bits become zero, which collapses the low-byte alphabet of the
    byte-split rANS aux stream (scales aux economy) at a bounded
    relative scale error of ``2**-(keep_bits+1)``. Codes and
    codebooks are untouched and the snapped values are exactly what
    the container stores, so roundtrip stays exact. Elements whose
    snap would become zero or non-finite keep their stored value.
    Encoder-side only; byte saving must be measured on the actual
    aux stream by the caller.
    """
    keep_bits = _check_snap_keep_bits(keep_bits)
    rep._validate()
    if keep_bits == 10:
        return rep
    return ScaledAdditiveRepresentation(
        rep.codes, rep.codebooks,
        _snap_fp16_mantissa(rep.scales, keep_bits),
        rep.shape, dim=rep.dim, group=rep.group)


def snap_codebooks_mantissa(rep, keep_bits=7):
    """Round stored codebook centers to a coarser fp16 mantissa grid.

    Same grid/bound contract as ``snap_scales_mantissa`` (relative
    center error <= ``2**-(keep_bits+1)``), applied to codebooks:
    codes and scales are untouched, snapped centers are exactly what
    the container stores (roundtrip exact), and elements whose snap
    would become zero or non-finite keep their stored value.
    Encoder-side only; byte saving must be measured on the actual
    aux stream by the caller.
    """
    keep_bits = _check_snap_keep_bits(keep_bits)
    rep._validate()
    if keep_bits == 10:
        return rep
    return ScaledAdditiveRepresentation(
        rep.codes, _snap_fp16_mantissa(rep.codebooks, keep_bits),
        rep.scales, rep.shape, dim=rep.dim, group=rep.group)


def affine_output_calibration(w, rep, x, bias, shrinkage=0.5):
    """Per-output-row alpha/beta matching dense output on ``x``.

    Least squares ``y ~ alpha * yhat + beta`` per row (same inputs
    for dense and coded outputs), shrunk toward identity by
    ``shrinkage`` in [0, 1]. Alpha folds into stored scales, beta
    into the stored bias; neither changes byte counts. Returns
    ``(alpha, beta)`` float32 arrays of length ``m``.
    """
    shrinkage = _check_nonneg_number(shrinkage, "shrinkage")
    if shrinkage > 1:
        raise ValueError("shrinkage must be <= 1")
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    x = _check_cal_inputs(x, n)
    _require_array(bias, "bias")
    if bias.shape != (m,):
        raise ValueError(f"bias must have shape ({m},)")
    b = bias.astype(np.float32)
    y = x @ w.T + b
    yh = scaled_additive_kernel(x, rep) + b
    ym, hm = y.mean(0), yh.mean(0)
    cov = ((yh - hm) * (y - ym)).mean(0)
    var = ((yh - hm) ** 2).mean(0)
    alpha = np.where(var > 0, cov / np.maximum(var, 1e-30), 1.0)
    beta = ym - alpha * hm
    alpha = 1.0 + shrinkage * (alpha - 1.0)
    beta = shrinkage * beta
    return alpha.astype(np.float32), beta.astype(np.float32)


def _hessian_blocks(x, dim, damping):
    """Dim-sized diagonal blocks of normalised ``E[x x^T]`` + damping.

    The assignment/refit objective prices a subvector error ``e`` by
    ``e^T H_block e`` with the full (off-diagonal included) block of
    the input second-moment matrix, normalised to mean diagonal 1.
    Cross-subvector coupling is ignored here and priced exactly by
    the held-out output-MSE gate in the benchmark.
    """
    n = x.shape[1]
    p = n // dim
    h = x.astype(np.float64).T @ x.astype(np.float64) / x.shape[0]
    mean_diag = float(np.diag(h).mean())
    if mean_diag <= 0:
        raise ValueError("calibration inputs are all zero")
    h /= mean_diag
    blocks = h.reshape(p, dim, p, dim).diagonal(
        axis1=0, axis2=2).transpose(2, 0, 1).copy()
    blocks += damping * np.eye(dim)[None]
    return blocks


def _scaled_target(w, rep):
    """Normalised target ``t = w / scale`` per subvector, or None."""
    m, n = rep.shape
    scales = rep.scales.astype(np.float32)
    if not np.isfinite(scales).all() or (scales == 0).any():
        return None
    per_group = rep.group // rep.dim
    scale_sub = np.repeat(scales, per_group, axis=1)  # (m, n/dim)
    t = w.reshape(m, n // rep.dim, rep.dim) / scale_sub[:, :, None]
    return np.ascontiguousarray(t, np.float32), scale_sub


def rd_reassign_scaled_hessian(w, rep, x, rate_weight=0.0, passes=1,
                               prox_weight=0.0, damping=0.05,
                               scale_ridge=0.01):
    """Entropy-constrained reassignment under block-Hessian distortion.

    Like ``rd_reassign_scaled`` but each subvector choice minimises
    ``scale^2 (t-c)^T H_block (t-c) + rate_weight*(-log2 p(code))``
    (+ ``prox_weight`` per flip vs the trained code), with
    ``H_block`` the full dim x dim block of ``E[x x^T]`` on the
    calibration inputs -- not the diagonal-moment proxy whose
    optimisation measured catastrophic on whole-model PPL
    (alloc41/42). Scales are re-fitted by exact output matching.
    Deterministic, encoder-side only.
    """
    rate_weight = _check_nonneg_number(rate_weight, "rate_weight")
    prox_weight = _check_nonneg_number(prox_weight, "prox_weight")
    damping = _check_nonneg_number(damping, "damping")
    passes = _require_int(passes, "passes")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    x = _check_cal_inputs(x, n)
    setup = _scaled_target(w, rep)
    if setup is None:
        return rep
    t, scale_sub = setup
    blocks = _hessian_blocks(x, rep.dim, damping)
    chol_t = np.linalg.cholesky(blocks).transpose(0, 2, 1)  # L^T
    centers = [rep.codebooks[s].astype(np.float32)
               for s in range(rep.stages)]
    codes = np.ascontiguousarray(rep.codes).copy()
    anchor = codes.copy()
    approx = np.zeros_like(t)
    for s in range(rep.stages):
        approx += centers[s][codes[s]]
    positions = n // rep.dim
    for _ in range(passes):
        for s in range(rep.stages):
            k = centers[s].shape[0]
            counts = np.bincount(codes[s].ravel(),
                                 minlength=k).astype(np.float64)
            p = (counts + 1.0) / (counts.sum() + k)
            extra = (rate_weight * -np.log2(p)).astype(np.float32)
            target = t - (approx - centers[s][codes[s]])
            new = np.empty_like(codes[s])
            for start in range(0, positions, 16):
                pc = slice(start, min(start + 16, positions))
                lt = chol_t[pc].astype(np.float32)
                tw = target[:, pc].transpose(1, 0, 2) @ lt
                cw = np.einsum("kd,pde->pke", centers[s], lt)
                dist = (-2.0 * (tw @ cw.transpose(0, 2, 1))
                        + (cw ** 2).sum(axis=2)[:, None, :]
                        + (tw ** 2).sum(axis=2)[:, :, None])
                dist = dist * (scale_sub[:, pc].T ** 2)[:, :, None]
                dist = dist + extra[None, None, :]
                if prox_weight:
                    dist = dist + prox_weight * (
                        np.arange(k)[None, None, :]
                        != anchor[s][:, pc].T[:, :, None])
                new[:, pc] = np.argmin(dist, axis=2).T.astype(np.uint8)
            codes[s] = new
            approx = t - target + centers[s][codes[s]]
    candidate = ScaledAdditiveRepresentation(
        codes, rep.codebooks, rep.scales, (m, n),
        dim=rep.dim, group=rep.group)
    return fit_scales_output_matching(w, candidate, x, ridge=scale_ridge)


def refine_codebooks_hessian(w, rep, x, passes=1, damping=0.05,
                             center_shrinkage=0.05, reassign=False,
                             prox_weight=0.0, scale_ridge=0.01):
    """Hessian-weighted codebook refit (codes fixed, then optional
    distortion-only reassignment), scales by output matching.

    Each center is the exact minimiser of
    ``sum scale^2 (r-c)^T H_block (r-c)`` over its assigned residual
    targets ``r``, shrunk toward the trained center by
    ``center_shrinkage`` (relative ridge). Byte counts unchanged.
    Deterministic, encoder-side only.
    """
    damping = _check_nonneg_number(damping, "damping")
    center_shrinkage = _check_nonneg_number(
        center_shrinkage, "center_shrinkage")
    prox_weight = _check_nonneg_number(prox_weight, "prox_weight")
    passes = _require_int(passes, "passes")
    if passes < 1:
        raise ValueError("passes must be >= 1")
    m, n = _check_weight_matrix(w)
    rep._validate()
    if rep.shape != (m, n):
        raise ValueError(f"rep shape {rep.shape} != w shape {(m, n)}")
    x = _check_cal_inputs(x, n)
    cur = rep
    for _ in range(passes):
        setup = _scaled_target(w, cur)
        if setup is None:
            return cur
        t, scale_sub = setup
        blocks = _hessian_blocks(x, cur.dim, damping)
        centers = [cur.codebooks[s].astype(np.float32)
                   for s in range(cur.stages)]
        codes = np.ascontiguousarray(cur.codes)
        approx = np.zeros_like(t)
        for s in range(cur.stages):
            approx += centers[s][codes[s]]
        positions = n // cur.dim
        for s in range(cur.stages):
            k = centers[s].shape[0]
            residual = t - (approx - centers[s][codes[s]])
            gram = np.zeros((k, cur.dim, cur.dim))
            vec = np.zeros((k, cur.dim))
            for pos in range(positions):
                u = scale_sub[:, pos].astype(np.float64) ** 2
                coeff = np.bincount(codes[s][:, pos], weights=u,
                                    minlength=k)
                gram += coeff[:, None, None] * blocks[pos][None]
                q = residual[:, pos].astype(np.float64) @ blocks[pos].T
                for j in range(cur.dim):
                    vec[:, j] += np.bincount(
                        codes[s][:, pos], weights=u * q[:, j],
                        minlength=k)
            trace = np.trace(gram, axis1=1, axis2=2) / cur.dim
            lam = center_shrinkage * np.maximum(
                trace, float(trace[trace > 0].mean())
                if bool((trace > 0).any()) else 1.0)
            lam = np.maximum(lam, 1e-12)
            reg = gram + lam[:, None, None] * np.eye(cur.dim)[None]
            rhs = vec + lam[:, None] * centers[s].astype(np.float64)
            try:
                new = np.linalg.solve(
                    reg, rhs[:, :, None])[:, :, 0].astype(np.float32)
            except np.linalg.LinAlgError:
                new = centers[s]
            centers[s] = new
            approx = t - residual + new[codes[s]]
        candidate = ScaledAdditiveRepresentation(
            cur.codes, np.stack(centers).astype(np.float16),
            cur.scales, (m, n), dim=cur.dim, group=cur.group)
        cur = fit_scales_output_matching(
            w, candidate, x, ridge=scale_ridge)
    if reassign:
        cur = rd_reassign_scaled_hessian(
            w, cur, x, rate_weight=0.0, passes=1,
            prox_weight=prox_weight, damping=damping,
            scale_ridge=scale_ridge)
    return cur


def scaled_additive_lookup_kernel(
        x: np.ndarray, rep: ScaledAdditiveRepresentation,
        stats: KernelStats | None = None,
        *, limits: KernelLimits | None = None) -> np.ndarray:
    """Lookup direct compute for scaled additive codes (027, 030).

    Like ``additive_lookup_kernel``, but the ``group/dim`` subvector
    groups sharing one scale accumulate into an ``m x batch`` buffer
    first and the per-row scale is applied once per scale group.
    Never allocates an ``m x n`` array and never decodes a slab.
    Feature 030 measured a fully vectorized gather (batched tables
    + fancy-index over all subvector groups) slower on every
    Pythia-410m shape, whole-model decode 0.97 -> 0.76 tok/s, so
    the per-group loop stays; only batch 1 with ``m <= 1024`` uses
    a ``take_along_axis`` path (one ``groups x K`` table matmul,
    gather per scale group), measured faster on the 1024-row
    shapes and slower at ``m >= 3072``. Summation order differs
    between paths; results agree to fp32 tolerance.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]), stages=rep.stages)
    dim, group = rep.dim, rep.group
    batch = int(x.shape[0])
    _peak_baseline = _start_peak(stats)
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    scales = rep.scales.astype(np.float32)
    codes_t = np.ascontiguousarray(rep.codes.transpose(0, 2, 1))  # no copy
    per_group = group // dim
    if batch == 1 and m <= 1024:
        xg = x.reshape(n // dim, dim)
        y = np.zeros(m, dtype=np.float32)
        for s in range(rep.stages):
            table = xg @ centers[s].T  # groups x K
            if stats is not None:
                stats.max_lookup_table_bytes = max(
                    stats.max_lookup_table_bytes, table.nbytes)
            for sg in range(n // group):
                g = slice(sg * per_group, (sg + 1) * per_group)
                gathered = np.take_along_axis(
                    table[g], codes_t[s, g].astype(np.int64), axis=1)
                y += gathered.sum(axis=0) * scales[:, sg]
                if stats is not None:
                    stats.max_lookup_table_bytes = max(
                        stats.max_lookup_table_bytes, gathered.nbytes)
        if stats is not None:
            stats.groups_processed += n // dim
        _finish_peak(stats, _peak_baseline)
        return y[None, :]
    yt = np.zeros((m, batch), dtype=np.float32)
    buffer = np.zeros((m, batch), dtype=np.float32)
    for sg in range(n // group):
        buffer.fill(0.0)
        for j in range(per_group):
            g = sg * per_group + j
            x_g_t = x[:, g * dim:(g + 1) * dim].T
            for s in range(rep.stages):
                table = centers[s] @ x_g_t  # K x batch
                if stats is not None:
                    stats.max_lookup_table_bytes = max(
                        stats.max_lookup_table_bytes, table.nbytes)
                buffer += table[codes_t[s, g]]
            if stats is not None:
                stats.groups_processed += 1
        yt += buffer * scales[:, sg][:, None]
    _finish_peak(stats, _peak_baseline)
    return np.ascontiguousarray(yt.T)


# Row-block cap for the slab kernel: at most this many decoded fp32
# weights exist at once (256 KiB), whatever m and n are.
SLAB_MAX_WEIGHTS = 65536


def scaled_additive_slab_kernel(
        x: np.ndarray, rep: ScaledAdditiveRepresentation,
        stats: KernelStats | None = None,
        *, limits: KernelLimits | None = None) -> np.ndarray:
    """Row-block slab decode + BLAS for scaled additive (Feature 028).

    Decodes at most ``SLAB_MAX_WEIGHTS`` weights at a time (a row
    block, scales applied in place) and multiplies with BLAS. Never
    materialises the dense ``m x n`` weight; the block bound is
    recorded in ``stats.max_decoded_slab_bytes``. Measured faster
    than the lookup kernel only for batch > 1 with ``m < n``; at
    batch 1 the lookup kernel wins on every Pythia-70m shape (the
    027 benchmark timed kernels under tracemalloc, which inflated
    the allocation-heavy lookup loop; 028 times without tracing and
    measures peak separately). See ``scaled_additive_kernel``.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    _check_kernel_limits(limits, m, n, int(x.shape[0]), stages=rep.stages)
    dim, group = rep.dim, rep.group
    _peak_baseline = _start_peak(stats)
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    scales = rep.scales.astype(np.float32)
    row_chunk = max(1, min(m, SLAB_MAX_WEIGHTS // n))
    y = np.empty((x.shape[0], m), dtype=np.float32)
    for start in range(0, m, row_chunk):
        rows = slice(start, min(start + row_chunk, m))
        slab = centers[0][rep.codes[0][rows]]
        for s in range(1, rep.stages):
            slab += centers[s][rep.codes[s][rows]]
        grouped = slab.reshape(rows.stop - rows.start, n // group, group)
        grouped *= scales[rows][:, :, None]
        slab = grouped.reshape(rows.stop - rows.start, n)
        if stats is not None:
            stats.max_decoded_slab_bytes = max(
                stats.max_decoded_slab_bytes, slab.nbytes)
        if x.shape[0] == 1:
            y[0, rows] = slab @ x[0]
        else:
            y[:, rows] = x @ slab.T
    if stats is not None:
        stats.groups_processed += n // dim
    _finish_peak(stats, _peak_baseline)
    return y


def scaled_additive_kernel(
        x: np.ndarray, rep: ScaledAdditiveRepresentation,
        stats: KernelStats | None = None,
        *, limits: KernelLimits | None = None) -> np.ndarray:
    """Hybrid scaled-additive kernel (Feature 028): slab or lookup.

    Dispatch from measured medians (timed without tracemalloc):
    Feature 028 chose slab for batch > 1 with ``m < n`` from
    Pythia-70m shapes; Feature 030 measured slab slower than
    lookup on every Pythia-410m shape at batch 2..128, winning
    only on the small ``512 x 2048`` shape at batch 64, so slab
    is now restricted to batch > 1 with ``m <= 512 < n``. Both
    paths keep the dense weight unmaterialised and honour the
    same stats/limits.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    if os.environ.get("HPSI_NATIVE_KERNEL") == "1":
        native = scaled_additive_native_kernel(x, rep, stats,
                                               limits=limits)
        if native is not None:
            return native
    if x.shape[0] > 1 and m <= 512 < n:
        return scaled_additive_slab_kernel(x, rep, stats, limits=limits)
    return scaled_additive_lookup_kernel(x, rep, stats, limits=limits)


# -- opt-in native kernel (036 decode + 041 prefill wiring) -------------
# native/scaled_additive.c measured 1.24-10.86x vs the NumPy lookup at
# batch 1 (benchmarks/results/feature036.md) but was never wired into
# the production dispatch, leaving whole-model decode latency at the
# NumPy rate (G9 restriction: 1.6612x). The chunked-dense prefill
# variant (sa_dense_chunk, Feature 041) measured 1.19-14.94x vs the
# NumPy lookup at batch 64 on every Pythia-410m shape, yet dispatch
# still excluded batch > 1 -- so a 512-token prefill (Pythia-1B bench)
# never reached native code at all. Opt-in only via
# HPSI_NATIVE_KERNEL=1: batch 1 uses sa_kernel, batch >= 8 uses
# sa_dense_chunk (transient row-chunk decode, <= 4 MiB, never the
# whole dense weight; recorded as max_decoded_slab_bytes, dense
# bytes stay 0), batch 2..7 stays NumPy (036/040: native loses or is
# unmeasured there). Compiles the in-repo C source with the system cc
# on first use -- with -fopenmp/-ffast-math/-march=native when the
# compiler accepts them (the C OpenMP pragmas were previously inert
# under plain -O3; -ffast-math reassociation measured rel err ~1e-7
# in 041), falling back flag-set by flag-set to plain -O3 -- and
# caches per-representation contiguous codes + fp32 codebooks/scales
# (one extra codes copy resident per rep while enabled -- the RSS
# trade-off of the opt-in). Any failure (no cc, no source,
# compile/load error, missing symbol) returns None and the caller
# falls back to the NumPy kernel. Same codes/codebooks/scales; no
# format, rate or quality change.
# Transient decoded row-chunk cap for native prefill (041 measured
# chunk=256 rows / 1-4 MB); the chunk is also capped below m rows.
NATIVE_DENSE_MAX_WBUF_BYTES = 4 * 1024**2
_NATIVE_LIB = None
_NATIVE_FAILED = False
_NATIVE_REP_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _native_lib():
    global _NATIVE_LIB, _NATIVE_FAILED
    if _NATIVE_LIB is not None or _NATIVE_FAILED:
        return _NATIVE_LIB
    try:
        import ctypes
        import subprocess
        import tempfile
        from pathlib import Path
        src = (Path(__file__).resolve().parent.parent
               / "native" / "scaled_additive.c")
        if not src.is_file():
            raise OSError("native source missing")
        out = Path(tempfile.mkdtemp(prefix="hpsi-native-")) / "sa.so"
        cc = os.environ.get("CC", "cc")
        # Best flags first; a compiler/arch without OpenMP or
        # -march=native must degrade, not disable the kernel.
        for flags in (["-O3", "-march=native", "-ffast-math", "-fopenmp"],
                      ["-O3", "-ffast-math", "-fopenmp"],
                      ["-O3"]):
            try:
                subprocess.run(
                    [cc, *flags, "-shared", "-fPIC", str(src),
                     "-o", str(out)],
                    check=True, capture_output=True, timeout=120)
                break
            except Exception:
                continue
        else:
            raise OSError("native compile failed")
        lib = ctypes.CDLL(str(out))
        lib.sa_kernel.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 7
        lib.sa_kernel.restype = None
        if hasattr(lib, "sa_dense_chunk"):
            lib.sa_dense_chunk.argtypes = ([ctypes.c_void_p] * 6
                                           + [ctypes.c_int] * 8)
            lib.sa_dense_chunk.restype = None
        _NATIVE_LIB = lib
    except Exception:
        _NATIVE_FAILED = True
    return _NATIVE_LIB


def scaled_additive_native_kernel(
        x: np.ndarray, rep: ScaledAdditiveRepresentation,
        stats: KernelStats | None = None,
        *, limits: KernelLimits | None = None) -> np.ndarray | None:
    """Native C scaled-additive kernel, or None to fall back.

    Batch 1: lookup-table kernel (036). Batch >= 8: chunked-dense
    prefill (041) decoding at most ``NATIVE_DENSE_MAX_WBUF_BYTES``
    of transient row chunk at a time (and always < m rows, so the
    full dense weight never exists; the chunk is recorded in
    ``stats.max_decoded_slab_bytes`` like the slab kernel, and
    ``dense_weight_bytes_materialized`` stays 0). Batch 2..7 and
    any native failure return None for the NumPy path. Validation,
    limits and stats accounting match the NumPy kernels.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    batch = int(x.shape[0])
    if batch != 1 and batch < 8:
        return None
    _check_kernel_limits(limits, m, n, batch, stages=rep.stages)
    lib = _native_lib()
    if lib is None:
        return None
    chunk = 0
    if batch >= 8:
        if not hasattr(lib, "sa_dense_chunk"):
            return None
        chunk = max(1, min(256, NATIVE_DENSE_MAX_WBUF_BYTES // (4 * n),
                           m // 2))
        if chunk >= m:
            return None
    _peak_baseline = _start_peak(stats)
    cached = _NATIVE_REP_CACHE.get(rep)
    if cached is None:
        cached = (np.ascontiguousarray(rep.codes),
                  np.ascontiguousarray(rep.codebooks, dtype=np.float32),
                  np.ascontiguousarray(rep.scales, dtype=np.float32))
        _NATIVE_REP_CACHE[rep] = cached
    codes, cb, scales = cached
    x_c = np.ascontiguousarray(x, dtype=np.float32)
    y = np.empty((batch, m), dtype=np.float32)
    groups, k = n // rep.dim, int(rep.codebooks.shape[1])
    if batch == 1:
        table = np.empty(rep.stages * groups * k, dtype=np.float32)
        lib.sa_kernel(x_c.ctypes.data, codes.ctypes.data, cb.ctypes.data,
                      scales.ctypes.data, y.ctypes.data, table.ctypes.data,
                      1, m, n, rep.dim, rep.group, rep.stages, k)
        if stats is not None:
            stats.max_lookup_table_bytes = max(
                stats.max_lookup_table_bytes, table.nbytes)
    else:
        wbuf = np.empty(chunk * n, dtype=np.float32)
        lib.sa_dense_chunk(x_c.ctypes.data, codes.ctypes.data,
                           cb.ctypes.data, scales.ctypes.data,
                           y.ctypes.data, wbuf.ctypes.data,
                           batch, m, n, rep.dim, rep.group,
                           rep.stages, k, chunk)
        if stats is not None:
            stats.max_decoded_slab_bytes = max(
                stats.max_decoded_slab_bytes, wbuf.nbytes)
    if stats is not None:
        stats.groups_processed += groups
    _finish_peak(stats, _peak_baseline)
    return y


def decode_scaled_additive_reference(
        rep: ScaledAdditiveRepresentation) -> np.ndarray:
    """Test-only full decode. Never used on the HPSI kernel path."""
    rep._validate()
    m, n = rep.shape
    out = np.zeros((m, n // rep.dim, rep.dim), dtype=np.float32)
    for s in range(rep.stages):
        out += rep.codebooks[s].astype(np.float32)[rep.codes[s]]
    grouped = out.reshape(m, n // rep.group, rep.group)
    scales = rep.scales.astype(np.float32)
    return (grouped * scales[:, :, None]).reshape(m, n)


# -- metrics ----------------------------------------------------------------

def error_metrics(y: np.ndarray, y_ref: np.ndarray) -> dict[str, float]:
    """Held-out error metrics. Non-finite or mismatched inputs are an
    error, never a metric: NaN used to report cosine 1.0 (audit B-03),
    i.e. a perfect-looking score for a broken output."""
    _require_array(y, "y")
    _require_array(y_ref, "y_ref")
    if y.shape != y_ref.shape:
        raise ValueError(f"y shape {y.shape} != y_ref shape {y_ref.shape}")
    if y.size == 0:
        raise ValueError("y and y_ref must be non-empty")
    for name, arr in (("y", y), ("y_ref", y_ref)):
        if arr.dtype not in (np.float16, np.float32, np.float64):
            raise ValueError(f"{name} must be a float array, got {arr.dtype}")
        _check_finite(arr, name)
    y64 = y.astype(np.float64)
    ref = y_ref.astype(np.float64)
    # Feature 058: relative_l2/cosine are scale-invariant, but huge
    # finite inputs overflowed the norms to inf and NaN cosine was
    # clamped to a perfect-looking 1.0 (orthogonal 1e308 vectors).
    # Scale by the peak first; max_abs rescales back.
    peak_y = float(np.abs(y64).max())
    peak_ref = float(np.abs(ref).max())
    peak = max(peak_y, peak_ref)
    if peak == 0.0:
        return {"relative_l2": 0.0, "cosine": 1.0, "max_abs": 0.0}
    if peak_ref == 0.0:
        raise ValueError("relative error is undefined for a zero reference")
    # Feature 059: scaling both by the joint peak underflowed a tiny
    # nonzero reference to exactly zero next to a huge y (1e308 vs
    # 1e-320), raising "zero reference" for a defined metric. Cosine
    # scales each vector by its own peak; relative_l2 scales by the
    # reference peak (overflow to inf there is the true magnitude).
    ref_unit = ref / peak_ref
    denom = float(np.linalg.norm(ref_unit))
    if peak_y == 0.0:
        cos = 0.0
    else:
        y_unit = y64 / peak_y
        cos = float(
            (y_unit * ref_unit).sum()
            / (float(np.linalg.norm(y_unit)) * denom)
        )
    with np.errstate(over="ignore", invalid="ignore"):
        rel_diff = y64 / peak_ref - ref_unit
        # Feature 060: the norm squares rel_diff, overflowing to inf
        # even when relative_l2 itself is representable (y ~1e308
        # against ref ~1 gives ~1.4e308, not inf). Scale by the peak
        # of rel_diff first; overflow after rescaling is the true
        # magnitude.
        rel_peak = float(np.abs(rel_diff).max())
        if rel_peak == 0.0:
            relative = 0.0
        elif np.isinf(rel_peak):
            relative = float("inf")
        else:
            relative = float(
                np.linalg.norm(rel_diff / rel_peak) * rel_peak / denom)
    diff = y64 / peak - ref / peak
    # Feature 061: opposite-sign huge inputs make the true max_abs
    # unrepresentable (2e308); that overflow is the true magnitude
    # (inf), but it leaked a RuntimeWarning to callers.
    with np.errstate(over="ignore"):
        max_abs = float(np.abs(diff).max() * peak)
    return {
        "relative_l2": relative,
        "cosine": max(-1.0, min(1.0, cos)),
        "max_abs": max_abs,
    }


def code_usage_stats(
        rep: AdditiveRepresentation | CodebookRepresentation
        | ScaledCodebookRepresentation) -> dict:
    """Empirical code-usage entropy diagnostic (Feature 023).

    Read-only measurement of how much of the fixed log2(K)
    bits/code rate the actual code distribution wastes, per stage,
    plus dead (never-used) centers. The aggregate entropy floor is
    for independent per-stage entropy coding: it ignores cross-stage
    correlation (joint entropy <= sum of marginals), codebook/index
    overhead and random-access cost, so it diagnoses wasted rate
    without promising a format. O(codes) time, O(K) memory, off the
    kernel path; invariant to the transposed internal code layout.
    """
    if isinstance(rep, AdditiveRepresentation):
        k = int(rep.codebooks.shape[1])
        stage_codes = [rep.codes[s] for s in range(rep.stages)]
    elif isinstance(rep, (CodebookRepresentation,
                          ScaledCodebookRepresentation)):
        k = int(rep.codebook.shape[0])
        stage_codes = [rep.codes]
    else:
        raise ValueError(
            "rep must be an Additive, Codebook or ScaledCodebook "
            f"representation, got {type(rep).__name__}")
    rep._validate()
    fixed_bits = float(np.log2(k)) if k > 1 else 0.0
    stages = []
    for codes in stage_codes:
        counts = np.bincount(codes.ravel().astype(np.int64),
                             minlength=k).astype(np.float64)
        total = float(counts.sum())
        used = counts[counts > 0]
        probs = used / total
        entropy = float(-(probs * np.log2(probs)).sum())
        stages.append({
            "codes": int(total),
            "k": k,
            "used_centers": int(used.size),
            "dead_centers": int(k - used.size),
            "entropy_bits_per_code": entropy,
            "fixed_bits_per_code": fixed_bits,
            "waste_bits_per_code": fixed_bits - entropy,
            "perplexity": float(2.0 ** entropy),
        })
    entropy_sum = sum(s["entropy_bits_per_code"] for s in stages)
    fixed_sum = fixed_bits * len(stages)
    return {
        "stages": stages,
        "dim": int(rep.dim),
        "fixed_bits_per_weight": fixed_sum / rep.dim,
        "entropy_floor_bits_per_weight": entropy_sum / rep.dim,
        "waste_bits_per_weight": (fixed_sum - entropy_sum) / rep.dim,
    }


def _entropy_from_counts(counts: np.ndarray) -> tuple[float, int]:
    """Plug-in entropy (bits) and occupied-bin count from counts."""
    total = float(counts.sum())
    used = counts[counts > 0].astype(np.float64)
    probs = used / total
    return float(-(probs * np.log2(probs)).sum()), int(used.size)


def joint_code_usage_stats(rep: AdditiveRepresentation) -> dict:
    """Adjacent-stage joint code-usage entropy diagnostic (026).

    Read-only extension of ``code_usage_stats`` (023): for each pair
    of adjacent stages it measures the plug-in joint entropy,
    conditional entropy H(s+1|s) and mutual information between the
    two code streams at the same subvector position, plus a
    first-order Miller-Madow bias correction
    ``(m - 1) / (2 * N * ln 2)`` with ``m`` occupied bins. The
    plug-in estimator understates joint entropy (and overstates MI)
    when samples are scarce against the K^2 joint bins, so both raw
    and corrected values are reported and the corrected MI is not
    clamped: a negative value reads as no evidence of correlation
    above estimator bias. The correction itself is only a
    first-order approximation in the sparse regime.

    Aggregates compare the independent per-stage floor (023) with
    an adjacent Markov-chain floor ``H(s0) + sum H(s+1|s)``; the
    difference is the extra rate adjacent joint entropy coding
    could in principle recover. Non-adjacent dependence, codebook /
    index / entropy-model overhead and random-access cost are
    ignored: this diagnoses wasted rate without promising a
    format. O(codes) time per pair, O(K^2) counting memory, off
    the kernel path; the internal transposed code layout applies
    identically to every stage, so flattened positions align.
    """
    if not isinstance(rep, AdditiveRepresentation):
        raise ValueError(
            "rep must be an AdditiveRepresentation, got "
            f"{type(rep).__name__}")
    rep._validate()
    k = int(rep.codebooks.shape[1])
    stage_codes = [rep.codes[s].ravel().astype(np.int64)
                   for s in range(rep.stages)]
    marginals = []
    for codes in stage_codes:
        counts = np.bincount(codes, minlength=k).astype(np.float64)
        entropy, used = _entropy_from_counts(counts)
        marginals.append((entropy, used))
    pairs = []
    for s in range(rep.stages - 1):
        a, b = stage_codes[s], stage_codes[s + 1]
        n = int(a.size)
        joint_counts = np.bincount(
            a * k + b, minlength=k * k).astype(np.float64)
        joint_h, joint_used = _entropy_from_counts(joint_counts)
        h_a, used_a = marginals[s]
        h_b, used_b = marginals[s + 1]
        denom = 2.0 * n * float(np.log(2.0))
        joint_h_mm = joint_h + (joint_used - 1) / denom
        h_a_mm = h_a + (used_a - 1) / denom
        h_b_mm = h_b + (used_b - 1) / denom
        mi = h_a + h_b - joint_h
        mi_mm = h_a_mm + h_b_mm - joint_h_mm
        pairs.append({
            "stages": [s, s + 1],
            "samples": n,
            "joint_bins_total": k * k,
            "joint_bins_used": joint_used,
            "entropy_a_bits_per_code": h_a,
            "entropy_b_bits_per_code": h_b,
            "joint_entropy_bits_per_code": joint_h,
            "joint_entropy_mm_bits_per_code": joint_h_mm,
            "conditional_entropy_bits_per_code": joint_h - h_a,
            "conditional_entropy_mm_bits_per_code":
                joint_h_mm - h_a_mm,
            "mutual_information_bits_per_code": mi,
            "mutual_information_mm_bits_per_code": mi_mm,
        })
    independent = sum(h for h, _ in marginals)
    independent_mm = sum(
        h + (used - 1) / (2.0 * int(stage_codes[0].size)
                          * float(np.log(2.0)))
        for h, used in marginals)
    chain = marginals[0][0] + sum(
        p["conditional_entropy_bits_per_code"] for p in pairs)
    chain_mm = independent_mm - sum(
        p["mutual_information_mm_bits_per_code"] for p in pairs)
    return {
        "pairs": pairs,
        "dim": int(rep.dim),
        "independent_floor_bits_per_weight": independent / rep.dim,
        "independent_floor_mm_bits_per_weight":
            independent_mm / rep.dim,
        "chain_floor_bits_per_weight": chain / rep.dim,
        "chain_floor_mm_bits_per_weight": chain_mm / rep.dim,
        "joint_gain_bits_per_weight":
            (independent - chain) / rep.dim,
        "joint_gain_mm_bits_per_weight":
            (independent_mm - chain_mm) / rep.dim,
    }
