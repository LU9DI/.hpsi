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

NumPy is an optional dependency (``bench``/``codec`` extras in
pyproject.toml); the container core in format/writer/reader remains
stdlib-only and importable without NumPy.
"""

from __future__ import annotations

import tracemalloc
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

def fp16_kernel(x: np.ndarray, w16: np.ndarray) -> np.ndarray:
    _require_array(w16, "w16")
    if w16.ndim != 2 or w16.shape[0] < 1 or w16.shape[1] < 1:
        raise ValueError(f"w16 must be a non-empty 2-D matrix, got {w16.shape}")
    _check_fp16(w16, "w16")
    _check_input(x, int(w16.shape[1]))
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


def quantize_int(w: np.ndarray, bits: int, group: int = INT_GROUP) -> IntRepresentation:
    bits = _require_int(bits, "bits")
    group = _require_int(group, "group")
    if bits not in (2, 4):
        raise ValueError("bits must be 2 or 4")
    m, n = _check_weight_matrix(w)
    if group < 1 or n % group or (n * bits) % 8:
        raise ValueError("n must be divisible by group and pack evenly")
    qmax = 2 ** (bits - 1) - 1
    grouped = w.reshape(m, n // group, group)
    maxabs = np.abs(grouped).max(axis=2)
    # MSE-optimal scale per group: search alpha * maxabs/qmax. A naive
    # maxabs scale is especially poor at INT2 (step = group max).
    alphas = np.linspace(0.2, 1.0, 41, dtype=np.float32)
    base = np.where(maxabs > 0, maxabs / qmax, 1.0).astype(np.float32)
    scales = base.copy()
    for s in range(0, m, 64):
        chunk = grouped[s:s + 64]                                # r,g,group
        cand = base[s:s + 64][:, :, None] * alphas               # r,g,a
        q = np.clip(np.rint(chunk[:, :, None, :] / cand[:, :, :, None]),
                    -qmax - 1, qmax)
        mse = ((q * cand[:, :, :, None] - chunk[:, :, None, :]) ** 2).mean(axis=3)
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


def int_kernel(x: np.ndarray, rep: IntRepresentation, row_chunk: int = 256) -> np.ndarray:
    rep._validate()
    row_chunk = _require_int(row_chunk, "row_chunk")
    if row_chunk < 1:
        raise ValueError("row_chunk must be >= 1")
    m, n = rep.shape
    _check_input(x, n)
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


def train_codebook(
    w: np.ndarray,
    k: int = CODEBOOK_K,
    dim: int = CODEBOOK_DIM,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
) -> np.ndarray:
    """Deterministic seeded Lloyd k-means on weight subvectors."""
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
    init_idx = rng.choice(sample.shape[0], size=k, replace=False)
    centers = sample[init_idx].copy()
    for _ in range(iterations):
        # assign in chunks: ||a-b||^2 via matmul
        labels = np.empty(sample.shape[0], dtype=np.int32)
        center_sq = (centers ** 2).sum(axis=1)
        for s in range(0, sample.shape[0], 16384):
            chunk = sample[s:s + 16384]
            dist = (chunk ** 2).sum(axis=1)[:, None] - 2.0 * chunk @ centers.T + center_sq
            labels[s:s + 16384] = np.argmin(dist, axis=1)
        new = centers.copy()
        for j in range(k):
            members = sample[labels == j]
            if len(members):
                new[j] = members.mean(axis=0)
            else:
                # deterministic reseed: sample point farthest from its center
                d = ((sample - centers[labels]) ** 2).sum(axis=1)
                new[j] = sample[int(np.argmax(d))]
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
    codes = np.empty(sub.shape[0], dtype=np.uint8)
    center_sq = (centers ** 2).sum(axis=1)
    for s in range(0, sub.shape[0], 131072):
        chunk = sub[s:s + 131072]
        dist = (chunk ** 2).sum(axis=1)[:, None] - 2.0 * chunk @ centers.T + center_sq
        codes[s:s + 131072] = np.argmin(dist, axis=1).astype(np.uint8)
    return CodebookRepresentation(codes.reshape(m, n // dim), codebook16, (m, n), dim)


@dataclass
class KernelStats:
    dense_weight_bytes_materialized: int = 0
    max_decoded_slab_bytes: int = 0
    groups_processed: int = 0
    peak_incremental_bytes: int = 0
    max_lookup_table_bytes: int = 0


def codebook_kernel(x: np.ndarray, rep: CodebookRepresentation,
                    stats: KernelStats | None = None) -> np.ndarray:
    """Direct compute: decode one m x dim slab per input group, accumulate.

    Never allocates an m x n array. ``stats`` records the largest decoded
    slab and tracemalloc peak incremental allocation during the kernel.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    dim = rep.dim
    centers = rep.codebook.astype(np.float32)  # K x dim, small
    y = np.zeros((x.shape[0], m), dtype=np.float32)
    tracing = tracemalloc.is_tracing()
    if tracing:
        tracemalloc.clear_traces()  # resets peak; pre-existing allocs untraced
    for g in range(n // dim):
        slab = centers[rep.codes[:, g]]              # m x dim decoded slab
        if stats is not None:
            stats.max_decoded_slab_bytes = max(stats.max_decoded_slab_bytes, slab.nbytes)
            stats.groups_processed += 1
        y += x[:, g * dim:(g + 1) * dim] @ slab.T
    if stats is not None and tracing:
        _, peak = tracemalloc.get_traced_memory()
        stats.peak_incremental_bytes = peak
    return y


def codebook_lookup_kernel(x: np.ndarray, rep: CodebookRepresentation,
                           stats: KernelStats | None = None) -> np.ndarray:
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
    dim = rep.dim
    tracing = tracemalloc.is_tracing()
    if tracing:
        # Reset before allocating yt so the reported peak includes it;
        # pre-existing allocations (incl. the codes layout) stay untraced.
        tracemalloc.clear_traces()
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
    if stats is not None and tracing:
        _, peak = tracemalloc.get_traced_memory()
        stats.peak_incremental_bytes = peak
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


def normalize_groups(w: np.ndarray, group: int = SCALE_GROUP) -> np.ndarray:
    """Divide each (row, group) of ``w`` by its RMS; zero groups stay zero.

    Encoder-side only. The normalized matrix has per-group RMS 1, so a
    codebook trained on it specializes on subvector shape rather than
    magnitude; magnitudes are restored by fitted scales (FR-002/003).
    """
    group = _require_int(group, "group")
    m, n = _check_weight_matrix(w)
    if group < 1 or n % group:
        raise ValueError("group must be >= 1 and divide n")
    grouped = w.reshape(m, n // group, group)
    rms = np.sqrt((grouped.astype(np.float64) ** 2).mean(axis=2))
    safe = np.where(rms > 0, rms, 1.0)
    return (grouped / safe[:, :, None].astype(np.float32)).reshape(m, n)


def fit_group_scales(w: np.ndarray, rep: CodebookRepresentation,
                     group: int = SCALE_GROUP) -> ScaledCodebookRepresentation:
    """Least-squares optimal per-(row, group) scale for a codebook rep.

    ``s = <w, ŵ> / <ŵ, ŵ>`` per group over the unscaled decode ŵ, so
    fitted scales never increase per-group weight MSE before fp16
    storage rounding (s=1 is feasible); a zero denominator (ŵ group
    all zero) yields the neutral scale 1.0. Decodes in row chunks, so
    no dense ``m x n`` decode exists even encoder-side.
    """
    rep._validate()
    group = _require_int(group, "group")
    m, n = rep.shape
    _check_weight_matrix(w)
    if w.shape != (m, n):
        raise ValueError("w shape must match representation shape")
    _check_scale_group(n, rep.dim, group)
    centers = rep.codebook.astype(np.float32)
    scales = np.ones((m, n // group), dtype=np.float32)
    for start in range(0, m, 256):
        rows = slice(start, min(start + 256, m))
        decoded = centers[rep.codes[rows]].reshape(-1, n)
        wg = w[rows].reshape(-1, n // group, group).astype(np.float64)
        dg = decoded.reshape(-1, n // group, group).astype(np.float64)
        denom = (dg * dg).sum(axis=2)
        numer = (wg * dg).sum(axis=2)
        scales[rows] = np.where(denom > 0, numer / np.where(denom > 0, denom, 1.0),
                                1.0).astype(np.float32)
    return ScaledCodebookRepresentation(
        rep.codes, rep.codebook, scales.astype(np.float16), (m, n),
        dim=rep.dim, group=group)


def scaled_codebook_lookup_kernel(
        x: np.ndarray, rep: ScaledCodebookRepresentation,
        stats: KernelStats | None = None) -> np.ndarray:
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
    dim, group = rep.dim, rep.group
    tracing = tracemalloc.is_tracing()
    if tracing:
        tracemalloc.clear_traces()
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
    if stats is not None and tracing:
        _, peak = tracemalloc.get_traced_memory()
        stats.peak_incremental_bytes = peak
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
    for s in range(0, sub.shape[0], 131072):
        chunk = sub[s:s + 131072]
        dist = (chunk ** 2).sum(axis=1)[:, None] - 2.0 * chunk @ centers.T + center_sq
        codes[s:s + 131072] = np.argmin(dist, axis=1).astype(np.uint8)
    return codes


def train_additive_codebooks(
    w: np.ndarray,
    stages: int,
    dim: int = ADDITIVE_DIM,
    k: int = CODEBOOK_K,
    sample_size: int = 65536,
    iterations: int = 25,
    seed: int = SEED_CODEBOOK,
) -> np.ndarray:
    """Greedy residual training: stage s fits the residual of stages < s.

    Encoder-side only; holds one dense fp32 residual copy. Returns fp16
    codebooks of shape (stages, K, dim). Stage seeds are ``seed + stage``.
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
                                    iterations=iterations, seed=seed + stage)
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
        for _ in range(refinement_passes):
            for s in range(stages):
                approx -= centers[s][chunk_codes[s]]
                chunk_codes[s] = _nearest_codes(chunk - approx, centers[s])
                approx += centers[s][chunk_codes[s]]
        codes[:, start:start + chunk.shape[0]] = chunk_codes
    return AdditiveRepresentation(
        codes.reshape(stages, m, n // dim), codebooks16, (m, n), dim)


def additive_kernel(x: np.ndarray, rep: AdditiveRepresentation,
                    stats: KernelStats | None = None) -> np.ndarray:
    """Direct compute: sum stage slabs per input group, accumulate.

    Never allocates an m x n array; the largest decoded slab is m x dim.
    """
    rep._validate()
    m, n = rep.shape
    _check_input(x, n)
    dim = rep.dim
    centers = [rep.codebooks[s].astype(np.float32) for s in range(rep.stages)]
    y = np.zeros((x.shape[0], m), dtype=np.float32)
    tracing = tracemalloc.is_tracing()
    if tracing:
        tracemalloc.clear_traces()  # resets peak; pre-existing allocs untraced
    for g in range(n // dim):
        slab = centers[0][rep.codes[0, :, g]].copy()   # m x dim decoded slab
        for s in range(1, rep.stages):
            slab += centers[s][rep.codes[s, :, g]]
        if stats is not None:
            stats.max_decoded_slab_bytes = max(stats.max_decoded_slab_bytes, slab.nbytes)
            stats.groups_processed += 1
        y += x[:, g * dim:(g + 1) * dim] @ slab.T
    if stats is not None and tracing:
        _, peak = tracemalloc.get_traced_memory()
        stats.peak_incremental_bytes = peak
    return y


def additive_lookup_kernel(x: np.ndarray, rep: AdditiveRepresentation,
                           stats: KernelStats | None = None) -> np.ndarray:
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
    dim = rep.dim
    tracing = tracemalloc.is_tracing()
    if tracing:
        # Reset before allocating yt so the reported peak includes it;
        # pre-existing allocations (incl. the codes layout) stay untraced.
        tracemalloc.clear_traces()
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
    if stats is not None and tracing:
        _, peak = tracemalloc.get_traced_memory()
        stats.peak_incremental_bytes = peak
    return np.ascontiguousarray(yt.T)


def decode_additive_reference(rep: AdditiveRepresentation) -> np.ndarray:
    """Test-only full decode. Never used on the HPSI kernel path."""
    rep._validate()
    m, n = rep.shape
    out = np.zeros((m, n // rep.dim, rep.dim), dtype=np.float32)
    for s in range(rep.stages):
        out += rep.codebooks[s].astype(np.float32)[rep.codes[s]]
    return out.reshape(m, n)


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
    diff = y64 - ref
    denom = float(np.linalg.norm(ref))
    y_norm = float(np.linalg.norm(y64))
    if denom == 0.0:
        if y_norm != 0.0:
            raise ValueError("relative error is undefined for a zero reference")
        return {"relative_l2": 0.0, "cosine": 1.0, "max_abs": 0.0}
    cos = float((y64 * ref).sum() / (y_norm * denom)) if y_norm else 0.0
    return {
        "relative_l2": float(np.linalg.norm(diff) / denom),
        "cosine": max(-1.0, min(1.0, cos)),
        "max_abs": float(np.abs(diff).max()),
    }
