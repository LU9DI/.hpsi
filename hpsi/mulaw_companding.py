"""Opt-in mu-law companding scalar quantization with LUT matvec (HPSI night94).

Standalone, stdlib-only, shadow slice. Nothing imports this module by
default; every entry point requires ``enabled=True`` exactly (``1`` is
rejected) and fails closed on invalid input.

Idea: weight blocks are usually bell-shaped (many small values, few
large). A uniform grid spends most codes on the tails. Mu-law
companding (the G.711 speech trick, applied here to weights) warps the
normalized range so codes are denser near zero:

    f(v)  = sign(v) * ln(1 + mu*|v|) / ln(1 + mu)      (compress)
    f^-1  = sign(f) * ((1 + mu)^|f| - 1) / mu          (expand)

``mu = 0`` is the exact identity limit, i.e. plain uniform quantization,
so the uniform baseline is a special case of the same format. ``mu`` is
chosen per tensor on a calibration split from a fixed grid, and only
accepted if it beats uniform by a margin on calibration; otherwise the
encoder falls back to ``mu = 0`` (uniform). That guard is what makes
the format safe on distributions where companding hurts (uniform,
bimodal): calibration simply refuses it.

Storage per block of ``block_size`` weights: ``bits`` per weight for the
codes plus one fp16 scale. ``mu`` is one small index per tensor.
Decoding never materializes the dense matrix: a ``2**bits``-entry LUT
per (bits, mu) maps code -> normalized value, and the matvec streams
rows of codes, multiplying ``lut[code] * scale * x[j]`` on the fly.
``dense_materialized`` is reported as 0 by construction.

No quality/PPL/latency claim: synthetic evidence only, in the companion
benchmark. Downloaded bytes: 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "MU_GRID",
    "EncodedBlock",
    "EncodedTensor",
    "compand",
    "expand",
    "build_lut",
    "encode_block",
    "decode_block",
    "select_mu",
    "encode_tensor",
    "matvec_codes",
    "bits_per_weight",
]

# Fixed calibration grid. Index into this tuple is what gets stored
# per tensor (4 bits cover all 11 entries).
MU_GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 11.0, 15.0, 23.0, 31.0)

_ALLOWED_BITS = (2, 3, 4, 5, 6, 8)
_MAX_BLOCK = 1 << 20


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise ValueError("mu-law companding is opt-in: pass enabled=True exactly")


def _check_bits(bits: object) -> int:
    if type(bits) is not int or bits not in _ALLOWED_BITS:
        raise ValueError(f"bits must be one of {_ALLOWED_BITS}")
    return bits


def _check_mu(mu: object) -> float:
    if type(mu) not in (int, float) or isinstance(mu, bool):
        raise ValueError("mu must be a real number")
    mu_f = float(mu)
    if not math.isfinite(mu_f) or mu_f < 0.0:
        raise ValueError("mu must be finite and >= 0")
    return mu_f


def _check_finite_seq(values, name: str) -> list[float]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of finite numbers")
    try:
        out = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a sequence of finite numbers") from exc
    if any(isinstance(v, bool) for v in values):
        raise ValueError(f"{name} must not contain booleans")
    if not all(math.isfinite(v) for v in out):
        raise ValueError(f"{name} must contain only finite numbers")
    return out


def compand(v: float, mu: float) -> float:
    """Compress normalized v in [-1, 1] toward the tails (denser near 0)."""
    mu = _check_mu(mu)
    if not math.isfinite(v) or not -1.0 <= v <= 1.0:
        raise ValueError("v must be finite and in [-1, 1]")
    if mu == 0.0:
        return float(v)
    return math.copysign(math.log1p(mu * abs(v)) / math.log1p(mu), v)


def expand(f: float, mu: float) -> float:
    """Inverse of compand()."""
    mu = _check_mu(mu)
    if not math.isfinite(f) or not -1.0 <= f <= 1.0:
        raise ValueError("f must be finite and in [-1, 1]")
    if mu == 0.0:
        return float(f)
    return math.copysign(((1.0 + mu) ** abs(f) - 1.0) / mu, f)


def build_lut(bits: int, mu: float, *, enabled: bool = False) -> tuple[float, ...]:
    """Code -> normalized dequantized value, length 2**bits."""
    _require_enabled(enabled)
    bits = _check_bits(bits)
    mu = _check_mu(mu)
    levels = 1 << bits
    return tuple(
        expand(-1.0 + 2.0 * code / (levels - 1), mu) for code in range(levels)
    )


@dataclass(frozen=True)
class EncodedBlock:
    codes: tuple[int, ...]
    scale: float
    bits: int
    mu: float


@dataclass(frozen=True)
class EncodedTensor:
    blocks: tuple[EncodedBlock, ...]
    rows: int
    cols: int
    block_size: int
    bits: int
    mu: float
    mu_index: int


def encode_block(
    values,
    bits: int,
    mu: float,
    *,
    enabled: bool = False,
) -> EncodedBlock:
    """Encode one block; scale = max|x| (0.0 for an exact all-zero block)."""
    _require_enabled(enabled)
    bits = _check_bits(bits)
    mu = _check_mu(mu)
    vals = _check_finite_seq(values, "values")
    if not vals:
        raise ValueError("values must be non-empty")
    if len(vals) > _MAX_BLOCK:
        raise ValueError("block too large")
    scale = max(abs(v) for v in vals)  # 0.0 == exact all-zero block
    levels = 1 << bits
    codes = []
    for v in vals:
        f = compand(v / scale, mu) if scale else 0.0
        code = round((f + 1.0) / 2.0 * (levels - 1))
        codes.append(min(levels - 1, max(0, code)))
    return EncodedBlock(codes=tuple(codes), scale=scale, bits=bits, mu=mu)


def decode_block(block: EncodedBlock, *, enabled: bool = False) -> list[float]:
    _require_enabled(enabled)
    if not isinstance(block, EncodedBlock):
        raise ValueError("block must be an EncodedBlock")
    lut = build_lut(block.bits, block.mu, enabled=True)
    if not math.isfinite(block.scale) or block.scale < 0:
        raise ValueError("block scale must be finite and >= 0")
    out = []
    for code in block.codes:
        if type(code) is not int or not 0 <= code < len(lut):
            raise ValueError("code out of range")
        out.append(lut[code] * block.scale)
    return out


def _mse_for_mu(values: list[float], bits: int, mu: float, block_size: int) -> float:
    total = 0.0
    for i in range(0, len(values), block_size):
        chunk = values[i : i + block_size]
        block = encode_block(chunk, bits, mu, enabled=True)
        decoded = decode_block(block, enabled=True)
        total += sum((a - b) ** 2 for a, b in zip(chunk, decoded))
    return total / len(values)


def select_mu(
    calibration,
    bits: int,
    *,
    block_size: int = 64,
    min_improvement: float = 0.02,
    enabled: bool = False,
) -> tuple[float, dict]:
    """Pick mu on calibration data; fall back to 0 unless it clearly wins.

    Returns (mu, report) where report carries the calibration MSE for
    every grid point, so a refusal is auditable, not silent.
    """
    _require_enabled(enabled)
    bits = _check_bits(bits)
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive int")
    if not math.isfinite(min_improvement) or not 0.0 <= min_improvement < 1.0:
        raise ValueError("min_improvement must be in [0, 1)")
    vals = _check_finite_seq(calibration, "calibration")
    if len(vals) < block_size:
        raise ValueError("calibration must cover at least one full block")
    mses = {mu: _mse_for_mu(vals, bits, mu, block_size) for mu in MU_GRID}
    best_mu = min(MU_GRID, key=lambda m: mses[m])
    uniform_mse = mses[0.0]
    accepted = (
        best_mu > 0.0
        and uniform_mse > 0.0
        and mses[best_mu] <= uniform_mse * (1.0 - min_improvement)
    )
    chosen = best_mu if accepted else 0.0
    report = {
        "calibration_mse_by_mu": {str(m): mses[m] for m in MU_GRID},
        "best_mu": best_mu,
        "chosen_mu": chosen,
        "accepted": accepted,
        "min_improvement": min_improvement,
    }
    return chosen, report


def encode_tensor(
    rows,
    bits: int,
    mu: float,
    *,
    block_size: int = 64,
    enabled: bool = False,
) -> EncodedTensor:
    """Encode a row-major matrix; blocks never cross a row boundary."""
    _require_enabled(enabled)
    bits = _check_bits(bits)
    mu = _check_mu(mu)
    if mu not in MU_GRID:
        raise ValueError("mu must come from MU_GRID so its index can be stored")
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive int")
    if isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("rows must be a non-empty sequence of rows")
    matrix = [_check_finite_seq(r, "row") for r in rows]
    cols = len(matrix[0])
    if cols == 0 or any(len(r) != cols for r in matrix):
        raise ValueError("rows must be non-empty and rectangular")
    blocks = []
    for row in matrix:
        for i in range(0, cols, block_size):
            blocks.append(encode_block(row[i : i + block_size], bits, mu, enabled=True))
    return EncodedTensor(
        blocks=tuple(blocks),
        rows=len(matrix),
        cols=cols,
        block_size=block_size,
        bits=bits,
        mu=mu,
        mu_index=MU_GRID.index(mu),
    )


def matvec_codes(tensor: EncodedTensor, x, *, enabled: bool = False) -> dict:
    """y = W x streaming over codes via the LUT; dense W never exists."""
    _require_enabled(enabled)
    if not isinstance(tensor, EncodedTensor):
        raise ValueError("tensor must be an EncodedTensor")
    vec = _check_finite_seq(x, "x")
    if len(vec) != tensor.cols:
        raise ValueError("x length must equal tensor cols")
    lut = build_lut(tensor.bits, tensor.mu, enabled=True)
    blocks_per_row = math.ceil(tensor.cols / tensor.block_size)
    if len(tensor.blocks) != tensor.rows * blocks_per_row:
        raise ValueError("tensor block count inconsistent with shape")
    y = []
    for r in range(tensor.rows):
        acc = 0.0
        for b in range(blocks_per_row):
            block = tensor.blocks[r * blocks_per_row + b]
            base = b * tensor.block_size
            if block.bits != tensor.bits or block.mu != tensor.mu:
                raise ValueError("block bits/mu inconsistent with tensor")
            if not math.isfinite(block.scale) or block.scale < 0:
                raise ValueError("block scale must be finite and >= 0")
            for j, code in enumerate(block.codes):
                if type(code) is not int or not 0 <= code < len(lut):
                    raise ValueError("code out of range")
                acc += lut[code] * block.scale * vec[base + j]
        y.append(acc)
    return {"y": y, "dense_materialized": 0, "lut_entries": len(lut)}


def bits_per_weight(tensor: EncodedTensor, *, enabled: bool = False) -> float:
    """Codes + one fp16 scale per block + 4-bit mu index per tensor."""
    _require_enabled(enabled)
    if not isinstance(tensor, EncodedTensor):
        raise ValueError("tensor must be an EncodedTensor")
    weights = tensor.rows * tensor.cols
    total_bits = weights * tensor.bits + len(tensor.blocks) * 16 + 4
    return total_bits / weights
