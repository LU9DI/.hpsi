"""Case matrix and hand computations for the B2.2 differential validation.

The accepted cases are described here so both the Rust side (`examples/lookup_cases.rs`,
which runs the kernel) and the Python side (`test_lookup_b22_differential.py`, which
decodes independently) work from the same declaration.

`EXPECTED_BITS` is a third opinion for the precision cases: a direct computation on the
intended centroid values, with each addition rounded to f32, that never looks at the
selector stream. It exists so a defect shared by the kernel and the byte-level reference
(they both decode the same selectors) still has something to answer to.
"""

from __future__ import annotations

import struct

import numpy as np

GROUP = 8
CODEBOOK_SIZE = 16
F32_MAX = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]


def bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def fbits(values: list[float]) -> list[int]:
    return [bits(value) for value in values]


def stages_f32(values: list[float]) -> float:
    """Sum values the way the contract does: f32 at every step, starting from stage 0."""
    with np.errstate(over="ignore"):
        total = np.float32(values[0])
        for value in values[1:]:
            total = np.float32(total + np.float32(value))
    return float(total)


# ---------------------------------------------------------------------------
# Handcrafted fixtures

def codebook_with_dim0(*stage_values: float) -> list[int]:
    """A codebook where centroid 0 of stage `s` has `stage_values[s]` at dimension 0.

    Every other centroid and dimension is exactly 0.0, so a selector stream of zero
    bytes decodes to `stage_values[s]` at every group's first column and to zero
    everywhere else.
    """
    bits_out = [0] * (len(stage_values) * CODEBOOK_SIZE * GROUP)
    for stage, value in enumerate(stage_values):
        bits_out[(stage * CODEBOOK_SIZE + 0) * GROUP + 0] = bits(value)
    return bits_out


def zero_selectors(rows: int, cols: int, codebooks: int) -> str:
    return "00" * (rows * (cols // GROUP) * codebooks // 2)


def dense_selectors(rows: int, cols: int, codebooks: int) -> str:
    """A stream that visits every one of the 16 codes at every stage."""
    groups = cols // GROUP
    stream = bytearray(rows * groups * codebooks // 2)
    for row in range(rows):
        for group in range(groups):
            for stage in range(codebooks):
                index = (row * groups + group) * codebooks + stage
                code = (row * 5 + group * 3 + stage * 7) % CODEBOOK_SIZE
                if index % 2 == 0:
                    stream[index // 2] = (stream[index // 2] & 0xF0) | code
                else:
                    stream[index // 2] = (stream[index // 2] & 0x0F) | (code << 4)
    return stream.hex()


# ---------------------------------------------------------------------------
# Cases

CASES: list[dict] = [
    # Codebook counts, all four stages.
    {"name": "codebooks-1-cols-16", "rows": 8, "cols": 16, "codebooks": 1,
     "ids": [0, 7, 3, 3, 1]},
    {"name": "codebooks-2-cols-64", "rows": 8, "cols": 64, "codebooks": 2,
     "ids": [0, 7, 4], "matvec": True},
    {"name": "codebooks-3-cols-48", "rows": 8, "cols": 48, "codebooks": 3,
     "ids": [0, 5, 7], "matvec": True},
    {"name": "codebooks-4-cols-128", "rows": 8, "cols": 128, "codebooks": 4,
     "ids": [0, 2, 7], "matvec": True},

    # Embedding widths.
    {"name": "cols-512-codebooks-1", "rows": 8, "cols": 512, "codebooks": 1,
     "ids": [0, 7, 5], "matvec": True},
    {"name": "cols-1024-codebooks-2", "rows": 6, "cols": 1024, "codebooks": 2,
     "ids": [0, 5]},
    {"name": "cols-2048-codebooks-1", "rows": 4, "cols": 2048, "codebooks": 1,
     "ids": [0, 3]},

    # Batch sizes, including the odd ones.
    {"name": "batch-1", "rows": 64, "cols": 32, "codebooks": 1, "ids": [0]},
    {"name": "batch-2", "rows": 64, "cols": 32, "codebooks": 1, "ids": [0, 63]},
    {"name": "batch-3-odd", "rows": 64, "cols": 32, "codebooks": 1, "ids": [1, 2, 3]},
    {"name": "batch-7", "rows": 64, "cols": 32, "codebooks": 1,
     "ids": [0, 9, 3, 63, 31, 32, 0]},
    {"name": "batch-64", "rows": 64, "cols": 32, "codebooks": 1,
     "ids": list(range(64))},
    {"name": "batch-512", "rows": 512, "cols": 32, "codebooks": 1,
     "ids": [(index * 37) % 512 for index in range(512)]},
    {"name": "batch-4096", "rows": 4096, "cols": 16, "codebooks": 1,
     "ids": [(index * 4051) % 4096 for index in range(4096)]},

    # Boundaries inside one batch.
    {"name": "first-and-last-id", "rows": 40, "cols": 32, "codebooks": 1,
     "ids": [0, 39, 39, 0]},
    {"name": "repeated-ids", "rows": 16, "cols": 32, "codebooks": 1,
     "ids": [5, 5, 5, 0, 5]},

    # Selector-space coverage with handcrafted codebooks.
    {"name": "sparse-codes-code-0", "rows": 6, "cols": 32, "codebooks": 2,
     "codebook_bits": codebook_with_dim0(0.5, 0.25),
     "selectors_hex": zero_selectors(6, 32, 2), "ids": [0, 5]},
    {"name": "sparse-codes-code-15", "rows": 6, "cols": 32, "codebooks": 2,
     "codebook_bits": codebook_with_dim0(0.5, 0.25),
     "selectors_hex": "ff" * (6 * (32 // GROUP) * 2 // 2), "ids": [0, 5]},
    {"name": "all-codes-dense", "rows": 8, "cols": 64, "codebooks": 2,
     "codebook_bits": [
         bits((index * 0.125) if index % 7 else -(index * 0.0625))
         for index in range(2 * CODEBOOK_SIZE * GROUP)
     ],
     "selectors_hex": dense_selectors(8, 64, 2), "ids": [0, 1, 2, 3, 7], "matvec": True},

    # Container path: block boundaries, one row per block, wide batch.
    {"name": "container-block-boundary", "kind": "container", "rows": 16, "cols": 32,
     "codebooks": 1, "block_rows": 4, "ids": [3, 4, 7, 8, 15, 0], "matvec": False},
    {"name": "container-block-rows-1", "kind": "container", "rows": 8, "cols": 16,
     "codebooks": 1, "block_rows": 1, "ids": [0, 1, 7, 3]},
    {"name": "container-wide-batch", "kind": "container", "rows": 256, "cols": 64,
     "codebooks": 2, "block_rows": 8, "ids": [(index * 97) % 256 for index in range(256)]},

    # Refusals: every one of these must fail with a stable message and no panic.
    {"name": "refused-odd-selectors-per-row", "rows": 4, "cols": 8, "codebooks": 1,
     "codebook_bits": [0] * (CODEBOOK_SIZE * GROUP), "selectors_hex": "0000",
     "ids": [0]},
    {"name": "refused-cols-not-multiple-of-8", "rows": 4, "cols": 20, "codebooks": 1,
     "codebook_bits": [0] * (CODEBOOK_SIZE * GROUP), "selectors_hex": "",
     "ids": [0]},
    {"name": "refused-codebook-count-0", "rows": 4, "cols": 16, "codebooks": 0,
     "codebook_bits": [], "selectors_hex": "", "ids": [0]},
    {"name": "refused-codebook-count-5", "rows": 4, "cols": 16, "codebooks": 5,
     "codebook_bits": [0] * (5 * CODEBOOK_SIZE * GROUP), "selectors_hex": "00000000",
     "ids": [0]},
    {"name": "refused-id-equals-rows", "rows": 4, "cols": 16, "codebooks": 1,
     "codebook_bits": [0] * (CODEBOOK_SIZE * GROUP), "selectors_hex": "00000000",
     "ids": [4]},
    {"name": "refused-id-u32-max", "rows": 4, "cols": 16, "codebooks": 1,
     "codebook_bits": [0] * (CODEBOOK_SIZE * GROUP), "selectors_hex": "00000000",
     "ids": [4294967295]},
    {"name": "refused-codebook-too-short", "rows": 4, "cols": 16, "codebooks": 1,
     "codebook_bits": [0] * (CODEBOOK_SIZE * GROUP - 1), "selectors_hex": "0000",
     "ids": [0]},
    {"name": "refused-codebook-too-long", "rows": 4, "cols": 16, "codebooks": 1,
     "codebook_bits": [0] * (CODEBOOK_SIZE * GROUP + 1), "selectors_hex": "0000",
     "ids": [0]},
    {"name": "refused-selectors-truncated", "rows": 4, "cols": 16, "codebooks": 1,
     "codebook_bits": [0] * (CODEBOOK_SIZE * GROUP), "selectors_hex": "000000",
     "ids": [0]},
]

# ---------------------------------------------------------------------------
# Precision cases and their hand computations

# 1.0 + 2^-24 + 2^-24, summed left to right in f32, is exactly 1.0.
_ASSOCIATION = stages_f32([1.0, 2.0**-24, 2.0**-24])
# 1e-45 is the smallest positive subnormal; two of them sum exactly to 2e-45.
_SUBNORMAL = stages_f32([1e-45, 1e-45])
# x + (-x) is +0.0 in round-to-nearest.
_UNDERFLOW = stages_f32([1e-45, -1e-45])
# Two finite maxima overflow to +infinity.
_OVERFLOW = stages_f32([F32_MAX, F32_MAX])
# x + (-x) is +0.0, and so is -0.0 + 0.0.
_MAX_CANCEL = stages_f32([F32_MAX, -F32_MAX])
_NEGATIVE_ZERO_THEN_ZERO = stages_f32([-0.0, 0.0])
# Three exact powers of two stay exact.
_POWERS = stages_f32([2.0**-20, 2.0**-20, 2.0**-20])

CASES.extend(
    [
        {"name": "precision-association-order", "rows": 2, "cols": 16, "codebooks": 3,
         "codebook_bits": codebook_with_dim0(1.0, 2.0**-24, 2.0**-24),
         "selectors_hex": zero_selectors(2, 16, 3), "ids": [0]},
        {"name": "precision-subnormal-sum", "rows": 2, "cols": 16, "codebooks": 2,
         "codebook_bits": codebook_with_dim0(1e-45, 1e-45),
         "selectors_hex": zero_selectors(2, 16, 2), "ids": [0]},
        {"name": "precision-subnormal-underflow", "rows": 2, "cols": 16, "codebooks": 2,
         "codebook_bits": codebook_with_dim0(1e-45, -1e-45),
         "selectors_hex": zero_selectors(2, 16, 2), "ids": [0]},
        {"name": "precision-negative-zero-single", "rows": 2, "cols": 16, "codebooks": 1,
         "codebook_bits": codebook_with_dim0(-0.0),
         "selectors_hex": zero_selectors(2, 16, 1), "ids": [0]},
        {"name": "precision-negative-zero-then-additive", "rows": 2, "cols": 16,
         "codebooks": 2, "codebook_bits": codebook_with_dim0(-0.0, 0.0),
         "selectors_hex": zero_selectors(2, 16, 2), "ids": [0]},
        {"name": "precision-magnitude-extremes", "rows": 2, "cols": 16, "codebooks": 2,
         "codebook_bits": codebook_with_dim0(F32_MAX, F32_MAX),
         "selectors_hex": zero_selectors(2, 16, 2), "ids": [0]},
        {"name": "precision-tiny-and-huge", "rows": 2, "cols": 16, "codebooks": 2,
         "codebook_bits": codebook_with_dim0(F32_MAX, -F32_MAX),
         "selectors_hex": zero_selectors(2, 16, 2), "ids": [0]},
        {"name": "precision-exact-powers-of-two", "rows": 2, "cols": 16, "codebooks": 3,
         "codebook_bits": codebook_with_dim0(2.0**-20, 2.0**-20, 2.0**-20),
         "selectors_hex": zero_selectors(2, 16, 3), "ids": [0]},
    ]
)


def _row(value: float, cols: int) -> list[int]:
    """Every group's first column holds `value`; every other column is exactly +0.0."""
    row = [bits(0.0)] * cols
    for group in range(cols // GROUP):
        row[group * GROUP] = bits(value)
    return row


EXPECTED_BITS: dict[str, list[int]] = {
    "precision-association-order": _row(_ASSOCIATION, 16),
    "precision-subnormal-sum": _row(_SUBNORMAL, 16),
    "precision-subnormal-underflow": _row(_UNDERFLOW, 16),
    "precision-negative-zero-single": _row(-0.0, 16),
    "precision-negative-zero-then-additive": _row(_NEGATIVE_ZERO_THEN_ZERO, 16),
    "precision-magnitude-extremes": _row(_OVERFLOW, 16),
    "precision-tiny-and-huge": _row(_MAX_CANCEL, 16),
    "precision-exact-powers-of-two": _row(_POWERS, 16),
}

# The values the cases are supposed to produce, quoted in the report.
EXPECTED_VALUES = {
    "precision-association-order": _ASSOCIATION,
    "precision-subnormal-sum": _SUBNORMAL,
    "precision-subnormal-underflow": _UNDERFLOW,
    "precision-negative-zero-single": -0.0,
    "precision-negative-zero-then-additive": _NEGATIVE_ZERO_THEN_ZERO,
    "precision-magnitude-extremes": _OVERFLOW,
    "precision-tiny-and-huge": _MAX_CANCEL,
    "precision-exact-powers-of-two": _POWERS,
}
