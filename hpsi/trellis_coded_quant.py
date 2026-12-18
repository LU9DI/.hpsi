"""Opt-in trellis-coded scalar quantizer (TCQ), shadow only.

Standalone stdlib slice for HPSI. Nothing imports this module by
default; every public entry point requires ``enabled=True`` exactly
and fails closed (``TCQError``, no partial output) on any invalid
input.

Scheme (declared, fixed; no training, no calibration, no download):

- Fine codebook: levels ``k * step`` for integer ``k`` in
  ``[-64, 63]`` (128 levels), partitioned into 4 subsets by
  ``k % 4`` (Ungerboeck-style set partitioning; each subset has 32
  levels spaced ``4 * step`` apart).
- A 4-state trellis restricts which subset may be used at each
  step. State ``s`` is the shift register of the last two branch
  bits; choosing branch bit ``b`` selects subset
  ``((s << 1) | b) % 4`` and moves to state ``((s << 1) | b) & 3``.
  The initial state is 0 and is known to the decoder, so it costs
  no bits.
- Rate accounting (fixed-length codes only): per weight the encoder
  emits 1 branch bit + a 5-bit index inside the subset = 6 bits.
  The equal-rate scalar baseline is a plain 64-level quantizer with
  step ``2 * step`` and ``k`` in ``[-32, 31]`` (also 6 bits, same
  nominal range). No entropy coding is implemented or claimed.
- Encoding is exact Viterbi dynamic programming minimizing total
  squared error over the whole sequence (deterministic tie-break:
  states in increasing order, branch bit 0 before 1, strict
  improvement only, final state chosen by ``(cost, state)``).

Honest limits: the trellis constraint means distortion is always
>= the unconstrained fine codebook (which costs 7 bits/weight);
values already on the equal-rate scalar grid can be hurt; encoding
is sequential over the sequence (state dependency), unlike
per-weight scalar rounding; the codebook range is asymmetric
(``[-64*step, 63*step]``) and out-of-range values are refused,
never clipped. Nothing here measures model quality, PPL, latency,
or any real checkpoint.
"""

from __future__ import annotations

import math

KIND = "hpsi_trellis_coded_quant_v1"
MAX_LEN = 8192
K_MIN, K_MAX = -64, 63          # fine codebook level indices
SUBSETS = 4                     # partition by k % 4
SUBSET_SIZE = 32                # levels per subset (5-bit index)
BITS_PER_WEIGHT = 6             # 1 branch bit + 5 subset-index bits
BASE_K_MIN, BASE_K_MAX = -32, 31  # equal-rate scalar baseline


class TCQError(ValueError):
    """Raised on any invalid input; encoding never partially emits."""


def _require_enabled(enabled: object) -> None:
    if enabled is not True:
        raise TCQError("trellis-coded quantizer is opt-in: enabled=True required")


def _validate_step(step: object) -> float:
    if isinstance(step, bool) or not isinstance(step, (int, float)):
        raise TCQError("step must be a real number")
    step = float(step)
    if not math.isfinite(step) or not (0.0 < step <= 1.0):
        raise TCQError("step must be finite and in (0, 1]")
    return step


def _validate_values(values: object, step: float) -> list[float]:
    if not isinstance(values, (list, tuple)):
        raise TCQError("values must be a list or tuple")
    if not (1 <= len(values) <= MAX_LEN):
        raise TCQError(f"sequence length must be in [1, {MAX_LEN}]")
    lo, hi = K_MIN * step, K_MAX * step
    out: list[float] = []
    for v in values:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise TCQError("each value must be a real number")
        v = float(v)
        if not math.isfinite(v):
            raise TCQError("each value must be finite")
        if v < lo or v > hi:
            raise TCQError(
                "value outside declared codebook range "
                f"[{lo}, {hi}]; outliers are refused, never clipped"
            )
        out.append(v)
    return out


def _nearest_in_subset(x: float, step: float, subset: int) -> tuple[int, float]:
    """Return (k, squared error) for the level in ``subset`` nearest x.

    Levels in the subset are ``k = K_MIN + subset + 4*m`` for
    ``m`` in ``[0, SUBSET_SIZE)``. Ties pick the smaller ``k``.
    """
    base = K_MIN + subset
    m_real = (x / step - base) / SUBSETS
    best_k, best_err = None, None
    for m in (math.floor(m_real), math.ceil(m_real)):
        m = max(0, min(SUBSET_SIZE - 1, m))
        k = base + SUBSETS * m
        err = (x - k * step) ** 2
        if best_err is None or err < best_err or (err == best_err and k < best_k):
            best_k, best_err = k, err
    return best_k, best_err


def encode(values, step, *, enabled=False) -> dict:
    """Encode a sequence; returns a shadow entry dict (codes + MSE)."""
    _require_enabled(enabled)
    step = _validate_step(step)
    xs = _validate_values(values, step)

    # Viterbi DP. dp[state] = total squared error; backpointers kept
    # per step as {next_state: (prev_state, branch_bit, k)}.
    dp: dict[int, float] = {0: 0.0}
    history: list[dict[int, tuple[int, int, int]]] = []
    for x in xs:
        ndp: dict[int, float] = {}
        back: dict[int, tuple[int, int, int]] = {}
        for state in sorted(dp):
            for b in (0, 1):
                subset = ((state << 1) | b) % SUBSETS
                k, err = _nearest_in_subset(x, step, subset)
                nxt = ((state << 1) | b) & 3
                cost = dp[state] + err
                if nxt not in ndp or cost < ndp[nxt]:
                    ndp[nxt] = cost
                    back[nxt] = (state, b, k)
        dp = ndp
        history.append(back)

    final_state = min(dp, key=lambda s: (dp[s], s))
    total_err = dp[final_state]

    branch_bits: list[int] = []
    subset_indices: list[int] = []
    state = final_state
    for back in reversed(history):
        prev, b, k = back[state]
        subset = ((prev << 1) | b) % SUBSETS
        branch_bits.append(b)
        subset_indices.append((k - K_MIN - subset) // SUBSETS)
        state = prev
    branch_bits.reverse()
    subset_indices.reverse()

    return {
        "kind": KIND,
        "shadow": True,
        "downloaded_bytes": 0,
        "step": step,
        "n": len(xs),
        "bits_per_weight": BITS_PER_WEIGHT,
        "total_bits": BITS_PER_WEIGHT * len(xs),
        "branch_bits": branch_bits,
        "subset_indices": subset_indices,
        "mse": total_err / len(xs),
    }


def decode(branch_bits, subset_indices, step, *, enabled=False) -> list[float]:
    """Replay the trellis state machine and return decoded levels."""
    _require_enabled(enabled)
    step = _validate_step(step)
    if not isinstance(branch_bits, (list, tuple)) or not isinstance(
        subset_indices, (list, tuple)
    ):
        raise TCQError("branch_bits and subset_indices must be lists or tuples")
    if len(branch_bits) != len(subset_indices):
        raise TCQError("branch_bits and subset_indices length mismatch")
    if not (1 <= len(branch_bits) <= MAX_LEN):
        raise TCQError(f"sequence length must be in [1, {MAX_LEN}]")
    out: list[float] = []
    state = 0
    for b, m in zip(branch_bits, subset_indices):
        if isinstance(b, bool) or not isinstance(b, int) or b not in (0, 1):
            raise TCQError("each branch bit must be the int 0 or 1")
        if isinstance(m, bool) or not isinstance(m, int) or not (
            0 <= m < SUBSET_SIZE
        ):
            raise TCQError(f"each subset index must be an int in [0, {SUBSET_SIZE})")
        subset = ((state << 1) | b) % SUBSETS
        k = K_MIN + subset + SUBSETS * m
        out.append(k * step)
        state = ((state << 1) | b) & 3
    return out


def _scalar_mse(xs: list[float], scalar_step: float, k_min: int, k_max: int) -> float:
    total = 0.0
    for x in xs:
        k = math.floor(x / scalar_step + 0.5)  # round half up, declared
        k = max(k_min, min(k_max, k))
        total += (x - k * scalar_step) ** 2
    return total / len(xs)


def baseline_equal_rate_mse(values, step, *, enabled=False) -> float:
    """MSE of the 6-bit scalar baseline (step 2*step, k in [-32, 31])."""
    _require_enabled(enabled)
    step = _validate_step(step)
    xs = _validate_values(values, step)
    return _scalar_mse(xs, 2.0 * step, BASE_K_MIN, BASE_K_MAX)


def unconstrained_fine_mse(values, step, *, enabled=False) -> float:
    """MSE of the unconstrained 128-level codebook (7 bits/weight).

    This is the honest upper bound on quality the trellis constraint
    gives up: TCQ distortion is always >= this value.
    """
    _require_enabled(enabled)
    step = _validate_step(step)
    xs = _validate_values(values, step)
    return _scalar_mse(xs, step, K_MIN, K_MAX)


def verify_entry(entry, values, step, *, enabled=False) -> bool:
    """Recompute the encoding and require an exact match, else raise."""
    _require_enabled(enabled)
    if not isinstance(entry, dict):
        raise TCQError("entry must be a dict")
    if entry.get("kind") != KIND:
        raise TCQError("entry kind mismatch")
    if entry.get("shadow") is not True:
        raise TCQError("entry must be shadow")
    if entry.get("downloaded_bytes") != 0:
        raise TCQError("entry downloaded_bytes must be 0")
    fresh = encode(values, step, enabled=True)
    for field in ("step", "n", "bits_per_weight", "total_bits",
                  "branch_bits", "subset_indices", "mse"):
        if entry.get(field) != fresh[field]:
            raise TCQError(f"entry field {field!r} does not match recomputation")
    return True
