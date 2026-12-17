"""Conditional vs independent rANS payload (synthetic, no GO).

Gates pre-registered in docs/decisions/2026-12-17-conditional-
rans-preregistration.md, 2026-12-17-spatial-rans-preregistration.md
2026-12-17-compact-freq-tables-preregistration.md and
2026-12-17-spatial-above-rans-preregistration.md:
cross-stage/spatial/vertical payloads <= 0.85x independent;
compact-table
selector <= 0.99x non-compact on correlated/spatial/both;
independent control <= independent + 1 byte/plane; exact
roundtrip (quality identical).
Prints JSON; exits 1 if the gate fails.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hpsi import entropy  # noqa: E402


def _skewed(rng, shape):
    p = np.exp(-np.arange(256) / 40)
    return rng.choice(256, shape, p=p / p.sum()).astype(np.uint8)


def correlated(rng, stages=4, shape=(512, 512)):
    planes = [_skewed(rng, shape)]
    for _ in range(stages - 1):
        keep = rng.random(shape) < 0.75
        planes.append(np.where(keep, planes[-1],
                               _skewed(rng, shape)).astype(np.uint8))
    return np.stack(planes)


def spatial(rng, stages=4, shape=(512, 512)):
    """Row-wise Markov planes: copy left neighbor with p=0.75,
    stages mutually independent (cross-stage context cannot help)."""
    planes = []
    for _ in range(stages):
        plane = _skewed(rng, shape)
        keep = rng.random(shape) < 0.75
        for j in range(1, shape[1]):
            plane[:, j] = np.where(keep[:, j], plane[:, j - 1],
                                   plane[:, j])
        planes.append(plane)
    return np.stack(planes)


def both(rng, stages=4, shape=(512, 512)):
    """Both correlations: stage 0 spatial copy-left p=0.75; stages
    > 0 copy prev stage p=0.6 else a fresh spatial plane."""
    planes = [spatial(rng, stages=1, shape=shape)[0]]
    for _ in range(stages - 1):
        fresh = spatial(rng, stages=1, shape=shape)[0]
        keep = rng.random(shape) < 0.6
        planes.append(np.where(keep, planes[-1],
                               fresh).astype(np.uint8))
    return np.stack(planes)


def vertical(rng, stages=4, shape=(512, 512)):
    """Column-wise Markov planes: copy above neighbor with p=0.75,
    stages and columns independent (left/cross-stage cannot help)."""
    planes = []
    for _ in range(stages):
        plane = _skewed(rng, shape)
        keep = rng.random(shape) < 0.75
        for i in range(1, shape[0]):
            plane[i, :] = np.where(keep[i, :], plane[i - 1, :],
                                   plane[i, :])
        planes.append(plane)
    return np.stack(planes)


def independent(rng, stages=4, shape=(512, 512)):
    return np.stack([_skewed(rng, shape) for _ in range(stages)])


def measure(codes):
    stream, planes = entropy.encode_codes_conditional(codes)
    back = entropy.decode_codes_conditional(stream, planes, codes.shape)
    return {
        "independent_bytes": entropy.codes_payload_bytes(codes),
        "conditional_selector_bytes":
            entropy.conditional_payload_bytes(codes),
        "noncompact_selector_bytes":
            entropy.conditional_payload_bytes(
                codes, compact_tables=False),
        "modes": [p["mode"] for p in planes],
        "exact_roundtrip": bool(np.array_equal(back, codes)),
    }


def main():
    rng = np.random.default_rng(20261217)
    corr = measure(correlated(rng))
    spat = measure(spatial(rng))
    indep = measure(independent(rng))
    both_m = measure(both(rng))
    vert = measure(vertical(rng))
    gate = (
        corr["exact_roundtrip"] and spat["exact_roundtrip"]
        and indep["exact_roundtrip"]
        and corr["conditional_selector_bytes"]
        <= 0.85 * corr["independent_bytes"]
        and spat["conditional_selector_bytes"]
        <= 0.85 * spat["independent_bytes"]
        and 2 in spat["modes"]
        and indep["conditional_selector_bytes"]
        <= indep["independent_bytes"] + len(indep["modes"])
        and both_m["exact_roundtrip"]
        and vert["exact_roundtrip"]
        and vert["conditional_selector_bytes"]
        <= 0.85 * vert["independent_bytes"]
        and 3 in vert["modes"]
        and all(m["conditional_selector_bytes"]
                <= 0.99 * m["noncompact_selector_bytes"]
                for m in (corr, spat, both_m)))
    print(json.dumps({"correlated": corr, "spatial": spat,
                      "independent": indep, "both": both_m,
                      "vertical": vert,
                      "gate_pass": gate},
                     indent=2))
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
