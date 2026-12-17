"""Conditional vs independent rANS payload (synthetic, no GO).

Gates pre-registered in docs/decisions/2026-12-17-conditional-
rans-preregistration.md and 2026-12-17-spatial-rans-preregistration.md:
cross-stage-correlated and spatial-correlated payloads each
<= 0.85x independent; independent control <= independent + 1
byte/plane; exact roundtrip (quality identical).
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


def independent(rng, stages=4, shape=(512, 512)):
    return np.stack([_skewed(rng, shape) for _ in range(stages)])


def measure(codes):
    stream, planes = entropy.encode_codes_conditional(codes)
    back = entropy.decode_codes_conditional(stream, planes, codes.shape)
    return {
        "independent_bytes": entropy.codes_payload_bytes(codes),
        "conditional_selector_bytes":
            entropy.conditional_payload_bytes(codes),
        "modes": [p["mode"] for p in planes],
        "exact_roundtrip": bool(np.array_equal(back, codes)),
    }


def main():
    rng = np.random.default_rng(20261217)
    corr = measure(correlated(rng))
    spat = measure(spatial(rng))
    indep = measure(independent(rng))
    gate = (
        corr["exact_roundtrip"] and spat["exact_roundtrip"]
        and indep["exact_roundtrip"]
        and corr["conditional_selector_bytes"]
        <= 0.85 * corr["independent_bytes"]
        and spat["conditional_selector_bytes"]
        <= 0.85 * spat["independent_bytes"]
        and 2 in spat["modes"]
        and indep["conditional_selector_bytes"]
        <= indep["independent_bytes"] + len(indep["modes"]))
    print(json.dumps({"correlated": corr, "spatial": spat,
                      "independent": indep, "gate_pass": gate},
                     indent=2))
    return 0 if gate else 1


if __name__ == "__main__":
    raise SystemExit(main())
