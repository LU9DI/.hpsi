"""Synthetic benchmark for the gated linear-attention state (stdlib).

All data is synthetic (seeded Gaussian), labelled as such;
``downloaded_bytes=0``; no model, no quality/PPL/latency claim.

Criteria PRE-DECLARED here, before running:
- C1 exactness: recurrent vs parallel form, alpha in {1.0, 0.95},
  d=16, T=128: max abs diff < 1e-9.  (Algebraic identity; must pass.)
- C2 long-context memory: d=64, T=4096, fp16 accounting:
  state_bytes / kv_cache_bytes < 0.02, and breakeven_tokens(64)
  satisfies kv(T*) > state >= kv(T*-1).
- C3 NEGATIVE expected (lossy vs softmax): d=32, T=128, Gaussian
  q/k/v, causal softmax attention (scaled dot) vs linear-attention
  output: relative L2 error > 0.10.  Confirming this is the honest
  result; linear attention is NOT softmax attention.
- C4 NEGATIVE expected (short context): d=64, T=16: state_bytes >
  kv_cache_bytes (ratio > 1).  The fixed state only wins past the
  break-even context.
- C5 decay bound: alpha=0.9, d=16, T=512: ||S||_F <= certificate
  bound, and ||S||_F(alpha=0.9) < ||S||_F(alpha=1.0) on the same
  stream (decay caps state growth; effective horizon 10 tokens).
- C6 exploratory, no threshold claimed: fp16-rounded state each step
  (simulated via struct '<e') vs fp64 state, d=32, T=1024, alpha=1:
  report relative output error at the final token.  Whatever it is,
  it is reported as measured.
"""
from __future__ import annotations

import json
import math
import random
import struct

from hpsi.linear_attention_state import (
    LinearAttentionState,
    breakeven_tokens,
    kv_cache_bytes,
    parallel_reference,
    phi,
    state_bytes,
)


def gauss_stream(rng, t, d):
    return ([[rng.gauss(0, 1) for _ in range(d)] for _ in range(t)],
            [[rng.gauss(0, 1) for _ in range(d)] for _ in range(t)],
            [[rng.gauss(0, 1) for _ in range(d)] for _ in range(t)])


def softmax_attention(qs, ks, vs):
    d = len(qs[0])
    scale = 1.0 / math.sqrt(d)
    out = []
    for t in range(len(qs)):
        scores = [sum(qs[t][i] * ks[i2][i] for i in range(d)) * scale
                  for i2 in range(t + 1)]
        m = max(scores)
        w = [math.exp(s - m) for s in scores]
        tot = sum(w)
        out.append([sum(w[i2] * vs[i2][j] for i2 in range(t + 1)) / tot
                    for j in range(d)])
    return out


def fp16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def main():
    results = {"synthetic": True, "downloaded_bytes": 0, "criteria": {}}

    # C1 exactness
    rng = random.Random(9101)
    qs, ks, vs = gauss_stream(rng, 128, 16)
    c1 = {}
    for alpha in (1.0, 0.95):
        st = LinearAttentionState(16, decay=alpha, enabled=True)
        got = []
        for q, k, v in zip(qs, ks, vs):
            st.update(k, v)
            got.append(st.query(q))
        ref = parallel_reference(qs, ks, vs, decay=alpha, enabled=True)
        diff = max(abs(a - b) for ra, rb in zip(got, ref)
                   for a, b in zip(ra, rb))
        c1[str(alpha)] = diff
    results["criteria"]["C1_exactness_max_diff"] = c1
    results["criteria"]["C1_pass"] = all(v < 1e-9 for v in c1.values())

    # C2 long-context memory
    sb, kv = state_bytes(64, 2), kv_cache_bytes(4096, 64, 2)
    t_star = breakeven_tokens(64, 2)
    results["criteria"]["C2"] = {
        "dim": 64, "tokens": 4096, "state_bytes_fp16": sb,
        "kv_cache_bytes_fp16": kv, "ratio": sb / kv,
        "breakeven_tokens": t_star,
    }
    results["criteria"]["C2_pass"] = sb / kv < 0.02 and \
        kv_cache_bytes(t_star, 64, 2) > sb >= kv_cache_bytes(t_star - 1, 64, 2)

    # C3 lossy vs softmax (negative expected)
    rng = random.Random(9103)
    qs, ks, vs = gauss_stream(rng, 128, 32)
    st = LinearAttentionState(32, enabled=True)
    lin = []
    for q, k, v in zip(qs, ks, vs):
        st.update(k, v)
        lin.append(st.query(q))
    soft = softmax_attention(qs, ks, vs)
    num = math.sqrt(sum((a - b) ** 2 for ra, rb in zip(lin, soft)
                        for a, b in zip(ra, rb)))
    den = math.sqrt(sum(b * b for rb in soft for b in rb))
    results["criteria"]["C3_softmax_rel_l2_error"] = num / den
    results["criteria"]["C3_negative_confirmed"] = num / den > 0.10

    # C4 short context (negative expected)
    sb16, kv16 = state_bytes(64, 2), kv_cache_bytes(16, 64, 2)
    results["criteria"]["C4"] = {
        "dim": 64, "tokens": 16, "state_bytes_fp16": sb16,
        "kv_cache_bytes_fp16": kv16, "ratio": sb16 / kv16,
    }
    results["criteria"]["C4_negative_confirmed"] = sb16 > kv16

    # C5 decay bound
    rng = random.Random(9105)
    _, ks, vs = gauss_stream(rng, 512, 16)
    norms = {}
    bound_ok = True
    for alpha in (1.0, 0.9):
        st = LinearAttentionState(16, decay=alpha, enabled=True)
        for k, v in zip(ks, vs):
            st.update(k, v)
        cert = st.certificate()
        norms[str(alpha)] = cert["state_frobenius_norm"]
        bound_ok = bound_ok and cert["state_frobenius_norm"] <= \
            cert["state_norm_bound"] + 1e-9
    results["criteria"]["C5"] = {"state_norms": norms, "bound_ok": bound_ok}
    results["criteria"]["C5_pass"] = bound_ok and norms["0.9"] < norms["1.0"]

    # C6 fp16 state rounding (exploratory)
    rng = random.Random(9106)
    qs, ks, vs = gauss_stream(rng, 1024, 32)
    d = 32
    s = [[0.0] * d for _ in range(d)]
    z = [0.0] * d
    st = LinearAttentionState(d, enabled=True)
    for k, v in zip(ks, vs):
        pk = [phi(x) for x in k]
        for i in range(d):
            for j in range(d):
                s[i][j] = fp16(s[i][j] + pk[i] * v[j])
            z[i] = fp16(z[i] + pk[i])
        st.update(k, v)
    pq = [phi(x) for x in qs[-1]]
    denom = sum(pq[i] * z[i] for i in range(d))
    out16 = [sum(pq[i] * s[i][j] for i in range(d)) / denom for j in range(d)]
    out64 = st.query(qs[-1])
    rel = math.sqrt(sum((a - b) ** 2 for a, b in zip(out16, out64))) / \
        math.sqrt(sum(b * b for b in out64))
    results["criteria"]["C6_fp16_state_rel_error_final_token"] = rel

    print(json.dumps(results, indent=2, sort_keys=True))
    with open("benchmark_linear_attention_state.json", "w") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
