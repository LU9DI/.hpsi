"""Synthetic benchmark: certified block-sparse attention. No downloads,
no real model; clustered vs isotropic keys are assumptions, not Qwen data.
KV bytes read are a counting model (fp16), not measured latency."""

import json
import math
import random

from hpsi.certified_block_sparse_attention import (
    build_metadata, certified_attention, metadata_byte_plan,
)


def make_blocks(rng, centers, block_len, dim, noise):
    blocks, all_k, all_v = [], [], []
    for c in centers:
        keys = [[x + rng.gauss(0, noise) for x in c] for _ in range(block_len)]
        values = [[rng.gauss(0, 1) for _ in range(dim)]
                  for _ in range(block_len)]
        all_k += keys
        all_v += values
        blocks.append((build_metadata(keys, values),
                       (lambda k=keys, v=values: (k, v))))
    return blocks, all_k, all_v


def exact(q, all_k, all_v):
    dim = len(q)
    scale = 1.0 / math.sqrt(dim)
    logits = [sum(a * b for a, b in zip(q, k)) * scale for k in all_k]
    m = max(logits)
    w = [math.exp(x - m) for x in logits]
    total = sum(w)
    return tuple(sum(wi * v[i] for wi, v in zip(w, all_v)) / total
                 for i in range(dim))


def run_case(name, q, blocks, all_k, all_v, epsilon, dim, block_len):
    res = certified_attention(q, blocks, enabled=True, epsilon=epsilon)
    err = math.dist(res.output, exact(q, all_k, all_v))
    plan = metadata_byte_plan(dim, block_len)
    kv_read = res.tokens_computed * 2 * dim * 2 \
        + res.blocks_total * plan["metadata_bytes"]
    kv_exact = len(all_k) * 2 * dim * 2
    return {
        "case": name, "epsilon": epsilon,
        "blocks_total": res.blocks_total,
        "blocks_computed": res.blocks_computed,
        "blocks_skipped": res.blocks_skipped,
        "tokens_computed": res.tokens_computed,
        "tokens_total": len(all_k),
        "omitted_mass_bound_fraction": res.omitted_mass_bound_fraction,
        "output_error_true": err,
        "output_error_certificate": res.output_error_certificate,
        "certificate_holds": err <= res.output_error_certificate + 1e-12,
        "kv_bytes_read_model": kv_read,
        "kv_bytes_exact_model": kv_exact,
        "kv_bytes_ratio": kv_read / kv_exact,
    }


def main():
    dim, block_len, n_blocks = 64, 64, 64  # seq 4096, one head
    rng = random.Random(20261218)
    centers = [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(n_blocks)]
    blocks, all_k, all_v = make_blocks(rng, centers, block_len, dim, 0.05)
    q = [1.5 * x + rng.gauss(0, 0.05) for x in centers[0]]  # sharp head

    rng_iso = random.Random(99)
    iso_centers = [[0.0] * dim for _ in range(n_blocks)]
    iso_blocks, iso_k, iso_v = make_blocks(rng_iso, iso_centers, block_len,
                                           dim, 1.0)
    q_iso = [rng_iso.gauss(0, 1) for _ in range(dim)]

    cases = [
        run_case("clustered_eps_1e-3", q, blocks, all_k, all_v, 1e-3,
                 dim, block_len),
        run_case("diffuse_head_eps_1e-3", [0.2 * x for x in q], blocks,
                 all_k, all_v, 1e-3, dim, block_len),
        run_case("isotropic_eps_1e-3_negative", q_iso, iso_blocks, iso_k,
                 iso_v, 1e-3, dim, block_len),
    ]
    verdict = all(c["certificate_holds"] for c in cases) \
        and cases[0]["blocks_skipped"] > 0
    out = {
        "synthetic": True, "downloaded_bytes": 0, "dense_materialized": 0,
        "seq": dim and block_len * n_blocks, "dim": dim,
        "block_len": block_len,
        "metadata_plan": metadata_byte_plan(dim, block_len),
        "cases": cases,
        "verdict": "PASSOU" if verdict else "FALHOU",
        "non_claims": [
            "clustered keys are an assumption; real Qwen KV geometry unmeasured",
            "KV bytes are a counting model, not latency",
            "certificate depends on seal-time metadata being correct",
        ],
    }
    print(json.dumps(out, indent=2))
    with open("benchmark_certified_block_sparse_attention.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
