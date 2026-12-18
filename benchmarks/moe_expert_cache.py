"""Synthetic MoE routing-trace bench. No weights, downloaded_bytes=0.

Geometry is illustrative only (32 layers x 64 experts, 8 MiB stored per
expert, top-8 routing, Zipf-skewed popularity with slow hot-set drift).
It measures planner accounting -- bytes that WOULD be loaded from
compressed storage -- not latency or quality. Exactness: every routed
expert is resident per step, so quality is unchanged by construction.
"""

import random

from hpsi.moe_expert_cache import ExpertCache

MIB = 1024 * 1024
LAYERS, EXPERTS, TOP_K, STEPS = 32, 64, 8, 4000
EXPERT_BYTES = 8 * MIB


def trace(rng):
    # Per-layer popularity ranks; hot set drifts every 500 steps.
    ranks = [list(range(EXPERTS)) for _ in range(LAYERS)]
    for layer in range(LAYERS):
        rng.shuffle(ranks[layer])
    weights = [1.0 / (r + 1) ** 1.1 for r in range(EXPERTS)]
    for step in range(STEPS):
        if step and step % 500 == 0:
            for layer in range(LAYERS):
                for _ in range(4):  # drift: swap a few ranks
                    a, b = rng.randrange(EXPERTS), rng.randrange(EXPERTS)
                    ranks[layer][a], ranks[layer][b] = ranks[layer][b], ranks[layer][a]
        layer = step % LAYERS
        pool = rng.choices(ranks[layer], weights=weights, k=TOP_K * 3)
        routed = list(dict.fromkeys(pool))[:TOP_K]
        while len(routed) < TOP_K:
            e = rng.randrange(EXPERTS)
            if e not in routed:
                routed.append(e)
        yield layer, routed


def main():
    rng = random.Random(20261218)
    steps = list(trace(rng))
    sizes = {(l, e): EXPERT_BYTES for l in range(LAYERS) for e in range(EXPERTS)}
    total_model = sum(sizes.values())
    naive = sum(len(ids) * EXPERT_BYTES for _, ids in steps)  # reload routed set/step
    print(f"synthetic geometry: {LAYERS} layers x {EXPERTS} experts x "
          f"{EXPERT_BYTES // MIB} MiB = {total_model / MIB:.0f} MiB total experts, "
          f"top-{TOP_K}, {STEPS} steps, downloaded_bytes=0")
    print(f"naive reload-routed-set bytes: {naive / MIB:.0f} MiB")
    for policy in ("lru", "lfu"):
        for budget_mib in (128, 256, 512, 1024, 2048):
            cache = ExpertCache(sizes, budget_mib * MIB, policy=policy, enabled=True)
            for layer, ids in steps:
                cache.plan_step(layer, ids)
            s = cache.stats()
            routed_total = s.hits + s.misses
            print(f"policy={policy} budget={budget_mib:5d} MiB ({budget_mib * MIB / total_model:5.1%} of experts): "
                  f"hit_rate={s.hits / routed_total:.3f} bytes_loaded={s.bytes_loaded / MIB:8.0f} MiB "
                  f"({naive / s.bytes_loaded:.2f}x less than naive) evictions={s.evictions} "
              f"peak={s.peak_resident_bytes / MIB:.0f} MiB")


if __name__ == "__main__":
    main()
