"""Synthetic evidence: continuous vs static batching (no model executed).

Workload: 64 seeded synthetic requests, prompt 32-256 tokens, output
8-128 tokens, all present at t=0. Both policies share max_batch_seqs=8,
max_kv_tokens=4096, max_step_tokens=512. Static baseline: fixed batches of
8 in FCFS order; a batch prefills (chunked by the same step budget), then
decodes until its slowest member finishes; slots idle meanwhile. This is a
scheduling simulation only -- no quality/latency/hardware claim.
downloaded_bytes=0.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpsi.qwen_cont_batch import BatchRequest, ContinuousBatchScheduler  # noqa: E402

SEQS, KV, STEP = 8, 4096, 512


def workload():
    rng = random.Random(20261218)
    return [
        BatchRequest(f"r{i}", rng.randint(32, 256), rng.randint(8, 128))
        for i in range(64)
    ]


def run_continuous(reqs):
    s = ContinuousBatchScheduler(
        max_batch_seqs=SEQS, max_kv_tokens=KV, max_step_tokens=STEP,
        enabled=True,
    )
    for r in reqs:
        s.submit(r)
    stats = s.run()
    return {
        "makespan_steps": stats.steps,
        "mean_finish_step": round(
            sum(s.finish_step(r.request_id) for r in reqs) / len(reqs), 2),
        "mean_first_token_step": round(
            sum(s.first_token_step(r.request_id) for r in reqs) / len(reqs), 2),
        "kv_peak": stats.kv_peak,
        "preemptions": stats.preemptions,
        "decode_tokens": stats.decode_tokens,
        "prefill_tokens": stats.prefill_tokens,
    }


def run_static(reqs):
    step, finishes, firsts, kv_peak = 0, {}, {}, 0
    for i in range(0, len(reqs), SEQS):
        batch = reqs[i:i + SEQS]
        # chunked prefill of whole batch before any decode
        remaining = sum(r.prompt_tokens for r in batch)
        while remaining > 0:
            step += 1
            remaining -= min(remaining, STEP)
        kv_peak = max(kv_peak, sum(
            r.prompt_tokens + r.max_new_tokens for r in batch))
        for r in batch:
            firsts[r.request_id] = step + 1
        for t in range(1, max(r.max_new_tokens for r in batch) + 1):
            step += 1
            for r in batch:
                if r.max_new_tokens == t:
                    finishes[r.request_id] = step
    return {
        "makespan_steps": step,
        "mean_finish_step": round(sum(finishes.values()) / len(reqs), 2),
        "mean_first_token_step": round(sum(firsts.values()) / len(reqs), 2),
        "kv_peak": kv_peak,
        "decode_tokens": sum(r.max_new_tokens for r in reqs),
        "prefill_tokens": sum(r.prompt_tokens for r in reqs),
    }


if __name__ == "__main__":
    reqs = workload()
    out = {
        "synthetic": True,
        "downloaded_bytes": 0,
        "requests": len(reqs),
        "config": {"max_batch_seqs": SEQS, "max_kv_tokens": KV,
                   "max_step_tokens": STEP},
        "continuous": run_continuous(reqs),
        "static": run_static(reqs),
    }
    print(json.dumps(out, indent=2))
