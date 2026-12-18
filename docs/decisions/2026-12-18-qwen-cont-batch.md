# Decision: continuous batching scheduler (2026-12-18, local, unpublished)

The queued greedy loop generates one sequence at a time; paged KV can
share/fork blocks, but nothing decides which requests run together under a
hard KV-token budget. This slice adds that policy only (stdlib, opt-in,
fail-closed): iteration-level admission in strict FCFS, decode priority,
chunked prefill bounded per step, youngest-first preemption with recompute
semantics when decode growth exceeds the KV budget, and submit-time
rejection of requests that can never fit alone (no queue deadlock).

Alternatives rejected this round: Hessian/GPTQ-style calibration and
per-group scales already exist in the repo (`codec.py`, Hessian tests);
sliding-window masking exists in tiled attention (night10); prefix sharing
exists in paged KV (night12). Wiring this scheduler into the real
generation loop / paged KV, and any real-hardware measurement, are
separate gated slices. No quality/latency/7B claim; synthetic evidence
only, downloaded_bytes=0.
