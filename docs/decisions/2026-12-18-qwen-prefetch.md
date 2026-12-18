# Decision: bounded layer prefetch (double-buffer), opt-in

Date: 2026-12-18. Status: local slice, NOT pushed. G9
PASS_WITH_RESTRICTIONS and FINAL_GO BLOCKED unchanged; root license
remains Lucas's decision. No weights downloaded, Qwen2.5-7B NOT
running, nothing run on Lucas's PC.

## Problem

The queued streamed multi-layer driver holds one layer and drops its
weights before requesting the next, serializing storage reads with
compute. Decode re-reads every layer per token, so that
serialization is additive latency on every token.

## Decision

`hpsi/qwen_prefetch.py::LayerPrefetcher`: iterator yielding
`(layer_index, weights)` in exact order; one worker thread fetches
the next layer while the caller computes the current one
(`lookahead=1` default, max 8). Residency is bounded twice: at most
`lookahead + 1` layers, and declared resident bytes never exceed
`max_resident_bytes` — a budget fitting only one layer degrades to
serial fetching rather than exceeding it, and a single oversized
layer is refused at construction before any fetch. Provider errors
surface at their own layer; after an error or `close()` nothing
further is submitted; `close()` cancels pending fetches and abandons
(not awaits) a running one. Fetches are strictly sequential on the
worker, so providers need only tolerate that one thread.

Opt-in: nothing imports it yet, defaults unchanged, stdlib only, so
it extracts onto main independently of queued slices. Wiring it into
the streamed driver (provider = store layer assembly, sizes =
`layer_bytes_bf16`) is a separate slice, as is any page-cache /
`posix_fadvise` policy.

## Honest limits

Prefetch hides only `min(fetch, compute)` per layer. The benchmark's
arithmetic model (BF16 layer 466,092,032 B at hidden 3584 /
intermediate 18944, 28 layers) shows model speedups of 1.004–1.103x
in IO-bound scenarios (100–500 MB/s disk) and 1.627x only in a
compute-bound scenario (7000 MB/s, 100 ms/layer compute). It does
not beat storage bandwidth and is not a substitute for compression
(the HPSI objective) — smaller layers fetch faster *and* overlap.
No measured latency, quality, RSS or real-model claim; evidence is
a deterministic event-gated overlap proof plus the labelled model.
