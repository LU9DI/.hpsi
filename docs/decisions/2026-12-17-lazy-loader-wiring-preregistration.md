# Lazy loader wiring — pre-registration (2026-12-17)

No GO declared; G9 not approved; FINAL_GO BLOCKED. This slice does
not move any gate criterion.

## Why this slice

`LazyBlockCache` landed in PR #138 and KL/PV-tuning in PR #139
(main c92eb91, verified live 2026-12-17; open PRs #137/#121 only).
The cache is not yet wired into the reader's exact-access paths:
`HpsiReader.read_range`/`read_item`/`read_tensor_block` re-read
payload blocks on every call, so repeated exact-item access (the
access pattern of direct-compute kernels) pays full storage traffic
and no resident bound applies to it. The pinned Pythia fixture
stays outside Git and is not available locally, so no PPL number is
claimed here: byte-identity with the uncached reader makes
downstream output (and therefore PPL) identical by construction,
exactly as in the #138 gate.

## Mechanism

`hpsi/loader.py`: `LazyLoader` owns an `HpsiReader` plus a
`LazyBlockCache` and serves `read_tensor_block`, `read_range`,
`read_item`, `iter_tensor_blocks` and `iter_layers` through the
cache, touching only overlapping blocks. Validation mirrors the
reader (exact int types, bounds, unknown names fail closed as
`KeyError`). Zero-length ranges and empty tensors delegate to the
reader so its post-open mutation re-pin still runs. If an
overlapping block's stored length differs from its logical length
(non-raw payload), the range delegates to the reader uncached
instead of slicing stored bytes at logical offsets. No dense
reconstruction: at most the bounded cache plus one returned range
is resident.

## Gate (fixed before measurement)

Synthetic fixture only (`benchmarks/lazy_loader_rss_bench.py`,
labeled synthetic, never G0/model evidence): 32 layers x 256 KiB,
64 KiB blocks, 512 KiB cache budget (1/16 of payload).

Pass requires ALL of: streamed bytes hash-identical to the
uncached reader; peak resident cache bytes <= budget on every
pass; a repeated exact-range read whose working set fits the
budget reads zero additional payload bytes; dense reconstructed
bytes = 0. RSS (`ru_maxrss`) is reported, not gated (allocator
noise); the deterministic resident bound is the gate.

## Result

Recorded after the run in the PR body and bench JSON output; this
file's gate was not edited to fit the outcome.
