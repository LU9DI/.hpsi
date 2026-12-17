# Real-container RSS JSON + G9 re-evaluation (2026-12-17)

No GO. G9: NOT_APPROVED. FINAL_GO: BLOCKED. Nothing deleted, no
format/codec change, no gate criterion moved.

## Live dedupe

Main `eb1ccbd` verified live 2026-12-17: #140 (lazy wiring), #141
(KL-OOD + real-RSS harness), #143 (subprocess eager-vs-lazy RSS gate),
#144 (conditional rANS) and #145 (spatial rANS) merged; this JSON file
absent on main, open PRs only old stacked #137/#121. Remaining gap was evidence, not
mechanism: #143's numbers existed only as a CI warning annotation on
a synthetic 32 MiB container; no committed JSON, no real-container
baseline/diff/output record. That is the slice published here:
`benchmarks/results/lazy_loader_rss_subprocess_real_2026-12-17.json`,
produced by the #143 bench unchanged, run locally (contained,
read-only container) against a real container outside Git.

## Numbers (2 runs, stable)

Container `hpsi-predictive-alloc34.hpsi` (outside Git),
sha256 `c4f11a1e…d67f`, 114,584,508 bytes, 131 tensors, 545 blocks,
payload 114,542,348 bytes, budget payload/16 = 7,158,896 bytes.

| | run 1 | run 2 |
|---|---|---|
| eager baseline RSS (VmRSS) | 135,618,560 | 135,790,592 |
| lazy RSS (VmRSS) | 28,766,208 | 28,766,208 |
| diff (saving) | 106,852,352 | 107,024,384 |
| saving / payload | 0.9329 | 0.9344 |

Lazy peak resident 7,158,848 <= budget; dense reconstructed = 0;
streamed output SHA-256 identical eager vs lazy
(`1c40621a…5e5d`). Pre-registered #143 gate: PASS both runs
(saving >= payload/4 by ~3.7x).

## G9 re-evaluation

This closes the "RSS evidence absent / synthetic only" objection
(Gemini, relayed 2026-12-17): bounded-RAM in-place block access with
identical output is now evidenced on a real 114 MB container, not
only synthetic fixtures. It does **not** approve G9: G9 remains
reopened/not approved per PR #121 decisions, and this slice
evidences the loader mechanism, not whole-model quality, not
trillion-parameter local execution, and not the formal G9/GO
decision package (owner decision). G9: NOT_APPROVED.
FINAL_GO: BLOCKED.

## Formal verdict record (post-429 reinforcement)

Published after a GitHub 429 interrupted the follow-up; verified
live 2026-12-17 that PR #146 (this JSON + doc + arithmetic test)
and PR #147 (compact freq tables) are merged on main, open PRs
only stale stacked #137/#121. The reinforcement pins the exact
published values in CI (`test_exact_published_values_and_verdict`):
eager RSS 135,618,560 / 135,790,592 bytes, lazy RSS 28,766,208 /
28,766,208 bytes, saving 106,852,352 / 107,024,384 bytes
(~107 MB, 0.9329 / 0.9344 of payload), lazy peak resident
7,158,848 <= budget 7,158,896, dense_reconstructed = 0, streamed
output SHA-256 identical eager vs lazy (`1c40621a...5e5d`).

Formal verdict, unchanged: **G9: NOT_APPROVED. FINAL_GO:
BLOCKED.** This evidence closes only the synthetic-only RSS
objection; it is not whole-model quality evidence and does not
approve G9 or GO. Only Lucas (owner) can approve GO. No vocab
pruning, license, or release decision is made here.
