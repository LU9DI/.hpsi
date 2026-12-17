# Spatial above-neighbor rANS (mode 3) — pre-registration (2026-12-17)

No GO. G9: NOT_APPROVED. FINAL_GO: BLOCKED. Only Lucas approves
GO. Nothing deleted, no container/format change, opt-in entropy
layer only, no vocab pruning/license/release.

## Live dedupe

Main `3154ab9` verified live 2026-12-17: #144 cross-stage
conditional (mode 1), #145 spatial left-neighbor (mode 2), #146
real RSS JSON, #147 compact freq tables merged; open PRs only
stale stacked #137/#121. Joint prev-x-left context (64 ctx) was
pre-registered, implemented and FAILED its gate in #147 (not
merged, threshold not relaxed). Gap: vertical (above-neighbor)
correlation within a plane is unused — weight-matrix rows are
not the only axis; columns share input-feature structure. Above
is already decoded in raster order, so conditioning is exact.

## Slice

Selector mode 3: symbol conditioned on the already-decoded above
neighbor (context = above >> 3, 32 contexts, first row context
0, compact freq table counted). Selector picks
min(independent, cross-stage, left, above) incl. tables, so
payload <= independent + 1 mode byte/plane always. Lossless:
quality identical by construction.

## Gate (registered before measurement)

Synthetic only (not G0/model evidence), 4x512x512, skewed codes:
- vertical planes (copy above neighbor p=0.75, stages and
  columns independent): selector bytes <= 0.85x independent,
  mode 3 selected, exact roundtrip.
- Existing gates unchanged: correlated/spatial <= 0.85x
  independent, compact <= 0.99x non-compact on
  correlated/spatial/both, independent control <= independent
  + 1 byte/plane, exact roundtrip everywhere.
- If the gate fails, mode 3 is not merged and the threshold is
  not relaxed (same rule as joint prev-x-left in #147).
- Real-model byte gain requires running the bench logic on real
  code planes outside Git; not claimed here.
