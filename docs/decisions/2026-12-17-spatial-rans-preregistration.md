# Spatial left-neighbor rANS mode — pre-registration (2026-12-17)

No G9 approval, no GO, FINAL_GO BLOCKED. Opt-in entropy layer only;
no container/format change, nothing deleted.

## Dedupe (live, 2026-12-17)

Merged: #144 conditional cross-stage rANS, #143 subprocess RSS gate,
#141 KL-OOD+RSS, #140 lazy wiring, #139 KL/PV-tuning. Open: only
stale stacked #137/#121. Gap: stage 0 is always coded independent
(no previous stage), and within-plane spatial correlation is unused.

## Slice

Selector mode 2: symbol conditioned on the already-decoded left
neighbor in the same row (context = left >> 3, 32 contexts, row
start = context 0; tables counted). Per-plane selector picks
min(independent, cross-stage, spatial) incl. table bytes, so
payload <= independent + 1 mode byte/plane always. Lossless:
quality identical by construction.

## Gate (registered before measurement; local execution blocked by
execution-risk check, evidence is CI)

Synthetic spatial planes (row Markov copy-left p=0.75, stages
independent, 4x512x512) in benchmarks/conditional_rans_bench.py:
selector bytes <= 0.85x independent, mode 2 selected, exact
roundtrip; existing cross-stage and independent-control gates
unchanged. Real-model byte gain is not claimed: it requires
running the bench logic on real code planes outside Git.
