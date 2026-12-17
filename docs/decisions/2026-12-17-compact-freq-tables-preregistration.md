# Compact freq tables for conditional rANS — pre-registration (2026-12-17)

No G9 approval, no GO, FINAL_GO BLOCKED. Opt-in entropy layer only;
no container/format change, nothing deleted, no gate criterion moved.

## Dedupe (live, 2026-12-17) + joint-context negative

Main `eb1ccbd`: #145 spatial rANS (mode 2), #144 cross-stage rANS
(mode 1), #143 RSS gate, #141, #140 merged; #146 publishes the
real-container RSS JSON. Open: only stale stacked #137/#121.

A joint prev-stage x left context (mode 3, 64 contexts, gate
pre-registered before measurement: both-correlated payload
<= 0.97x single-context baseline, mode 3 on stages > 0) was
implemented and measured locally 2026-12-17 and FAILED its gate:
modes [2,1,1,1], joint selector = single-context = 731,161 bytes
on 4x512x512 both-correlated planes. Coarser buckets (>>5 vs >>3)
plus doubled table bytes (64x256 uint16 = 32 KiB/plane) lose to
mode 1. Mode 3 is NOT merged; threshold was not relaxed. The
measured bottleneck is freq-table overhead itself: every
conditional plane pays 32x256 uint16 = 16 KiB of tables.

## Slice

Log-quantized freq tables in the selector: each freq entry stored
as 1 byte (0 = absent; else 1 + round(254*log2(f)/12), f in
[1,4096]). Decoding renormalizes each row to sum 4096, preserving
the zero pattern and >= 1 where present. The encoder re-encodes
each candidate stream with the *decoded* table, so decode stays
exact (lossless, quality identical by construction) and selector
accounting counts stream + compact table bytes. Table cost halves:
16 KiB -> 8 KiB per conditional plane, 512 -> 256 B independent.
`compact_tables=False` reproduces the pre-slice selector/accounting
as baseline. Planes carry `freq_bytes`; legacy `freq` planes still
decode.

## Gate (registered before measurement; synthetic only, no
## G0/model/GO claim)

benchmarks/conditional_rans_bench.py cases: cross-stage correlated,
spatial, both-correlated (stage 0 spatial copy-left p=0.75; stages
> 0 copy prev p=0.6 else fresh spatial plane), independent control
(all 4x512x512, existing generators/seeds unchanged):

1. Exact roundtrip everywhere; freq-table roundtrip rows sum to
   4096 with zero pattern preserved.
2. Compact selector payload <= 0.99x non-compact selector payload
   on correlated, spatial AND both-correlated (streams + tables +
   mode bytes counted both sides; stream penalty included).
3. Compact payload <= 0.85x independent on correlated/spatial
   (unchanged #144/#145 threshold); independent control
   <= independent + 1 byte/plane; tiny planes still pick mode 0.

If the gate fails, report the failure; do not relax thresholds.
Real-model byte gain is not claimed: it requires running the bench
logic on real code planes outside Git.
