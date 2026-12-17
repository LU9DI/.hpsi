# Pre-registration: conditional (cross-stage) rANS coding — 2026-12-17

No GO. G9 not approved, FINAL_GO BLOCKED. Nothing deleted, no format
change: this is an opt-in coding layer beside the existing per-plane
rANS, not wired into the container writer.

## Gap (live dedupe 2026-12-17)

Main after #143 (subprocess RSS), #142 (Gemini workflow), #141 (KL-OOD
+ real-RSS harness), #140 (lazy wiring), #139 (KL tuning). Cross-stage
joint/conditional entropy exists only as a diagnostic
(`codec.joint_code_usage_stats`, Feature 026); actual stored coding is
independent per-plane rANS (`hpsi/entropy.py`). The measured
conditional-entropy floor is therefore never collected as bytes.

## Slice

Stage s>0 may be rANS-coded conditioned on the already-decoded stage
s-1 code at the same position, context = prev_code >> 3 (32 contexts,
one 256-symbol freq table each, tables counted in payload). Coding is
lossless: decode == codes bit for bit, quality identical by
construction. A per-plane selector stores 1 mode byte and picks
whichever of independent vs conditional is smaller *including table
bytes*, so payload can never exceed independent + 1 byte/plane.

## Pre-registered gate (fixed before measurement)

Synthetic only, never G0/model evidence:

1. Exact roundtrip on correlated, independent, constant and tiny
   planes.
2. Correlated stages (4 stages, 512x512, each stage copies previous
   with p=0.75 else skewed resample): selector payload <= 0.85x
   independent payload (streams + tables + mode bytes counted).
3. Independent stages (same marginals, no correlation): selector
   payload <= independent payload + 1 byte/plane (no regression).
4. Tiny plane: selector must not pick conditional when table overhead
   loses.

If the gate fails, report the failure; do not relax thresholds.
Real-model byte gain requires running the bench on real code planes
outside Git; no such number is claimed here.
