# Feature 221 — G0 reuse capped tier overshoot reduction share sixteenthing

Reduction share of the decode/encode ratio overshoot above
its floor after the cached-encode reuse cap is reduced
to a sixteenth (one minus sixteenthed overshoot over original), at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Complement of Feature 220 remaining share
(reduction = 1 - remaining); extends Feature 215 eighthing reduction
share. Sixteenthing never increases the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
