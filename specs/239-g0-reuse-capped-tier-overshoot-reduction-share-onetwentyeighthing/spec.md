# Feature 239 — G0 reuse capped tier overshoot reduction share onetwentyeighthing

Reduction share of the decode/encode ratio overshoot above
its floor after the cached-encode reuse cap is reduced
to a one-hundred-twenty-eighth (one minus scaled overshoot over original), at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Complement of Feature 238 remaining share
(reduction = 1 - remaining); extends Feature 233. Onetwentyeighthing never increases the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
