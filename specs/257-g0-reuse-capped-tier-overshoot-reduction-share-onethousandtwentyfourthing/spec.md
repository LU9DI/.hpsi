# Feature 257 — G0 reuse capped tier overshoot reduction share onethousandtwentyfourthing

Reduction share of the decode/encode ratio overshoot above
its floor after the cached-encode reuse cap is reduced
to a one-thousand-twenty-fourth (one minus scaled overshoot over original), at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Complement of Feature 256 remaining share
(reduction = 1 - remaining); extends Feature 251. Onethousandtwentyfourthing never increases the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
