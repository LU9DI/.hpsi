# Feature 260 — G0 reuse capped tier overshoot reduction onethousandtwentyfourthing

Absolute reduction of the decode/encode ratio overshoot above
its floor after the cached-encode reuse cap is reduced
to a one-thousand-twenty-fourth (overshoot minus the scaled overshoot), at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Absolute counterpart of Feature 257 reduction share;
extends Feature 254. Onethousandtwentyfourthing never increases the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
