# Feature 266 — G0 reuse capped tier overshoot reduction twothousandfortyeighthing

Absolute reduction of the decode/encode ratio overshoot above
its floor after the cached-encode reuse cap is reduced
to a one-two-thousand-forty-eighth (original minus scaled overshoot), at 128/512/2048 tokens for target rates
0.25/0.5/0.65 tok/s. Absolute counterpart of Feature 263 reduction share;
extends Feature 260. Twothousandfortyeighthing never increases the overshoot.
Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
