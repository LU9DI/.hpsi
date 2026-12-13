# Feature 171 — G0 reuse capped tier encode share

Encode share of session wall time
(amortized/(amortized+tokens*decode)) at the delivered
whole encode-speedup tier (Feature 160) with cached-encode
reuse capped at 1/2/5/10 sessions, at or below the 144
ceiling 1-target*decode, at 128/512/2048 tokens for target
rates 0.25/0.5/0.65 tok/s. Analytic only; does NOT approve
G0. Real artifact/perplexity/G0-09 owed.
