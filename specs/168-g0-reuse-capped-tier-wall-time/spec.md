# Feature 168 — G0 reuse capped tier wall time

Session wall time at the delivered whole encode-speedup
tier (Feature 160) with cached-encode reuse capped at
1/2/5/10 sessions: encode/(tier*k) + tokens*decode,
inverse of the delivered rate in Feature 161, at
128/512/2048 tokens for target rates 0.25/0.5/0.65
tok/s. Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
