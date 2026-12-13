# Feature 170 — G0 reuse capped tier encode amortized

Amortized encode seconds charged per session
(encode/(tier*cap)) at the delivered whole encode-speedup
tier (Feature 160) with cached-encode reuse capped at
1/2/5/10 sessions, wall time (168) minus per-token decode,
at 128/512/2048 tokens for target rates 0.25/0.5/0.65
tok/s. Analytic only; does NOT approve G0. Real
artifact/perplexity/G0-09 owed.
