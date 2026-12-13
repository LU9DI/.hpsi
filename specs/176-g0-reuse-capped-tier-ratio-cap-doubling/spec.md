# Feature 176 — G0 reuse capped tier ratio cap doubling

Encode-to-decode share ratio (Feature 175) change when the
cached-encode reuse cap doubles from 1/2/5/10 sessions and the
whole encode-speedup tier re-rounds, at 128/512/2048 tokens for
target rates 0.25/0.5/0.65 tok/s. A larger cap can move the
delivered product either way. Analytic only; does NOT approve
G0. Real artifact/perplexity/G0-09 owed.
