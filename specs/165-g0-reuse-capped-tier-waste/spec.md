# Feature 165 — G0 reuse capped tier waste

Fraction of the last whole speedup tier wasted by
rounding the encode speedup up (Feature 160) when
cached-encode reuse is capped at 1/2/5/10 sessions:
Feature 164 product slack divided by the tier step k,
at session lengths 128/512/2048 tokens, for target
rates 0.25/0.5/0.65 tok/s. Analytic only; does NOT
approve G0. Real artifact/perplexity/G0-09 owed.
