# Feature 181 — G0 reuse capped tier whole tier change

Change in whole tier (ceil of exact product over reuse cap)
when the cached-encode reuse cap doubles, at 128/512/2048
tokens for target rates 0.25/0.5/0.65 tok/s. Doubling the
cap halves the tier grid step, so the whole tier never
rises, even though the delivered product never falls
(Feature 180). Analytic only; does NOT approve G0.
Real artifact/perplexity/G0-09 owed.
