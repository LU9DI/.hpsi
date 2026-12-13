# Feature 182 — G0 reuse capped tier whole tier halving change

Change in whole tier (ceil of exact product over reuse cap)
when the cached-encode reuse cap halves, at 128/512/2048
tokens for target rates 0.25/0.5/0.65 tok/s. Halving the
cap doubles the tier grid step, so the whole tier never
falls, even though the delivered product never rises
(inverse of Feature 181). Analytic only; does NOT approve G0.
Real artifact/perplexity/G0-09 owed.
