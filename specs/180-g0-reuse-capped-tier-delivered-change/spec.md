# Feature 180 — G0 reuse capped tier delivered change

Change in delivered product (whole tier x reuse cap) when
the cached-encode reuse cap doubles, at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Doubling rounds the
delivered product to a coarser grid, so the delivered
product never falls. Analytic only; does NOT approve G0.
Real artifact/perplexity/G0-09 owed.
