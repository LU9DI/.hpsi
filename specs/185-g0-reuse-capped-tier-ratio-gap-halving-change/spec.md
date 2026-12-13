# Feature 185 — G0 reuse capped tier ratio gap halving change

Change in the gap between the exact encode/decode share
ratio ceiling and the delivered ratio when the
cached-encode reuse cap halves, at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Halving the cap
refines the product grid, so the gap never grows
(complement of Feature 184 attainment). Analytic only;
does NOT approve G0. Real artifact/perplexity/G0-09 owed.
