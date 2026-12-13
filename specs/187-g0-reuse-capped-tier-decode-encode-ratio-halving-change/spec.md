# Feature 187 — G0 reuse capped tier decode/encode ratio halving change

Change in the delivered decode/encode share ratio when the
cached-encode reuse cap halves, at 128/512/2048 tokens
for target rates 0.25/0.5/0.65 tok/s. Halving the cap
refines the product grid, so the ratio never rises toward
its floor (inverse of Feature 186). Analytic only;
does NOT approve G0. Real artifact/perplexity/G0-09 owed.
