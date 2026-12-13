# Feature 114 — G0 decode-only speedup session rate

Decode speedup needed for a whole session of 128/512/2048 tokens
to reach 1/2/5 tok/s effective with encode fixed (feature094).
Sessions whose time budget is below the encode floor are
infeasible at any decode speedup. Analytic only; does NOT
approve G0. Real artifact/perplexity owed.
