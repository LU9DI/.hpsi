# Feature 116 — G0 min session tokens, encode speedup

Minimum session length for encode speedup x (decode fixed,
feature084) to reach 0.25/0.5/0.65 tok/s effective. Encode-side
counterpart of feature115; rates at/above the decode-only ceiling
are infeasible at any encode speedup. Analytic only; does NOT
approve G0. Real artifact/perplexity owed.
