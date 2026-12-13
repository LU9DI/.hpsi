# Feature 077 — G0 max context per KV scheme (true bytes/elem)

Plug Feature 076 true bytes/elem (scale overhead included) into the
069-071 budget solver: tied weights 359 MB, budgets 512/768/1024 MB,
largest resident context per KV scheme. Grouped g32 overhead moves
the answer ~12%; per-token schemes <1%. Analytic only; does not
approve G0.
