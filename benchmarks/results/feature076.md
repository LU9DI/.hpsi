# Feature 076 results (true KV bytes/elem incl. scales)

Payload plus FP16 scale storage per slice. Analytic only; does NOT approve G0.

- per_token_int8: 1.0020 B/elem, KV ctx2048 100.9 MB
- per_token_int4: 0.5020 B/elem, KV ctx2048 50.5 MB
- per_channel_int4: 0.5010 B/elem, KV ctx2048 50.4 MB
- grouped_int4_g128: 0.5156 B/elem, KV ctx2048 51.9 MB
- grouped_int4_g32: 0.5625 B/elem, KV ctx2048 56.6 MB
- outlier_split_int4_keep2pct: 0.5319 B/elem, KV ctx2048 53.5 MB
- hadamard_int4: 0.5020 B/elem, KV ctx2048 50.5 MB
