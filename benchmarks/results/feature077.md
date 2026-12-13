# Feature 077 results (max context per KV scheme, true bpe)

Tied weights 359 MB; scale overhead included (076).
Analytic only; does NOT approve G0.

- 512 MB fp16: max ctx 1553
- 512 MB per_token_int8: max ctx 3100
- 512 MB per_token_int4: max ctx 6188
- 512 MB grouped_int4_g128: max ctx 6024
- 512 MB grouped_int4_g32: max ctx 5522
- 512 MB outlier_split_int4_keep2pct: max ctx 5839
- 768 MB fp16: max ctx 4157
- 768 MB per_token_int8: max ctx 8298
- 768 MB per_token_int4: max ctx 16564
- 768 MB grouped_int4_g128: max ctx 16125
- 768 MB grouped_int4_g32: max ctx 14781
- 768 MB outlier_split_int4_keep2pct: max ctx 15631
- 1024 MB fp16: max ctx 6761
- 1024 MB per_token_int8: max ctx 13496
- 1024 MB per_token_int4: max ctx 26940
- 1024 MB grouped_int4_g128: max ctx 26226
- 1024 MB grouped_int4_g32: max ctx 24040
- 1024 MB outlier_split_int4_keep2pct: max ctx 25423
