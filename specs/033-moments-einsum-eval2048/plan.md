# Plan 033

1. Micro: matmul vs einsum (jk/NT) shapes 410m, fp16/int8
   (negativo quantizado), atenção/head.
2. `benchmarks/feature033.py`: texto eval autorado 2048+;
   momentos einsum streaming (410m mmap, 1.4b shards); A/B
   cal128 vs 032; re-encode 410m + PPL-512 antigo; eval
   chunked KV dim2/INT4 410m+1.4b em subprocessos (pares em
   paralelo, RSS por processo); parciais resumíveis.
3. Testes sintéticos (momentos, chunked, texto, smoke).
4. Suíte, converge honesto, commit local, sem push.
