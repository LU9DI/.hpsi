# Plan 031

1. Download pythia-1.4b-deduped (config/tokenizer/index + 2 F32
   safetensors shards) outside Git; record size/SHA-256 and
   Apache-2.0 license from the HF API.
2. `benchmarks/feature031.py`: mmap ShardStore (F32/F16), forward
   with pluggable linear + FP16 embeddings/head in slabs, streaming
   encode by type, inference in a subprocess (KV decode +
   prefill + kernel PPL-512), streaming dense PPL-512, smoke.
3. Synthetic tests; real round; converge with an honest G0
   verdict; full suite; local commit, no push.
