# Plan 031

1. Baixar pythia-1.4b-deduped (config/tokenizer/index + 2 shards
   safetensors F32) p/ fora do Git; registrar tamanho/SHA-256 e
   licença Apache-2.0 da API HF.
2. `benchmarks/feature031.py`: ShardStore mmap (F32/F16), forward
   com linear plugável + embeddings/head FP16 em slabs, encode
   streaming por tipo, inferência em subprocesso (decode KV +
   prefill + PPL-512 kernel), PPL-512 denso streaming, smoke.
3. Testes sintéticos; rodada real; converge com veredito G0
   honesto; suíte completa; commit local, sem push.
