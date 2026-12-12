# Plan 030

1. `benchmarks/feature030.py`: encode p/ artefato fora do Git;
   inferência (decode KV-cache batch-1 + prefill) em subprocesso
   por variante; smoke sintético.
2. Medir baseline com kernel atual; se lookup Python for gargalo,
   vetorizar com chunk limitado em `hpsi/codec.py` + testes.
3. Rodada real 410m antes/depois; registrar resultados e veredito
   G0 honesto; suíte completa verde; commit local.
