# Plan 029

1. Baixar pythia-410m-deduped (Apache-2.0) fora do Git; conferir tamanho/SHA-256.
2. `benchmarks/feature029.py`: forward GPT-NeoX por config, loader genérico, variantes FP16/INT4/dim2-sqrt, kernel nas formas reais, RSS.
3. Smoke + testes; rodar protocolo 512/512; registrar resultados e veredito G0 honesto.
