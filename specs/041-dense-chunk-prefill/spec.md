# Feature 041 — prefill denso em chunks (batch grande)
Origem: converge 040 — tiled ganha em batch 8, perde p/ numpy em
batch 64 (0,45–0,95x); próximo passo registrado: "matmul denso
parcial". Gather aleatório na tabela (8 MB/tile) é o gargalo.
## Escopo
- `sa_dense_chunk` em `native/scaled_additive.c`: reconstrói
  W[chunk=256][n] dos códigos (transiente 256*n*4 B = 1–4 MB,
  códigos seguem comprimidos), y=x@W^T vetorizado (-ffast-math).
- `benchmarks/feature041.py`: artefato real 410m (033), shapes
  únicos, batch 8/64, dense vs tiled (040) vs numpy, erro relativo.
- Decode batch1 segue nativo por linha (036), sem tocar.
  Sem formato/taxa novos, sem custo/deps. Nada deletado.
## AC
- AC-001 erro relativo vs numpy < 1e-5 (incl. bordas de chunk).
- AC-002 speedup honesto same-run batch 8/64; se não ganhar do
  numpy em batch 64, declarar e não adotar.
- Memória transiente declarada; G0 NÃO aprovado por esta feature.
