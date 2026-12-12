# Converge 040
- AC-001 ok: erro relativo 1,2–1,6e-07 vs numpy no artefato real;
  teste unitário cobre bordas de tile (batch 1/3/8/9/17, dim 2/4).
- AC-002 misto (interleaved, VM contendida, razões): batch 8 tiled
  ganha do numpy nos 4 shapes (1,10–2,53x) e do nativo por linha em
  2/4 (1,73–2,33x); batch 64 perde para numpy (0,45–0,95x) — numpy
  amortiza tabela/gather vetorizado, chunking em 8 não fecha a conta.
  TILE=16 testado em 2 shapes: sem ganho claro, revertido p/ 8.
- Decisão: NÃO adotar como caminho de prefill geral; fica como kernel
  candidato só p/ chunk≈8, pendente whole-model prefill em VM quieta.
  Decode batch1 segue nativo por linha (036).
- Aberto: prefill batch grande segue gargalo (numpy); próximo passo
  honesto é whole-model prefill chunked-8 vs numpy, ou tabela via
  matmul denso parcial. G0 segue NÃO aprovado.
