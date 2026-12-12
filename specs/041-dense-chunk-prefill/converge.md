# Converge 041
- AC-001 ok: erro relativo 2,3–3,5e-07 vs numpy no artefato real;
  teste unitário cobre bordas de chunk (300 linhas, chunk 64),
  dim 2/4, batch 1/8/64.
- AC-002 ok em batch 64 (interleaved, VM contendida, razões):
  dense ganha do numpy nos 4 shapes (1,19–14,94x) e do tiled 040
  (1,80–10,70x). Batch 8: ganha 3/4 (perde 3072x1024, 0,87x).
  Ressalva: contenção forte infla razões extremas (1024x1024);
  direção consistente, magnitude a confirmar em VM quieta.
- Memória: W transiente 1 MB (n=1024) a 4 MB (n=4096) por linear;
  códigos seguem comprimidos, nada denso persistido.
- Decisão: candidato a caminho de prefill batch>=64 (e >=8 na
  maioria dos shapes); decode batch1 segue nativo 036. Pendente
  whole-model prefill em VM quieta antes de adotar no runtime.
- G0 segue NÃO aprovado (sem modelo pesado local demonstrado).
