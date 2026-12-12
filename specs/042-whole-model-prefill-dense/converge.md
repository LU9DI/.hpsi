# Converge 042
- Whole-model prefill prompt64 (410m 033, 2 rounds interleaved,
  VM contendida): numpy mediana 75,25 s (0,85 tok/s) vs dense
  31,99 s (2,00 tok/s) = 2,35x. Rounds: 89,31/30,81 e 61,19/33,17.
- Argmax idêntico nas 64 posições; logits max abs diff 4,0e-3
  (ordem de redução fp amplificada em 24 camadas).
- Ressalva da 041 atendida: dense-chunk confirmado whole-model
  p/ prefill batch64. Adotar no runtime = próximo passo (troca
  de linear por batch: 1 nativo 036, >=64 dense; 8 tiled 040
  candidato). G0 NÃO aprovado.
