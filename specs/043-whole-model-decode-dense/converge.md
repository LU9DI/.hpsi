# Converge 043
- Whole-model decode batch1 (410m 033, prompt16, 8 tokens greedy,
  2 rounds interleaved, VM contendida): numpy 0,50 tok/s,
  dense-chunk 1,05 tok/s (2,09x), native C 036 1,20 tok/s (2,38x).
- Prefill16 no mesmo run: dense 3,87 s vs numpy 11,04 s vs
  native 13,51 s — dense confirma também em batch16.
- Tokens greedy idênticos nas 3 variantes.
- Decisão: híbrido por batch no runtime — decode batch1 native
  036, prefill >=16 dense-chunk 041. Dense NÃO substitui native
  no decode. G0 NÃO aprovado.
