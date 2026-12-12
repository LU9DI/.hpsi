# Feature 033 — momentos baratos (einsum/streaming) + eval 2048

Origem: Feature 032 encode dim2 2,67x (124,2 s, PPL-512 3,847
410m), momentos viraram gargalo (182,1 s cal512, 59% do
pipeline). Amostragem cal256 reprovou (PPL 4,233). D-15 G0 NÃO
aprovado: eval 512 tokens de texto repetido (~196 tokens únicos
x3), CPU/numpy, momentos caros.

## Escopo

- Momentos sem amostragem: forward de calibração cal512 completo
  com matmuls via `np.einsum(optimize=False)` (loops SIMD do
  numpy) em vez do BLAS de referência do sistema, pesos em
  streaming por linear (mmap/shard fp16 -> fp32 transposto por
  linear, descartado), sem LM head. Mesma matemática; só ordem
  de redução fp32 muda (diferença medida vs caminho 032).
- Negativo declarado: forward quantizado em dtype numpy
  (fp16/int8) medido em shape real — esperado lento sem BLAS
  quantizado; registrar GFLOPS, não adotar se perder.
- Re-encode dim2 410m com momentos einsum (protocolo 032
  inalterado) + PPL-512 no eval antigo pelo kernel: confirmar
  sem regressão vs 3,847.
- Momentos cal512 também no 1.4b (streaming por shard), tempo
  vs 788,6 s históricos (031).
- Eval maior: texto novo autorado para esta feature (declarado,
  sem repetição, disjunto de CAL/EVAL antigos), 2048 tokens,
  forward em chunks com KV cache (streaming, logits não
  materializados inteiros), atenção/head via einsum, lineares
  pelo kernel (dim2) / int_kernel (INT4) intocados. PPL-2048 e
  prefixo-512 dim2 vs INT4 + baseline denso FP32 no 410m
  (artefatos 032/030). Eval 1.4b adiado nesta rodada (custo CPU
  na VM compartilhada: par 410m levou ~47 min de parede);
  momentos 1.4b medidos e eval resumível do parcial. Sem
  re-encode para o eval.
- Sem custo, nada deletado, sem push/PR/merge/release/
  visibilidade/force-push. Modelos/artefatos fora do Git.
  Commit local curto.

## Requisitos

- FR-001: momentos einsum conferem com o caminho 032 em teste
  sintético e no cal128 real (diff rel. pequena, declarada).
- FR-002: forward chunked confere com forward completo em
  teste sintético (NLL igual dentro de tolerância fp32).
- FR-003: texto eval >=2048 tokens pelo tokenizer real, sem
  parágrafo repetido, shingles disjuntos de CAL/EVAL antigos;
  hash registrado.
- FR-004: tempos/PPL/RSS/loadavg em
  `benchmarks/results/feature033.{json,md}`, limites declarados
  (VM compartilhada, CPU/numpy, um texto de eval).
- FR-005: smoke sintético sem modelo real.

## Critério de aceitação

- AC-001: momentos cal512 410m substancialmente mais rápidos
  que 182,1 s (meta >=2x) com PPL-512 re-encodado sem regressão
  além de +0,02 vs 3,847 — ou resultado honesto.
- AC-002: PPL-2048 dim2 vs INT4 (+denso) medido no 410m;
  1.4b adiado declarado. G0 segue NÃO aprovado (um texto
  autorado, CPU/numpy, decode lento continuam abertos).
