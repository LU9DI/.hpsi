# Plan 032

1. Perfil por etapa em shapes 410m (normalize/kmeans++/Lloyd/
   labels/fit/decode) + micro-benchmarks matmul skinny vs
   broadcasting, chunk, float32 vs float64.
2. Otimizar `hpsi/codec.py` encoder-side (rótulos ponderados
   dim=2 por broadcasting com buffer reusado, init k-means++
   float32, sem tile de pesos do tamanho da matriz, normalize/
   fit sem cópias float64 da matriz inteira), mantendo API e
   representação; testes de equivalência vs referência.
3. `benchmarks/feature032.py`: smoke sintético; encode 410m
   otimizado (momentos medidos à parte) salvando artefato fora
   do Git; PPL-512 pelo kernel; comparação 029/030.
4. Suíte completa, converge honesto, commit local, sem push.
