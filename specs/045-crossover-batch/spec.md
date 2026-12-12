# Feature 045 — crossover batch 2–7 do seletor híbrido
Origem: specs/044 ("crossover batch 2-7 não medido", threshold
parametrizável). Artefato 410m fora do Git e ausente neste ambiente:
medição sintética determinística nas formas lineares do 410m
(1024×1024, 4096×1024, 1024×4096), dim2/group128, batch 1–8,
native (036) vs dense-chunk (041), interleaved, mediana.
## AC
- AC-001 rel err native/dense vs kernel NumPy < 1e-4 em todo batch.
- AC-002 crossover por forma reportado same-run; threshold do seletor
  só muda com evidência; sintético não aprova G0 nem substitui
  medição no artefato real.
## Resultado (2026-12-12, sintético)
Dense vence batch 2–8 nas 3 formas; batch1 só native vence em
4096×1024 (3,56 vs 5,40 ms). Threshold=1 do seletor confirmado
neste recorte; sem mudança. Rel err < 4e-7. G0-09 parcial: exit
codes CLI pinados em teste (0 ok / 1 erro / 2 uso); T10/T15/T17/T18
não existem nesta main — lacuna explícita, G0 segue NÃO aprovado.
