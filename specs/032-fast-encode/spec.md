# Feature 032 — encode rápido sem perder PPL

Origem: Feature 031 (Pythia-1.4b) dim2 PPL-512 3,180 vs INT4
3,440, decode 1,50×, prefill 2,63×, mesma memória; mas encode
dim2 874 s + momentos 789 s vs INT4 332 s. D-15 G0 NÃO aprovado
(eval 512, encode, CPU/numpy). Gargalo: encode.

## Escopo

- Perfil onde o tempo vai (momentos / k-means++ / Lloyd /
  encode de rótulos / refinamento / fit de escalas) em shapes
  reais do Pythia-410m, declarado o que é sintético.
- Otimizar o caminho encoder-side em `hpsi/codec.py` sem mudar
  representação, taxa nem formato: vetorização (evitar matmul
  "skinny" dim=2 contra BLAS de referência), cache/reuso de
  buffers, eliminar cópias/tiles do tamanho da matriz, precisão
  de trabalho declarada onde mudar. Amostragem reduzida só se
  declarada e medida (sample/iter/cal), nunca escondida.
- Medir no Pythia-410m (modelo/artefato fora do Git): encode
  dim2 completo otimizado vs base 030 (332 s, mesma VM
  compartilhada — razão na mesma rodada é o sinal quando
  possível), PPL-512 pelo kernel vs 029 (dim2 3,842; INT4
  4,285), bpw/artefato iguais, MSE de peso.
- Momentos: medir o forward de calibração; se reduzir tokens
  de calibração, declarar e confirmar PPL.
- Sem custo, nada deletado, sem push/PR/merge/release/
  visibilidade/force-push. Commit local curto.

## Requisitos

- FR-001: rótulos do caminho rápido conferem com a referência
  (brute-force float64) em teste sintético: concordância alta
  e distorção ponderada não pior além de tolerância declarada.
- FR-002: representação/artefato idênticos em estrutura (codes
  uint8, codebooks/scales fp16, mesmo bpw); kernel intocado.
- FR-003: tempos por etapa + encode total + PPL registrados em
  `benchmarks/results/feature032.{json,md}`, com loadavg, CPUs
  e limites (CPU/numpy, VM compartilhada, eval 512).
- FR-004: smoke sintético sem modelo real no benchmark.

## Critério de aceitação

- AC-001: encode dim2 do 410m substancialmente mais rápido
  (meta ≥2× vs base comparável) com PPL-512 sem regressão além
  do ruído declarado (≤ +0,02 vs 3,842) — ou resultado honesto
  se não atingir. G0 segue não aprovado salvo evidência nova
  (eval maior e fora de CPU/numpy continuam abertos).
