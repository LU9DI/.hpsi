# Converge 033 — momentos einsum/streaming + eval 2048

## Resultado
- Momentos cal512 sem amostragem (cal256 segue reprovada):
  forward completo com matmuls `np.einsum(optimize=False)` e
  pesos em streaming por linear (mmap/shard, sem head).
  410m: 67,3 s vs 182,1 s históricos 032 (2,71x); A/B mesmo
  run cal128: 35,3 s (032) vs 14,4 s (einsum), diff rel. máx
  1,04e-04 (só ordem de redução fp32). 1.4b: 388,0 s vs
  788,6 s históricos 031 (2,03x).
- Negativo declarado: forward quantizado em numpy puro é
  inviável aqui — micro 128x1024x4096: fp32 einsum 10,97
  GFLOPS, fp32 matmul (BLAS referência) 3,52, fp16 0,26,
  int8 0,34. Sem BLAS quantizado, dtype menor não ajuda.
- Re-encode dim2 410m com momentos einsum: 107,3 s, bpw
  4,128, MSE 1,016e-05, PPL512 eval antigo 3,833 vs 3,847
  (032) — sem regressão (AC-001 ok). Pipeline momentos+encode
  410m: ~175 s vs ~306 s (032).
- Eval 2048 novo (texto autorado declarado, sem repetição,
  disjunto de CAL/EVAL; sha256 em feature033.json), chunked
  KV, 410m: denso FP32 PPL 35,02; dim2 55,91; INT4 66,37.
  dim2 vence INT4 por 15,8% de PPL (NLL -0,171), mas fica
  +60% acima do denso — o eval antigo repetido (3,83)
  escondia esse gap. Prefixo-512 mesma ordem.
- Eval2048 1.4b NÃO rodado nesta rodada (declarado): par
  410m levou ~47 min de parede na VM compartilhada; momentos
  1.4b medidos, eval resumível do parcial
  (`--run` sem `--skip-eval14`).

## Limites honestos
- Um único texto de eval autorado; PPL absoluto não é
  comparável a benchmarks públicos. Tempos de eval são de
  parede sob contenção (pares em paralelo + VM compartilhada);
  razões de PPL são o sinal, não os segundos.
- Embeddings/head seguem FP16/FP32 fora do artefato dim2;
  bpw é só das lineares.
- G0 segue NÃO aprovado: gap vs denso em texto não visto,
  decode CPU lento (~1 tok/s ordem), modelo pesado local não
  provado. Próximo gargalo: qualidade a 4 bpw em texto real
  (calibração maior/mais diversa) e velocidade do kernel,
  não mais o encode/momentos.
