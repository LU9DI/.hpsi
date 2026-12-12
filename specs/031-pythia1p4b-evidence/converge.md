# Feature 031 — converge

Evidência ≥1B: EleutherAI/pythia-1.4b-deduped (Apache-2.0 via
API HF, 1.414.647.808 params) fora do Git
(`~/workspace/hpsi/models/pythia-1.4b-deduped/`; shards F32
4.987.196.512 B sha256 2028d298…8871 e 671.429.088 B sha256
19f03c7b…8272; artefato `pythia-1.4b-artifacts-031/`). Denso
FP32 (5,66 GB) não cabe na VM compartilhada de 7,8 GiB: tudo
streaming via mmap tensor a tensor (momentos por forward denso
preguiçoso 512, encode gravando o .npz tensor a tensor,
inferência em subprocesso). Mesmo protocolo 029/030 (cal/eval
512 disjuntos, lineares de todas as camadas, dim2/1 estágio
momentos^0,5 sample 32768 iter 10 grupo 128 vs INT4 grupo 128;
1.207.959.552 params quantizados). Desvio declarado: embeddings/
head FP16 residentes nas variantes comprimidas (030: FP32),
head em slabs; denso só PPL-512 streaming (decode denso não
medido). Stats dim2: `dense_weight_bytes_materialized == 0`.
Smoke: store sharded F32 roundtrip, kernel vs decode-forward,
KV greedy = forward completo, PPL em chunks = ingênua.

VM compartilhada loadavg ~1,1–1,5; razões na mesma rodada são o
sinal. Encode: momentos 789 s (compartilhado), INT4 332 s,
dim2 874 s — encode dim2 segue 2,6× o INT4, gargalo aberto.

| Variante | PPL-512 | decode tok/s | prefill tok/s | residente | pico RSS |
|---|---:|---:|---:|---:|---:|
| denso F32 streaming | 2,895 | — | — | — | 1988 MB |
| INT4 (622,9 MB, 4,125 bpw) | 3,440 | 0,195 | 0,66 | 1038 MB | 1447 MB |
| dim2 momentos^0,5 (623,0 MB, 4,126 bpw) | 3,180 | 0,292 | 1,74 | 1038 MB | 1370 MB |

dim2 vence INT4 em tudo na mesma memória: PPL-512 3,18 vs 3,44
(gap p/ denso 2,89 bem menor que o do INT4; no 410m era 3,84 vs
4,29), decode 1,50×, prefill 2,63×, PPL-128 14,46 vs 17,55,
RSS menor. MSE de peso 4,48e-6 vs 5,34e-6. Texto greedy coerente
nas duas variantes (JSON). A vantagem cresce com a escala
(410m: decode 1,22×, prefill 1,50×).

## Veredito

- AC-001: cumprido. O caminho inteiro pelo kernel escala p/
  ≥1B nesta VM sem materializar linear densa, com qualidade e
  velocidade acima do INT4 no mesmo tamanho.
- D-15 G0: segue NÃO aprovado. Falta avaliação maior (segue
  512 tokens de um texto), encode rápido (874 s + 789 s de
  momentos) e evidência fora de CPU/numpy de 1 núcleo efetivo
  (0,29 tok/s absoluto não é uso prático; decode denso nem foi
  medido aqui). Próximo gargalo: encode rápido sem perder PPL
  ou eval maior.
- Suíte: 300 testes, 299 verdes; 1 falha pré-existente em
  ea25d56, fora do escopo (nenhum arquivo rastreado alterado):
  `test_adaptive_pair.Feature018BenchmarkSmokeTests` espera o
  conjunto antigo de variantes do feature018. Testes novos da
  031 (3) verdes.
- Sem push/PR/merge/release; commit local. Nada deletado, sem
  custo, modelo/artefato fora do Git.
