# Feature 031 — evidência ≥1B (Pythia-1.4b-deduped)

Origem: Feature 030 (410m) decode dim2 0,97 vs INT4 0,79 tok/s,
prefill 3,8 vs 2,5, residente 569 MB igual, PPL512 3,84 vs 4,29
(029). D-15 G0 NÃO aprovado: falta modelo ≥1B, eval maior e
encode rápido. Gargalo decisivo viável sem custo: repetir
PPL + inferência kernel vs INT4 num modelo ≥1B gratuito.

## Escopo

- EleutherAI/pythia-1.4b-deduped (Apache-2.0 via API HF;
  1.414.647.808 params), fora do Git, tamanhos + SHA-256 dos
  shards registrados. Safetensors oficiais são F32 em 2 shards
  (5,66 GB) — disco cabe (132 GB livres), RAM não cabe denso
  FP32 (5,66 GB + cópias numa VM de 7,8 GiB compartilhada):
  tudo em streaming via mmap, tensor a tensor.
- Mesmo protocolo 029/030: calibração 512, eval 512 (textos
  disjuntos da 027), lineares de todas as camadas, dim2/1 estágio
  momentos^0,5 sample 32768 iter 10 grupo 128 vs INT4 grupo 128.
- Encode streaming: momentos por forward denso preguiçoso (uma
  linear por vez do mmap); encode por tipo salvando artefato
  fora do Git e liberando reps antes do próximo tipo.
- Inferência por variante em subprocesso (RSS limpo): decode
  greedy batch-1 KV-cache prompt 16 / 32 tokens, prefill 128,
  PPL-512 pelo kernel (sem decode denso das lineares).
  Embeddings/head residentes em FP16 (convertidos do F32,
  head em slabs) nas duas variantes — desvio declarado da 030
  (FP32) por RAM; normas/bias FP32. Denso: só PPL-512 streaming
  como baseline de qualidade (decode denso exigiria reler
  4,8 GB/token do cache de página; não medido, declarado).
- Sem custo, nada deletado, modelo/artefato fora do Git, sem
  push/PR/merge/release. Resultado local.

## Requisitos

- FR-001: nenhuma linear comprimida decodificada densa na
  inferência (stats dim2 `dense_weight_bytes_materialized == 0`);
  encode nunca materializa o modelo inteiro.
- FR-002: PPL-512, decode/prefill tok/s, residente, pico RSS,
  encode s, bpw/artefato por variante; método e limites
  declarados (CPU/numpy, VM compartilhada, head FP16).
- FR-003: smoke sintético sem modelo real: store sharded F32,
  encode streaming, kernel-forward vs decode-forward, KV-cache
  vs forward completo.

## Critério de aceitação

- AC-001: números reais ≥1B registrados mesmo se dim2 perder;
  veredito honesto sobre G0 (1,4B em CPU/numpy ainda não prova
  modelo pesado; eval segue 512 tokens e encode segue medido,
  não otimizado nesta rodada).
