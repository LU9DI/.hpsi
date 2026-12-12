# Feature 029 — evidência em modelo maior: Pythia-410m-deduped

Origem: Feature 028 (Pythia-70m) fechou o gap a ~4 bits
(dim2/1 estágio momentos^0,5 PPL 6,60 vs INT4 8,79 a 4,135 bpw),
mas D-15 G0 segue NÃO aprovado sem evidência em modelo maior.

## Escopo

- Modelo gratuito maior, fora do Git: `EleutherAI/pythia-410m-deduped`
  (licença Apache-2.0 segundo a API do Hugging Face), safetensors
  FP16, tamanho e SHA-256 conferidos e registrados no resultado.
- Mesmo protocolo da 028: calibração 512 tokens e avaliação 512
  tokens em textos distintos (os mesmos da 027/028), lineares de
  todas as camadas quantizadas, embeddings/norms/bias intactos,
  sample_size 32768, iterations 10, group 128, k-means++.
- Variantes: FP16 (referência), INT4 grupo 128, dim2/1 estágio
  momentos^0,5. bpw real = artefato (códigos+codebooks+escalas;
  packed+escalas no INT) × 8 / pesos quantizados. Também o total
  do modelo com lineares comprimidos e o resto em FP16.
- Forward GPT-NeoX generalizado por `config.json` (hidden, camadas,
  heads, rotary_pct, residual paralelo), validado por smoke
  sintético e pela PPL FP16 plausível; sem depender de torch.
- Kernel batch-1 (e batch 64 numa forma) nas formas reais do 410m
  — (3072,1024), (1024,1024), (4096,1024), (1024,4096) — híbrido
  dim2 vs INT4 vs FP32 denso, cronometrado sem tracemalloc, pico
  medido à parte (mesmo método da 028, pesos sintéticos semeados).
- Pico de RSS do processo registrado. Sem mudança de formato/
  codec, sem custo, nada deletado, sem push/PR/merge nesta rodada.

## Requisitos

- FR-001: loader safetensors genérico registra tamanho/SHA-256 e
  rejeita arquivo divergente do esperado quando informado.
- FR-002: forward generalizado confere com o da 027 no config do
  70m (smoke sintético com a mesma forma) e roda no config do 410m.
- FR-003: benchmark registra PPL/NLL, bpw real, artefato, encode s,
  MSE de peso, kernel batch-1/64 com pico, e RSS máximo.
- FR-004: smoke sintético sem modelo real (CI/testes).

## Critério de aceitação

- AC-001: números do 410m registrados mesmo se dim2 ficar atrás do
  INT4. G0 só muda com evidência de modelo pesado local com custo
  muito baixo — 410M/512 tokens ainda é evidência intermediária,
  não prova de modelo pesado; o veredito deve dizer isso.
