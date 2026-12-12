# Feature 024 — avaliação em tensor real do fixture canônico D-15 G0

Origem: o usuário declarou não ter o fixture canônico de
166.029.852 bytes e mandou encontrar o original ou arrumar outro
tensor real público, com autorização ampla de testes (2026-12-11,
sem custo, nada deletado, sem release/visibilidade/force-push).

A origem foi encontrada nos registros do próprio repositório, fora
da `main`: a branch `feat/hpsi-v0.2-p0-4-smollm2-t0` traz o
D-15BE (`docs/audits/2026-12-09-hpsi-d15be-g0-fixture-recovery-and-validation.md`),
que identifica o fixture canônico como `model.safetensors` de
`EleutherAI/pythia-70m-deduped` na revisão fixada
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, 166.029.852 bytes,
SHA-256 `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`
(licença Apache-2.0 do modelo). A branch
`audit/d15av-mobile-g0-cloud` (commit `b8e5c46`) fixa a mesma
identidade. Os documentos da `main` que diziam "sem hash/origem
registrados" (`docs/ideas-inventory-2026-12-11.md`, spec 007)
estavam desatualizados em relação a essas branches; esta feature
corrige o registro na `main` sem apagar o histórico.

## Escopo e limites (explícitos)

- Baixar o fixture canônico da origem fixada, conferir tamanho
  exato e SHA-256 antes de qualquer uso; divergência aborta.
- Rodar a validação G0 documentada no D-15BE no que esta VM
  permite (identidade, regeneração do manifesto, digests por
  tensor, suítes Python da branch histórica) e registrar o que
  não rodou (Rust sem toolchain; G0-09 continua `NOT_EXECUTED`).
  **Isto não aprova o D-15 G0** — aprovação é decisão do dono,
  como o próprio D-15BE registra.
- Teste real separado do codec da `main` sobre um tensor real do
  fixture: compressão na mesma taxa (aditivo 2/4 estágios =
  2/4 bits/peso vs INT2/INT4), erro de peso e de saída held-out,
  velocidade e memória do kernel sem materializar o denso.
- Sem mudança de formato, taxa, treino ou kernel; sem fixture
  sintético como substituto de gate; o modelo não entra no Git.

## Requisitos

- FR-001: `benchmarks/feature024.py` fixa modelo, revisão, URL,
  tamanho e SHA-256 esperados; aceita `--model-file` local ou
  baixa para diretório temporário, e recusa arquivo com tamanho
  ou hash divergente antes de parsear qualquer tensor.
- FR-002: parser safetensors mínimo e limitado no script de
  benchmark (pasta separada de pesquisa): header com teto de
  tamanho, offsets conferidos contra o tamanho do arquivo,
  dtype/shape do tensor-alvo conferidos exatamente
  (`gpt_neox.layers.3.mlp.dense_4h_to_h.weight`, F16, 512×2048).
- FR-003: variantes FP16 (referência), INT2, INT4, aditivo
  2 estágios e aditivo 4 estágios (treino greedy k-means++ +
  encode beam, como na Feature 023), cada uma com bytes de
  artefato `.hpsi` reais (códigos+codebooks / packed+scales via
  container), bits/peso com overhead, razão vs fonte F16, MSE de
  peso calculado em blocos, erro held-out, latência
  mediana/p95 e tempo de encode.
- FR-004: caminho HPSI sem denso: kernel lookup aditivo com
  `KernelStats` + tracemalloc; o relatório registra
  `dense_weight_bytes_materialized`, maior tabela lookup e pico
  incremental, e o script falha se o denso for materializado.
  O encoder (offline) segura cópia densa fp32 — divulgado.
- FR-005: divulgações honestas no relatório: ativações held-out
  são gaussianas sintéticas (peso real, ativação não), um único
  tensor de um modelo pequeno, VM compartilhada (latência é
  ordem de grandeza), e que nada disso aprova D-15 G0 nem mede
  qualidade de modelo (perplexidade/logits fora de escopo).
- FR-006: testes offline (`tests/test_real_tensor_fixture.py`)
  cobrem parser/validação com bytes safetensors construídos no
  teste (unidade de parser, não fixture de gate), rejeição por
  hash/tamanho, extração do tensor e MSE em blocos; nenhum teste
  baixa rede nem exige o modelo.

## Clarificações

- Tensor único não é avaliação de modelo: sem calibração com
  ativações reais, sem perplexidade, sem claim de speedup de
  inferência. É a primeira medição rate-distortion em peso real
  do codec da `main`, na mesma taxa dos baselines INT.
- A identidade do fixture vem de branches históricas não
  mergeadas; esta feature registra a proveniência na `main` e
  reproduz a verificação, sem mergear aquelas branches.
