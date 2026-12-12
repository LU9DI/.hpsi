# Feature 024 — Converge

## Fixture canônico: encontrado, baixado e verificado

A origem estava nos registros do repositório fora da `main`:
D-15BE (branch `feat/hpsi-v0.2-p0-4-smollm2-t0`, commit `5bc36d4`)
e o workflow fixado da branch `audit/d15av-mobile-g0-cloud`
(commit `b8e5c46`) identificam o fixture canônico como
`model.safetensors` de `EleutherAI/pythia-70m-deduped` na revisão
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` (Apache-2.0).
Download nesta VM e verificação antes de qualquer uso:
**166.029.852 bytes exatos e SHA-256
`3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`**,
idênticos ao registro histórico. Nenhum tensor substituto foi
necessário. Os documentos da `main` que diziam fixture
indisponível/sem origem estavam desatualizados; corrigidos nesta
feature sem apagar o histórico.

## Validação G0 reproduzida (D-15BE) nesta VM

Em cópia isolada da branch histórica (fora do Git):

- `tools/manifest_v3_fixtures.py real <modelo>`: exit 0,
  "94 entradas, 34392 bytes" — regeneração do manifesto
  **byte-idêntica** ao versionado (SHA-256 `95bc7e36…`) e os
  **94 digests por tensor** recalculados conferem com a tabela
  histórica (`4d482651…`).
- Python: `test_manifest_v3.py` **82 passed, 2 skipped** (Rust
  CLI não construída — sem toolchain Rust nesta VM); os casos
  dependentes do fixture (P2/P2-noconfig) passam com o arquivo
  presente no caminho canônico esperado.
  `test_manifest_v3_fixtures.py` + alias + corpus:
  **24 passed, 1 failed, 18 skipped** — a falha é
  `test_the_fixture_inventory_is_true`: o inventário registra
  `error-codes.json` com 15.479 bytes (forma CRLF) e o checkout
  LF tem 14.952; divergência pré-existente da branch, sem relação
  com o fixture. Skips: Rust CLI/container não construídos e
  "not a git checkout".
- **Não executado:** suítes Rust (G0-01/04/05) por falta de
  cargo nesta VM e G0-09, que segue `NOT_EXECUTED` como no
  D-15BE. **D-15 G0 não está aprovado** — aprovação é do dono.

## Teste real do codec da main (tensor do fixture)

`benchmarks/feature024.py`, relatório em
`benchmarks/results/feature024.{json,md}`: tensor real
`gpt_neox.layers.3.mlp.dense_4h_to_h.weight` (F16 512×2048,
SHA-256 do tensor `80ed0b9e…`), batch held-out 64 com ativações
gaussianas sintéticas, treino greedy k-means++ + encode beam 8:

| Variante | Bits/peso (artefato) | MSE peso | Rel. L2 held-out | Latência mediana | Pico kernel |
|---|---:|---:|---:|---:|---:|
| FP16 | 16,004 | 0 | 0 | 304 ms | 4,33 MB |
| INT2 | 2,127 | 1,2543e-4 | 0,40666 | 199 ms | 9,04 MB |
| **Aditivo 2** | **2,065** | **8,3317e-5** | **0,32955** | 287 ms | **0,35 MB** |
| INT4 | 4,128 | 1,0411e-5 | 0,11728 | 234 ms | 9,04 MB |
| **Aditivo 4** | **4,128** | **8,5352e-6** | **0,10492** | 378 ms | **0,37 MB** |

Leitura honesta: na mesma taxa, o aditivo vence o INT em erro —
MSE de peso **−33,6%** a ~2 bits/peso e **−18,0%** a ~4
bits/peso, com rel. L2 held-out também menor — e o kernel lookup
não materializa o denso (`dense_weight_bytes_materialized=0`,
pico incremental ~0,35 MB contra 9,04 MB do caminho INT que
desquantiza em blocos e 2 MB só do tensor F16). Em compensação o
kernel Python atual é **mais lento** que INT2/INT4 e que o FP16
denso nesta VM compartilhada, e o encode custa 55 s/138 s contra
~1 s do INT. Entropia de uso em peso real: desperdício de
0,041 bits/peso (2 estágios) e 0,128 (4 estágios), maior que no
sintético da Feature 023 (0,008/0,046) — codificação entrópica
merece reavaliação com este dado, ainda sem decisão de formato.

Comprovado: identidade do fixture, manifesto/digests G0
reproduzidos, e rate-distortion do codec em peso real na mesma
taxa com kernel sem denso. Não comprovado: qualidade de modelo
(perplexidade/logits), ativações reais/calibração, speedup de
inferência, escala 4096, suítes Rust e G0-09; D-15 G0 segue
não aprovado.

Testes: `tests/test_real_tensor_fixture.py` (9 testes offline:
identidade fixada, rejeição por tamanho/hash, parser limitado,
extração exata, MSE em blocos vs referência). Suíte completa: `python3 -m unittest discover -s tests` exit 0
(274 testes) nesta VM, com contenção de CPU de outro agente.
