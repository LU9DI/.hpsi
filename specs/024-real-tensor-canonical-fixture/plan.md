# Feature 024 — Plan

- Proveniência: D-15BE na branch `feat/hpsi-v0.2-p0-4-smollm2-t0`
  (fixture = Pythia-70m-deduped @ `e93a9faa…`, 166.029.852 B,
  SHA-256 `3da38833…`) e workflow da branch
  `audit/d15av-mobile-g0-cloud` (`b8e5c46`) com a mesma identidade.
- Download para `/tmp` (fora do Git), verificação de tamanho e
  SHA-256 antes do uso; validação G0 do D-15BE reproduzida em
  cópia isolada da branch histórica (manifesto byte-idêntico,
  94 digests, suítes Python; Rust sem toolchain nesta VM).
- `benchmarks/feature024.py` (pesquisa, pasta separada): parser
  safetensors limitado, extração de
  `gpt_neox.layers.3.mlp.dense_4h_to_h.weight` (512×2048 F16),
  variantes FP16/INT2/INT4/aditivo-2/aditivo-4 na mesma taxa,
  artefato `.hpsi` real via helpers da Feature 002, MSE em
  blocos, erro held-out gaussiano, latência, `KernelStats` +
  tracemalloc provando kernel sem denso.
- `tests/test_real_tensor_fixture.py`: parser/validação offline,
  rejeição por hash/tamanho, MSE em blocos vs referência.
- `docs/ideas-inventory-2026-12-11.md`: atualização da feature e
  correção do registro "fixture indisponível/sem origem".
- Nenhuma mudança em `hpsi/` (produção), formato ou kernel.
