# Feature 035 — kernel nativo batch=1 (pesquisa)

Origem: decisão delegada D-15 G0 (PR #24) — G0 NÃO aprovado;
entre os bloqueios, velocidade: o kernel lookup NumPy é mais
lento que INT/FP16 e o encode/batch=1 seguem lentos. Decode
token-a-token é batch=1, o caminho crítico para rodar modelo
pesado local com memória muito baixa. G0-09 (T10/T15/T17/T18)
é da linhagem Rust/manifest e não executável nesta VM sem
cargo; não é substituído por esta feature.

## Escopo e limites

- Protótipo C single-thread em `benchmarks/` (pesquisa separada;
  produção `hpsi/` intocada), mesma representação/taxa do
  aditivo (códigos uint8 layout transposto, codebooks fp16),
  sem mudança de formato, sem materializar denso.
- Memória extra além de entradas/saída: tabela K floats + um
  estágio de centros fp32, independente de m*n.
- Medição batch=1 vs NumPy lookup, FP16 denso e INT na mesma
  taxa de estágios, códigos/centros sintéticos (timing de
  kernel; erro só vs referência NumPy na mesma representação).
- Sem claim de qualidade de modelo/inferência completa;
  **D-15 G0 segue não aprovado**. Promoção a produção exige
  spec própria, build empacotado e validação em modelo real.

## Requisitos

- FR-001: `benchmarks/native_batch1_kernel.c` valida argumentos
  (null/dimensões/K<=256/dim<=32) e retorna erro sem sucesso
  parcial; conversão fp16->fp32 correta incl. subnormal/zero.
- FR-002: `benchmarks/feature035.py` compila com cc do sistema
  em diretório temporário (flags registradas, fallback -O3),
  valida entrada no wrapper e grava relatório json/md.
- FR-003: testes offline em `tests/test_feature035_native_kernel.py`
  (skip sem cc/NumPy) contra o kernel NumPy de produção.
