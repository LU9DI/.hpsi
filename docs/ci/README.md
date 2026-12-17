# CI — instalação manual (1 passo)

O app GitHub usado pela automação não tem permissão Workflows, então o push de `.github/workflows/*` retorna 403. O workflow pronto está ao lado, em `docs/ci/tests.yml` (fora de `.github/workflows`, por isso pôde ser commitado).

## Passo único (Lucas, pela web do GitHub)

1. Abra a criação do arquivo já na branch deste PR (`experiment/alloc81-83`):
   https://github.com/LU9DI/.hpsi/new/experiment/alloc81-83?filename=.github%2Fworkflows%2Ftests.yml
   (se o nome não vier preenchido: Add file → Create new file e digite o caminho exato `.github/workflows/tests.yml`)
2. Cole o conteúdo exato de `docs/ci/tests.yml` desta branch e clique em **Commit changes** (commit direto na branch `experiment/alloc81-83`).

Destino exato: `.github/workflows/tests.yml`

## O que a CI roda

- `pip install "numpy>=1.26,<3" "cryptography>=51,<52"` (Python 3.12, ubuntu-latest; cryptography é o backend ML-DSA pinado para os testes de proveniência rodarem sem skip)
- Comando exato: `python -m unittest discover -s tests`

## Conferir depois

- Aba **Actions** do repo: workflow `tests` disparado no push; e no PR #120, o check `unittest` aparece.
- Se ficar vermelho, abrir o log do passo `python -m unittest discover -s tests` — falha de teste é resultado real, não declarar CI verde sem o check passar.
- Depois de instalado, `docs/ci/` pode ser removido num commit futuro (opcional).

Nota: a execução local foi autorizada pelo Lucas e roda nesta branch (`python3 -m unittest discover -s tests`, resultados nos registros de gate em `docs/decisions/`); isso não é CI verde — o workflow ainda não foi instalado no GitHub (push 403) e nenhum check do Actions passou.
