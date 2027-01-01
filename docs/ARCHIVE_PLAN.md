# Plano de archive — vitrine do repositório

Status: **plano, nada movido ou apagado nesta rodada.** Mover histórico
para `archive/` é decisão do dono, em PR própria, com `git mv` para
preservar histórico. `LICENSE` fica como está em qualquer cenário.

## Keep (produto e prova atual)

- `v1/` — CLI pública local.
- `mcp/` — MCP local v2 + corpus FNR.
- `hpsi/` — container/codec (core stdlib-only).
- `prefix-router/`, `serverless/` — componentes públicos testados.
- `tests/` — suíte do CI (inclui anti-regressão `line is not None` e MCP).
- `README.md`, `SECURITY.md`, `CONTRIBUTING.md`, `pyproject.toml`,
  `.github/` — vitrine e empacotamento.
- `docs/threat-model.md` e docs referenciados pelo README/SECURITY.

## Archive proposto (mover para `archive/`, sem apagar)

- `research/` — relatórios e linhas de pesquisa encerradas
  (adaptive-precision, bits-mistos, seis-mecanismos etc.).
- `specs/` fora do caminho do v1 — centenas de specs históricas
  (001–310+); manter no repo, fora da vitrine.
- `benchmarks/feature*`, `benchmarks/alloc*`,
  `benchmarks/predictive_alloc*` e testes pares — experimentos de
  alocação/compressão da rota encerrada.
- `docs/decisions/`, `docs/gates/` e docs datados de rodada —
  registro histórico, linkável a partir de `archive/`.
- `evidence/`, `native/`, `tools/` de gate/fixture antigos — só depois
  de conferir referências no CI e nos testes.

## Delete

- Nada nesta rodada. Candidato futuro só com prova de duplicidade ou
  arquivo gerado (cache/índice), nunca código ou evidência única.

## Ordem segura quando o dono aprovar

1. PR só de `git mv` para `archive/` (sem editar conteúdo), CI verde.
2. Atualizar links internos quebrados (README, SECURITY, docs).
3. Conferir que `pipx install`/`uvx` e o CI não dependem dos paths
   movidos.
4. Só então considerar remoção de duplicados comprovados.

## Fora de escopo

- `LICENSE`: intacto; nenhuma licença nova é anunciada antes de
  decisão jurídica do dono.
- Private Vulnerability Reporting: habilitar em Settings → Security
  é ação do dono no GitHub (o texto do `SECURITY.md` já prevê).
