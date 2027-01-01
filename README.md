# HPSI — contexto local para agentes de IA

HPSI é uma camada local, stdlib-only, que indexa um repositório no seu
computador e entrega ao agente só os trechos relevantes — com `path:line`
real e redação de segredos antes de qualquer trecho sair da máquina.
O modelo continua sendo o que você já usa (nuvem existente ou local);
HPSI não é plataforma, não hospeda inferência e não promete rodar
modelos gigantes em qualquer PC.

> **Status: alpha / research preview.** `release_ready=false`, sem GO
> final. `dense_bytes_materialized` ainda **não foi medido** com trace
> real, então nenhum claim é feito a partir dele. Números abaixo são
> medições datadas, não promessas.

## Instalar (1 comando)

Direto do GitHub (ainda não publicado no PyPI):

```bash
pipx install git+https://github.com/LU9DI/.hpsi.git
# ou, sem instalar:
uvx --from git+https://github.com/LU9DI/.hpsi.git hpsi-context --help
```

Isso expõe dois comandos:

- `hpsi-context` — CLI local: `index`, `query`, `redact`, `proxy`.
- `hpsi-mcp` — servidor MCP local (stdio) para OpenCode/Cursor/Claude Code.

## Usar

```bash
hpsi-context index /caminho/do/repo
hpsi-context query /caminho/do/repo "onde fica a redação sqlite?" --top-k 5
hpsi-mcp --repo /caminho/do/repo
```

A query devolve hits com `path`, `line`, `line_start`, `line_end` e
`citation="path:line"` (linha = início do chunk indexado; o intervalo
completo vai em `line_start`–`line_end`).

O MCP expõe `hpsi_index`, `hpsi_query`, `hpsi_read`, `hpsi_symbol` e
`hpsi_status`, com memória de sessão por tarefa: intervalos já lidos
voltam como stub `[covered]` em vez de reenviar o código, edição de
arquivo invalida o intervalo (`[superseded]` + delta), leitura focada
(read JIT) entrega só as linhas que casam e o resto fica expansível,
e símbolos são resolvidos direto para `path:line`.

## Números honestos (medições, não claims)

- **Patch21 (Modal, DeepSeek-V4.1-Flash-1214, 24 tarefas N01–N24, A/B):**
  empate de acerto 17/24 × 17/24 contra grep justo; modo HPSI com
  custo US$ 0,1111 × US$ 0,1345, 1.093.973 prompt tokens e ~71% de
  cache hit. Diagnóstico: o gargalo era releitura (39,5% das leituras)
  e turnos picotados — é isso que a memória de sessão ataca.
- **Redação:** FNR **0/48** na suíte adversarial sintética atual
  (`mcp/fnr_redaction.py`), 0 falsos positivos em 10 linhas benignas.
  É número desse corpus sintético — **não** significa imunidade a
  segredos reais.
- **Não vale como prova:** uma rodada Kaggle one-shot empatou 2/24 ×
  2/24 porque a query devolvia `line=None` e o scorer zerou as
  citações. O bug foi corrigido (PR #240, teste travando regressão);
  o sinal de eficiência daquela rodada é observacional, não claim.

A validação séria pendente é um único teste limpo em escala real
(repo grande / tarefas reais de bugfix, nota = teste oficial passando)
contra ripgrep justo. Até lá, trate qualquer percentual como
provisório.

## Privacidade

Arquivos brutos, índice SQLite/FTS5 e segredos ficam locais. Só trechos
curtos e redigidos são enviados ao provedor que **você** escolher, e
esses trechos seguem a política de retenção desse provedor. Atenção:
um agente com leitura nativa de arquivos em paralelo pode pular a
redação — restrinja a leitura direta e use o MCP como caminho de
contexto.

## Estrutura

| Path | O que é |
|---|---|
| `v1/hpsi_cli.py` | CLI pública local (índice FTS5, query, redação, proxy) |
| `mcp/hpsi_mcp.py` | MCP local stdio (memória de sessão, JIT, symbols) |
| `hpsi/` | Formato container e codec (pesquisa, stdlib-only no core) |
| `prefix-router/`, `serverless/` | Componentes públicos com testes próprios |
| `research/`, `specs/`, `benchmarks/` | Histórico de pesquisa — ver `docs/ARCHIVE_PLAN.md` |

## Segurança

Reporte vulnerabilidades em privado: veja `SECURITY.md`. Sem auditoria
externa até aqui; não use como garantia de segurança.

## Historical research status

The earlier compression research is alpha / research preview — not a
release. Gate G0 is approved within its stated scope only; that is not
a general GO, and no partial GO is final. Synthetic fixtures are code
tests only and are never G0 evidence. Per the decision record in
`docs/decisions/2026-12-16-pr121-decisions.md`: R-2 is closed, OD-01
is ratified, and G9 is reopened; G9 is not approved or executed, there
is no final GO, and that record states CI not green because the
Workflows permission was missing at the time.

## 12. Security, authorship, and licensing

See [`SECURITY.md`](SECURITY.md) for the scoped status, known
restrictions, and vulnerability reporting, and
[`docs/threat-model.md`](docs/threat-model.md) for the security model.
No external security audit has been performed.

HPSI is developed anonymously. No author, owner, legal name, or
company registration is stated publicly here. This project's own code
is dual-licensed under the restrictive public terms in
[`LICENSE`](LICENSE) plus a separate paid commercial license; the
final public license text is pending legal validation. Third-party
models, datasets, and dependencies remain under their own licenses.
External code contributions are closed; bug reports and ideas are
welcome under [`CONTRIBUTING.md`](CONTRIBUTING.md).
