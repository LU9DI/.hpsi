# hpsi-mcp v2 — MCP local fino (stdio, stdlib-only, US$0)

Base: MCP v1 de `hpsi-semana1-20270101` (MemoriaSessao pública limpa,
covered_ranges + content_hash + geração, stub `[covered]`, delta
difflib). Sem push, sem tocar LICENSE, sem código/paths privados.

## O que entrou na v2

1. **read JIT (retain + expand)** — `hpsi_read` com `focus` (string ou
   lista) retorna só linhas que casam ± `context_lines` (padrão 2),
   com marcador `[jit]`, `omitted_ranges/omitted_lines` e
   `expandable=true`. Ler o mesmo intervalo **sem** focus expande
   exatamente as linhas omitidas (`status=expanded`), sem duplicar o
   já entregue. Só linha efetivamente entregue é marcada covered —
   inclusive quando `max_chars` trunca (a próxima leitura continua
   de onde parou, não vira stub falso).
2. **superseded** — hash mudou ⇒ a leitura nova traz marcador
   `[superseded] gen/hash antigos → gen/hash novos`, campo
   `superseded{...}` e contador em `hpsi_status`
   (`superseded_hits`, `superseded_recent`). Append-only: histórico
   nunca é reescrito; quem invalida é a mensagem nova.
3. **symbols** — nova tool `hpsi_symbol`: tabela SQLite em memória,
   regexes lineares (Python/JS/TS/Go/Rust/Java/C#/Ruby/PHP/C/C++:
   def/class/function/const-arrow/func/fn/struct/enum/trait/
   interface/module/type), busca exata → prefixo → substring,
   resposta `path:line` + assinatura redigida. Construída no
   `hpsi_index` e preguiçosamente no 1º `hpsi_symbol`; rebuild
   automático quando fingerprint (path+mtime+size) muda.
4. **LRU 512** — `MemoriaSessao(max_slices=512)` padrão: teto de
   slices cobertos por sessão; evicta arquivo menos recentemente
   usado primeiro (toque em leitura protege). `hpsi_status` expõe
   `slices`, `lru_cap`, `evicted_slices/files`. Limite honesto:
   arquivo evictado perde geração/superseded em memória; reler
   reentrega o conteúdo (correto, só menos econômico).
5. **FNR da redação** — padrões expandidos (PEM, JWT, Bearer/Basic,
   headers, credencial em URL, tokens conhecidos
   GitHub/GitLab/Slack/Stripe/SendGrid/npm/PyPI/HF/Modal/OpenAI/
   Anthropic/AWS/GCP/Azure/Telegram/Discord/canário, assignments
   sensíveis por componente de chave, flags de CLI) e corpus
   adversarial sintético em `mcp/fnr_redaction.py`:
   **48 casos, FNR = 0,0; 10 linhas benignas, 0 falsos positivos**
   (token_count, secretary_name, passwordless etc. intactos).
   Número do corpus sintético — não é claim sobre segredos reais.

Extra: `hpsi_query` normaliza hit de CLI antigo (`line=None` +
`line_start` ⇒ `line`/`citation` reais) e o fallback grep já emite
`line/line_start/line_end/citation`. `suggested_action` continua
neutro/determinístico, igual para qualquer braço (sem nudge
assimétrico). Fora do v1/v2 conforme decisão: repo_notes entre
sessões, embeddings/ONNX, cache semântico, LICENSING.md.

## Rodar
```powershell
python mcp\hpsi_mcp.py --repo C:\Users\lucas\.hpsi
```
Config MCP: igual à v1 (command python, args hpsi_mcp.py --repo ...).
Empacotamento uvx/pipx continua proposta pendente de layout no repo
público; nada publicado.

## Testes (offline, US$0)
```powershell
cd mcp
python -m unittest test_hpsi_mcp -v   # 13 testes
python fnr_redaction.py               # FNR JSON, exit 1 se vazar
```
Cobrem contrato v1 + JIT retain/expand/sem-match, truncamento não
marcado covered, superseded same-size, symbols exato/prefixo/
rebuild pós-edição, index constrói symbols, LRU 512 + evicção +
proteção por toque, FNR=0 e citation sem None. Ver RESULTADOS.md.
