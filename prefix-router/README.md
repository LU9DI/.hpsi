# Prefix cache exato + roteador de dificuldade (CPU, stdlib)

Código genérico/público, sem segredo nem receita privada. Sem GPU, sem
dependência externa (só biblioteca padrão do Python 3).

## O que é

1. **Prefix cache exato hash-encadeado** (`prefix_router/cache.py`)
   - Prompt dividido em blocos fixos de 512 caracteres (só blocos cheios
     são cacheáveis; a cauda parcial nunca é servida do cache).
   - Hash encadeado: `h_i = SHA-256(h_{i-1} || bloco_i)`, com `h_-1`
     derivado de um namespace (ex.: id do modelo). Um bloco só é hit se
     **todos** os blocos anteriores também forem, na mesma ordem — é
     prefixo exato, não busca aproximada/semântica.
   - Na leitura, o texto do bloco armazenado é comparado caractere a
     caractere com o bloco pedido (hit não depende só do hash).
   - **Invalidação por mudança de arquivo, por bloco**: com
     `insert_segments([...])`, cada bloco depende só das fatias exatas
     dos arquivos-fonte que o compõem (`FileSliceDep`: caminho +
     intervalo de caracteres + SHA-256 da fatia). Antes de servir
     qualquer hit, as fatias são reverificadas no disco. Editar o fim
     de um arquivo mantém o prefixo intacto em hit; o primeiro bloco
     cuja fatia mudou é expulso e para a cadeia — zero hit obsoleto,
     sem perder bloco intacto. O modo legado `file_deps`
     (`caminho -> SHA-256` do arquivo inteiro, anexado a todos os
     blocos) continua disponível e invalida tudo a qualquer edição.
     `invalidate_changed_files()` faz a varredura proativamente (com
     fatias, expulsa só os blocos cuja fatia mudou).
   - Capacidade limitada com expulsão LRU determinística.

2. **Roteador de dificuldade determinístico** (`prefix_router/router.py`)
   - Mesma entrada ⇒ mesma rota, sempre (sem aleatoriedade, sem modelo).
   - Score por sinais auditáveis: tamanho (tokens aprox.), cercas de
     código, stack trace, símbolos matemáticos, verbos de tarefa
     complexa (PT/EN), nº de perguntas/restrições, arquivos citados.
   - Override de risco (segurança/cripto/produção/deploy/jurídico/
     médico/financeiro) **só com comando**: o termo de risco precisa
     estar na mesma cláusula que um imperativo de ação ("faça deploy
     em produção"), pedido educado ("pode fazer deploy?") ou
     necessidade ("preciso fazer deploy"). Pergunta informativa sobre
     o tema ("como funciona o deploy?", "resuma o documento de
     deploy") vale +1 e não vai para o pesado por isso. Casamento sem
     acento ("faca deploy em producao" também é comando). Contexto
     muito grande ⇒ modelo pesado.
   - Saída: `small_local` (trivial) ou `heavy` (complexo), com score e
     lista de motivos.

Tokens são **aproximação rotulada**: `chars/4`. Não é tokenizer real;
serve para comparar reutilização relativa, não para faturar.

## Pré-registro do benchmark (escrito ANTES de rodar)

Registrado em 2026-12-30, antes da primeira execução de `benchmark.py`.
Esta seção não será alterada depois; resultados vão na seção final.

**Arquivos reais do workspace** (somente leitura; nenhum é modificado;
caminhos externos ao repo, citados sem backticks): os README, STRUCTURE e
DEPLOY do projeto filtraai-seo-fix como contexto base, e o README de
custom-skills entrando no meio da conversa.

**Sequência multi-turno pré-registrada (10 turnos)**: prompt de cada
turno = instrução de sistema genérica + os 3 arquivos base (com
cabeçalho de caminho) + histórico acumulado de perguntas/respostas
curtas simuladas + pergunta nova. No turno 6, o README de custom-skills
é acrescentado ao contexto (antes do histórico), como acontece quando o
usuário anexa um arquivo novo no meio da conversa. Perguntas fixas, na
ordem, sobre os documentos (resumo, estrutura, deploy, riscos, etc. —
lista literal em `benchmark.py`, definida junto deste pré-registro).

**Fase de edição (invalidação)**: cópia temporária de um arquivo real é
cacheada, depois editada no disco. Mede-se (a) lookup do prompt antigo
com dependência do arquivo — deve dar **zero hit obsoleto**; (b) lookup
do prompt reconstruído com o conteúdo novo — o trecho alterado não pode
vir do cache antigo.

**Métricas**: por turno e no total — tokens aprox. do prompt
(`chars/4`), tokens reutilizados do prefixo, hit rate de tokens
(reutilizados/total, **incluindo o turno 1 frio** — critério mais duro),
tempo de CPU do benchmark, distribuição de rotas do roteador nas 10
perguntas.

**Gate (PASS/KILL)**:
- PASS se hit rate de tokens no total (turnos 1–10) **≥ 50%** E
  **zero hit obsoleto** após a edição.
- Caso contrário, KILL (reportar números como saírem, sem ajustar a
  sequência nem o gate depois de ver o resultado).

**Limites honestos**: isto mede reutilização de prefixo em texto, não
economia real de KV-cache num modelo (não há modelo aqui). O ganho real
dependeria de o runtime do modelo aceitar KV pré-computado por bloco.
Roteador é heurística determinística, não classificador treinado: erra
em casos de fronteira; motivos expostos permitem auditar cada decisão.

## Como rodar

A partir da raiz do repositório:

```sh
cd prefix-router
python3 -m unittest discover -s tests -v
python3 benchmark.py            # imprime tabela + veredito do gate
python3 benchmark.py --json     # idem, em JSON
```

O benchmark usa os documentos empacotados em `benchmark_docs/` por padrão;
`--docs-dir` permite apontar para outra cópia com o mesmo layout de
arquivos. Nenhum caminho externo fixo é necessário.

## Resultados (primeira execução, 2026-12-30)

Testes: **18/18 OK** (`python3 -m unittest discover -s tests`, 0,010 s;
pytest não está instalado no ambiente, unittest é o runner).

Benchmark (tokens aprox. `chars/4`, rotulado):

| turno | tok aprox | reutilizados | hit | rota |
|------:|----------:|-------------:|----:|------|
| 1 (frio) | 1444,5 | 0 | 0,0% | small_local |
| 2 | 1474,5 | 1408 | 95,5% | small_local |
| 3 | 1504,2 | 1408 | 93,6% | heavy |
| 4 | 1531,8 | 1408 | 91,9% | small_local |
| 5 | 1553,5 | 1408 | 90,6% | small_local |
| 6 (arquivo novo) | 2667,5 | 1408 | 52,8% | small_local |
| 7 | 2699,2 | 2560 | 94,8% | small_local |
| 8 | 2725,8 | 2688 | 98,6% | heavy |
| 9 | 2745,2 | 2688 | 97,9% | small_local |
| 10 | 2776,5 | 2688 | 96,8% | small_local |

- **Total: 17.664 / 21.123 tok aprox reutilizados = 83,6%** (turnos
  1–10, incluindo o frio); turnos quentes 2–10: 89,8%.
- **Hit obsoleto após edição: 0 blocos.** Prompt reconstruído com o
  conteúdo novo: 0 blocos hit (ver limite abaixo).
- Roteador: 8× `small_local`, 2× `heavy`. CPU do benchmark: ~0,015 s.
- **GATE: PASS** (83,6% ≥ 50% e zero hit obsoleto).

Defeitos observados (não corrigidos pós-hoc para não mexer no resultado):
1. Turnos 3 e 8 foram para `heavy` só pela palavra "deploy" numa
   pergunta informativa — o override de risco não distingue perguntar
   sobre deploy de mandar fazer deploy. Próximo passo: exigir verbo
   imperativo junto ao termo de risco.
2. A dependência de arquivo é anexada a todos os blocos do prompt:
   editar o fim de um arquivo invalida também blocos anteriores
   inalterados (seguro, mas conservador — prompt reconstruído deu
   0 hit em vez de reaproveitar o prefixo intacto). Próximo passo:
   dependência por bloco, só nos blocos que contêm trecho do arquivo.

## Resultados (segunda execução, 2026-12-30, após corrigir os 2 defeitos)

Correções: (1) override de risco só com imperativo/comando na mesma
cláusula do termo de risco; (2) dependência por bloco via fatias
(`insert_segments`). Sequência de 10 turnos, perguntas, arquivos e
limiares do gate **inalterados**; o texto dos prompts é idêntico ao da
primeira execução. A fase de edição agora edita dentro do último bloco
cheio (em vez de anexar no fim) para medir as duas metades do
requisito: prefixo intacto continua em hit **e** zero bloco obsoleto
(bloco servido a partir do primeiro bloco alterado; hit de prefixo
intacto não é obsoleto).

Testes: **34/34 OK** (18 originais + 11 de dependência por bloco +
5 de roteador risco/comando), 0,012 s.

Benchmark (tokens aprox. `chars/4`, rotulado): mesmos números de
reuso da primeira execução — **17.664 / 21.123 tok aprox reutilizados
= 83,6%** (turnos 1–10, incl. frio); quentes 2–10: 89,8%.

- Roteador: **10× `small_local`, 0× `heavy`** — turnos 3 ("Como
  funciona o deploy…?") e 8 ("Qual documento fala de deploy?") agora
  score 1 (menção informativa), não mais `heavy`. Comandos de risco
  ("faça deploy em produção", "revise a segurança", "pode fazer
  deploy?") seguem `heavy` nos testes.
- Edição no bloco 2 de 3 (último bloco cheio): prefixo intacto
  **2 blocos hit** no prompt antigo e **2 blocos hit** no prompt
  reconstruído (antes: 0); **hit obsoleto: 0 blocos**.
- CPU do benchmark: ~0,005 s.
- **GATE: PASS** (83,6% ≥ 50% e zero hit obsoleto), com os dois
  defeitos da primeira execução corrigidos.

## v1.1 — benchmark autocontido e template serverless (2026-12-30)

As execuções originais acima usaram arquivos externos ao repositório
(citados sem backticks no pré-registro), o que impedia rodar `benchmark.py`
sem edição. Nesta versão:

- Os caminhos fixos foram removidos: o benchmark lê por padrão os
  documentos empacotados em `benchmark_docs/` (mesmo layout de 3 arquivos
  base + 1 arquivo anexado no turno 6) e aceita `--docs-dir` opcional.
- O benchmark roda sem alteração a partir da raiz ou de `prefix-router/`
  e mantém o mesmo gate, a mesma sequência de 10 turnos e a mesma fase de
  edição em cópia temporária.
- Números atuais com o corpus empacotado (tokens aprox. `chars/4`):
  **10.112 / 12.295 = 82,2%** reutilizados no total (turnos 1–10, incl.
  frio); turnos quentes 2–10: **89,1%**; edição no bloco 1 de 2 com
  **1 bloco** de prefixo intacto em hit (prompt antigo e reconstruído) e
  **0 hit obsoleto**; roteador **10/10 `small_local`**; **GATE: PASS**.
- O template serverless (`serverless/`, scale-to-zero, apenas stdlib,
  redação antes do encaminhamento, sem recursos pagos) foi integrado a
  este branch; testes locais: **6/6 OK** (`python3 -m unittest discover
  -s serverless/tests -v`).
