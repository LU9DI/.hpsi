# HPSI — Gerador reproduzível de manifesto arquitetural (P0-4H)

**Data:** 2026-11-15
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD na origem:** `0a435301e10eebf6fce5674e8c7f9984ec2d7d6d`
**Commit de implementação/testes:** `3036af5` (`feat(tools): generate the architectural manifest reproducibly`)
**Natureza:** ferramenta de geração determinística, testes de reprodutibilidade e reprodução exata da fixture SmolLM2. Nenhum byte do formato físico v0.1, peso, container ou metadata foi alterado; nenhum download; a política de resolução da P0-4G não mudou. Sem push, merge, tag, release, publicação ou deploy; P0-5 não iniciado.

---

## 1. Objetivo e resultado

A P0-4F introduziu a validação de manifesto arquitetural v2 e a P0-4G a política que resolve `tensor_role=unknown` contra uma declaração externa. Em ambas, o manifesto era um **artefato pronto**: o processo que o produziu nunca foi versionado. A fixture `tests/fixtures/smollm2-135m-instruct.manifest.v2.json` existia, o gerador não.

Esta missão entrega esse gerador — versionado, documentado, com entradas declaradas e saída canônica — e prova que ele reproduz a fixture commitada **byte a byte**, não "de forma equivalente".

**Veredito: PASS**, com uma ressalva registrada na §12.1: os *bytes* do `config.json` original (861 B) não estão disponíveis localmente, então a reprodução parte do **valor** de configuração registrado na própria fixture. Como o manifesto embute a configuração por valor, o artefato reproduzido é idêntico; o que não foi verificado é a igualdade byte a byte do arquivo de entrada `config.json`.

Resultados principais:

| Item | Resultado |
|---|---|
| Reprodução da fixture | bytes idênticos, 155 337 B, `sha256=e324854dad56f9b62bed516aa8afe91f70837f86ac0894506685b52010b659da` |
| Determinismo (A–E) | 7 execuções independentes, mesmo hash; diretório, ambiente e `PYTHONHASHSEED` não influenciam |
| Recusas (F) | 5 entradas inválidas → `exit 2`, 1 divergência de checkout → `exit 1`, nenhum arquivo criado |
| Sensibilidade a configuração (G) | mudança que importa altera o hash; configuração que contradiz a fonte é recusada |
| Fixture continua válida (H) | `--verify` exit 0; validador Rust e parser Python aceitam o manifesto gerado com o mesmo resultado da fixture |
| Portões | `cargo fmt` 0, `cargo clippy -D warnings` 0, `cargo test` 313, `pytest` 274, `unittest` 109, `compileall` 0 |

## 2. Pré-verificação

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD completo | `0a435301e10eebf6fce5674e8c7f9984ec2d7d6d` (recuperado no local, não de hash curto) |
| Árvore rastreada | limpa |
| Índice | nada preparado |
| Histórico recente | `0a43530` docs P0-4G, `8e41771` feat P0-4G, `7ec983a` docs P0-4F, `f6a4795` feat P0-4F |
| Itens não rastreados | 42 na origem, lista idêntica a `.tmp-phase4/phaseRole/00-untracked.txt` |
| Evidência da P0-4G | 32 arquivos legíveis em `.tmp-phase4/phaseRole/` |

Nada divergiu do esperado. Ao final desta fase os 42 itens continuam intactos; esta fase acrescentou três entradas não rastreadas (as duas que foram commitadas saíram da lista, e `.tmp-phase4/phaseGen/` permanece como evidência), conferido por comparação de conjuntos em `.tmp-phase4/phaseGen/08-untracked-now.txt`.

## 3. Reconstrução do processo anterior

O gerador anterior não existe no repositório: `git log -- tools/` não contém nenhum produtor de manifesto, e a fixture entrou na árvore em `f6a4795` já pronta, com `provenance.generator = "hpsi-manifest-gen/0.1"` e `derived_from = ["config.json", "model.safetensors header"]`. A reconstrução abaixo não é suposição: cada passo foi confirmado contra os artefatos preservados.

### 3.1 Evidência disponível

| Evidência | Conteúdo | Leitura |
|---|---|---|
| `manifest-rolefree.json` (snapshot) | 122 103 B, 272 tensores, `sha256=ef3f4feb7b8db1c99667d8f0351109487fb83d2df616b0b32234a217c3b6ccf7` | documento intermediário, **idêntico à fixture em tudo exceto `tensor_role`** nos 210 tensores de projeção; serializado como `json.dumps(doc)` de uma linha (round-trip exato confirmado) |
| fixture commitada | 155 337 B, `sha256=e324854d…` | é `json.dumps(doc, indent=1)`: o round-trip com `indent=1` reproduz os mesmos 155 337 B e o mesmo hash |
| `tree.json` do snapshot | `config.json` com 861 B, blob git `36293b60…` | o arquivo de configuração não está presente localmente; só seus metadados |
| `model.safetensors` | 269 060 552 B, `sha256=5af571cb…` | fonte de nomes, formas, dtypes e do hash por payload |
| diferença rolefree ↔ fixture | 210 entradas com `tensor_role` `[]` → `["linear_projection"]`; nenhum outro campo difere | confirma o passo de estampagem de papéis |

### 3.2 Processo reconstruído

1. Ler `config.json` e o header do Safetensors (nomes, formas, dtypes, offsets).
2. Montar o documento v2: bloco `model` (id, revision, license, arquivo com bytes e SHA-256 calculado sobre os 269 MB), bloco `architecture` (classe, `model_type`, configuração embutida), `rules`, `provenance` e uma entrada por tensor, ordenada por nome — com classe, papel, orientação, camada e agrupamento VQ.
3. Gravar esse documento como `manifest-rolefree.json` (uma linha, `json.dumps` padrão).
4. Estampar `linear_projection` nos 210 tensores de bloco de posto 2 (o embedding já vinha com `embedding_table`).
5. Gravar a fixture na forma canônica (`indent=1`).

Cardinalidade confere: 1 embedding + 30 × 7 projeções + 30 × 2 normas + 1 norma final = 272 registros.

### 3.3 O que o gerador faz diferente

| Aspecto | Processo anterior | Gerador desta fase |
|---|---|---|
| Passos | dois (documento base + estampagem), ferramenta não preservada | um passo determinístico; os papéis saem da mesma tabela que decide a classe |
| Forma de saída | intermediário em uma linha, final em `indent=1` | sempre `indent=1`; não existe intermediário |
| Validação | posterior, pelo consumidor | antes de escrever: o parser v2 recebe exatamente os bytes que serão gravados |
| Identidade | embutida na ferramenta ad hoc | argumentos explícitos e validados (`--model-id`, `--revision`, `--license`) |
| Reprodutibilidade | não demonstrável | demonstrada por sete execuções e pela comparação com a fixture |

## 4. O gerador

`tools/architecture_manifest_from_safetensors.py` (507 linhas), executável, sem dependências além da biblioteca padrão e de `tools/audit_hpsi_container.py`.

### 4.1 Entradas

| Entrada | Obrigatória | Validação |
|---|---|---|
| `--safetensors` | sim | arquivo legível; header válido; payload de cada tensor acessível |
| `--config` | sim | JSON UTF-8 de objeto, ≤ 1 MiB, `model_type` não vazio, `architectures` com exatamente um nome, `num_hidden_layers` inteiro em 1..=512 |
| `--model-id` | sim | texto não vazio, ≤ 1024 B |
| `--revision` | sim | `^[0-9a-fA-F]{40}$`; normalizado para minúsculas |
| `--license` | sim | texto não vazio |
| `--file-path` | não | caminho POSIX relativo; padrão = nome do arquivo de origem |
| `--config-name` | não | caminho POSIX relativo; padrão = nome do arquivo de configuração |
| `--codebook-count` | não | `1`, `2`, `3` ou `4`; padrão `1` |
| `--output` \| `--verify` | um dos dois | mutuamente exclusivos |

Nada mais é consultado: sem relógio, variáveis de ambiente, caminho do host, código do modelo ou rede.

### 4.2 Saídas e códigos de retorno

| Modo | Efeito | Sucesso | Divergência | Entrada inválida |
|---|---|---|---|---|
| `--output P` | grava o manifesto em `P` (bytes gravados com `write_bytes`, sem tradução de fim de linha) | 0 | — | 2 |
| `--verify P` | não grava nada; compara os bytes gerados com `P` | 0 (`OK: reproduced … byte for byte`) | 1 | 2 |

Erros vão para `stderr` com o prefixo `hpsi-manifest-gen:`; nenhuma exceção escapa, incluindo `--verify` apontando para arquivo inexistente e `--output` em diretório inexistente (exit 2, mensagem `cannot read`/`cannot write`).

## 5. Forma canônica

| Regra | Implementação |
|---|---|
| Ordem de chaves no topo | `format`, `version`, `model`, `architecture`, `rules`, `provenance`, `tensors` |
| Ordem de chaves na entrada | `name`, `aliases`, `shape`, `dtype`, `sha256`, `parameter_class`, `tensor_role`, `orientation`, (`index_axis` só no embedding), (`layer` só quando há camada), `grouping` |
| Ordem dos tensores | por nome, byte a byte (`sorted`) |
| Serialização | `json.dumps(indent=1)`, ASCII com escapes, UTF-8, LF, **sem** newline final |
| Autoverificação | o payload é relido e reserializado; se não for idêntico, a geração falha (`canonical serialization is not stable`) |
| Configuração embutida | copiada como valor, **preservando a ordem de chaves** recebida (a fixture não está totalmente ordenada: `transformers_version` precede `transformers.js_config`) |
| Hashes | SHA-256 do payload bruto de cada tensor e do arquivo inteiro, recalculados na geração |

O LF e a ausência de newline final não são preferência estética: são o que faz a comparação byte a byte funcionar, porque o blob commitado está nessa forma. O `--verify` reconhece o caso em que a única diferença é o CRLF do checkout do Git e explica isso em vez de reportar corrupção.

## 6. Reaproveitamento e não-duplicação

| Componente existente | Uso |
|---|---|
| `SafeTensorFile` (`tools/audit_hpsi_container.py`) | leitura de header e payloads, com as mesmas regras e os mesmos erros do auditor |
| `ArchitectureOracle.load_document()` (novo, 15 linhas) | valida o documento já decodificado, sem I/O; `load()` passou a delegar a ele |
| Tabela de regras do parser v2 | permanece **única**; o gerador não reimplementa formas, dtype, cobertura de slots, faixa de camadas nem aritmética de agrupamento |

O gerador decide apenas **qual slot um nome reivindica** — um nome é um rótulo. Se a reivindicação é arquiteturalmente verdadeira é decidido pelo parser, contra as formas e a configuração. Por isso o gerador valida os bytes finais com o parser antes de gravá-los: se as duas definições divergissem, a geração falharia em vez de produzir um artefato que o auditor rejeita.

## 7. Limites e recusas

| Limite | Valor | Recusa |
|---|---|---|
| tensores no manifesto | 1..=1 000 000 | `source declares N tensors; the manifest accepts 1..=1000000` |
| camadas | 1..=512 | `num_hidden_layers must be an integer in 1..=512` |
| texto (id, licença, papel, nome) | 1024 B | `exceeds 1024 bytes` |
| configuração | 1 MiB | `config file … exceeds 1048576 bytes` |
| caminho registrado | 512 B | `exceeds 512 bytes` |
| revisão | 40 hex | `model revision does not match ^[0-9a-fA-F]{40}$` |
| caminho registrado | POSIX relativo | `must be a relative POSIX path without backslashes` / `must not contain empty, '.' or '..' components` / `must not contain ':'` |
| nome de tensor | tabela Llama | `unsupported tensor name` / `unsupported block '…'` |
| posto por classe | embedding 2, projeção 2, norma 1 | `an embedding table must be rank 2` / `a projection must be rank 2` / `a layer norm must be rank 1` |
| cobertura de slots | todos os slots da configuração | `missing layer slot 0:post_attention_layernorm` |
| agrupamento | só posto 2, dtype F16/BF16/F32, colunas múltiplas de 8 | grava `grouping: null` (não inventa seletor) |

A recusa por `:` merece nota. A regra de caminho do **validador v2** (P0-4F) rejeita `/` inicial, `\` e componentes `..`, mas aceita `C:/…`, que também é absoluto. O gerador é deliberadamente mais estrito e recusa qualquer componente com `:`. A divergência é registrada como limitação (§12.4) em vez de alterar a política do validador nesta fase.

## 8. Determinismo: testes A–H

| Teste | O que prova | Evidência | Resultado |
|---|---|---|---|
| A. duas execuções em diretórios diferentes | o diretório corrente não entra na saída | `.tmp-phase4/phaseGen/{runA,runB}/manifest.json` | bytes idênticos (`cmp`), mesmo hash |
| B. comparação byte a byte | igualdade binária, não semântica | `cmp` de A; `.tmp-phase4/phaseGen/40-ab-sha256.txt` | idênticos |
| C. comparação de SHA-256 | o digest é estável | `40-ab-sha256.txt`, `41-clean-env-sha256.txt` | `e324854d…` em todas as execuções |
| D. ambiente limpo | `env -i` (só `PATH` e `PYTHONHASHSEED`), sementes `0`, `1`, `424242`, outro diretório e outro diretório de trabalho | `.tmp-phase4/phaseGen/runC/manifest-*.json` | mesmo hash nas três |
| E. ordenação estável | ordem canônica independente da ordem do header; rename não reordena | teste `test_header_order_does_not_change_the_tensor_entries`; `copy/renamed` | entradas idênticas; só 2 linhas mudam com outro nome de arquivo |
| F. entradas incompletas/inválidas | recusa nomeada, sem artefato parcial | `.tmp-phase4/phaseGen/42-invalidos-e-sensibilidade.txt` | 5 casos exit 2, 1 exit 1, nenhum arquivo criado |
| G. sensibilidade a configuração | mudança relevante altera o manifesto; contradição é recusada | `runD-eps.json` vs `runA`; caso `hidden_size=512` | hash muda (`28662314…`); config inconsistente exit 2 |
| H. fixture continua válida | o artefato gerado é aceito pelos consumidores e a fixture não mudou | `43-rust-inspect-generated.txt`, `44-rust-inspect-fixture.txt`, `45-verify-final.txt` | ambos exit 0, `rank2=211 confirmed=211`, `policy=v2 … resolved_from_manifest=211` |

Detalhes que valem registro:

* **Mesmo nome, outro diretório** — cópia da fonte em `copy/same/model.safetensors` gerou bytes idênticos ao `runA`: o caminho absoluto da fonte não vaza.
* **Outro nome** — `copy/renamed/model-copy.safetensors` alterou exatamente duas linhas (`model.files[0].path` e `provenance.derived_from[1]`), e nada mais. O nome é uma entrada, não um detalhe interno.
* **Ambiente limpo** — a mesma saída com `env -i` prova que nenhuma variável de ambiente, locale ou cache de hash participa do resultado.
* **Custo** — 23,75 s para 269 MB (hash do arquivo inteiro + 272 hashes de payload). O tempo não foi otimizado de propósito: o código faz o óbvio.

## 9. Reprodução exata da fixture

| Artefato | Bytes | SHA-256 |
|---|---|---|
| blob commitado (`git cat-file -p HEAD:tests/fixtures/…v2.json`) | 155 337 | `e324854dad56f9b62bed516aa8afe91f70837f86ac0894506685b52010b659da` |
| geração (`phaseGen/runA`, `runB`, `runC/*`, `copy/same`) | 155 337 | `e324854d…` (idêntico) |
| cópia do working tree | 162 978 | `22f6132af21934c11bb9a51393a236d61a990e0dda06b55e8a51531a9876eb91` (CRLF do checkout) |

A cópia do working tree **não** é o alvo: no Windows, o Git converte LF em CRLF ao fazer checkout, então o arquivo em disco tem 7 641 B a mais. O gerador emite LF e o `--verify` aponta a diferença como checkout, com a instrução de comparar o blob (`git cat-file -p HEAD:<path>`). Nenhum ajuste foi feito na fixture nem no gerador para "fazer passar": o alvo é a forma canônica, que é o que está commitado.

## 10. Integridade

| Restrição | Verificação |
|---|---|
| sem download | nenhuma requisição de rede; entradas são arquivos locais já presentes |
| sem alteração de pesos/container | `git show --stat 3036af5` toca apenas `tools/` e `tests/`; artefatos do SmolLM2 com os mesmos SHA-256 de antes (`5af571cb…` e `51b5c339…`) |
| formato físico v0.1 intocado | nenhuma alteração em `crates/`; o gerador só lê Safetensors e escreve JSON |
| política da P0-4G intocada | `orientation summary` e `role resolution summary` do auditor Rust são idênticos para o manifesto gerado e para a fixture |
| sem expansão de arquitetura | a tabela cobre exatamente o conjunto Llama da fixture; qualquer outro nome é recusado |
| fixture não foi reescrita | o arquivo não aparece em nenhum commit desta fase |

## 11. Portões executados

| Portão | Comando | Resultado |
|---|---|---|
| formatação | `cargo fmt --all -- --check` | 0 |
| lints | `cargo clippy --workspace --all-targets -- -D warnings` | 0 |
| testes Rust | `cargo test --workspace --all-targets --no-fail-fast` | 313 passaram, 21 binários, exit 0 |
| testes Python | `python -m pytest tests -q` | 274 passaram (242 anteriores + 32 novos), exit 0 |
| testes Python (unittest) | `python -m unittest discover -s tests` | 109 passaram, exit 0 |
| sintaxe | `python -m compileall -q tools tests` | 0 |
| específicos do gerador | `--verify` da fixture, `inspect` Rust com manifesto gerado e com a fixture, parser Python sobre ambos | todos exit 0 |

Os 32 testes novos (`tests/test_architecture_manifest_generator.py`, 530 linhas) usam um modelo sintético BF16 de uma camada para cobrir forma canônica, ordenação, hashes, sensibilidade a configuração, recusas, `--verify` e aceitação pelo parser, e um teste marcado com `skipif` que reproduz a fixture real quando o snapshot do SmolLM2 está presente.

Condição pré-existente, não alterada: `python -m unittest discover` sem `-s tests` encontra 0 testes e retorna 5 (a descoberta parte da raiz e não alcança `tests/`). Não é regressão desta fase.

## 12. Limitações

1. **Bytes do `config.json` original.** O arquivo tem 861 B no snapshot, mas não está disponível localmente (só o metadado no `tree.json`), e baixá-lo está fora de escopo. A reprodução usa o valor de configuração registrado na fixture (896 B com `indent=2`, `sha256=684c7c6b…`), que é exatamente o valor embutido no manifesto. Consequência: a igualdade do **manifesto** é provada ao byte; a igualdade do **arquivo de entrada** não. Fechar isso exige o `config.json` original e uma execução com ele — o manifesto deve continuar idêntico, porque só o valor é embutido.
2. **Cobertura de arquitetura.** A tabela de nomes cobre o conjunto Llama (embedding, 7 projeções por camada, 2 normas por camada, norma final), o mesmo que a impressão digital do parser v2 entende. Outro layout é recusado por nome, nunca adivinhado.
3. **Versão do gerador.** `provenance.generator = "hpsi-manifest-gen/0.1"` é o rótulo do esquema herdado da fixture; a ferramenta em si é versionada pelo Git. Se as regras mudarem, o rótulo deve mudar e a fixture deve ser regenerada de forma deliberada, com o diff revisado — o `--verify` transforma essa decisão em um passo explícito.
4. **Regra de caminho do validador v2.** Como registrado na §7, o validador aceita `C:/…`; o gerador recusa. Alinhar o validador é uma mudança de política do consumidor, fora do escopo desta fase.
5. **Papéis fixos.** Toda matriz de bloco recebe `linear_projection`. Modelos com projeções que não são lineares (vieses de atenção, convoluções) não são representáveis e são recusados por nome.
6. **Sem fuzzing.** As entradas inválidas são cobertas por 32 testes dirigidos; não há fuzzing do CLI nem do parser (a fase não alterou o parser).

## 13. Veredito

**PASS.** O manifesto arquitetural v2 deixou de ser um artefato sem produtor: existe um gerador versionado, com entradas explícitas, limites, recusas nomeadas e forma canônica, e ele reproduz a fixture commitada byte a byte — com o mesmo SHA-256 — em sete execuções independentes, em diretórios diferentes, com ambiente limpo e sementes de hash diferentes. O artefato gerado é aceito pelo validador Rust e pelo parser Python, e a auditoria resultante é idêntica à da fixture. A única lacuna é a igualdade byte a byte do arquivo `config.json` de entrada, registrada na §12.1 e sem efeito sobre o manifesto.

## 14. Evidências

Diretório `.tmp-phase4/phaseGen/` (não rastreado, preservado):

| Arquivo | Conteúdo |
|---|---|
| `00-branch-head.txt`, `01-status.txt`, `02-staged.txt`, `03-worktree-diff.txt`, `04-untracked-count.txt`, `05-untracked-diff.txt`, `08-untracked-now.txt` | estado do Git antes e depois, contagem e comparação da lista de não rastreados |
| `06-fixture-working-tree-sha256.txt` | hash da fixture em disco (CRLF) e do blob (LF) |
| `07-audit-tool-diff.txt` | diff de `tools/audit_hpsi_container.py` (`load_document`) |
| `config.json`, `config-eps.json`, `config-hidden512.json` | configuração reconstruída e variantes usadas em G |
| `fixture-blob.json` | cópia do blob commitado, alvo das comparações |
| `generated.json`, `runA/`, `runB/`, `runC/`, `runD-eps.json`, `runE-timed.json` | execuções de reprodutibilidade |
| `copy/same/`, `copy/renamed/` | independência de diretório e de nome do arquivo |
| `40-ab-sha256.txt`, `41-clean-env-sha256.txt` | digests das execuções A/B e D |
| `42-invalidos-e-sensibilidade.txt` | transcrição das recusas F e da sensibilidade G |
| `43-rust-inspect-generated.txt`, `44-rust-inspect-fixture.txt`, `45-verify-final.txt` | aceitação do manifesto gerado e da fixture pelos dois consumidores |
| `50-fmt.txt`, `51-clippy.txt`, `52-compileall.txt`, `53-pytest.txt`, `54-unittest.txt`, `55-rust-test.txt` | portões |
