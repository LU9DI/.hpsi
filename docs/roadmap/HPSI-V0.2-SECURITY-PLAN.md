# HPSI Toolkit v0.2 — plano de segurança e fuzzing

**Data:** 2026-11-10 (America/Sao_Paulo, UTC−03)
**Repositório:** `C:\Users\lucas\HPSI`
**Baseline auditada:** branch `feat/hpsi-core-container`, commit `80913dd72ce3f1681804266edc3cae073426f6ab` (v0.1 aprovada)
**Branch de planejamento:** `feat/hpsi-v0.2-planning`, criada no mesmo commit, sem alterações de produto
**Natureza:** auditoria e planejamento somente-leitura. Nenhum decoder, correção de código, alteração de contrato público ou de formato foi implementado nesta missão.

**Legenda de evidência**

- **[F] Fato verificado** — observado diretamente no código ou documento no commit acima.
- **[H] Hipótese** — plausível, não confirmada; exige teste ou medição dedicada.
- **[D] Decisão pendente** — requer aprovação antes de qualquer implementação.
- **[R] Recomendação** — proposta deste plano, sujeita a revisão.

---

## 1. Escopo e método

Este documento cobre a auditoria de fuzzing pedida na §2 da missão e o plano de segurança que a v0.2 deve seguir. Foram examinados, sem executar código de produto:

1. Todos os pontos de entrada que consomem bytes não confiáveis: cabeçalho, metadados, diretórios de tensor/bloco/integridade, payload de bloco e leitura de arquivo.
2. Os caminhos de importação e operação em `crates/hpsi-ops` (Safetensors, calibração, manifesto de arquitetura, auditoria de orientação, executor VQ).
3. O workspace `fuzz/` (manifesto, alvos, corpus, artefatos, políticas de licença).
4. Os workflows de CI que compilam ou executam fuzzing.
5. Os limites numéricos declarados em `ReaderLimits`, no escritor e no CLI.

O método foi leitura estática e contagem de corpus/artefatos. Nenhuma campanha de fuzzing foi executada nesta missão; o orçamento de recursos proposto está na §8 e depende de aprovação explícita.

---

## 2. Superfícies de entrada não confiáveis

| # | Superfície | Ponto de entrada | Limite vigente | Validação observada |
|---:|---|---|---|---|
| S1 | Cabeçalho HPSI (128 B) | `Header::parse` (`crates/hpsi-format/src/header.rs:27`) | `max_file_size` 1 TiB | magic, versão exata 0.1, tamanho, flags zero, tamanho declarado = real, tamanhos fixos de entrada, reservado zero, regiões não vazias e sem sobreposição |
| S2 | Metadados JSON | `Metadata::parse` (`crates/hpsi-format/src/metadata.rs:18`) | 16 MiB, profundidade 32, string 1 MiB, 1 000 000 itens | chaves de topo estritas, `format`/`metadata_version`, nomes UTF-8 sem NUL ≤ 1024 B, nomes duplicados rejeitados |
| S3 | Diretório de tensores (128 B cada) | `validate_directories` (`crates/hpsi-format/src/reader.rs:409`) | 1 000 000 tensores, 2 GiB de diretórios | ID/ordem, rank ≤ 8, dtype conhecido, codec ≠ 0, dimensões ativas não nulas, bytes lógicos consistentes |
| S4 | Diretório de blocos (64 B cada) | `validate_directories` (`reader.rs:409`) | 16 000 000 blocos, 64 MiB por payload | `layout == 0`, offsets contíguos, cobertura lógica exata, payload dentro da região, `codec 1 ⇒ payload == logical` (`reader.rs:509`) |
| S5 | Diretório de integridade (32 B cada) | `validate_integrity_coverage` (`reader.rs:560`) | derivado dos limites anteriores | algoritmo 1, flags/reservado zero, alvo único, referência consistente |
| S6 | Grafo de referências (representação/auxiliar) | `validate_acyclic_references` (`reader.rs:679`) | derivado | alvos existentes, arestas convergentes aceitas, ciclos rejeitados |
| S7 | Payload de bloco | `read_block` / `verify_all` (`reader.rs:205`, `reader.rs:222`) | `max_payload_bytes_per_block` 64 MiB | tamanho exato, `try_reserve_exact`, CRC32C por registro |
| S8 | Cabeçalho Safetensors | `SafeTensorFile::open` (`crates/hpsi-ops/src/safetensors.rs:191`) | header ≤ 100 MiB no CLI (`apps/hpsi-cli/src/main.rs:393`, `:503`) | comprimento, chaves duplicadas rejeitadas, dtype × bits, produto de shape com overflow checado, offsets contíguos cobrindo toda a região |
| S9 | Tensores Safetensors (conteúdo) | `read_f32_elements_into`, `TransposedFloatReader` (`safetensors.rs`) | blocos de 64 KiB; tile ≤ 4 MiB e ≤ 64 linhas | finitude de valores, janelas limitadas por linha/tile |
| S10 | Bundle de calibração (JSON) | `ActivationCalibration::from_json` (`crates/hpsi-ops/src/activation.rs:198`) | 64 MiB por arquivo, 128 MiB total, 1 024 arquivos (`main.rs:15-18`) | contagem = features, finito, não negativo, ≤ `f32::MAX`, hash de 64 hex, `module_type` restrito |
| S11 | Manifesto de arquitetura (JSON) | `ArchitectureFacts::from_json` (`crates/hpsi-ops/src/orientation.rs:370`) | 8 MiB (`main.rs:18`) | esquema, duplicatas de nome, consistência com o container |
| S12 | Metadados de proveniência (`user.source_tensors`) | `audit_container` (`crates/hpsi-ops/src/orientation.rs:1754`) | limitado apenas pelos 16 MiB de metadados | campos de orientação, papel, eixo de índice, coerência com o shape |

**Fato [F]:** não existe descompressão em nenhum caminho da v0.1. `ZSTD_FRAME` e os codecs 3–6 são identificadores declarados sem decodificador (`docs/format-v0.1.md` §7). Portanto **não há bomba de descompressão hoje**; o risco correspondente pertence ao plano de decoders (`HPSI-V0.2-FORMAT-DECODER-PLAN.md`).

**Fato [F]:** o workspace proíbe `unsafe_code` (`Cargo.toml`, `[workspace.lints.rust]`), e todas as alocações proporcionais a dados não confiáveis usam `try_reserve_exact` (por exemplo `reader.rs:205-219`).

---

## 3. Invariantes de segurança confirmadas na v0.1

Estas invariantes devem ser preservadas e estendidas, não substituídas:

1. **Tamanho declarado = tamanho real.** Um arquivo truncado ou com tamanho inflado não é aceito (`header.rs:27`).
2. **Cobertura exata.** A soma dos `logical_length` dos blocos de um tensor deve igualar `logical_nbytes` (`reader.rs:520-524`); offsets lógicos contíguos; payloads contíguos e sem sobreposição (`reader.rs:532`).
3. **IDs e ordenação estritos.** Tensores e blocos são numerados e ordenados; qualquer lacuna ou reordenação é erro de diretório.
4. **Sem recursão ilimitada em grafo.** Ciclos de representação/auxiliar são rejeitados por caminhamento iterativo (`reader.rs:679`, `:738`).
5. **Limites antes de alocar.** `ReaderLimits` é aplicado antes de reservar memória; não há `Vec::with_capacity` derivado de campo não confiável.
6. **Leitura em fluxo.** `verify_all` usa buffers de 64 KiB e `verify_padding` tem orçamento explícito (`reader.rs:271-283`).
7. **Publicação sem sobrescrita.** O importador grava arquivo temporário, faz `sync_all`, reabre, verifica e só então publica por `hard_link` (`crates/hpsi-ops/src/model_import_writer.rs:230-275`).
8. **Integridade é de corrupção acidental.** CRC32C não autentica e não protege contra produtor malicioso (`docs/format-v0.1.md` §8). Nenhuma documentação da v0.2 pode sugerir o contrário.

---

## 4. Avaliação da estrutura `fuzz/` atual

### 4.1 Fato [F] — configuração

| Item | Estado observado |
|---|---|
| Workspace | `fuzz/` separado (`members = ["."]`), `publish = false` |
| Dependências | `libfuzzer-sys = "0.4"`, `hpsi-format` por caminho |
| Alvos | `fuzz_header` (chama `Header::parse`), `fuzz_model_reader` (abre `ModelReader` sobre `MemorySource` e chama `verify_all`) |
| Corpus | 42 arquivos em `fuzz/corpus/fuzz_header`; 627 em `fuzz/corpus/fuzz_model_reader`; ≈12 MB no total |
| Artefatos de crash | `fuzz/artifacts` vazio (0 arquivos) |
| Cobertura | um único `.profraw` em `fuzz/coverage`, sem relatório gerado |
| CI contínuo | `ci.yml` apenas formata e compila os alvos (`cargo +nightly check --bins`); não executa fuzzing |
| Campanha manual | `fuzz.yml` é `workflow_dispatch`, padrão de 600 s por alvo, dois alvos, timeout de 30 min |
| Política de dependências | `fuzz/deny.toml` com allow-list MIT/Apache-2.0/Unlicense/Unicode-3.0 e exceção NCSA apenas para `libfuzzer-sys = "=0.4.13"` |

### 4.2 Lacunas

| # | Lacuna | Consequência |
|---:|---|---|
| L1 | Apenas `hpsi-format` é fuzzado | `hpsi-ops` — importador Safetensors, calibração, manifesto, auditoria de orientação, executor VQ — não tem nenhum alvo |
| L2 | Nenhuma execução contínua | regressões de parser só aparecem em campanha manual, que depende de alguém disparar o workflow |
| L3 | `fuzz_model_reader` descarta entradas > 8 MiB e copia o buffer (`data.to_vec()`) | limites entre 8 MiB e 1 TiB não são exercitados; pico de memória ≈ 2× a entrada |
| L4 | Sem `-max_len`, `-timeout`, `-rss_limit_mb` ou dicionário | campanhas crescem sem teto de recurso e sem semântica de campos que ajudaria a atingir caminhos profundos |
| L5 | Nenhuma medição de cobertura versionada | não há critério objetivo para dizer que um parser foi exercitado |
| L6 | Sem alvo de round-trip (escritor → leitor) | invariantes do escritor são cobertas só por testes de unidade |
| L7 | Corpus não versionado com metadados de origem | não se sabe se os 627 casos cobrem os ramos de erro que interessam |

**Fato [F]:** o corpus atual não contém nenhum crash salvo; a ausência de artefatos é consistente com "nenhum crash encontrado", não com "caminho exaustivamente validado".

---

## 5. Achados da auditoria

Severidade: **A** = disponibilidade/DoS relevante; **B** = cobertura insuficiente; **C** = robustez/higiene.

### F-01 — Detecção de duplicatas quadrática em `user.source_tensors` (severidade A)

**[F]** `audit_container` percorre todas as entradas de proveniência e, para cada nome, faz `described.iter().any(|known| known == entry_name)` (`orientation.rs:1766`). Em seguida, para cada tensor rank-2, repete a varredura linear (`orientation.rs:1812`). Não existe limite para o número de entradas além dos 16 MiB de metadados.

**[H]** Com ~200 000 entradas mínimas em 16 MiB, o número de comparações de string fica na ordem de 2 × 10¹⁰. `inspect` e `verify` chamam essa auditoria, portanto um arquivo HPSI estruturalmente válido pode consumir minutos de CPU — um DoS local barato contra ferramentas de auditoria.

**[R]** Para a v0.2: substituir por `HashSet`/`BTreeSet` (O(n log n) ou O(n)) e aplicar um teto explícito de entradas de proveniência (por exemplo 100 000) com erro tipado. Correção é pequena, mas **não deve ser feita nesta missão** por congelamento do v0.1.

### F-02 — `hpsi-ops` sem fuzzing (severidade B)

**[F]** `fuzz/Cargo.toml` depende apenas de `hpsi-format`. O importador Safetensors aceita JSON com offsets e produtos de shape; o caminho é significativamente mais complexo que o cabeçalho HPSI e não tem alvo.

**[R]** Prioridade P0: alvos `fuzz_safetensors_header`, `fuzz_calibration_json`, `fuzz_architecture_manifest`, `fuzz_vq_executor` e `fuzz_orientation_audit`.

### F-03 — Fuzzing não contínuo (severidade B)

**[F]** `ci.yml` compila os alvos mas não os executa; `fuzz.yml` é manual.

**[R]** P0: job noturno com orçamento fixo (ver §8), teto de tempo por alvo e upload de artefatos; execução obrigatória em campanha de release.

### F-04 — Teto artificial de 8 MiB no leitor (severidade C)

**[F]** `fuzz_model_reader` retorna cedo para entradas > 8 MiB e duplica o buffer ao construir `MemorySource`.

**[R]** Classificar entradas em faixas: pequenas (< 1 MiB) para throughput; médias (até 64 MiB) com `-rss_limit_mb` explícito; o limite de 1 TiB jamais deve ser exercitado por alocação real, apenas por validação de campos.

### F-05 — Ausência de parâmetros de campanha (severidade C)

**[F]** Nenhum `-max_len`, `-timeout`, `-rss_limit_mb` ou dicionário nos workflows.

**[R]** Definir por alvo `max_len`, `timeout` e `rss_limit_mb`, e um dicionário com tokens do formato (`HPSS`, nomes de codecs, `"format":"hpsi"`, `tensor_names`, `user`, `source_tensors`).

### F-06 — Clonagem de proveniência (severidade C)

**[F]** `provenance_entries` clona a lista inteira de entradas (`orientation.rs:841`) antes da auditoria.

**[R]** Emprestar `&Value` em vez de clonar; o ganho é ~2× no pior caso de 16 MiB. Baixa prioridade isolada, mas trivial junto com F-01.

### F-07 — Metadados HPSI não rejeitam chaves JSON duplicadas (severidade C)

**[F]** Metadados usam `serde_json::from_slice` direto (`metadata.rs:18`), onde a última chave vence silenciosamente. O cabeçalho Safetensors, ao contrário, rejeita duplicatas via visitor dedicado (`safetensors.rs:118-222`).

**[H]** A divergência cria ambiguidade de interpretação entre produtores (um emissor pode sobrescrever `user` ou `model` sem erro), sem impacto de memória.

**[R]** v0.2: aplicar o mesmo visitor ao bloco de metadados. Exige decisão sobre compatibilidade (ver `HPSI-V0.2-FORMAT-DECODER-PLAN.md` §5), pois artefatos v0.1 com duplicatas hoje são aceitos.

### F-08 — Recursão de JSON depende do limite interno da biblioteca (severidade C, hipótese)

**[F]** `max_json_depth = 32` é verificado **depois** da desserialização (`metadata.rs:81-122`); `serde_json` impõe limite interno próprio.

**[H]** O limite interno (128 níveis) impede estouro de pilha antes da checagem; não foi encontrado teste que exercite aninhamento extremo.

**[R]** Adicionar caso de teste com aninhamento próximo do limite e documentar a dependência desse comportamento da biblioteca.

### F-09 — `expect` internos (informativo)

**[F]** Há `expect` em invariantes internas: spool do importador (`model_import_writer.rs`) e `entry.role.expect("checked above")` (`orientation.rs:1109`).

**[H]** Não são alcançáveis por dados não confiáveis porque o estado é validado antes.

**[R]** Manter, mas incluir no alvo de fuzz de round-trip para confirmar que nenhum caminho os viola.

### F-10 — Sem autenticidade (informativo, documentado)

**[F]** CRC32C detecta corrupção acidental; não há hash criptográfico nem assinatura.

**[R]** A v0.2 não deve introduzir criptografia sem um caso de uso aprovado; se houver, é mudança de formato e precisa de versão própria.

---

## 6. Plano de fuzzing proposto para a v0.2

### 6.1 Alvos

| Prioridade | Alvo | Entrada | Oráculo |
|---|---|---|---|
| P0 | `fuzz_safetensors_header` | bytes brutos do arquivo | `SafeTensorFile::open` não entra em pânico, não aloca além do teto, retorna erro tipado |
| P0 | `fuzz_safetensors_read` | header + janela de leitura | `read_f32_elements_into` e `TransposedFloatReader` respeitam limites de janela e recusam não finitos |
| P0 | `fuzz_header` (existente, endurecido) | header | igual, com `max_len = 160` |
| P0 | `fuzz_model_reader` (existente, endurecido) | container | `open` + `verify_all` + `verify_padding` com orçamento |
| P1 | `fuzz_orientation_audit` | container + manifesto opcional | `audit_container` termina dentro do tempo e não amplifica memória |
| P1 | `fuzz_calibration_json` | JSON de calibração | `ActivationCalibration::from_json` + `validate` |
| P1 | `fuzz_architecture_manifest` | JSON de arquitetura | `ArchitectureFacts::from_json` |
| P2 | `fuzz_vq_executor` | par codebook/índices + janela de linhas | `ProjectionExecutor::new` + `matvec_rows` |
| P2 | `fuzz_writer_roundtrip` | descritores gerados | artefato escrito é reaberto e verificado |

### 6.2 Corpus

- Reaproveitar os 42/627 casos existentes como semente mínima.
- Adicionar sementes estruturais por alvo: cabeçalho válido mínimo, cabeçalho válido com cada diretório vazio, container com um tensor RAW de 1 byte, Safetensors com 1 tensor F32 1×1, Safetensors com BF16/F16, calibração mínima válida, manifesto mínimo válido.
- Manter `fuzz/corpus/<alvo>/` versionado e um `README` por alvo com a origem de cada semente (gerada por código, não copiada de modelo real).
- Não versionar entradas derivadas de checkpoints reais; usar séries sintéticas determinísticas.

### 6.3 Sanitização

- `cargo-fuzz` com ASan e UBSan (padrão em Linux); execução adicional em MSan é opcional e depende de toolchain estável para as dependências.
- Windows/MSVC fica fora das campanhas automatizadas nesta versão; os testes de integração locais continuam sendo o gate de plataforma.

### 6.4 Duração e critérios de cobertura

| Campanha | Duração por alvo | Critério de saída |
|---|---|---|
| PR (smoke) | 60 s, apenas alvos P0 | build + execução sem crash; não bloqueia por cobertura |
| Noturna | 30 min | nenhum crash; corpus cresce; relatório de cobertura publicado |
| Semanal estendida | 4 h | nenhum crash; estabilidade do corpus |
| Release | 24 h por alvo P0/P1 | nenhum crash; cobertura de linhas do parser ≥ 90 % (medida por `cargo llvm-cov` sobre os testes de fuzz) |

**[D]** O patamar de 90 % é proposta, não medição. Precisa de aprovação e de uma medição inicial para ser calibrado. Sem medição prévia, o critério correto é "sem regressão em relação ao baseline medido", não um número arbitrário.

### 6.5 Propriedades (invariantes testáveis)

Além de "não entra em pânico", cada alvo deve afirmar:

1. Erro tipado, nunca `unwrap`/`panic` em dados não confiáveis.
2. Nenhuma alocação excede `ReaderLimits` nem o teto do alvo.
3. Toda leitura de payload fica dentro de `[offset, offset+length)`.
4. Nenhum caminho decodifica codec ≠ 1 na v0.2 inicial; codec desconhecido retorna `UnsupportedCodec`.
5. `verify_all` só retorna sucesso quando todos os registros declarados conferem.
6. Tempo de execução do `audit_container` é aproximadamente linear no tamanho da proveniência após a correção de F-01.

---

## 7. Gates de segurança para a v0.2

| Gate | Critério |
|---|---|
| G-S1 | `cargo audit` sem avisos abertos |
| G-S2 | `cargo deny check` no workspace e em `fuzz/` |
| G-S3 | Nenhuma dependência nova sem licença compatível, versão fixada e justificativa registrada (relevante para o decoder Zstandard) |
| G-S4 | `cargo clippy -- -D warnings` e `cargo +nightly fmt --check` |
| G-S5 | Fuzzing P0 executado na campanha de release com artefatos publicados |
| G-S6 | Nenhum `unsafe` novo (lint `forbid` mantido) |
| G-S7 | Cobertura de fuzz medida e comparada ao baseline antes de qualquer release |

O ponto G-S3 é o mais sensível: qualquer decoder que dependa de C (`zstd-sys`) altera a matriz de build e a política de licenças; a alternativa pura em Rust precisa ser avaliada com os mesmos critérios (ver plano de decoders).

---

## 8. Orçamento de recursos

Nenhuma campanha longa será executada sem aprovação. Estimativas abaixo assumem runner Linux de 4 vCPU e são **orçamento proposto**, não consumo medido.

| Campanha | Alvos | Duração | Frequência | Custo estimado |
|---|---|---:|---|---|
| PR smoke | 4 P0 | 60 s cada | por PR | ~5 min de runner por PR |
| Noturna | 4 P0 + 3 P1 | 30 min cada | diária | 3,5 h de CPU/dia |
| Semanal | 7 alvos | 4 h cada | semanal | 28 h de CPU/semana |
| Release | 4 P0 + 3 P1 | 24 h cada | por release | 168 h de CPU/release |
| Cobertura | 7 alvos | 15 min cada | por release | ~2 h de CPU/release |
| Armazenamento | corpus + artefatos | — | contínuo | estimar após a primeira campanha; hoje o corpus ocupa ≈12 MB |

Restrições:

- Nenhum download de modelo, dataset ou corpus externo sem autorização explícita.
- Nenhum envio de artefatos para serviços externos.
- Campanhas de release só após os gates de correção (F-01) e de cobertura (F-02) estarem fechados.

---

## 9. Riscos residuais

| Risco | Probabilidade | Impacto | Mitigação |
|---|---|---|---|
| F-01 explorado contra ferramenta de auditoria | média | alto (CPU) | correção P0 com `HashSet` + teto |
| Regressão silenciosa em `hpsi-ops` | média | alto | fuzzing P0 e testes de propriedade |
| Novo decoder introduzir bomba de saída | média | alto | limites encadeados e alvo de fuzz obrigatório antes de habilitar o codec |
| Dependência C do Zstandard quebrar build reprodutível | média | médio | avaliar alternativa pura em Rust e fixar versão |
| Assumir que CRC32C autentica | baixa | médio | manter texto normativo explícito |

---

## 10. Decisões pendentes

1. **[D] Aprovar a correção de F-01 na v0.2** e o teto de entradas de proveniência (valor a definir).
2. **[D] Aprovar o conjunto de alvos P0/P1** e a execução noturna com o orçamento da §8.
3. **[D] Definir o patamar de cobertura** com base em uma medição inicial, em vez de fixar 90 % de antemão.
4. **[D] Autorizar (ou não) dependência com código C** para o decoder Zstandard, com a política de licenças correspondente.
5. **[D] Decidir se metadados passarão a rejeitar chaves duplicadas** (F-07), o que é mudança de comportamento de leitura.
