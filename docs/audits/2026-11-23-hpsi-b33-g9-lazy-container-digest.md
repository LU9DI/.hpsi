# HPSI v0.2 — B3.3: fechamento do G-9 (digest do container opcional/lazy)

**Data:** 2026-11-23
**Fase:** B3.3 (correção isolada do G-9)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Baseline declarado pela missão:** HEAD após os commits B3.2 `e522d4a` e `9098e5f`
**Baseline encontrado:** `9098e5f` (B3.2 concluído; ver §1)
**SHA de saída:** `c6b18c9` (implementação) + commit deste relatório

**Escopo respeitado:** apenas `crates/hpsi-ops/src/integration.rs`,
`crates/hpsi-ops/examples/integration_evidence.rs`,
`crates/hpsi-ops/tests/integration_b26.rs`,
`crates/hpsi-ops/tests/integration_g9.rs` e este relatório. Sem runtime, sem
`matvec`, sem G-2, sem bridge `ArchitectureFacts`, sem mudança no formato físico
v0.1 ou no Manifest v3, sem dependência nova, sem download, sem `push`, `merge`,
`rebase`, `tag`, `release`, `deploy`, sem `git add -A` e sem comando destrutivo.

---

## 0. Resumo

O G-9 dizia que o SHA-256 integral do container era calculado incondicionalmente
ao abrir um snapshot, custava 26,6% de uma carga em B2.6 e não era consultado por
nenhum portão — ou seja, era um rótulo de auditoria apresentado no lugar onde um
leitor poderia supor uma garantia de integridade.

A correção aplicada:

1. abrir um snapshot **não** calcula mais o digest;
2. o digest passa a ser pedido explicitamente por
   `ExperimentalIntegration::container_digest()`, que o calcula **uma vez** sobre o
   buffer imutável `Arc<[u8]>` e reutiliza o resultado;
3. `ContainerSnapshot::Owned` deixa de carregar `sha256`; portanto um snapshot
   clonado ou compartilhado não pode carregar um digest velho nem sugerir que foi
   hasheado;
4. um snapshot fornecido pelo chamador (`CallerProvided`) **não tem digest** e o
   pedido é recusado com `IntegrationFailure::Source` — ausência explícita, nunca
   string vazia nem prova de validade;
5. nenhuma verificação obrigatória foi alterada: payloads, Manifest v3, binding,
   máscaras e `SafeLoader` continuam verificando exatamente o que verificavam.

**Estado do G-9: CLOSED**, com as limitações de §10 (nenhuma delas reabre o gap).

---

## 1. Baseline e segurança

### 1.1 Estado encontrado

| Item | Esperado pela missão | Encontrado | Situação |
| --- | --- | --- | --- |
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | confere |
| HEAD | após `e522d4a` e `9098e5f` | `9098e5f` | confere |
| Index | limpo | limpo | confere |
| Rastreados modificados | 0 | 0 | confere |
| Não rastreados | 64 (B3.1) + artefatos de B3.2 | **65 entradas** | confere (`.tmp-phase4/phaseB32/` presente) |
| `.tmp-phase4/phaseB31/` | preservado | presente, intocado | confere |

Entrada: 65 entradas não rastreadas. Saída: as mesmas 65, mais
`.tmp-phase4/phaseB33/` (evidência desta fase). O novo teste
`crates/hpsi-ops/tests/integration_g9.rs` passou a ser rastreado no commit de
implementação. Nenhum item não rastreado foi removido, renomeado ou lido como
entregável.

### 1.2 Comandos que não foram executados

Nenhum `git add -A`, nenhum `git reset --hard`, `git clean`, `git push`, `merge`,
`rebase`, `tag`, `release` ou `deploy`. Cada commit usou caminhos explícitos e o
diff staged foi inspecionado antes de commitar.

---

## 2. Auditoria do comportamento anterior

### 2.1 Onde o digest existia

| Ponto | Papel anterior |
| --- | --- |
| `integration.rs::open_owned` | calculava `digest_hex(&bytes)` incondicionalmente e gravava em `ContainerSnapshot::Owned { bytes, sha256 }` |
| `integration.rs::IntegrationPhases::container_digest_nanos` | media esse cálculo dentro da abertura |
| `examples/integration_evidence.rs::matrix` | lia `sha256` do snapshot para o relatório |
| `examples/integration_evidence.rs::path` | imprimia a fase `container_digest_nanos` |
| `examples/integration_evidence.rs::lookup` | imprimia `container_sha256` para o teste de paridade Python |
| `tests/integration_b26.rs` | comparava `sha256` do snapshot com o hash do arquivo |
| `tests/test_b26_integration_parity.py` | recalculava `sha256(container.raw)` e comparava com a evidência |

O `SafeLoader`, o binding, as máscaras, o `audit_boundaries` e o kernel VQ **não**
liam o digest integral. O loader e o binding usam digests individuais de payload,
que são outros valores e continuam obrigatórios.

### 2.2 Propriedades observadas

| Pergunta | Resposta anterior |
| --- | --- |
| Calculado mais de uma vez? | Não: uma vez por abertura; duas aberturas calculavam duas vezes. |
| Armazenado? | Sim, no enum do snapshot, por toda a vida do valor. |
| Podia ser invalidado? | Não havia invalidação — o buffer é imutável —, mas o campo vivia no snapshot, que é `Clone`. |
| Havia pressuposto de que sempre existia? | Sim: `Owned` sempre tinha `sha256`; o exemplo e o teste de paridade dependiam disso. |
| Alguém comparava com referência externa? | Não. O documento declara digests dos pesos de origem, não do `.hpsi`. |
| Algum portão o consultava? | Não. |

Não foi modificado código nesta etapa de inspeção.

---

## 3. Contrato implementado

### 3.1 Superfície

```rust
pub enum ContainerSnapshot {
    Owned { bytes: u64 },   // sem digest
    CallerProvided,         // sem digest por contrato
}

impl ExperimentalIntegration {
    /// SHA-256 do buffer imutável, calculado no primeiro pedido e cacheado.
    /// Não é garantia de integridade.
    pub fn container_digest(&self) -> Result<String, IntegrationError>;

    /// O digest se já foi pedido; não calcula nada.
    pub fn container_digest_if_computed(&self) -> Option<&str>;
}
```

`IntegrationPhases::container_digest_nanos` permanece na API e vale **0** por
construção desde G-9. O campo foi mantido para que relatórios anteriores não
desalinhem e para que a ausência do custo seja explícita; o custo de um pedido
deve ser medido no ponto da chamada (o exemplo o faz com `Instant`).

### 3.2 Semântica

| Regra | Implementação |
| --- | --- |
| Não calcular ao criar/abrir | `open_owned` não chama `digest_hex`; `open_source` também não |
| Pedido explícito | `container_digest()` |
| Reutilização segura | `OnceLock<String>` por `ExperimentalIntegration`, sobre `Arc<[u8]>` imutável |
| Digest de estado anterior não reutilizável | não existe "estado" mutável: o único buffer é o `Arc<[u8]>` lido na abertura; não há caminho em disco sendo seguido |
| Distinção não-calculado × calculado × indisponível | `container_digest_if_computed() == None` (não calculado), `Some` (calculado), `container_digest()` = `Err(Source)` (indisponível por ser `CallerProvided`) |
| Ausência não é prova de integridade | documentado no módulo, no enum e no método; nenhum portão a consulta |
| Não enfraquecer SafeLoader | nenhuma linha de `loader.rs`, binding, máscaras ou `audit_boundaries` foi alterada |
| Sem cache global | o cache é um campo do valor; não há `static`, arquivo ou cache compartilhado |

### 3.3 O que o digest cobre

O SHA-256 cobre **o arquivo completo exatamente como foi lido para o buffer**:
header, metadados, diretórios, regiões de payload, padding e trailers de
integridade. Não é um digest canônico de uma representação reconstruída, não é o
digest de um payload individual e não é o `manifest_sha256`.

Para `pythia94.hpsi` o valor produzido é
`b55d0b6edff56f125550726ef4eb8b33e0ce1b7bf68e505698f0b2c204559479`, idêntico ao
registrado em B2.6/B3.1. Para o fixture `bound.hpsi`:
`e0d62f5513570424fab5dd806b62e25d4fda64d5a5ca6909dd9965547d169c25`.

---

## 4. Threat model

| # | Cenário | Antes | Depois |
| --- | --- | --- | --- |
| 1 | Container modificado depois da abertura | O buffer `Arc<[u8]>` já imunizava; o digest ficava congelado junto | Igual: o digest é calculado sobre o mesmo buffer, nunca relido do disco |
| 2 | Arquivo substituído mantendo o caminho | O buffer não seguia o caminho | Igual; teste `the_digest_does_not_follow_a_rewritten_origin` fixa isso |
| 3 | Mudança concorrente durante a leitura de abertura | `fs::read` podia observar um arquivo rasgado; o loader recusaria pelos digests declarados | Igual; o digest nomeia exatamente os bytes que foram lidos, sem alegar leitura atômica |
| 4 | Digest calculado antes de mudança de estado | Inexistente: o estado não muda | Inexistente: o buffer é imutável e o cache só pode conter o hash dele |
| 5 | Snapshot clonado ou compartilhado | O clone copiava o `sha256`, podendo sugerir um digest "do clone" | O snapshot não tem digest; o cache pertence ao valor que possui o buffer |
| 6 | Leitura parcial ou erro de I/O | O digest era do buffer já lido; falha de leitura abortava antes | Igual: falha de abertura não produz valor e, portanto, não produz digest; `CallerProvided` nunca inventa um |
| 7 | Confusão entre digest integral e digest de payload | Nomes distintos, mas o campo no snapshot facilitava a leitura errada | A distinção é estrutural: o digest integral é método separado; payload/pair digests continuam no loader/binding |
| 8 | Consumidor assume que digest ausente = container válido | Possível, porque `Owned` sempre tinha digest | Impossível: `CallerProvided` retorna `Err`; `Owned` não calculado retorna `None` em `_if_computed`, e a validade é decidida pelo loader |

Nenhuma linha do threat model mostra o digest alterando o resultado de um portão.
Por isso torná-lo opcional **não relaxa verificação**: não havia verificação
dependente dele.

---

## 5. Implementação

### 5.1 `integration.rs`

- `ContainerSnapshot::Owned { bytes, sha256 }` → `Owned { bytes }`.
- `ExperimentalIntegration` ganhou `owned: Option<Arc<[u8]>>` e
  `container_digest: OnceLock<String>`.
- `open_owned` converte uma vez `Vec<u8>` → `Arc<[u8]>`, entrega um clone ao
  `MemorySource` e guarda o mesmo `Arc` para o digest. Não há segunda cópia do
  container.
- `container_digest()`:

  1. devolve o cache, se existir;
  2. recusa `CallerProvided` com `IntegrationFailure::Source`;
  3. calcula com `digest_hex` dentro de `OnceLock::get_or_init` e devolve o valor.

- `container_digest_if_computed()` expõe o estado sem calcular.
- `Debug` mostra o estado do digest (`None`/`Some`) sem calcular.
- Um contador `#[cfg(test)]` torna "calculado uma vez" observável sem medição de
  tempo; testes de integração não o veem.

### 5.2 Exemplo e testes existentes

- `integration_evidence.rs` pede o digest explicitamente em `lookup` e `path`,
  mede o pedido em `path` (`container_digest_request_nanos`) e separa no `bench`:
  `load` (sem digest), `load_with_digest`, `container_digest.first` e
  `container_digest.cached`.
- `integration_b26.rs` passou a pedir o digest e a afirmar
  `phases.container_digest_nanos == 0` na abertura.

### 5.3 O que **não** mudou

Formato físico v0.1, header, CRC32C, `ReaderLimits`, Manifest v3, schema,
`SafeLoader`, verificação de payloads, binding, máscaras, kernel VQ, fuzz
targets e workflows de CI (B3.2). Nenhuma dependência foi adicionada.

---

## 6. Testes

### 6.1 Novos testes

`crates/hpsi-ops/tests/integration_g9.rs` (11 testes):

| Teste | O que fixa |
| --- | --- |
| `opening_the_snapshot_does_not_compute_the_digest` | fase = 0 ns e `_if_computed == None` após abrir |
| `operations_that_need_no_digest_do_not_depend_on_one` | lookup, máscara e `audit_boundaries` funcionam e não calculam o digest |
| `the_digest_is_the_sha256_of_the_exact_container_bytes` | fixture: hash dos bytes exatos |
| `the_pinned_pythia_digest_is_the_sha256_of_the_file` | Pythia: mesmo valor de B2.6 (skipped se o artefato não existir) |
| `a_caller_provided_source_has_no_digest` | `CallerProvided` ⇒ `Err(Source)`, sem string vazia; loader/binding continuam funcionando |
| `a_cloned_snapshot_carries_no_digest` | clonar o snapshot não calcula nem transporta digest |
| `the_digest_does_not_follow_a_rewritten_origin` | arquivo reescrito após abrir não muda o digest; reabrir falha |
| `a_failed_read_never_produces_a_digest` | arquivo ausente ⇒ falha de abertura, sem valor e sem digest |
| `a_failing_source_is_refused_at_open_and_yields_no_value` | fonte que falha toda leitura ⇒ `Load`/`Container` |
| `concurrent_requests_agree_on_the_same_immutable_bytes` | 8 threads pedem o digest e concordam |
| `the_container_digest_is_not_a_payload_or_pair_digest` | digest integral ≠ codebook ≠ indices ≠ `manifest_sha256` |

Teste unitário em `integration.rs`:

| Teste | O que fixa |
| --- | --- |
| `the_container_digest_is_computed_once_on_request` | abertura sem hash; primeiro pedido incrementa o contador uma vez; segundo pedido não incrementa |

O teste `integration_b26::the_pinned_pythia_checkpoint_integrates_end_to_end`
foi atualizado para o novo enum, para pedir o digest e para exigir fase zero.

### 6.2 Comandos e resultados

| Comando | Resultado |
| --- | --- |
| `cargo test -q -p hpsi-ops --test integration_g9` | **11 passed**, 0 failed |
| `cargo test -q -p hpsi-ops --lib the_container_digest_is_computed_once_on_request` | **1 passed** |
| `cargo test -q -p hpsi-ops --test integration_b26` | **24 passed**, 0 failed |
| `cargo test -q --workspace` | **575 passed, 0 failed, 1 ignored** (32 binários) |
| `cargo fmt --all --check` | limpo |
| `cargo clippy -q --workspace --all-targets -- -D warnings` | 0 warnings |
| `python -m pytest tests -q` | **759 passed** (530,73 s) |
| `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` |
| `cargo run -q --release -p hpsi-ops --example integration_evidence -- path` | `container_digest_nanos = 0`; `container_sha256 = b55d0b6e…` |

Delta Rust: **+12** = 11 de `integration_g9` + 1 unitário; 563 (B3.1/B3.2) + 12 =
575. Nenhum teste existente foi removido ou filtrado.

Nota de execução: a primeira invocação de `pytest` foi feita sem
`~/.cargo/bin` no `PATH`; as fixtures que chamam `cargo run` falharam por
`FileNotFoundError`. Reexecutada com o `PATH` correto, passou inteira (759). O
log da tentativa e o da execução válida estão em `.tmp-phase4/phaseB33/`.

### 6.3 Suítes de segurança e paridade

- O teste adversarial de B2.6 (`integration_b26`, 24 testes) continua passando:
  identidade, documento, binding, TOCTOU, orçamentos e leituras injetadas.
- A paridade Rust/Python (`tests/test_b26_integration_parity.py`) continua
  comparando o SHA-256 calculado em Python com `container_sha256` produzido pelo
  exemplo — agora sob pedido explícito — e passou dentro dos 759.
- Nenhum target de fuzz ou workflow foi tocado; a cobertura F7/B3.2 permanece
  como estava.

---

## 7. Benchmark

### 7.1 Metodologia

Mesmo caminho sintético de B2.6: `pythia94.hpsi` (29 844 284 B), documento e
config pinados em `tests/fixtures/manifest_v3/real-pythia70m/`, sem download.
Três execuções independentes de:

```text
cargo run -q --release -p hpsi-ops --example integration_evidence -- bench
```

Cada execução mede 11 aberturas sem digest, 3 aberturas com pedido de digest e 21
reutilizações do cache; os números abaixo são medianas (e dispersão) das amostras.
O host não tem isolamento de núcleo, então as execuções 2 e 3 ficaram mais lentas
em **todos** os estágios; por isso a comparação relevante é dentro de cada
execução, não entre execuções.

### 7.2 Resultados

| Execução | load sem digest | digest, 1º pedido | digest em cache | load com digest | digest ÷ load com digest |
| --- | --- | --- | --- | --- | --- |
| 1 | **649,11 ms** | **194,48 ms** | **0,0002 ms** | **837,34 ms** | **23,2%** |
| 2 | 1 245,85 ms | 418,14 ms | 0,0002 ms | 1 742,40 ms | 24,0% |
| 3 | 1 360,73 ms | 445,27 ms | 0,0002 ms | 1 924,86 ms | 23,1% |

O primeiro pedido da execução 1 (194,48 ms; p10 193,04, p90 217,30) é comparável
ao valor de B2.6 (197,92 ms; 26,6% de 743,55 ms). O `load` sem digest da execução 1
(649,11 ms) é menor que o total de B2.6 porque o hash não é mais pago; não se
afirma ganho percentual entre hosts ou entre execuções.

Estágios da execução 1 (medianas):

| Estágio | Mediana |
| --- | --- |
| documento (limite + parse) | 1,81 ms |
| identidade | 0,52 ms |
| leitura do arquivo (snapshot) | 16,50 ms |
| **digest do container na abertura** | **0,00 ms** |
| loader completo | 595,95 ms |
| — verificação v3 | 258,79 ms |
| — snapshot + máscaras | 344,02 ms |
| — payloads | 0,75 ms |
| binding | 17,15 ms |
| **total da abertura** | **649,11 ms** |

### 7.3 Memória

| Grandeza | Valor | Natureza |
| --- | --- | --- |
| container possuído | 29 844 284 B | o mesmo `Arc<[u8]>` de antes; não há segunda cópia |
| acréscimo do cache | 64 bytes ASCII + estado do `OnceLock` | por integração, apenas após o pedido |
| cache global / em disco | nenhum | por decisão de contrato |

### 7.4 O que não é afirmado

Não há medição de tokens/s, geração, `matvec`, latência de runtime ou ganho
percentual de produção. O benchmark mede abertura, leitura, digest sob pedido,
cache, loader e binding no caminho experimental existente.

---

## 8. Limitações remanescentes

1. **`CallerProvided` nunca tem digest**, mesmo quando o chamador passa um
   `MemorySource` imutável. É conservador de propósito: o módulo não possui o
   buffer e não pode prometer que ele não muda.
2. **O digest não é âncora externa.** Nada no documento ou no container declara o
   digest do `.hpsi`; trocar container e documento de binding juntos continua
   indetectável (G-3, aberto).
3. **`fs::read` durante escrita concorrente** pode observar um arquivo rasgado. O
   loader recusa pelos digests declarados, e o digest integral nomeia exatamente
   os bytes lidos — ele não afirma leitura atômica.
4. **`container_digest_nanos` fica em 0** por compatibilidade; medir o pedido é
   responsabilidade do chamador. O exemplo já o faz.
5. **Não há espelho Python da API.** O teste de paridade recalcula o SHA-256 em
   Python para comparar com a evidência; isso é independente e continua válido.
6. **Benchmark sem isolamento de núcleo**, com 3 execuções e variância alta do
   host. As razões e medianas são o que se afirma; valores absolutos entre
   execuções não são comparáveis.

---

## 9. Arquivos, commits e preservação

### 9.1 Commits

| Commit | Conteúdo |
| --- | --- |
| `c6b18c9` | `feat(integration): tornar o digest do container lazy e opcional` — implementação, exemplo, testes |
| commit deste relatório | `docs(b33): registrar o fechamento do G-9` |

Cada commit foi precedido de `git status`, inspeção de `git diff --cached
--stat`/`--name-only` e uso de caminhos explícitos. Nenhum commit anterior foi
alterado.

### 9.2 Arquivos modificados

| Arquivo | Mudança |
| --- | --- |
| `crates/hpsi-ops/src/integration.rs` | enum, campos, métodos, fases, teste unitário |
| `crates/hpsi-ops/examples/integration_evidence.rs` | pedido explícito, medição separada, JSON do bench |
| `crates/hpsi-ops/tests/integration_b26.rs` | novo enum + fase zero + pedido de digest |
| `crates/hpsi-ops/tests/integration_g9.rs` | 11 testes novos |
| `docs/audits/2026-11-23-hpsi-b33-g9-lazy-container-digest.md` | este relatório |

### 9.3 Preservação

- Não rastreados: 65 entradas na entrada, 66 na saída (as 65 mais
  `.tmp-phase4/phaseB33/`). `.tmp-phase4/phaseB31/` e `.tmp-phase4/phaseB32/`
  estão intactos. Nenhuma evidência anterior foi apagada ou reescrita.
- v0.1: `git diff 9098e5f..HEAD --name-only` lista apenas os quatro arquivos de
  código/teste desta fase e este relatório. Não há diff em
  `crates/hpsi-format/`, `docs/format-v0.1.md`, `specs/`, `fuzz/`, `.github/` ou
  nos contratos v1/v2/v3.
- F7/B3.2: os nove alvos de fuzz, `FUZZ_TARGETS`, limites e workflows não foram
  tocados.

---

## 10. Critério de encerramento do G-9

| # | Critério | Evidência | Status |
| --- | --- | --- | --- |
| 1 | Digest não calculado automaticamente em caminhos que não o pedem | `open_owned`/`open_source` sem `digest_hex`; fase = 0; teste `opening_the_snapshot_does_not_compute_the_digest` | **cumprido** |
| 2 | Pedido explícito produz o digest correto | `b55d0b6e…` para Pythia e `e0d62f55…` para o fixture; testes de bytes exatos | **cumprido** |
| 3 | Reutilização sem risco de stale digest | `OnceLock` sobre `Arc<[u8]>` imutável; snapshot sem campo de digest; teste de arquivo reescrito | **cumprido** |
| 4 | Nenhuma garantia obrigatória enfraquecida | nenhuma mudança em loader, binding, máscaras, payloads; `audit_boundaries` passa | **cumprido** |
| 5 | SafeLoader continua verificando tudo | `integration_b26` (24 testes) e workspace (575) passam | **cumprido** |
| 6 | Testes de segurança e regressão passam | clippy 0, fmt limpo, pytest 759, golden 74/0 | **cumprido** |
| 7 | Benchmark separa claramente os custos | §7: load, digest 1º, cache, load com digest, estágios | **cumprido** |

**G-9: CLOSED.**

---

## 11. Próximo passo

Nada de G-2, B3.4, `matvec`, bridge `ArchitectureFacts` ou runtime foi iniciado,
conforme a missão. O próximo item da ordem recomendada pela B3.1 é **G-2**
(bridge v3 → `ArchitectureFacts`, com F1/F2/F3/F9 decididos junto), que depende de
decisões de vocabulário e por isso começa por design, não por código.
