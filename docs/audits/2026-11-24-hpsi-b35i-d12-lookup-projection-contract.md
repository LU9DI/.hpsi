# HPSI v0.2 — B3.5I: formalização de D-12 e separação Lookup / Projection

**Data:** 2026-11-24
**Fase:** B3.5I (formalização contratual; **nenhuma implementação**)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada e de saída:** `db03ae7f77a898ee0495e2da80006b9ecb117446`
**Relatório base:** `docs/audits/2026-11-24-hpsi-b35h-owner-approval-and-contract.md` (827 linhas) — lido integralmente
**Natureza:** documental. Nenhuma linha de `crates/`, `apps/`, `tools/`, `fuzz/`,
`specs/`, fixtures ou `docs/format-v0.1.md` foi alterada.

**Veredito do gate: `D12_CONTRACT_RESOLVED`** — §7, com três condições que
acompanham o veredito (§7.2) e **sem autorizar implementação**.

Marcas: **[F]** fato medido nesta fase; **[D]** decisão; **[R]** recomendação;
**[H]** inferência declarada.

---

## 0. Gate

### 0.1 Gate inicial (verificado, não presumido)

| # | Item | Esperado | Encontrado | Estado |
|---|---|---|---|---|
| 1 | Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| 2 | HEAD | `db03ae7` | `db03ae7f77a898ee0495e2da80006b9ecb117446` | **confere** |
| 3 | Índice vazio | `git diff --cached` vazio | 0 linhas | **confere** |
| 4 | Árvore rastreada limpa | 0 modificações | 0 | **confere** |
| 5 | Untracked | 71 caminhos | **71** (`git ls-files -o --exclude-standard --directory`) | **confere** |
| 6 | Relatório B3.5H presente | sim, íntegro | 56 545 B, 827 linhas, 8 seções + §0/§5/§7 | **confere** |
| 7 | Bridge / `VerifiedDocument` / B3.6 implementados? | não | `VerifiedDocument`, `from_verified_document`, `FactsProvenance`, `ProfileConfirmed`, `resolve_vq_lookup_layout`, `OutputEmbedding`: **0 ocorrências** em `crates/`, `apps/`, `tools/` | **confere** |

Nenhuma divergência. A missão prosseguiu sem correção automática.

### 0.2 Estado final

| Item | Valor |
|---|---|
| Commits nesta fase | **1, exclusivamente documental** (este relatório) |
| Código alterado | **nenhum** |
| `resolve_vq_layout` | **intocado** |
| `resolve_vq_lookup_layout` | **especificado, não implementado** |
| Rust / Python | intocados |
| Manifest v3 / `ArchitectureFacts` / formato v0.1 | intocados |
| Untracked | **71 preservados** + `.tmp-phase4/phaseB35i/` (evidência, ver §0.3) |

### 0.3 Evidência produzida nesta fase

| Artefato | Conteúdo |
|---|---|
| `.tmp-phase4/phaseB35i/baseline-suites.log` | as cinco suítes de projeção executadas (**94 testes verdes**, §5.1) |
| `.tmp-phase4/phaseB35i/README.md` | o que foi medido e como |

Nada além disso. Nenhum diretório pré-existente foi tocado.

---

## 1. D-12 — decisão formal registrada

| Campo | Valor |
|---|---|
| **Identificador** | **D-12** (B3.5H §5.2, BLK-6) |
| **Estado** | **`APPROVED`** |
| **Alternativa aprovada** | **A** — criar resolvedor independente `resolve_vq_lookup_layout`, preservando integralmente a política positiva de `resolve_vq_layout` |
| **Aprovador** | proprietário do projeto (autorização registrada no enunciado desta fase) |
| **Data da aprovação** | 2026-11-24 |
| **Escopo aprovado** | separação **contratual** entre o caminho de lookup e o caminho de projection |
| **Escopo não aprovado** | implementação de código, bridge, `VerifiedDocument`, `ArchitectureFacts`, Manifest v3, B3.6, `matvec`, runtime, formato físico v0.1 |
| **Dependências** | B14/B14a–B14j (matriz de isolamento, §4); F9; `integration_b26`; `EmbeddingBinding::verify`; preservação da política positiva de `resolve_vq_layout` (`8c27347`) |
| **Decisão irmã em aberto** | **D-15** (§6.4): exposição de `EmbeddingBinding::layout()` — necessária porque concede hoje uma conversão lookup→`HpsiVqLayout` (§3.2.9, fato F-1) |
| **Efeito sobre A1–A11** | **nenhum**; ver §1.1 |

### 1.1 A1–A11 não são tocadas por esta fase

D-12 não é A1–A11: aquelas tratam da autoridade do perfil, do vocabulário de
papéis, do transporte de `role_evidence`, de `aliases` e da assurance. D-12 trata
de **quem pode servir um layout**. As onze permanecem, individualmente,
`REQUIRES_HUMAN_APPROVAL` — inclusive A8, de que D-12 depende indiretamente (§6.1).

> **Regra respeitada:** nenhuma aprovação desta fase altera o estado de A1–A11.

### 1.2 Justificativa (reproduzida e ampliada a partir de B3.5H §5.2)

1. **[F] O único consumidor de layout em produção é o caminho de lookup.** Em
   `crates/hpsi-ops/src/` o único chamador de `resolve_vq_layout` é
   `EmbeddingBinding::verify` (`integration.rs:538`), que serve exatamente
   `gpt_neox.embed_in.weight` (`integration.rs:1183`, `EMBEDDING_TABLE`).
2. **[F] A política positiva de `resolve_vq_layout` recusa qualquer papel
   não-projeção** (`orientation.rs:2594-2603`), o que inclui `embedding_table`,
   `other` e qualquer variante futura.
3. **[F] Portanto, com os papéis que A4 exige, o resolvedor atual recusa o tensor
   que a integração precisa** — medido em B3.5H §5.2, com e sem
   `allow_unverified`. F9 (`None,true → Some(&facts),false`) e B2 eram, como
   escritos, insatisfazíveis.
4. **[F] A correção já estava nomeada desde B3.1** (G-2, "Evidência"): *"a correção
   natural — um `resolve_vq_lookup_layout` espelhado — é a primeira tarefa de uma
   fase de consolidação"*.
5. **[D] Alternativa A preserva as duas propriedades exigidas de uma vez:** o
   matvec continua com política positiva intacta, e o lookup ganha contrato
   próprio, mais estrito em papel e mais forte em dimensão (§3.2.6).
6. **Alternativas rejeitadas.** (B) excluir o lookup do escopo deixaria F9 aberto e
   a integração sem contrato; (C) fatos sem papéis anularia A4/A8 — a ponte deixaria
   de suprir o papel que é a sua razão de existir.

---

## 2. Arquitetura dos dois caminhos

```
                    proveniência do container (user.source_tensors)
                                     │
                    audit_entry(&index, entry, facts)          ← compartilhado:
                                     │                           validação de layout,
                                     │                           shape física, orientação
              ┌──────────────────────┴──────────────────────┐
              ▼                                             ▼
   resolve_vq_layout                            resolve_vq_lookup_layout
   (projeção / matvec)                          (tabela indexada / lookup)
              │                                             │
   admissão POSITIVA:                           admissão POSITIVA-INVERSA:
   só papel de projeção                         só papel de tabela indexada
   `Unknown` isento → assurance                 `Unknown` NÃO é isento
              │                                             │
   orientação: qualquer das duas                orientação: `linear_out_in`
   (o layout é o do matvec)                     (linha endereçável = eixo 0)
              │                                             │
   shape: logical_shape                         shape: logical_shape + eixo 0
   (simetria do stream não distingue)           (as duas dimensões fixadas
                                                 independentemente pelo slot)
              │                                             │
   ResolvedVqTensor { layout, facts }           ResolvedVqLookup { layout: LookupLayout,
              │                                             facts, axis: 0 }
              ▼                                             ▼
   HpsiVqExecutor::new(...).matvec()             lookup_hpsi_rows(..) / EmbeddingBinding
```

O que é **compartilhado** e o que é **exclusivo**:

| Etapa | Compartilhada? | Por quê |
|---|---|---|
| leitura da proveniência + `audit_entry` | **sim** | mesma fonte de verdade e mesmas regras de layout (`orientation.rs:2098`); duplicá-las criaria dois dialectos |
| recusa de `disposition != quantize_vq` | sim | o par VQ não existe em tensor RAW |
| exigência de `logical_shape` | sim | o layout não é derivável sem ele |
| admissão de **papel** | **não** | a pergunta é oposta: "isto multiplica?" vs "isto é tabela indexada?" |
| exigência de **orientação** | **não** | matvec aceita as duas; lookup só a que torna a linha endereçável |
| exigência de **shape** | **não** | matvec não distingue transposição (stream simétrico); lookup **precisa** distinguir |
| tipo de retorno | **não** | impede conversão acidental lookup→projeção (§3.2.9) |
| leitura de payload | **não** | só o lookup lê bytes (o matvec recebe o `ModelReader` no executor) |

---

## 3. Especificação dos dois resolvedores

### 3.1 `resolve_vq_layout` — caminho de projeção (preservação integral)

**Nada muda.** A política positiva de `8c27347` é tratada como **invariante
congelada**: qualquer alteração nela exige decisão própria e novo gate.

| # | Invariante preservada | Evidência |
|---|---|---|
| P-1 | Admissão é política **positiva**: `!has_projection && !role.is_projection() && *role != Unknown` ⇒ recusa | `orientation.rs:2594-2603` [F] |
| P-2 | `EmbeddingTable` rejeitada, com `allow_unverified` ou sem | `orientation_test`/`orientation_contract`; B3.5R §3.4 [F] |
| P-3 | `Other` rejeitada, idem | idem [F] |
| P-4 | `Unknown` **isento** da recusa por papel; fica sujeito ao portão de assurance (`assurance.is_confirmed() \|\| allow_unverified`) | `orientation.rs:2610-2620` [F] |
| P-5 | Qualquer papel **futuro** não-projeção é recusado por construção, sem edição | comentário e forma da guarda, `orientation.rs:2585-2593` [F] |
| P-6 | Recusa por papel ocorre **antes** de `logical_shape` (2605), da assurance (2610) e da leitura do codebook (2622) | [F] |
| P-7 | Exige `disposition == quantize_vq`; recusa RAW | `orientation.rs:2567-2572` [F] |
| P-8 | Exige `logical_shape` declarado | `orientation.rs:2605` [F] |
| P-9 | `validate_entry_layout` + `check_physical_layout` continuam valendo (shape física, `index_axis`, entrelaçamento papel↔orientação) | `orientation.rs:2219-2231`, `:2043` [F] |
| P-10 | Retorno `ResolvedVqTensor` com `HpsiVqLayout { rows, cols, codebook_count }` | `orientation.rs:2624-2633` [F] |
| P-11 | Nenhum papel novo é admitido implicitamente: a guarda não enumera rejeitados | `orientation.rs:2585-2593` [F] |

**Proibição explícita:** D-12 **não** autoriza relaxar P-1…P-11 em favor do lookup.
O resolvedor de lookup é um **segundo** portão, não um afrouxamento do primeiro.

### 3.2 `resolve_vq_lookup_layout` — caminho de lookup

#### 3.2.1 Interface proposta

```rust
/// Layout de uma tabela indexada, pronto para um lookup por linha.
///
/// Tipo distinto de `HpsiVqLayout` de propósito: um resultado de lookup não é
/// autorização para `matvec`, e o tipo é o lugar onde essa assimetria fica
/// verificável (ver REQ-LKP-04 e D-15).
pub struct LookupLayout {
    rows: usize,            // linhas endereçáveis (eixo 0)
    cols: usize,            // largura decodificada por linha
    codebook_count: usize,
    codebook_tensor_id: u32,
    indices_tensor_id: u32,
    codebook_bytes: u64,
    indices_bytes: u64,
}

pub struct ResolvedVqLookup {
    pub layout: LookupLayout,
    pub facts: TensorOrientationFacts,
    /// Sempre 0 nesta versão: o lookup endereça a linha armazenada.
    pub axis: u8,
}

pub fn resolve_vq_lookup_layout(
    reader: &ModelReader,
    name: &str,
    facts: Option<&ArchitectureFacts>,
) -> Result<ResolvedVqLookup, OrientationError>;
```

Decisões de interface, com justificativa:

| Decisão | Justificativa |
|---|---|
| **Sem `allow_unverified`** | no lookup o `allow_unverified` do matvec só existe para aceitar **orientação** não confirmada. Aqui o papel é obrigatório (§3.2.3) e a orientação é derivada do eixo declarado; um tensor sem papel é recusado por `LookupRoleNotEstablished`, e um `allow_unverified` não poderia abrir isso sem reintroduzir a inferência que D-12 proíbe. Não há, portanto, o que relaxar — e um parâmetro que não pode ser honrado não deve existir. |
| **Tipo de retorno próprio** | `HpsiVqLayout` é aceito por `HpsiVqExecutor::new` (`vq.rs:1345`), que implementa `matvec`. Devolver `HpsiVqLayout` criaria, por construção, a conversão que REQ-LKP-04 proíbe. |
| **Sem `From<LookupLayout> for HpsiVqLayout`** | idem. Consumo apenas por APIs de lookup (`lookup_hpsi_rows`, `EmbeddingBinding`). |
| **`axis: u8` explícito** | o eixo é a razão de existir do contrato (§3.2.5); deixá-lo implícito em `rows`/`cols` apagaria a única informação que distingue lookup de matvec. |

#### 3.2.2 Papéis aceitos

> **L-1 (papel).** O caminho de lookup é servido **exclusivamente** por
> `TensorRole::EmbeddingTable`. Nenhum outro papel é admitido, e `Unknown` **não**
> é admitido.

| Papel efetivo (`effective_roles()`) | Lookup | Projeção (inalterada) | Justificativa do lookup |
|---|---|---|---|
| `[EmbeddingTable]` | **aceito** | recusado (P-2) | é a única função cuja semântica é "a linha é o índice"; `index_axis` fixa a orientação (`orientation.rs:519-523`) |
| `[LinearProjection]` | **recusado** — `ProjectionRoleInLookup` | aceito (P-1) | multiplicar não é indexar; servir um peso projetivo como tabela responderia outra pergunta (mesmo raciocínio do comentário de 2576-2583, invertido) |
| `[Conv1dProjection]` | **recusado** — idem | aceito | idem |
| `[Other]` | **recusado** — `LookupRoleNotIndexed` | recusado (P-3) | papel conhecido, não indexado |
| `[OutputEmbedding]` (futuro, A8) | **recusado** nesta versão — `LookupRoleNotIndexed` | recusado (P-5) | é tabela materializada, mas o eixo indexado de uma cabeça de saída é decisão de A8 e de um contrato próprio; **não** herda admissão de lookup por ser "tabela" |
| `[Unknown]` / ausência | **recusado** — `LookupRoleNotEstablished` | aceito sob assurance (P-4) | a assimetria é deliberada: no matvec, "papel não estabelecido" cai no portão de assurance, que é o mecanismo explícito de aceitação; no lookup, aceitar `Unknown` significaria **presumir que o tensor é uma tabela**, exatamente a inferência que §7.1 da missão de B3.4 e o comentário de `resolve_role` proíbem (`orientation.rs:341-357`) |
| conjunto com mais de um papel, todos tabela | aceito apenas se o conjunto coerente for exatamente `{EmbeddingTable}` | — | `roles` é conjunto (`orientation.rs:537-541`); dois papéis de tabela seriam contradição de vocabulário, não ambiguidade de layout |
| conjunto tabela+projeção (o caso atado) | **recusado** — `LookupRoleAmbiguous` | aceito se houver projeção (P-1) | é o caso documentado em `orientation-policy.md` §8: o mesmo array é alcançado como tabela e como projeção; servir o lookup é legítimo **só** quando a linha é o índice, e o conjunto misto não prova isso |

**Nota sobre o caso atado.** `has_projection` em `resolve_vq_layout`
(`orientation.rs:2595`) faz o matvec **aceitar** o conjunto misto. O lookup não
pode copiar essa regra: aceitar `{embedding_table, linear_projection}` no lookup
consumiria as linhas de um tensor usado também como projeção, sem prova de que o
eixo armazenado é o índice. Por isso L-1 usa **igualdade de conjunto**, não
pertinência.

#### 3.2.3 Identidade e assurance

| Requisito | Condição verificável | Justificativa |
|---|---|---|
| **L-2 (papel confirmado)** | `role_resolution.is_confirmed()` — origem `Agreement` ou `Manifest`, nunca `Unresolved` nem `Container` | sem confirmação não há prova de que o tensor é tabela; é o que substitui P-4 no lookup |
| **L-3 (identidade, quando o papel vem do manifesto)** | se `origin == Manifest`, então `facts.identity.verified()` | V2 só supre papel após identidade verificada (`orientation.rs:448-472`); aceitar papel suprido sem identidade reabriria a substituição que A4 fecha |
| **L-4 (confiança declarada)** | `role_assurance` pode ser `Confirmed` (Agreement) ou `DeclaredNotConfirmed` com `origin == Manifest`; `NotDeclared` é recusado | mantém a distinção de confiança de B3.5R §3.3 visível no relatório de auditoria |
| **L-5 (orientação)** | `effective_orientation()` derivada do eixo deve ser `LinearOutIn` (§3.2.5) e `verify` deve estar confirmada pelo slot quando `facts` existirem | o eixo é a evidência; a confirmação impede que proveniência auto-atestada decida o layout |
| **L-6 (fatos obrigatórios)** | `facts: Option<&ArchitectureFacts>` existe e contém expectativa para `name`; ausência ⇒ `LookupRequiresArchitecture` | decorre de L-1: sem fatos o papel é `Unknown`, e `Unknown` é recusado. Não é uma checagem extra; é a consequência |

**Consequência declarada:** o lookup passa a **exigir** fatos arquiteturais. Isso é
a intenção de D-12 e o motivo de F9 existir: o `None` de hoje era a ausência de
contrato, não um modo de operação. O caminho de lookup deixa de funcionar "porque a
proveniência disse `unknown` e o portão de assurance foi contornado com `true`".

#### 3.2.4 Shape e orientação esperados

> **L-7 (eixo 0).** O lookup endereça a linha armazenada. Exige-se
> `index_axis == Some(0)`, equivalente a `effective_orientation() == LinearOutIn`
> para `EmbeddingTable`.

| Caso | `index_axis` | `effective_orientation` | Lookup | Justificativa |
|---|---|---|---|---|
| tabela agrupada ao longo do eixo 0 | `0` | `linear_out_in` | **aceito** | `(rows, cols) = (source_shape[0], source_shape[1])`, sem transposição (`tools/architecture_oracle.py:92-94`); a linha armazenada **é** o índice |
| tabela agrupada ao longo do eixo 1 | `1` | `conv1d_in_out` | **recusado** — `LookupAxisRequiresTranspose` | o layout é `(cols, rows)` com transposição (`architecture_oracle.py:95-96`); endereçar a linha armazenada devolveria o eixo errado. É a mesma recusa que `require_lookup_orientation` já faz hoje (`integration.rs:840-853`) |
| sem `index_axis` | — | `None` | **recusado** — já recusado antes por `validate_entry_layout` (`OrientationRequired` para entrada de origem, `orientation.rs:1729-1739`) | v0.1 exige o token de agrupamento quando qualquer parte do layout é declarada |

> **L-8 (dimensões independentes).** Quando `facts` trazem expectativa com
> `source_shape`, ela deve ser exatamente `[rows, cols]` do layout, **na ordem**, e
> `rows`/`cols` não podem ser trocados.

**Por que o lookup precisa disto e o matvec não:** o stream de seletores fixa o
produto `rows × cols`, que é **simétrico** — `16×32` e `32×16` armazenam os mesmos
bytes (`orientation.rs:2036-2042`, comentário de `check_physical_layout`). O matvec
não se importa: multiplicar por `A` ou por `Aᵀ` usa o mesmo par de dimensões
declaradas. O lookup se importa: endereçar a linha `id` de uma tabela transposta lê
a coluna `id`. Hoje a integração compensa isso **fora** do resolvedor, comparando
`layout.rows` com `config.vocab_size` e `layout.cols` com `config.hidden_size`
(`integration.rs:583-600`, campos `config_vocab_size`/`config_hidden_size` em
`EmbeddingBinding`, `:492-499`). D-12 move essa garantia **para dentro** do
resolvedor, porque uma garantia que mora no chamador não é garantia da camada —
é exatamente a crítica de B3.1 G-2 ("o consumidor recria uma regra própria, o que
funciona mas não é uma garantia da camada").

O `source_shape` da expectativa é a evidência independente porque o plano `profile`
já o confronta com o slot derivado de `config` (`v3.profile.shape_mismatch`), e
`audit_entry` reconfere contra a `source_shape` do container
(`orientation.rs:2296-2304`) [F]. Logo a cadeia é:
`config → slot.shape → perfil verificado → expectation.source_shape → layout`.

#### 3.2.5 Dtype e layout

> **L-9 (codebook).** `F32`, rank 3, dimensões `[codebook_count, 16, GROUP_SIZE]`,
> `logical_nbytes == GROUP_SIZE × 16 × codebook_count × 4`.

> **L-10 (seletores).** `Opaque`, rank 1, `dimensions[0] == logical_nbytes ==
> index_payload_bytes(rows, cols, codebook_count)`.

> **L-11 (representabilidade por linha).** `cols % GROUP_SIZE == 0`,
> `selectors_per_row = (cols/GROUP_SIZE) × codebook_count` deve ser **par**,
> `rows > 0`, `1 ≤ codebook_count ≤ 4`.

| Regra | Evidência | Por que é obrigatória **antes** de ler bytes |
|---|---|---|
| `1..=4` codebooks | `selector_bytes` (`integration.rs:881-886`); `HpsiVqExecutor::new` (`vq.rs:1135`) | o kernel não constrói executor fora dessa faixa |
| seletor por linha par | `index_payload_bytes` devolve `None` se `selectors % 2 != 0` (`orientation.rs:2017-2027`) | sem paridade não há início de linha byte-alinhado; `[rows, 8]` a 1 codebook é exatamente esse caso, e hoje é recusado com mensagem própria (`integration.rs:551-566`) |
| `cols % GROUP_SIZE == 0` | `index_payload_bytes` (`orientation.rs:2018-2021`) | grupo parcial não é codificável |
| bytes do codebook | `HpsiVqExecutor::new` (`vq.rs:1361-1370`); `EmbeddingBinding::verify` (`integration.rs:602-628`) | descritor inconsistente não pode ser aceito |
| o último nibble não usado é zero | `vq.rs:1158-1160` | única condição de payload **não** detectável antes da leitura — fica declarada como tal (§3.2.7) |

#### 3.2.6 Limites de dimensões e bytes

> **L-12.** Nenhuma alocação proporcional ao payload antes de todas as checagens de
> descritor; e nenhuma alocação acima do perfil do chamador.

| Limite | Origem | Aplicação no lookup |
|---|---|---|
| `loader.max_file_bytes` / `max_container_bytes` | `IntegrationLimits` (`integration.rs:132-141`) | o snapshot já foi limitado na abertura; o resolver não reabre |
| `loader.max_bytes_per_tensor` | `read_payload` (`integration.rs:893-902`) | teto do codebook e do stream, conferido **antes** de `try_reserve_exact` |
| `max_lookup_rows = 1 << 20` | `MAX_LOOKUP_ROWS` (`vq.rs:185`), `IntegrationLimits::max_lookup_rows` | é limite de **chamada**, não de resolução: o resolver não o aplica e não deve aplicá-lo |
| `max_lookup_output_bytes` | `IntegrationLimits` (`:140`) | idem: pertence ao consumidor |
| overflow de `rows`, `cols`, bytes | `usize::try_from` (`orientation.rs:2633-2640`) | recusa `LookupDimensionOverflow` em vez de truncar |

**Distinção registrada:** o resolver fixa **o que pode ser endereçado**; o
consumidor fixa **quanto se pede**. Misturar os dois faria o resolver depender de
`IntegrationLimits`, que é do nível de integração.

#### 3.2.7 Condições anteriores à leitura do codebook

Ordem obrigatória das checagens no resolvedor de lookup:

| # | Etapa | Lê payload? | Erro possível |
|---|---|---|---|
| 1 | proveniência presente | não (metadado) | `LookupProvenanceMissing` |
| 2 | entrada encontrada por nome exato | não | `LookupTensorNotDeclared` |
| 3 | `audit_entry` completo (layout, shape física, papel↔orientação) | **não** — `TensorIndex` é construído só com descritores | erros de layout existentes |
| 4 | `disposition == quantize_vq` | não | `LookupNotQuantized` |
| 5 | admissão de papel (L-1…L-4) | não | `LookupRoleNotEstablished`, `ProjectionRoleInLookup`, `LookupRoleNotIndexed`, `LookupRoleAmbiguous` |
| 6 | eixo 0 / orientação (L-7) | não | `LookupAxisRequiresTranspose` |
| 7 | `logical_shape` presente | não | `LookupLogicalShapeMissing` |
| 8 | dimensões independentes (L-8) | não | `LookupShapeNotConfirmed` |
| 9 | representabilidade e faixa de codebooks (L-11) | não | `LookupNotRowAddressable`, `LookupCodebookCount` |
| 10 | descritores do par (L-9, L-10) | **não** — `reader.tensor()` é metadado | `LookupCodebookDescriptor`, `LookupSelectorDescriptor` |
| 11 | overflow de dimensões (L-12) | não | `LookupDimensionOverflow` |

**Regra dura:** nenhuma etapa ≥ 11 pode ser movida para depois da primeira leitura
de payload. O único critério que só se verifica lendo bytes — nibble não usado
(`vq.rs:1158`) — é declarado como tal e permanece sob responsabilidade do
`HpsiVqExecutor`, não deste resolvedor.

#### 3.2.8 Relação com `EmbeddingBinding::verify`

`EmbeddingBinding::verify` continua sendo o **consumidor**, não um segundo
resolvedor. Depois de D-12 implementada, a divisão é:

| Responsabilidade | Hoje | Depois |
|---|---|---|
| layout do par (rows/cols/codebook_count) | `resolve_vq_layout(.., None, true)` | `resolve_vq_lookup_layout(.., Some(&facts))` |
| papel e eixo | `require_table_entry` no documento (`integration.rs:739-773`) | resolvedor (L-1, L-7) **e** documento (mantido: é a declaração do artefato) |
| dimensões independentes | `config_vocab_size`/`config_hidden_size` no chamador (`:583-600`) | resolvedor (L-8) **e** chamador (mantido: cinto e suspensório; nada afrouxa) |
| representabilidade por linha | `selector_bytes` no chamador (`:551-566`) | resolvedor (L-11) **e** chamador |
| descritores do par | chamador (`:602-655`) | resolvedor (L-9, L-10) **e** chamador |
| identidade de conteúdo (SHA-256 do par) | chamador (`:658-695`) | **só** chamador — o resolver não lê bytes |
| `allow_unverified` | usado (`true`) | **eliminado** do caminho por F9 |

**Regra:** nenhuma checagem **sai** do consumidor. D-12 **acrescenta** um portão;
não substitui os que existem. Remoção de checagem no chamador exigiria decisão
própria.

#### 3.2.9 Não concessão de admissão para projection / matvec

> **REQ-LKP-04.** Um resultado de lookup não pode ser convertido, por API pública,
> em autorização de `matvec`.

**Fato medido nesta fase (F-1) — exposição pré-existente:**

| Fato | Evidência |
|---|---|
| `EmbeddingBinding::layout()` devolve `HpsiVqLayout` **publicamente** | `integration.rs:502-511` [F] |
| `HpsiVqLayout` tem campos `pub` | `vq.rs:1301-1307` [F] |
| `HpsiVqExecutor::new(reader, HpsiVqLayout)` aceita esse layout e implementa `matvec` | `vq.rs:1345`, `:1170` [F] |

Consequência: **hoje** um chamador de `EmbeddingBinding` obtém um `HpsiVqLayout` da
tabela de embedding e pode construir um executor que multiplica por ela. Isso é
anterior a D-12 e não é criado por ela — mas significa que a propriedade pedida no
§7 (o lookup não concede permissão de matvec) **não vale no código atual**.

D-12 fecha a parte que lhe pertence:

| Nível | Propriedade | Como |
|---|---|---|
| resolvador | lookup não produz `HpsiVqLayout` | tipo `LookupLayout`, sem `From`/`Into`/acessores (§3.2.1) |
| resolvador | lookup não altera a admissão de projeção | nenhuma edição em `resolve_vq_layout` (P-1…P-11) |
| consumidor | `EmbeddingBinding` não deve expor `HpsiVqLayout` | **REQ-LKP-05** + **D-15** (§6.4) |
| executor | `HpsiVqExecutor::new` aceita qualquer `HpsiVqLayout` montado à mão | **limitação pré-existente**, ver R-LKP-3 |

**R-LKP-3 (residual declarado):** `HpsiVqLayout` é público e `HpsiVqExecutor::new` é
público; um chamador que monte o layout manualmente contorna **os dois**
resolvedores, hoje e depois de D-12. Fechar isso exigiria tipos opacos no kernel —
mudança de API fora do escopo desta fase. Registrado, não silenciado.

---

## 4. Matriz obrigatória de isolamento

Nenhum destes testes foi executado (não há implementação). Nenhum é declarado
aprovado. Todos são **exigidos** da implementação futura, com id estável.

| # | Exigência da missão | Teste | Camada | Asserção mínima | Depende de |
|---|---|---|---|---|---|
| **B14a** | `EmbeddingTable` é aceita pelo lookup quando satisfaz os requisitos | `lookup_accepts_a_confirmed_table` | resolve | `Ok`, `axis == 0`, `rows/cols` do slot, `codebook_count` do par | D-12 implementada |
| **B14b** | `EmbeddingTable` continua rejeitada pela projeção | `projection_still_refuses_the_table` | resolve | `resolve_vq_layout(.., Some(&facts), true)` ⇒ `Err` contendo `is not a projection`; e a mesma recusa com `false` | nenhuma (regressão de P-2) |
| **B14c** | `Other` não ganha admissão pelo novo resolvedor | `lookup_refuses_other` | resolve | `Err(LookupRoleNotIndexed)`; e projeção segue recusando | D-12 |
| **B14d** | `Unknown` não é convertido em papel conhecido | `lookup_refuses_unknown_and_does_not_resolve_it` | resolve | `Err(LookupRoleNotEstablished)`; `facts.role_resolution.state` permanece o que era (o resolver não escreve estado) | D-12 |
| **B14e** | `Conflict` é rejeitado | `lookup_refuses_a_conflicted_role` | resolve | `Err` e nenhuma leitura de payload (contador de leitura = 0) | D-12 |
| **B14f** | Tabela válida de lookup não chega ao matvec | `a_lookup_layout_is_not_an_executor_layout` | API | teste de compilação: não existe conversão de `LookupLayout` para `HpsiVqLayout`; e `HpsiVqExecutor::new` não aceita `LookupLayout` | D-12 + REQ-LKP-04 |
| **B14g** | Tabela com identidade ou binding inválido é rejeitada | `lookup_refuses_unverified_identity` | resolve | `facts.identity` não verificada + `origin == Manifest` ⇒ `Err`; container com `binding != Required` nunca chega a fatos (`VerifiedDocument` não cunhado) | D-12 + A4/§3.3 de B3.5H |
| **B14h** | Rejeição antes da leitura de payload quando detectável na validação | `lookup_refuses_before_reading_the_pair` | resolve | para cada etapa 1–10 de §3.2.7, `reader` instrumentado registra **0** leituras de payload | D-12 |
| **B14i** | Rust e Python permanecem coerentes | `lookup_vocabulary_matches_python` | parity | `TENSOR_ROLES`/`ROLE_ORIENTATIONS` idênticos; `index_axis 0 ⇒ linear_out_in` nos dois; Python recusa `conv1d_in_out` para lookup pela mesma regra de eixo | D-12 + R3/R4 |
| **B14j** | Nenhum caminho alternativo converte lookup em autorização de projeção | `no_public_conversion_from_lookup` | API | (i) `LookupLayout` sem acessor que devolva `HpsiVqLayout`; (ii) `EmbeddingBinding` não expõe `HpsiVqLayout` (REQ-LKP-05); (iii) teste de compilação | D-12 + **D-15** |

**Tabela complementar (assimetria dos dois portões), exigida para provar que a
separação não é apenas nominal:**

| Papel efetivo | `resolve_vq_layout` | `resolve_vq_lookup_layout` | Teste |
|---|---|---|---|
| `linear_projection` | **aceito** | recusado (`ProjectionRoleInLookup`) | B14b invertido + `asymmetry_table` |
| `conv1d_projection` | **aceito** | recusado | idem |
| `embedding_table` (`index_axis 0`) | recusado | **aceito** | B14a + B14b |
| `embedding_table` (`index_axis 1`) | recusado | recusado (`LookupAxisRequiresTranspose`) | B14b + `asymmetry_table` |
| `other` | recusado | recusado | B14c |
| `unknown` | **aceito sob assurance** | recusado | B14d + `kernel_admission::unknown_is_a_state_not_an_admission` |
| `{embedding_table, linear_projection}` | **aceito** (há projeção) | recusado (`LookupRoleAmbiguous`) | `asymmetry_table` |

O último par de linhas é o teste que **prova** que D-12 não copiou a regra do
matvec: se o lookup aceitasse o conjunto misto, teria herdado `has_projection` e a
assimetria não existiria.

---

## 5. Regressões obrigatórias

### 5.1 Linha de base medida nesta fase (projeção, antes de qualquer mudança)

| Suíte | Resultado | Papel na regressão |
|---|---|---|
| `kernel_admission` | **6 passed** [F] | fixa a política positiva (P-1, P-2, P-3, P-4, P-5) |
| `orientation_contract` | **52 passed** [F] | fixa orientação, assurance, `allow_unverified`, recusas de layout |
| `role_resolution` | **9 passed** [F] | fixa V1/V2, `unknown`, `ManifestDeclared`, conflitos |
| `embedding_contract_e2e` | **11 passed** [F] | fixa o caminho de lookup ponta a ponta |
| `identity_alias_contract` | **16 passed** [F] | fixa identidade/alias do artefato |
| **Total** | **94 passed, 0 failed** [F] | — |

Estas cinco suítes **devem permanecer verdes, sem edição**, depois de D-12. Se
qualquer uma exigir mudança de asserção, a mudança **não** é implementação de
D-12: é alteração de contrato de projeção e exige gate próprio.

### 5.2 F9 — `(None, true) → (Some(&facts), false)`

| Campo | Conteúdo |
|---|---|
| **Sítio** | `integration.rs:538` — **único** chamador de `resolve_vq_layout` em produção [F] |
| **Mudança exigida** | o sítio passa a chamar `resolve_vq_lookup_layout(&reader, name, Some(&facts))`; o par `allow_unverified = true` **desaparece** desse caminho |
| **Pré-requisito** | ponte (`from_verified_document`) para produzir `facts`; logo F9 **depende** de A1/A4 e de §3.3 de B3.5H |
| **Teste** | `integration_does_not_pass_allow_unverified` (I2 de B3.4/B3.5): asserção de que o caminho não usa o flag, por ausência na assinatura ou por instrumentação |
| **Falha esperada se implementado fora de ordem** | implementar F9 antes da ponte deixa `facts` indisponível; a integração passa a não compilar ou a exigir `None`, e o lookup volta a ser recusado por L-1 |

### 5.3 `integration_b26`

| Campo | Conteúdo |
|---|---|
| **Arquivo** | `crates/hpsi-ops/tests/integration_b26.rs` — 24 testes (B3.1 §7) |
| **Testes diretamente em risco** | `the_pinned_pythia_checkpoint_integrates_end_to_end` (`:333`), `the_lookup_matches_an_independent_decode_of_the_same_bytes` (`:493`), `the_boundary_audit_rechecks_every_loaded_byte` (`:557`), `the_lookup_outlives_a_rewritten_origin` (`:576`), `a_container_that_declares_a_different_source_digest_is_refused` (`:722`) [F] |
| **Risco** | todos usam o caminho de lookup; se `EmbeddingBinding` migrar para um resolvedor que **exige** fatos, os fixtures precisam fornecer `ArchitectureFacts` |
| **Como fornecer sem a ponte** | construir `ArchitectureFacts` em teste, como `role_resolution.rs` já faz (`v2_facts()`, `:334-351`) — não é preciso esperar a bridge para exercitar o resolvedor [F] |
| **Critério** | nenhuma asserção existente pode ser enfraquecida; se algum teste passar a construir fatos, isso é **adição**, não relaxamento |

### 5.4 `EmbeddingBinding::verify`

| Campo | Conteúdo |
|---|---|
| **Checagens preservadas, uma a uma** | §3.2.8 (tabela) — papel/eixo, dimensões independentes, representabilidade, descritores, identidade de conteúdo |
| **Proibição** | nenhuma checagem sai do consumidor nesta fase; remoção exige decisão própria |
| **Teste de equivalência** | `embedding_binding_keeps_every_check`: para 6 containers negativos (`qclass-*`, `qdeclared-mismatch`, `qorphan`, `qextra-key`) a recusa continua vindo do mesmo componente, com a mesma mensagem |
| **Regressão dura** | `embedding_contract_e2e` (11) e `identity_alias_contract` (16) verdes **sem edição** |

### 5.5 Comportamento anterior de `resolve_vq_layout`

| Propriedade | Teste que a fixa | Exigência |
|---|---|---|
| `EmbeddingTable` recusada | `orientation_contract` (52) + `kernel_admission` (6) | inalterada |
| `Other` recusada | idem | inalterada |
| `Unknown` aceito sob assurance | `kernel_admission::unknown_is_a_state_not_an_admission` | inalterada |
| Assinatura de 4 parâmetros | teste de compilação / chamadas existentes | inalterada |
| Tipo `ResolvedVqTensor` | idem | inalterado |
| Mensagem com prefixo `is not a projection` | asserções `contains(...)` | inalterada |

### 5.6 Fixtures e testes existentes de projeção

| Artefato | Ação |
|---|---|
| `tests/fixtures/manifest_v3/**` (74 casos dourados) | **nenhuma** |
| `tests/fixtures/embedding_layout_cases.json` | **nenhuma** nesta decisão; R4 (casos de `output_embedding`) é de A8, não de D-12 |
| `tests/fixtures/identity_alias_cases.json` | **nenhuma** |
| containers de fixture (`bound.hpsi`, `class-only.hpsi`, …) | **nenhuma** |
| `golden-lines.json` | **nenhuma** (D-12 não cria código `v3.*`) |

### 5.7 O que esta fase **não** declara

Nenhum dos testes de §4 e §5 foi executado, porque não existe código novo. As cinco
suítes de §5.1 foram executadas e são a **linha de base**; elas não são "aprovação"
de D-12 — são a prova de que o ponto de partida está verde e de que qualquer
alteração de resultado em projeção é regressão.

---

## 6. Contrato atualizado

### 6.1 Requisitos normativos (candidatos a texto de contrato)

| ID | Enunciado |
|---|---|
| **N-9** | O layout de um tensor para `matvec` e o layout de um tensor para lookup são **decisões distintas**, com admissão distinta. Um resolvedor MUST NOT servir as duas funções. |
| **N-10** | A admissão de projeção é positiva: somente papéis de projeção são admitidos, e `Unknown` é isento da recusa por papel, permanecendo sujeito ao portão de assurance. (inalterado; congela `8c27347`) |
| **N-11** | A admissão de lookup é positiva e **exclusiva**: somente `EmbeddingTable` com `index_axis = 0` é admitido. `Unknown`, `Other`, projeções e conjuntos mistos MUST ser recusados. |
| **N-12** | Um documento ou container que prove ser tabela MUST NOT ganhar admissão de projeção por esse fato, e vice-versa. As duas provas não são conversíveis. |
| **N-13** | O lookup MUST NOT aceitar orientação `conv1d_in_out`: a linha armazenada é o índice, e uma tabela agrupada no eixo 1 exigiria transposição, que este contrato não realiza. |
| **N-14** | O lookup MUST establish both dimensions independently (produto `rows × cols` é simétrico e não distingue transposição). |
| **N-15** | Toda recusa detectável sem ler payload MUST ocorrer antes da primeira leitura de payload. |

### 6.2 Requisitos de implementação

| ID | Requisito | Condição verificável | Teste |
|---|---|---|---|
| REQ-LKP-01 | Existir `resolve_vq_lookup_layout(reader, name, facts)` como operação separada | função pública, sem `allow_unverified` | B14a |
| REQ-LKP-02 | `resolve_vq_layout` inalterado em assinatura, comportamento e mensagens | `git diff` não toca a função; 94 testes verdes sem edição | §5.1, §5.5 |
| REQ-LKP-03 | Admissão de lookup conforme L-1…L-4 | tabela de §4 (assimetria) | B14a–B14e, `asymmetry_table` |
| REQ-LKP-04 | `LookupLayout` não conversível em `HpsiVqLayout` por API pública | sem `From`/`Into`/acessor; teste de compilação | B14f |
| REQ-LKP-05 | `EmbeddingBinding` não expõe `HpsiVqLayout` | `layout()` removido ou restrito a `pub(crate)` | B14j (**requer D-15**) |
| REQ-LKP-06 | Eixo e dimensões conforme L-7, L-8 | `index_axis=1` recusado; `[rows,cols]` na ordem | `asymmetry_table`, B14h |
| REQ-LKP-07 | Descritores e representabilidade conforme L-9…L-11 | 5 recusas distintas | B14h |
| REQ-LKP-08 | Ordem de checagens de §3.2.7 | 0 leituras de payload para cada falha 1–10 | B14h |
| REQ-LKP-09 | `EmbeddingBinding` mantém **todas** as checagens atuais | 6 containers negativos com a mesma recusa | §5.4 |
| REQ-LKP-10 | Paridade de vocabulário e de derivação de eixo com Python | conjuntos idênticos; `0 ⇒ linear_out_in` | B14i |
| REQ-LKP-11 | Erros do lookup são distintos dos de projeção | 10 variantes nomeadas (§6.3) | B14c–B14e |

### 6.3 Erros propostos

| Variante | Condição | Etapa (§3.2.7) |
|---|---|---|
| `LookupProvenanceMissing` | container sem `user.source_tensors` | 1 |
| `LookupTensorNotDeclared` | nome ausente da proveniência | 2 |
| `LookupNotQuantized` | `disposition != quantize_vq` | 4 |
| `LookupRoleNotEstablished` | `[Unknown]`/ausente, ou resolução não confirmada | 5 |
| `ProjectionRoleInLookup` | papel de projeção | 5 |
| `LookupRoleNotIndexed` | `Other` (e `OutputEmbedding` nesta versão) | 5 |
| `LookupRoleAmbiguous` | conjunto misto tabela+projeção | 5 |
| `LookupAxisRequiresTranspose` | `index_axis = 1` / `conv1d_in_out` | 6 |
| `LookupLogicalShapeMissing` | sem `logical_shape` | 7 |
| `LookupShapeNotConfirmed` | `expectation.source_shape` ≠ `[rows, cols]` | 8 |
| `LookupNotRowAddressable` | `cols % GROUP_SIZE != 0` ou seletor/linha ímpar | 9 |
| `LookupCodebookCount` | fora de `1..=4` | 9 |
| `LookupCodebookDescriptor` / `LookupSelectorDescriptor` | descritor inconsistente | 10 |
| `LookupDimensionOverflow` | dimensão não cabe em `usize` | 11 |

**Nenhum código `v3.*` novo.** O catálogo permanece **71** (72 só se C2/A2 for
aprovado). D-12 é contrato de consumidor, como A6b.

### 6.4 Dependências com A1–A11 (documentadas, **não** presumidas)

| Dependência | Estado | Efeito se não aprovada |
|---|---|---|
| **A1/A4** — orientação e papéis vêm do perfil; V2 + identidade | `REQUIRES_HUMAN_APPROVAL` | sem papel suprido, o lookup só aceita tabela que o **container** declare como tal; no artefato pinado (94/94 `unknown`) isso significa que **nada** é servido por lookup. D-12 fica especificada mas inerte. |
| **A7/F4** — preservar `role_evidence` | `REQUIRES_HUMAN_APPROVAL` | sem efeito no lookup (L-1 não usa evidência) |
| **A8** — `TensorRole::OutputEmbedding` | `REQUIRES_HUMAN_APPROVAL` | D-12 recusa `output_embedding` no lookup **por decisão explícita** (L-1). Se A8 for aprovada **e** o proprietário quiser lookup de cabeça de saída, isso é **decisão nova** (D-16), não consequência de D-12 |
| **A10** — `ProfileConfirmed` | `REQUIRES_HUMAN_APPROVAL` | o lookup consome `facts.assurance`/`provenance` como vierem; não decide o rótulo |
| **A11** — ordem | `REQUIRES_HUMAN_APPROVAL` | D-12 exige apenas que o resolvedor venha **antes** da migração de `EmbeddingBinding` |
| **§3.3 de B3.5H** — identidade como tipo | proposta, não aprovada | L-3 depende de `identity.verified()`; sem o tipo, a checagem continua booleana e forjável (R-LKP-2) |
| **D-15** (§6.5) | **nova, em aberto** | REQ-LKP-05/B14j não são satisfazíveis |

### 6.5 Decisões abertas que esta fase cria

| # | Decisão | Recomendação | Por que não pode ser presumida |
|---|---|---|---|
| **D-15** | `EmbeddingBinding::layout()` deve ser removido, restrito a `pub(crate)`, ou mantido com aviso? | **restringir a `pub(crate)`** | é remoção de método público: quebra de API que o proprietário precisa aceitar. Sem isso, o lookup concede `HpsiVqLayout` hoje (F-1) |
| **D-16** | `OutputEmbedding` poderá ser servido por lookup no futuro? | **não nesta versão**; decisão separada | L-1 recusa por decisão explícita; mudar isso exige contrato de eixo para a cabeça de saída, que A8 não define |
| **D-17** | O `LookupLayout` deve substituir `HpsiVqLayout` no `EmbeddingBinding` (campos duplicados) ou o binding mantém os campos primitivos que já tem? | **manter primitivos** (`rows`, `cols`, `codebook_count`, ids) — `EmbeddingBinding` já os tem (`integration.rs:461-468`) | muda struct pública de integração; preferível não decidir por implementação |

### 6.6 Limitações e riscos residuais

| # | Item | Natureza | Tratamento |
|---|---|---|---|
| R-LKP-1 | `EmbeddingBinding::layout()` expõe `HpsiVqLayout` da tabela | **defeito pré-existente medido (F-1)** | REQ-LKP-05 + D-15 |
| R-LKP-2 | `identity` é `bool` forjável até §3.3 de B3.5H ser aprovada | residual | L-3 é condição necessária, não suficiente; registrado |
| R-LKP-3 | `HpsiVqLayout` e `HpsiVqExecutor::new` são públicos: layout manual contorna os dois resolvedores | residual pré-existente | fechar exigiria tipos opacos no kernel (fora de escopo); registrado |
| R-LKP-4 | Tabela transposta **com** `index_axis` errado declarado coerentemente continua indistinguível | residual | L-8 usa o slot derivado de `config`; um perfil errado propaga (R-06 de B3.5H) |
| R-LKP-5 | Último nibble não usado só é verificável lendo payload | residual de ordem | declarado em §3.2.7; responsabilidade do `HpsiVqExecutor` |
| R-LKP-6 | Lookup fica **inoperante** no artefato pinado até A1/A4 | dependência | documentado em §6.4; é o preço de não inferir papel |
| R-LKP-7 | Duplicação parcial de checagens entre resolvedor e `EmbeddingBinding` | de desenho, deliberada | §5.4 proíbe remoção; custo aceito em troca de "a garantia não mora no chamador" |

---

## 7. Gate final

### 7.1 Critérios de `D12_CONTRACT_RESOLVED`

| # | Critério | Estado | Evidência |
|---|---|---|---|
| 1 | D-12 registrada como aprovada | **cumprido** | §1 (APPROVED, alternativa A, aprovador, escopo, data) |
| 2 | Os dois caminhos especificados separadamente | **cumprido** | §3.1 (P-1…P-11) e §3.2 (L-1…L-12, interface, erros, ordem) |
| 3 | Política positiva de projeção preservada | **cumprido** | §3.1 + §5.5 + REQ-LKP-02 (nenhuma edição em `resolve_vq_layout`) |
| 4 | O lookup não concede permissão de matvec | **cumprido no contrato** | REQ-LKP-04/05, tipo `LookupLayout`, B14f/B14j — com o fato F-1 e D-15 registrados (§3.2.9) |
| 5 | F9 e `integration_b26` mapeados como regressões obrigatórias | **cumprido** | §5.2, §5.3, §5.4 |
| 6 | Matriz de testes completa | **cumprido** | §4 (B14a–B14j + tabela de assimetria) + §5 |

### 7.2 Veredito

**`D12_CONTRACT_RESOLVED`.**

Este veredito congela o **contrato** de D-12. Ele **não** autoriza implementação, e
não altera o estado de A1–A11.

**Condições que acompanham o veredito:**

1. **D-15 precisa de resposta antes de qualquer linha de código.** O critério 4 é
   satisfeito pelo contrato (REQ-LKP-04/05 + testes), mas o **código atual** viola a
   propriedade: `EmbeddingBinding::layout()` devolve `HpsiVqLayout` publicamente
   (`integration.rs:502-511`) [F]. Restringir isso quebra API pública; é decisão do
   proprietário, não de implementação.
2. **O lookup ficará inoperante no artefato pinado até A1/A4.** L-1 recusa
   `Unknown`, e as 94 proveniências do Pythia dizem `unknown`. Isso é intencional
   (§6.4, R-LKP-6): implementar D-12 antes de A1/A4 produz um resolvedor correto e
   sem uso, e é preferível a um resolutor permissivo.
3. **B14a–B14j não são declarados aprovados.** Não há código; a matriz é exigência,
   não resultado. As 94 asserções de projeção de §5.1 foram executadas nesta fase e
   são a linha de base.

### 7.3 O que continua proibido

Implementar `resolve_vq_lookup_layout`; alterar `resolve_vq_layout`; alterar Rust ou
Python; implementar bridge ou `VerifiedDocument`; modificar `ArchitectureFacts`,
Manifest v3, fixtures ou formato físico v0.1; iniciar B3.6, `matvec` ou runtime;
baixar dependências, modelos ou fixtures.

---

## 8. Encerramento

| Item | Valor |
|---|---|
| Arquivo criado | `docs/audits/2026-11-24-hpsi-b35i-d12-lookup-projection-contract.md` |
| Commit | exclusivamente documental, 1 arquivo (**SHA em `git log -1`; não auto-referenciável aqui**) |
| Código alterado | nenhum |
| `resolve_vq_layout` | intocado |
| Testes executados | 5 suítes de projeção, **94 passed / 0 failed** (§5.1) |
| Testes **não** executados | B14a–B14j, regressões de §5.2–§5.7 (exigem implementação) |
| Untracked | 71 preservados + `.tmp-phase4/phaseB35i/` |
| Veredito | **`D12_CONTRACT_RESOLVED`** |

Revisado antes do commit: `git status`, `git diff`, `git diff --cached --name-only`,
`git diff --cached --stat`, `git diff --cached --check`. Apenas caminho explícito
adicionado; nunca `git add -A`. Sem `push`, `merge`, `rebase`, `tag`, `release`,
publicação ou deploy.

**Parado para revisão humana.** Próximo gate recomendado: resposta a **D-15**
(§6.5) — é o único item que impede a implementação de satisfazer o critério 4 sem
quebrar API por decisão implícita.
