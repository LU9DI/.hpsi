# HPSI v0.2 — B3.5 / G-2: prontidão de implementação

**Data:** 2026-11-24
**Fase:** B3.5 (gate de prontidão; investigação e contrato, **sem implementação**)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada e de saída:** `bd2cc87094f079888ee68fbcd11511972f1977bf`
**Relatório de referência:** `docs/audits/2026-11-23-hpsi-b34-g2-contract-decisions.md`
**Natureza:** auditoria documental. Nenhuma linha de produto alterada.

**Veredito: `NOT_READY`** — com quatro bloqueios concretos (§8.2), nenhum deles
relacionado a formato físico.

Marcas: **[F]** fato medido nesta fase ou em fase citada; **[D]** decisão;
**[R]** recomendação; **[H]** inferência declarada.

---

## 1. Baseline

### 1.1 Estado verificado antes de qualquer leitura

| Item | Esperado | Encontrado | Estado |
|---|---|---|---|
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| HEAD | `bd2cc87` | `bd2cc87094f079888ee68fbcd11511972f1977bf` | **confere** |
| Índice (`git diff --cached`) | vazio | vazio | **confere** |
| Rastreados modificados | 0 | 0 | **confere** |
| Untracked | preservados | **70** entradas antes desta fase (medida colapsada: `git ls-files -o --exclude-standard --directory`); **71** após este relatório | **confere** (nenhum caminho removido) |
| Stashes | 0 | 0 | **confere** |
| `.tmp-phase4/phaseB31/`…`phaseB34/` | preservados | presentes | **confere** |

O HEAD **não** foi presumido: foi lido. Bate com o SHA informado pela missão.
Nenhum comando destrutivo foi executado; nenhum `git add -A`; nenhum `push`,
`merge`, `rebase`, `tag`, `release`, `deploy`.

### 1.2 Artefatos usados como evidência

| Artefato | Tamanho | Papel |
|---|---|---|
| `tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json` | 34 392 B | documento v3 pinado (94 entradas) **[F]** |
| `tests/fixtures/manifest_v3/real-pythia70m/payload-digests.json` | 11 212 B | digests declarados por payload |
| `.tmp-phase4/phaseV3R/pythia94.hpsi` | 29 844 284 B | container pinado (120 tensores) **[F]** |
| `crates/hpsi-ops/tests/role_resolution.rs` | 22 856 B | semântica V1/V2 executável **[F]** |

### 1.3 Verificações executadas nesta fase

| Comando | Resultado |
|---|---|
| `cargo test -p hpsi-ops --test role_resolution --test orientation_contract` | **52 passed**, 9 passed, 0 failed (exit 0) **[F]** |
| Leitura do documento pinado (JSON) | 94 entradas; 94/94 com `sha256`; 0 com `orientation`; 0 com `aliases`; 0 com `role_evidence` **[F]** |
| Leitura da proveniência do container pinado | 94 entradas; `tensor_role = "unknown"` em **94/94**; `weight_orientation` em 26 (todas `linear_out_in`); `orientation_source = legacy_default` **[F]** |

Nada foi executado com intenção de alterar fixtures. Os dois artefatos pinados
foram apenas lidos.

---

## 2. Revisão A1–A11

As 11 decisões são da §10 do relatório B3.4 (linhas 1135–1147). Reproduzo cada
uma com a evidência que a sustenta, o impacto nas quatro decisões originais
Q1–Q4, o efeito no dialecto v3 e o status de análise. A coluna **aprovação**
é independente do status: nenhuma destas pode ser aprovada por implementação.

> **Status** = prontidão analítica: `RESOLVED` (evidência conclusiva),
> `DEFERRED` (só faz sentido depois de outra), `BLOCKED` (falta evidência ou
> pré-condição). **Não** significa aprovada.

### A1 — Q1 = C: o perfil declara orientação; a ponte a exige

| Campo | Conteúdo |
|---|---|
| **Questão original** | Adotar C: `orientation` é normativo quando o perfil o declara, com valor vindo do perfil? |
| **Evidência** | P0-4L §4.1 lista "`orientation` conforme o perfil" na coluna de obrigações da classe `matrix`; §5.3 diz que o valor é decisão do perfil **[F]**. `profile::Slot` **não tem** campo de orientação (`profile.rs:30-40`) **[F]**. `compare_slot` não compara o campo (`mod.rs`), e `resolve_vq_layout` lê orientação da **proveniência do container**, não do documento (`orientation.rs:2547+`) **[F]**. Nenhum `.rs` lê `Entry::orientation`; `Entry` tem o campo (`schema.rs:186`) e o parser o preenche, e ele morre ali **[F]**. A mutação `orientation: conv1d_in_out` sobre matriz `linear_out_in` verifica com exit 0 (B3.4 §3.6, reproduzido lá) **[F]**. |
| **Conclusão** | A obrigação está **escrita e não implementada**. Não é política em aberto: é lacuna de aplicação. O valor normativo deve ser literal do perfil registrado (código), porque orientação **não** é derivável de `config`+`shape` de forma genérica — só de matriz não quadrada coberta por slot, ou de `embedding_matrix` via `index_axis` (§3.5 do B3.4). |
| **Recomendação** | **Aprovar C.** |
| **Dependências** | A2 (estágio C1/C2), A3 (versão de schema para C2). |
| **Impacto Q1–Q4** | **Q1: define.** Q2/Q3/Q4: nenhum. |
| **Impacto no dialecto** | C1: **nenhum**. C2: **+1 código** (`v3.profile.orientation_mismatch`, 71→72). |
| **Status** | **RESOLVED** (análise conclusiva) · aprovação **PENDENTE** |

### A2 — Q1-C1 (só ponte) vs C2 (verificador compara o eco)

| Campo | Conteúdo |
|---|---|
| **Questão original** | Aplicar a orientação apenas na ponte (C1) ou também no verificador, comparando `entry.orientation` com o slot (C2)? |
| **Evidência** | Nenhum dos 74 casos dourados declara `orientation`; o documento pinado declara 0/94 **[F]**. Logo **C2 não altera veredito de nenhum documento existente** — só acrescenta 1 caso novo (o catálogo exige cobertura). C1 não toca o verificador e mantém `manifest-verify` aceitando a mutação de §3.6 **[F]**. |
| **Conclusão** | C1 e C2 são complementares, não alternativas: C1 fecha a autoridade dos fatos; C2 fecha a aceitação silenciosa pelo verificador. C1 sozinho deixa o buraco aberto para quem só roda `manifest-verify`. |
| **Recomendação** | **C1 agora, C2 em seguida** (duas aprovações separáveis). |
| **Dependências** | A1, A3. |
| **Impacto Q1–Q4** | **Q1: define o estágio.** Demais: nenhum. |
| **Impacto no dialecto** | C1 nenhum; C2 +1 código e +1 caso na suíte. |
| **Status** | **RESOLVED** · aprovação **PENDENTE** |

### A3 — C2 exige novo `schema_version`?

| Campo | Conteúdo |
|---|---|
| **Questão original** | Uma recusa nova (`v3.profile.orientation_mismatch`) obriga a bumpar `version`? |
| **Evidência** | `orientation` já é campo do v3, já tem token fechado de dois valores, já é opcional, e a obrigação "conforme o perfil" já está no contrato **[F]**. O formato (campos, tipos, obrigatoriedade) **não muda**; muda o catálogo de diagnósticos **[F]**. Nenhum emissor conhecido escreve o campo **[F]**. |
| **Conclusão** | É *tightening* de v3, não formato novo. Bumpar para v4 inflaria o custo de uma mudança que não altera a leitura de nenhum documento válido. |
| **Recomendação** | **Não** exigir `schema_version` novo; registrar C2 como endurecimento de v3. |
| **Dependências** | A2. |
| **Impacto Q1–Q4** | **Q1** apenas. |
| **Impacto no dialecto** | `version` permanece `3`; catálogo 71→72. |
| **Status** | **RESOLVED** · aprovação **PENDENTE** |

### A4 — Ponte usa `role_policy = V2` + identidade verificada

| Campo | Conteúdo |
|---|---|
| **Questão original** | A ponte deve usar política V2 e exigir identidade estabelecida? |
| **Evidência** | `resolve_role` escolhe a política por `facts.role_policy`, default **V1** quando não há fatos (`orientation.rs:377`, `:1206`) **[F]**. `RoleResolutionPolicy::V2` só é atribuída por `manifest_v2.rs:1144` **[F]**. A identidade é `ManifestIdentity { structural_fingerprint, payload_sha256 }` e `verified()` exige ambos (`orientation.rs:330-351`) **[F]**; `manifest_v2.rs:1145-1150` a monta **[F]**. No documento pinado, **94/94** entradas têm `sha256`, logo `payload_sha256` é satisfazível **[F]**. Testes executáveis fixam as duas semânticas: V1 + container `unknown` + expectativa `[linear_projection]` ⇒ **1 `role_conflict`** (`role_resolution.rs:448-469`); V2 + identidade verificada + container `unknown` ⇒ papel suprido pelo manifesto (`role_resolution.rs:334-351`) **[F]**. |
| **Conclusão** | **V2 + identidade verificada é condição necessária e suficiente para a substituição de papel funcionar** — isso se confirma. **Mas a consequência declarada no B3.4 está errada** (correção em §3.4): as 94 entradas **não** entram em `role_conflict` sob V1, porque o perfil só atribui `tensor_role` a **2** dos 94 slots e `resolve_role` devolve `Unknown` (não conflito) quando a expectativa não tem papel (`orientation.rs:395-404`). O efeito real de V1 são **2** entradas — e ambas ficam fora do caminho do kernel de qualquer forma (§3.5). |
| **Recomendação** | **Aprovar V2 + identidade**, com a justificativa corrigida: é a política correta e forward-looking, **não** um desbloqueio do artefato pinado. |
| **Dependências** | A1; definição de como a ponte deriva `identity` (§5.3). |
| **Impacto Q1–Q4** | **Q1** (autoridade), **Q3** (papel suprido). Q2/Q4: indireto. |
| **Impacto no dialecto** | Nenhum. |
| **Status** | **RESOLVED com correção** · aprovação **PENDENTE (reapreciação)** |

### A5 — Tensor sem slot com `unknown_tensors: report`

| Campo | Conteúdo |
|---|---|
| **Questão original** | A ponte aceita ou recusa um tensor que o perfil não descreve? |
| **Evidência** | `UnknownTensorPolicy::Report` gera **achado**, não violação (`orientation.rs:824-830`) **[F]**. O documento pinado usa `rules.unknown_tensors = "reject"` **[F]**, portanto o caso não ocorre nele. Aceitar um tensor sem slot obrigaria a ponte a inventar orientação, o que §7.1 da missão proíbe. |
| **Conclusão** | Recusar (`UncoveredTensor`) é a única opção coerente: sem slot não há obrigação, logo não há fato. |
| **Recomendação** | **Recusar.** |
| **Dependências** | nenhuma. |
| **Impacto Q1–Q4** | Nenhum direto; é pré-condição do contrato de §5. |
| **Impacto no dialecto** | Nenhum. |
| **Status** | **RESOLVED** · aprovação **PENDENTE** |

### A6 — Como a ponte transporta `role_evidence`?

| Campo | Conteúdo |
|---|---|
| **Questão original** | A6a (expectativa vazia; dado só em `Entry`) ou A6b (converter com `RoleEvidence::from_json` e recusar linha incoerente)? |
| **Evidência** | `ArchitectureExpectation.role_evidence` é tipado (`Vec<RoleEvidence>`) e `RoleEvidence::from_json` **valida** papel↔layout, `index_axis` só para tabela e alias único (`orientation.rs:570-689`) **[F]**. Hoje **Rust e Python descartam** o campo; `Entry` não o tem (`schema.rs:178-194`) **[F]**. O documento pinado tem 0 linhas de `role_evidence` **[F]**. |
| **Conclusão** | A6b entrega a associação módulo→alias a `ArchitectureFacts` sem transformar validação em regra do dialecto: a ponte fica **mais estrita** que o verificador, nunca mais frouxa. A6a perde a única informação não redundante (qual alias carrega qual papel). |
| **Recomendação** | **A6b.** |
| **Dependências** | A7 (preservar em `Entry`). |
| **Impacto Q1–Q4** | **Q3** (semântica), **Q4** (aliases como vocabulário da evidência). |
| **Impacto no dialecto** | Nenhum (validação de consumidor). |
| **Status** | **RESOLVED** · aprovação **PENDENTE** |

### A7 — Q3 = A + F4 (preservar sem validar)

| Campo | Conteúdo |
|---|---|
| **Questão original** | `role_evidence` permanece informativo e é preservado em `Entry` como JSON bruto? |
| **Evidência** | P0-4L §5.1 chama o campo de **informativo** **[F]**. `Entry` não possui o campo (`schema.rs:178-194`) **[F]**. O parser valida forma/limite e descarta; o Python faz igual (B3.4 §4.6) **[F]**. Evidência absurda e evidência contraditória passam com exit 0 (B3.4 §4.5) **[F]**. |
| **Conclusão** | O contrato já diz "informativo"; o que falta é **não perder o dado**. Preservar como `Vec<serde_json::Value>` bruto não recusa nada hoje aceito e não muda o dialecto. Validar no v3 (Q3=B) estreitaria o aceito sem comprar evidência, porque `module`/`module_class` não são falsificáveis. |
| **Recomendação** | **Aprovar A + F4.** |
| **Dependências** | A6. |
| **Impacto Q1–Q4** | **Q3: define.** |
| **Impacto no dialecto** | Nenhum. |
| **Status** | **RESOLVED** · aprovação **PENDENTE** |

### A8 — Q2 = variante `OutputEmbedding`

| Campo | Conteúdo |
|---|---|
| **Questão original** | Mapear `output_embedding` como variante nova de `TensorRole`? |
| **Evidência** | O token `output_embedding` é válido no v3 (`schema.rs:1001`) e o documento pinado o usa em `embed_out.weight` **[F]**. `TensorRole::parse` conhece **cinco** tokens e não tem `output_embedding` (`orientation.rs:118-128`) **[F]**. `resolve_vq_layout` bloqueia `EmbeddingTable | Other` quando não há papel de projeção (`orientation.rs:2586-2594`) **[F]** — **`OutputEmbedding` não está nessa guarda**. Opção (b) `Other` não é sequer representável: `validate_entry_layout` proíbe `index_axis` para papel não indexado. |
| **Conclusão** | A variante é necessária para o documento pinado atravessar a ponte. **Achado novo desta fase:** adicionar a variante **sem estender a guarda de `resolve_vq_layout`** deixaria uma tabela de saída passar pelo caminho `matvec` — a propriedade que o B3.4 §5.1 promete ("bloqueada de `resolve_vq_layout`") **não é obtida só pela variante**. |
| **Recomendação** | **Aprovar**, com a guarda estendida explicitamente e o teste B12 como fechamento. |
| **Dependências** | A1 (a ponte precisa do mapa), matriz de layout. |
| **Impacto Q1–Q4** | **Q2: define.** |
| **Impacto no dialecto** | Nenhum (token v3 já existe). |
| **Status** | **RESOLVED** (com requisito de implementação adicional) · aprovação **PENDENTE** |

### A9 — Q4 = carregar `aliases` sem criar expectativas

| Campo | Conteúdo |
|---|---|
| **Questão original** | `aliases` viram expectativas? |
| **Evidência** | O schema v3 valida 0..=64, nome válido e ausência de colisão (`schema.rs:792-848`) **[F]**. O plano `profile` cobre um slot se o nome **ou** um alias casa (B3.4 §5.2) **[F]**. Nenhum fixture v3 tem `aliases` não vazio; o documento pinado tem 0 **[F]**. `orientation.rs:541` documenta `aliases` como "nomes que carregam cada papel". |
| **Conclusão** | Carregar como dado é aditivo e não muda veredito. Criar expectativa por alias partiria a identidade do parâmetro em dois, contra `orientation-policy.md` §8. Alias como chave de busca inventaria fatos para um nome que não é o do container. |
| **Recomendação** | **Aprovar**: carregar em `expectation.aliases`; `expectation(name)` continua por nome exato. |
| **Dependências** | A6 (mesmo caso atado). |
| **Impacto Q1–Q4** | **Q4: define.** |
| **Impacto no dialecto** | Nenhum. |
| **Status** | **RESOLVED** · aprovação **PENDENTE** |

### A10 — `OrientationAssurance::ProfileConfirmed` (variante nova)

| Campo | Conteúdo |
|---|---|
| **Questão original** | Reutilizar `ArchitecturallyConfirmed` ou criar variante para "confirmação por perfil"? |
| **Evidência** | `ArchitecturallyConfirmed` é a única assurance que `resolve_vq_layout` aceita sem `allow_unverified` (`orientation.rs:2600`) **[F]**. Um fato derivado do **perfil registrado** não é a mesma coisa que um fato derivado de um manifesto externo ao artefato; reutilizar o rótulo sobrestata a garantia. |
| **Conclusão** | Variante nova é a leitura honesta; reutilizar exigiria doc-comment permanente explicando a diferença, que o código não impõe. |
| **Recomendação** | **Variante nova.** |
| **Dependências** | A1, contrato de `FactsProvenance`. |
| **Impacto Q1–Q4** | **Q1**. |
| **Impacto no dialecto** | Nenhum (API interna). |
| **Status** | **RESOLVED** · aprovação **PENDENTE** |

### A11 — Ordem de implementação

| Campo | Conteúdo |
|---|---|
| **Questão original** | A ordem F7 → G-9 (feito) → Q1-C1/Q2/Q3-A/Q4 → ponte → C2 → G-3/G-1 é a correta? |
| **Evidência** | F7 fechado em 9098e5f; G-9 fechado em cb3cc87 (`docs(b33)`) **[F]**. A ponte depende de Q2 (vocabulário) e Q3/F4 (preservação); Q1-C2 depende da ponte existir para ter consumidor; G-3/G-1 dependem de decisão de formato. |
| **Conclusão** | A ordem é coerente: implementar a ponte antes de Q1-C1/Q2/Q3-A/Q4 obrigaria a retrabalhar o vocabulário e o transporte. |
| **Recomendação** | **Aprovar.** |
| **Dependências** | todas as anteriores. |
| **Impacto Q1–Q4** | Nenhum (é ordem, não semântica). |
| **Impacto no dialecto** | Nenhum. |
| **Status** | **DEFERRED** — só é verificável durante a implementação; não há evidência executável hoje. |

### 2.1 Síntese dos status

| Status | Itens |
|---|---|
| RESOLVED | A1, A2, A3, A4 (com correção), A5, A6, A7, A8 (com requisito), A9, A10 |
| DEFERRED | A11 |
| BLOCKED | nenhum **analiticamente**; o bloqueio é de aprovação, não de evidência |

---

## 3. Política de papéis V1/V2

### 3.1 Definição normativa

`RoleResolutionPolicy` tem exatamente dois valores (`orientation.rs:179-199`) **[F]**:

- **V1** — a leitura histórica. `unknown` no container era **papel explícito**;
  se a definição não o evidenciava, era **contradição**.
- **V2** — política aditiva: `unknown` (ou ausência) é **ausência de claim**, e o
  manifesto pode suprir o papel **somente** quando provou a identidade do tensor.

O doc-comment é explícito: "Version 1 manifests keep the semantics they always
had … Version 2 adds the explicit policy below, so a manifest that can prove a
tensor's identity may supply the role a legacy container never established."

### 3.2 Diferenças de comportamento (medidas pelo código e pelos testes)

| Situação | V1 | V2 | Evidência |
|---|---|---|---|
| container `unknown` + definição com papel | **Conflict** | **Confirmed/Manifest** (se identidade verificada) | `orientation.rs:409-442` vs `:444-472`; testes `role_resolution.rs:448-469` e `:334-351` |
| container `unknown` + identidade **não** verificada | Conflict | `Unknown` + note explicando | `orientation.rs:448-457` |
| container declara papel + definição concorda | Confirmed/Agreement | Confirmed/Agreement | `:413-421`, `:474-482` |
| container declara papel + definição discorda | Conflict (mensagem V1) | Conflict (mensagem `policy v2`) | `:423-441`, `:484-501` |
| expectativa sem papel (vazio) | `Unknown` | `Unknown` | `:395-404` (early return, **igual nas duas**) |
| `unknown` dos dois lados | — | `Unknown` | teste `role_resolution.rs:471-496` |

### 3.3 Origem de cada papel

Quatro origens declaradas (`orientation.rs:232-242`): `Unresolved`, `Container`,
`Manifest`, `Agreement`. A confiança acompanha (`:257-266`): `Unresolved`,
`ManifestDeclared`, `Agreement`. **`ManifestDeclared` é deliberadamente mais fraca
que `Agreement`**: o container não contribuiu nada.

### 3.4 Correção da premissa de A4 — o caso das 94 entradas

O B3.4 (A4 e §7.7) afirma que, sob V1, "as 94 entradas com `tensor_role: unknown`
entram em `role_conflict` e a ponte fica inutilizável". **A medição não sustenta
essa magnitude.**

Medido nesta fase **[F]**:

| Fato | Valor |
|---|---|
| Entradas no documento v3 pinado | 94 |
| Entradas do documento com `tensor_role` declarado | **2** (`output_embedding` em `embed_out.weight`; `embedding_table` em `gpt_neox.embed_in.weight`) |
| Entradas do documento **sem** `tensor_role` | **92** |
| Entradas da proveniência do container com `tensor_role = "unknown"` | **94/94** |
| Slots do perfil `gpt_neox/1` que declaram `tensor_role` | **2** (`profile.rs:212-233`); os demais usam `tensor_role: Vec::new()` (`profile.rs:282-288`) |

Como a ponte deriva `roles` de `Slot::tensor_role` (B3.4 §7.4), as 92 entradas não
embeddings produzem `ArchitectureExpectation.roles` **vazio**. Em
`resolve_role`, o primeiro `if` relevante é:

```rust
let manifest_roles: Vec<TensorRole> = expectation.roles.iter()...filter(!= Unknown).collect();
if manifest_roles.is_empty() {
    return RoleResolution { ..RoleResolution::unresolved() };   // Unknown, sem conflito
}
```

(`orientation.rs:389-404` **[F]**). Isso vale **antes** do desvio por política.
Portanto, sob V1:

- **92 entradas** → `RoleState::Unknown`, **sem conflito** (idêntico a V2);
- **2 entradas** (as de embedding) → `Conflict`, porque `expectation.roles`
  contém `EmbeddingTable`/`OutputEmbedding` e não contém `Unknown`.

**Consequência para a decisão A4:** V1 vs V2 no artefato pinado afeta **2 de 94**
entradas, não 94. E ambas ficam **fora do caminho do kernel** de qualquer forma:

- `gpt_neox.embed_in.weight` (`EmbeddingTable`) é recusado por
  `resolve_vq_layout` com "no lookup kernel is implemented"
  (`orientation.rs:2586-2594`) **[F]**;
- `embed_out.weight` (`OutputEmbedding`) só será representável depois de A8 —

e mesmo depois, **só será recusado se a guarda for estendida** (§5.5).

**Portanto:** V2 continua sendo a escolha correta (é a semântica pretendida e
evita conflito espúrio em tabelas), mas **não é o desbloqueio do artefato
pinado** que o B3.4 descreveu. A justificativa de A4 precisa ser reaprovada com
esta evidência corrigida. Isto é o **bloqueio BLK-1** do §8.2.

### 3.5 Impacto nas 24 matrizes (o caminho realmente usado)

As 24 matrizes do perfil têm `tensor_role` vazio; sob **qualquer** política o
resultado é `RoleState::Unknown`, e a assurance de orientação **não** depende do
papel (teste `unknown_on_both_sides` mostra `ArchitecturallyConfirmed` com papel
`unknown`). As 24 matrizes já declaram `weight_orientation = linear_out_in` na
proveniência do container, e o perfil (após Q1) declararia o mesmo valor — logo a
orientação casa independentemente de V1/V2.

### 3.6 Estabelecimento da identidade

`ManifestIdentity::verified()` = `structural_fingerprint && payload_sha256`
(`orientation.rs:348-350`) **[F]**. Não existe construtor público que a cunhe a
partir de uma verificação v3 — `ManifestIdentity` só tem `none()`
(`orientation.rs:340-345`) **[F]**; o único sítio que a torna verdadeira é
`manifest_v2.rs:1145-1150`, no caminho v2 **[F]**. Ver §5.3.

### 3.7 Impacto em fixtures e compatibilidade

Nenhum fixture v3 declara `orientation`, `aliases` não vazio ou `role_evidence`
**[F]**. Logo V1/V2 e as decisões Q1/Q3/Q4 **não mudam o veredito de nenhum dos
74 casos**; só casos novos são acrescentados. Os testes de política existentes
(52 em `role_resolution.rs`, 9 em `orientation_contract.rs`) passam sem
alteração **[F]**.

### 3.8 V2 pode ser adotada sem alterar o dialecto?

**Sim.** `role_policy` é estado interno de `ArchitectureFacts`, não campo do
documento; V2 já existe e já é exercida pelos manifestos v2 **[F]**. Adotá-la na
ponte não muda o significado de nenhum documento v3 nem reinterpreta manifests
históricos (v1 continua lido como V1 por `from_json`, `orientation.rs:1206`
**[F]**).

---

## 4. Identidade e integridade

### 4.1 Separação exigida

| Garantia | O que cobre | Estado | Quem a estabelece |
|---|---|---|---|
| **Identidade do documento** | que o documento v3 verificado é o que foi lido | **parcial** | plano `binding` (sha256 do documento, `mod.rs:239-259`) **[F]** |
| **Identidade do container** | que o container é o declarado | **verificada** | `binding = Required` + `source_tensors[].source_sha256` **[F]** |
| **Integridade dos payloads** | que os bytes não foram corrompidos | **verificada** | CRC32C do formato v0.1 + descritores **[F]** |
| **Identidade do checkpoint original** | que os pesos vêm do Pythia-70M de uma revisão | **NÃO** (G-8) | nada; `model.files[]` não é comparado |
| **Fidelidade arquitetural** | que o layout corresponde à arquitetura | **parcial** | perfil registrado + orientação da proveniência; matriz quadrada não distinguível |
| **Fidelidade funcional** | que os valores reconstruídos são fiéis | **NÃO** (G-5) | nada; falta o `model.safetensors` |

### 4.2 G-1 — o loader não materializa o par VQ

| Campo | Conteúdo |
|---|---|
| **Status** | **OPEN** (por desenho; P2) |
| **Evidência** | `plan.quantized.push(QuantizedSource{..}); continue` — "no byte enters a consumable structure without a declared digest behind it" (B3.1 G-1) **[F]**. O kernel relê o container por `ModelReader`. |
| **Relação com a ponte** | **Não é pré-condição.** A ponte produz fatos de *layout*; não move bytes. Ela pode ser implementada com G-1 aberto. |
| **O que a ponte não pode afirmar** | que os bytes usados pelo kernel vieram da mesma leitura do loader. |
| **Bloqueia READY?** | Sim, pelo **critério 4** da missão (§8.1), não por dependência técnica. |

### 4.3 G-3 — o par VQ não tem digest próprio

| Campo | Conteúdo |
|---|---|
| **Status** | **OPEN** (P1) |
| **Evidência** | `source_sha256` é identidade **declarada**; o digest do par é registrado pelo próprio consumidor na abertura (`EmbeddingBinding::confirm_digests`), não por referência externa (B3.1 G-3) **[F]**. |
| **Relação com a ponte** | **Não é pré-condição**, mas é o risco que sobrevive à ponte: substituir codebook+índices e recompor CRC32C não é detectado por nenhuma camada. |
| **O que a ponte não pode afirmar** | que o par consumido é o par declarado. |
| **Bloqueia READY?** | Sim, pelo **critério 4**. |

### 4.4 G-5 — sem fonte densa, não há alegação de fidelidade

| Campo | Conteúdo |
|---|---|
| **Status** | **BLOCKED** (arquivo ausente; download proibido) |
| **Relação com a ponte** | Independente: a ponte não lê pesos. |
| **Consequência** | Nenhuma afirmação de fidelidade numérica ao Pythia pode ser feita. |

### 4.5 G-8 — a identidade do checkpoint não cobre `model.files[]`

| Campo | Conteúdo |
|---|---|
| **Status** | **OPEN** (P2) |
| **Evidência** | `CheckpointIdentity` compara id, revisão, licença, classe, tipo, fingerprint e `config_sha256`; **nenhum campo de `model.files[]`** (B3.1 G-8) **[F]**. O documento pinado declara 1 arquivo (`model.safetensors`, 166 029 852 B, `sha256 3da38833…`) **[F]**. |
| **Relação com a ponte** | Independente, e o `Document` nem preserva `model.id/revision/license` (§4.6). |
| **Consequência** | A ponte não pode afirmar identidade de checkpoint. |

### 4.6 O que o `Document` já perde hoje

`Document` (`schema.rs:245-251`) preserva `model_files`, `architecture`, `rules`,
`absent` e `tensors`. **Não** preserva `model.id/revision/license` nem
`provenance` **[F]** — o JSON os tem (o pinado declara `model` e `provenance`),
mas o tipo não. `Entry` (`schema.rs:178-194`) não preserva `role_evidence` **[F]**.
Isso é F4, endereçado por A7/R2.

### 4.7 Pré-condições da ponte versus garantias que ela não pode dar

| Pré-condição **obrigatória** (a ponte deve recusar sem ela) | Garantia **não** obtida pela ponte |
|---|---|
| documento passou `schema` + `profile` + `source` sem violação | identidade do checkpoint (G-8) |
| com container: `content` + `binding = Required` e `summary.declared` | integridade do par VQ (G-1/G-3) |
| `binding` presente e declarado (sem container não há fatos) | fidelidade numérica (G-5) |
| `fingerprint` registrado | fidelidade funcional |
| `identity` derivada da verificação (estrutura + todos os `sha256`) | que o perfil registrado esteja correto |
| todo slot com papel/forma coberto, ou recusa explícita | que matriz quadrada não foi transposta na importação |

**Regra dura proposta:** `VerifiedDocument` **não pode** ser construído se
qualquer pré-condição da coluna esquerda faltar; e `from_verified_document`
**não pode** produzir fatos quando a coluna direita for o que o chamador precisa.
A ponte deve declarar a coluna direita como limite, não como garantia.

---

## 5. Contrato final

### 5.1 Cunhagem de `VerifiedDocument`

```rust
/// Prova de que um documento atravessou os planos que o tornam utilizável como
/// fatos. Sem construtor público: só o verificador a emite.
pub struct VerifiedDocument<'a> {
    document: &'a Document,
    planes: PlanesPassed,      // schema, profile, source, content, binding
    binding: Option<BindingMode>,
    identity: ManifestIdentity, // derivada da verificação, nunca do documento
}
```

Regras de cunhagem:

1. `planes` só é `supports_facts()` quando `schema`, `profile` e `source`
   passaram com **zero violações** (achados não contam como violação).
2. Em modo container, `content` e `binding` devem estar presentes e
   `binding == Required`; `summary.declared` deve ser `true`.
3. `identity` é preenchida **pelo verificador**: `structural_fingerprint` do
   plano `profile`, `payload_sha256` de "todas as entradas declaram `sha256`".
   O documento não tem como influenciar esse campo.
4. `fingerprint` não registrado ⇒ não há `VerifiedDocument` (o plano `profile`
   já devolve `v3.profile.not_registered`, exit 2) **[F]**.
5. Não há construtor público; `S4` é um teste de compilação.

### 5.2 Assinatura

```rust
impl ArchitectureFacts {
    pub fn from_verified_document(
        document: &VerifiedDocument<'_>,
        profile: &Profile,
    ) -> Result<Self, BridgeError>;
}
```

`ArchitectureFacts` ganha `pub provenance: FactsProvenance`, com
`ExternalManifest` nos `from_json` existentes e `RegisteredProfile` na ponte.

### 5.3 Campos preservados, derivados e não confiáveis

| Campo da expectativa | Fonte | Classificação |
|---|---|---|
| `name` | `Entry::name` | preservado |
| `source_shape` | `Entry::shape[0..2]` (rank 2), já conferido pelo plano `source` | preservado |
| `aliases` | `Entry::aliases` | preservado (A9) |
| `role_evidence` | `Entry::role_evidence` bruto → `RoleEvidence::from_json` | preservado, **não confiável** (A6b/A7) |
| `orientation` | `Slot::orientation` (perfil) | **derivado**; `Entry::orientation` só confere |
| `roles` | `Slot::tensor_role` (perfil) | **derivado** |
| `index_axis` | `Slot::index_axis` | derivado |
| `model_type` / `rules` | documento, já iguais ao perfil por verificação | preservado |
| `role_policy` | constante **V2** | derivado |
| `identity` | verificação | derivado |
| `Entry::sha256`, `source_sha256` | não entram | **não confiáveis como layout** (são identidade) |
| `architecture.config` | não entra | não confiável (entrada do perfil) |
| `model.id/revision/license`, `provenance` | não entram | não confiáveis, e hoje nem preservados (F4) |

### 5.4 Regras de conflito

| Conflito | Comportamento |
|---|---|
| `entry.orientation` presente e ≠ `Slot::orientation` | `OrientationContradiction` — recusa |
| `entry.tensor_role` ≠ `Slot::tensor_role` | `RoleContradiction` (erro de uso; não deve ocorrer) |
| `entry.class/shape/dtype` ≠ slot | erro de uso |
| tensor sem slot | `UncoveredTensor` (A5) |
| slot que admite orientação sem `orientation` | `ProfileIncomplete` |
| linha de `role_evidence` incoerente | `IncoherentRoleEvidence` (A6b) |
| `binding != Required` ou `declared == false` | `UnboundContainer` |
| `absent` | não vira expectativa |

### 5.5 Requisito adicional descoberto (Q2 × `resolve_vq_layout`)

A guarda atual é:

```rust
if !has_projection && matches!(role, TensorRole::EmbeddingTable | TensorRole::Other) { ... }
```

(`orientation.rs:2586-2594`) **[F]**. Uma variante `OutputEmbedding` **não é
capturada** por esse `matches!`. Consequência: sem estender a guarda, uma tabela
de saída materializada passaria pelo caminho `matvec`.

**Requisito para a implementação (a aprovar em A8):** a guarda deve cobrir todo
papel com `!is_projection()` que represente tabela, incluindo `OutputEmbedding`,
e o teste **B12** deve provar que `resolve_vq_layout` a recusa mesmo com
`allow_unverified = true`. Sem isso, A8 não é seguro.

### 5.6 Arquitetura não registrada

Sem perfil registrado não há `VerifiedDocument` (exit 2) e a ponte nunca é
chamada. Se for chamada com perfil estranho, recusa com `UnregisteredProfile` e
**não** cai de volta para `Entry::orientation`. A orientação permanece **sem
garantia** — o que é diferente de "garantida como declarada".

### 5.7 Vínculo perfil × manifest × container

```
documento v3 ──binding Required──► container (source_sha256 por tensor)
      │                                   │
      │ fingerprint + config              │ proveniência (weight_orientation)
      ▼                                   ▼
   Profile  ──orientation/papéis──► ArchitectureFacts ──► audit_entry
                                          │                   │
                                          └──── compara ──────┘
                                     assurance só se iguais
```

O perfil é derivado do `fingerprint` + `config` do próprio documento, e o plano
`profile` já valida a coerência slot a slot **[F]**. A ponte deve **recomputar**
o perfil e exigir igualdade, ou aceitar o perfil e validar a coerência, mas nunca
confiar em um perfil trazido de fora sem relação com o documento.

### 5.8 Impossibilidade de fatos a partir de documento não verificado

Garantida por três barreiras independentes: (1) `VerifiedDocument` sem
construtor público; (2) `from_verified_document` recebe `&VerifiedDocument`, não
`&Document`; (3) `PlanesPassed::supports_facts()` falso ⇒ o verificador não
cunha. Uma quarta, defensiva: a ponte recusa `binding != Required`.

---

## 6. Matriz de testes

Separada por camada, como pedido. `E` = já existe; `N` = novo.

### 6.1 Parser (`schema`)

| # | Teste | Tipo |
|---|---|---|
| P1 | `orientation` aceito em `matrix`, recusado em `embedding_matrix` (`v3.schema.field_not_allowed`) | E/N |
| P2 | token de orientação desconhecido continua `v3.schema.orientation` | E |
| P3 | `role_evidence` > 64 entradas → `v3.schema.limit` | E |
| P4 | `role_evidence` não-array → `v3.schema.type` | E |
| P5 | **F4**: `Entry::role_evidence` preservado como JSON bruto e igual à entrada | N |
| P6 | **F4**: `Document` preserva `model.id/revision/license` e `provenance` | N |
| P7 | `aliases` válidos preservados | N |
| P8 | alias duplicado/colidente continua recusado | E |

### 6.2 Verificação / dialecto

| # | Teste | Tipo |
|---|---|---|
| D1 | catálogo sem código não testado (Rust e Python) | E (muda com C2) |
| D2 | 74 casos dourados inalterados; C2 acrescenta 1 | E |
| D3 | paridade Rust/Python caso a caso | E |
| D4 | C2: `orientation` ≠ perfil ⇒ `v3.profile.orientation_mismatch` | N |
| D5 | C2: `orientation` ausente ⇒ sem violação | N |
| D6 | determinismo, códigos de saída, "findings never fail" | E |

### 6.3 Perfil

| # | Teste | Tipo |
|---|---|---|
| PR1 | todo slot `matrix` de `gpt_neox/1` declara `linear_out_in`; `embedding_matrix` deriva de `index_axis` | N |
| PR2 | perfil derivado idêntico em Rust e Python, incluindo `orientation` | N |
| PR3 | `ProfileIncomplete` nunca dispara para `gpt_neox/1` | N |
| PR4 | perfil sem orientação declarada não produz fatos | N |

### 6.4 Ponte

| # | Teste | Tipo |
|---|---|---|
| B1 | documento pinado + perfil ⇒ 94 expectativas | N |
| B2 | `resolve_vq_layout(..., Some(&facts), false)` confirma por perfil | N |
| B3 | proveniência adulterada para `conv1d_in_out` ⇒ falha mesmo com `allow_unverified` | N |
| B4 | `orientation` contraditória ⇒ `OrientationContradiction` | N |
| B5 | fixture atado: `absent` não vira expectativa | N |
| B6 | fixture não atado: `output_embedding` presente | N |
| B7 | determinismo byte a byte | N |
| B8 | documento que não passou `profile` não cunha `VerifiedDocument` | N |
| B9 | `binding != Required` ⇒ `UnboundContainer` | N |
| B10 | tensor sem slot com regra `report` ⇒ `UncoveredTensor` | N |
| B11 | `role_evidence` transportada (A6b) e linha incoerente recusada | N |
| B12 | `OutputEmbedding` **recusado** por `resolve_vq_layout`, mesmo com `allow_unverified` | N |
| B13 | todo token de papel do v3 tem mapeamento, sem pânico nem mapeamento silencioso | N |

### 6.5 Integração

| # | Teste | Tipo |
|---|---|---|
| I1 | `integration_b26` completa continua verde | E |
| I2 | integração deixa de passar `None, true` | N |
| I3 | container com documento contraditório recusado na ponte, antes do kernel | N |
| I4 | fixture tiny atravessa com 33 expectativas | N |
| I5 | Pythia real atravessa com 94 (skip se artefato ausente) | N |
| I6 | carga sem `allow_unverified` e sem manifesto externo continua recusando | E |
| I7 | **novo**: V1 vs V2 sobre o artefato pinado ⇒ 2 conflitos vs 0, 92 `Unknown` nos dois | N |

### 6.6 Parity Rust/Python

| # | Teste | Tipo |
|---|---|---|
| R1 | `manifest_v3.py` deriva as mesmas orientações por slot que `profile.rs` | N |
| R2 | parser Python preserva `role_evidence` e `model` com a mesma forma | N |
| R3 | `TENSOR_ROLES` do auditor inclui `output_embedding`; `ROLE_ORIENTATIONS` mapeia por `index_axis` | N |
| R4 | `embedding_layout_cases.json` ganha casos de `output_embedding` (axis 0 e 1) | N |
| R5 | `identity_alias_cases.json` ganha caso positivo com `output_embedding` + alias | N |
| R6 | 74 dourados continuam 74/0 nas duas linguagens | E |

### 6.7 Cenários negativos obrigatórios (pedido da missão)

| Cenário pedido | Coberto por |
|---|---|
| manifest válido e container vinculado | B1, B2, I4, I5 |
| binding ausente | B9 |
| identidade ausente | B8 + teste de perfil (PR4) |
| `role_policy` V1 | I7, `role_resolution.rs:448` |
| `role_policy` V2 | I7, `role_resolution.rs:334` |
| role desconhecido | B13, `role_resolution.rs:471` |
| orientation contraditória | B4, D4 |
| `role_evidence` contraditória | B11 |
| aliases duplicados ou ambíguos | P8 |
| perfil não registrado | PR4, §5.6 |
| documento alterado após verificação | S1/S2 + binding (sha256 do documento) |
| container substituído | B3, I3 |
| payload divergente | `source_sha256` do plano `source` (E) |
| **matriz quadrada com orientação contraditória** | B4 (forma não discrimina; só a declaração recusa) |

---

## 7. Riscos

### 7.1 Riscos que a ponte não fecha

| # | Risco | Origem |
|---|---|---|
| R1 | Matriz quadrada transposta na importação | forma `[n,n]` idêntica nas duas orientações |
| R2 | Substituição do par VQ | G-3 |
| R3 | Identidade do checkpoint | G-8 / F8 |
| R4 | `config.json` não fornecido | `v3.source.config_file_unverified` é achado |
| R5 | `role_evidence` não falsificável | `module`/`module_class` não existem no artefato |
| R6 | Perfil errado propaga erro | conhecimento de código |
| R7 | Tensor sem slot | A5 recusa |

### 7.2 Riscos de implementação

| # | Risco | Controle |
|---|---|---|
| I1 | `Document` não verificado chega à ponte | tipo sem construtor público |
| I2 | `ManifestIdentity` forjada | hoje os campos são `pub` (`orientation.rs:330-337`) — a ponte deve construir a sua, nunca aceitar a do chamador; ver BLK-4 |
| I3 | Assurance inflacionada | `FactsProvenance` + `ProfileConfirmed` |
| I4 | Ordem não determinística | ordenar por nome; B7 |
| I5 | Perda de entradas | recusar tensor sem slot; B10 |
| I6 | Parser duplicado diverge | R1/R2 |
| I7 | `OutputEmbedding` atravessa `matvec` | estender a guarda; B12 |

---

## 8. Veredito

### 8.1 Critérios de READY

| # | Critério | Estado |
|---|---|---|
| 1 | A1–A11 revisadas | **SIM** (§2) |
| 2 | V1/V2 compreendidas e documentadas | **SIM** (§3) |
| 3 | Identidade definida sem ambiguidade | **NÃO** — não existe tipo de identidade v3; `ManifestIdentity` não tem construtor de verificação e tem campos públicos (§3.6, §5.3) |
| 4 | Pré-condições G-1/G-3 resolvidas | **NÃO** — ambos **OPEN** (P2/P1) |
| 5 | G-5/G-8 separados de identidade declarativa | **SIM** (§4) |
| 6 | Contrato de `VerifiedDocument` estável | **PARCIAL** — definido aqui, mas depende de A2/A3/A7 e da decisão de API |
| 7 | Testes negativos definidos | **SIM** (§6.7) |
| 8 | Nenhuma mudança no formato físico v0.1 necessária | **SIM** — todas as decisões são metadado/API |
| 9 | Sem decisão normativa pendente sem aprovação | **NÃO** — A1–A11 aguardam aprovação; A4 exige reapreciação |

### 8.2 Bloqueios

| # | Bloqueio | Evidência | O que destrava |
|---|---|---|---|
| **BLK-1** | A4 apoiada em premissa refutada (94 conflitos → 2, nenhum no caminho do kernel) | §3.4, medido **[F]** | reaprovar A4 com a justificativa corrigida |
| **BLK-2** | A1–A11 sem aprovação humana | §2 | aprovação formal de A1–A11 |
| **BLK-3** | G-1 e G-3 OPEN (critério 4) | §4.2, §4.3 | decisão: (a) resolver G-3/G-1 antes da ponte, ou (b) aprovar explicitamente que a ponte não os cobre e ajustar o critério 4 |
| **BLK-4** | Identidade não definida como tipo: não há construtor de verificação; `ManifestIdentity` é `pub` com campos `pub` | `orientation.rs:330-351` **[F]** | decidir a API de identidade (construtor privado ao verificador) — não é formato |
| **BLK-5** | Q2 sem a extensão da guarda de `resolve_vq_layout` deixa `OutputEmbedding` passar por `matvec` | `orientation.rs:2586-2594` **[F]** | aprovar A8 **com** o requisito de estender a guarda e o teste B12 |

### 8.3 Veredito

**`NOT_READY`.**

A análise está **completa** nos nove critérios de estudo, mas a implementação
**não** pode começar com segurança por cinco razões concretas, das quais duas
são técnicas e independentes de aprovação (BLK-4, BLK-5), uma é factual
(BLK-1), uma é de escopo (BLK-3) e uma é processual (BLK-2).

O que **está** pronto: o contrato da ponte (§5), a separação de garantias (§4), a
matriz de testes (§6) e a resposta a "V2 sem mudança de dialecto?" — **sim** (§3.8).

O que **não** está pronto: a decisão A4 precisa de nova base, a identidade
precisa virar tipo, a guarda de `resolve_vq_layout` precisa cobrir
`OutputEmbedding`, e G-1/G-3 continuam abertos.

**Nenhuma mudança no formato físico v0.1 é necessária** para qualquer item acima.

---

## 9. Encerramento

Nada de G-2 foi implementado. Nenhuma linha de `crates/`, `apps/`, `tools/`,
`fuzz/`, `.github/`, `specs/` ou `docs/format-v0.1.md` foi alterada. Nenhuma
fixture normativa foi modificada. Nenhum `schema_version`, código de erro,
contrato v1/v2/v3, `TensorRole`/`ArchitectureFacts` ou `ManifestIdentity` foi
tocado. Nenhuma dependência nova, nenhum download.

O único artefato novo é este relatório. Nenhum diretório untracked novo foi
criado. Confirmado por existência em disco (`Test-Path`) que os itens
preservados continuam presentes, incluindo `.venv-capture/`, `.pytest_cache/`,
`fuzz/coverage/`, `.tmp-phase4/phaseB31/`…`phaseB35/` e o container pinado
`.tmp-phase4/phaseV3R/pythia94.hpsi`, que foi apenas **lido**.

**Nota de métrica:** a §1.1 do relatório B3.4 registra "66/67 entradas não
rastreadas". A medição desta fase, com `git ls-files -o --exclude-standard
--directory`, dá **70 antes** e **71 depois** deste relatório. As duas contagens
não são diretamente comparáveis (regra de colapso/agrupamento diferente), então
registro o número medido e o invariante que de fato verifiquei: **nenhum caminho
não rastreado foi removido, renomeado ou esvaziado**.

O commit é exclusivamente documental e contém apenas este arquivo. Verificado
antes do commit: `git status`, `git diff`, `git diff --cached --name-only`.

**Parado para revisão humana.** B3.6, `matvec` e runtime **não** foram
iniciados e não devem começar antes de BLK-1…BLK-5 serem resolvidos.
