# HPSI v0.2 — B3.5R: resolução corretiva dos bloqueios de readiness

**Data:** 2026-11-24
**Fase:** B3.5R (corretiva: evidência, política de admissão e contrato; **sem** bridge)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada:** `408ea6686f473b6b9ba470301cb4addc05283e19` (`docs(b3.5)`)
**Relatórios base:** `2026-11-23-hpsi-b34-g2-contract-decisions.md` (1202 linhas) e
`2026-11-24-hpsi-b35-g2-implementation-readiness.md` (738 linhas), ambos lidos
integralmente e inalterados.

**Veredito: `READY_FOR_IMPLEMENTATION_REVIEW`** — com três condições explícitas
(§9.3). Nenhuma aprovação humana é declarada; autoriza apenas a revisão humana de
uma implementação proposta.

Marcas: **[F]** fato medido nesta fase; **[D]** decisão; **[R]** recomendação;
**[H]** inferência declarada.

---

## 1. Estado inicial e final

### 1.1 Gate inicial (verificado, não presumido)

| Item | Esperado | Encontrado | Estado |
|---|---|---|---|
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| HEAD | `408ea66` | `408ea6686f473b6b9ba470301cb4addc05283e19` | **confere** |
| Índice | vazio | vazio | **confere** |
| `git diff HEAD` | vazio | vazio | **confere** |
| `408ea66` é o commit B3.5 | documento único | `docs(b3.5): auditar a prontidao…`, 1 arquivo, 738 inserções | **confere** |
| Untracked | 70 caminhos, preservados | 70 (medida colapsada) | **confere** |
| Stashes | 0 | 0 | **confere** |

Nenhum caminho untracked foi removido, renomeado, esvaziado ou reorganizado.
`.venv-capture/`, `.pytest_cache/`, `fuzz/coverage/`, `.tmp-phase4/phaseB31/`…
`phaseB35/` e o container pinado `.tmp-phase4/phaseV3R/pythia94.hpsi` permanecem
intactos (o container foi apenas **lido**).

Nenhum `git reset`, `clean`, `restore`, checkout destrutivo, `git add -A`,
`push`, `merge`, `rebase`, `tag`, `release` ou `deploy`.

### 1.2 Estado final

| Item | Valor |
|---|---|
| Commit de código | `8c27347cbbd598ce20e481347da54b323fecd77c` — `fix(kernel): admitir apenas papeis de projecao no matvec` |
| Commit documental | este relatório (o SHA do próprio commit não é auto-referenciável; ver `git log`) |
| Código alterado | `crates/hpsi-ops/src/orientation.rs` (+14/−4) |
| Teste novo | `crates/hpsi-ops/tests/kernel_admission.rs` (6 testes) |
| Suíte do workspace | **581 passed / 0 failed / 1 ignored** |
| `cargo fmt --all -- --check` | exit 0 |
| Contrato físico v0.1 | **intocado** |
| Manifest v3 | **intocado** |
| Untracked | **70 pré-existentes preservados** + 1 diretório de evidência novo (`.tmp-phase4/phaseB35r/`) |

---

## 2. BLK-1 — correção de A4 com evidência reproduzível

### 2.1 O que o B3.4 afirmou

Do §10 do B3.4 (A4): *"Ponte usa `role_policy = V2` + `identity = verified` … sem
isso, as 94 entradas com `tensor_role: unknown` entram em `role_conflict` e a
ponte é inutilizável no artefato pinado (V1: `expectation.roles.contains(&Unknown)`
é falso → `Err`)"*.

### 2.2 Medição independente dos sete pontos exigidos

| # | Ponto | Medição | Como |
|---|---|---|---|
| 1 | Entradas totais no documento | **94** | `tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json`, chave `tensors` **[F]** |
| 2 | Entradas com `tensor_role` **declarado** | **2** — `embed_out.weight` → `["output_embedding"]`; `gpt_neox.embed_in.weight` → `["embedding_table"]` | idem **[F]** |
| 3 | Entradas **sem** `tensor_role` | **92** | idem; histograma `{output_embedding: 1, embedding_table: 1, ausente: 92}` **[F]** |
| 4 | Proveniências do container com `unknown` | **94/94** | `.tmp-phase4/phaseV3R/pythia94.hpsi` (29 844 284 B, 120 tensores) via `tools/audit_hpsi_container.py` **[F]** |
| 5 | Slots do perfil com expectativa explícita de papel | **2** | `profile.rs:212-233` (`embedding_table`, `output_embedding`); os demais usam `tensor_role: Vec::new()` (`profile.rs:282-288`) **[F]** |
| 6 | `resolve_role` sem expectativa | devolve `RoleState::Unknown`, **sem conflito** | `orientation.rs:395-404` (early return antes do desvio por política) **[F]** |
| 7 | `resolve_role` com expectativa e divergência de política | V1 ⇒ `Conflict`; V2 com identidade ⇒ `Confirmed/Manifest` | `orientation.rs:409-442` / `:444-472`; testes `role_resolution.rs:448-469` e `:334-351` **[F]** |

Cadeia que explica o ponto 6, citada do código:

```rust
let manifest_roles: Vec<TensorRole> = expectation.roles.iter()
    .copied().filter(|role| *role != TensorRole::Unknown).collect();
if manifest_roles.is_empty() {
    return RoleResolution { ..RoleResolution::unresolved() };   // Unknown, sem conflito
}
```

Esse retorno ocorre **antes** de `if policy == RoleResolutionPolicy::V1`
(`orientation.rs:409`), portanto vale igualmente para V1 e V2.

### 2.3 Tratamento de `embed_in.weight` e `embed_out.weight`

| Tensor | Papel no perfil | Proveniência do container | Efeito sob V1 | Efeito sob V2 | Chega ao `matvec`? |
|---|---|---|---|---|---|
| `gpt_neox.embed_in.weight` | `embedding_table`, `index_axis = 0` | `tensor_role: unknown`, `weight_orientation: linear_out_in` | `Conflict` (expectativa tem papel) | `Confirmed/Manifest` | **Não** — `EmbeddingTable` é recusada por `resolve_vq_layout` (`orientation.rs:2597-2603`), independentemente da política **[F]** |
| `embed_out.weight` | `output_embedding`, `index_axis = 0` | `tensor_role: unknown`, `weight_orientation: linear_out_in` | `Conflict` | `Confirmed/Manifest` **após A8** | **Não hoje**: `TensorRole` não tem a variante; o token é recusado no parse (§3.4) **[F]** |

### 2.4 Conclusão corrigida de A4

1. **V2 não desbloqueia o artefato inteiro.** O artefato nunca esteve bloqueado por
   política: 92 das 94 entradas produzem expectativa **sem papel** e permanecem
   `Unknown` sob qualquer política.
2. **V1/V2 afetam somente as entradas com expectativa explícita.** São **2**, não 94.
   Nenhuma delas está no caminho do kernel: uma é `EmbeddingTable`, recusada por
   desenho; a outra só se torna representável depois de A8.
3. **`Unknown` não vira `Conflict` artificialmente.** A ausência de papel na
   expectativa é ausência de obrigação, não contradição — e o código já implementa
   essa distinção antes do desvio por política.
4. **Nenhum papel é inferido.** O perfil declara papéis apenas onde os conhece; a
   ponte derivaria `roles` de `Slot::tensor_role`, não de nomes nem de formas.

**[R] A4 corrigida:** adotar `role_policy = V2` + identidade verificada **como
semântica pretendida e correta** — evita conflito espúrio em tabelas e prepara a
substituição de papel — **não** como condição de viabilidade do artefato pinado.
A justificativa de necessidade muda de "sem isso a ponte é inutilizável" para "sem
isso duas tabelas produzem conflito espúrio e o papel suprido pelo perfil não
funciona".

**Dependências de A4:** A1 (autoridade do perfil), definição de identidade (§4) e,
para o efeito prático no artefato, A8 (variante `OutputEmbedding`).

**Impacto em Q1–Q4:** Q1 (autoridade) e Q3 (papel suprido). Q2/Q4 apenas indiretos.
**Impacto em Manifest v3:** nenhum. **Impacto Rust/Python:** nenhum (política é
estado interno).

---

## 3. BLK-5 — auditoria e correção da admissão de `OutputEmbedding`

### 3.1 O que existe hoje

| Componente | Estado | Evidência |
|---|---|---|
| `TensorRole` | **5 variantes**: `LinearProjection`, `Conv1dProjection`, `EmbeddingTable`, `Other`, `Unknown` | `orientation.rs` (enum) **[F]** |
| `TensorRole::is_projection` | verdadeiro **apenas** para as duas projeções | `orientation.rs:134-140` **[F]** |
| Guarda de admissão (antes) | `!has_projection && matches!(role, EmbeddingTable \| Other)` | `orientation.rs:2586-2588` (pré-correção) **[F]** |
| Guarda de admissão (depois) | `!has_projection && !role.is_projection() && *role != Unknown` | `orientation.rs:2597` **[F]** |
| Ordem no `resolve_vq_layout` | recusa de papel (2597) **antes** de `logical_shape` (2605), assurance (2610) e leitura do codebook (2623) | **[F]** |
| Python | `TENSOR_ROLES` e `ROLE_ORIENTATIONS` idênticos aos do Rust; sem caminho de kernel | `audit_hpsi_container.py:78-99`, `architecture_oracle.py:41-59` **[F]** |

### 3.2 O defeito

A guarda era uma **enumeração negativa** dos papéis rejeitados. Consequência: uma
variante nova que não fosse `EmbeddingTable` nem `Other` — exatamente o caso de
`OutputEmbedding` proposto em A8 — **atravessaria a guarda** e chegaria ao `matvec`.
A propriedade que o B3.4 §5.1 promete ("bloqueada de `resolve_vq_layout`") não seria
obtida apenas adicionando a variante.

É um defeito **latente**: hoje não é explorável, porque a variante não existe e o
token é recusado no parse (§3.4).

### 3.3 Correção aplicada (isolada, comportamento preservado)

```rust
// Admission to the VQ kernel is a positive policy, not an enumeration of the
// roles we happen to reject today: only the projection roles can be answered
// by a matvec. `Unknown` is deliberately exempt from this refusal …
if let Some(blocking) = effective_roles
    .iter()
    .copied()
    .find(|role| !has_projection && !role.is_projection() && *role != TensorRole::Unknown)
{
    return Err(OrientationError(format!(
        "{name}: role {} is not a projection (resolved from {}) and the VQ matvec layout does not apply to it; only linear_projection and conv1d_projection are admitted by the VQ kernel, so preserve it RAW or reconstruct it densely",
        blocking.as_str(), orientation.role_resolution.origin.as_str()
    )));
}
```

**Política positiva de admissão (documentada, não apenas negada):**

| Papel | `is_projection` | Admitido pelo kernel | Motivo |
|---|---|---|---|
| `linear_projection` | **sim** | **sim** | o matvec responde à pergunta do modelo |
| `conv1d_projection` | **sim** | **sim** | idem (layout transposto, mesma operação) |
| `embedding_table` | não | **não** | é lookup, não multiplicação |
| `other` | não | **não** | papel conhecido, não projeção |
| `unknown` | não | **não por papel** | ausência de claim: fica sujeito ao portão de assurance, que é o mecanismo explícito de aceitação |
| *qualquer variante futura não-projeção* | não | **não** | a política positiva a recusa por construção |

**Prova de equivalência de comportamento (hoje):** o conjunto recusado pela nova
predicada é exatamente `{embedding_table, other}` — o mesmo da enumeração anterior.
Isso está fixado em teste (`kernel_refuses_every_non_projection_role_except_unknown`).
A única mudança observável é a mensagem de erro, cujo prefixo `"is not a projection"`
foi preservado (as asserções existentes usam `contains("is not a projection")` e
`contains("role other is not a projection")`, ambas satisfeitas) **[F]**.

### 3.4 Os sete pontos exigidos — evidência

| # | Exigência | Resultado | Evidência |
|---|---|---|---|
| 1 | `EmbeddingTable` continua rejeitada | **passa** | `orientation_contract.rs:1479` e `:1666` (com `allow_unverified = true`), suíte executada: 9 passed **[F]** |
| 2 | `Other` continua rejeitada | **passa** | `orientation_contract.rs:1666`, idem **[F]** |
| 3 | `OutputEmbedding` rejeitada explicitamente | **passa no estado atual, no ponto mais forte possível**: o token não parseia — `TensorRole::parse("output_embedding")` ⇒ `Err("unknown tensor_role …")` | teste `output_embedding_is_not_representable_yet` (novo) **[F]**; Python: `entry_layout_violation(tensor_role="output_embedding")` ⇒ `('role_token_unknown', "unknown tensor_role 'output_embedding'")` **[F]** |
| 4 | Rejeição antes da leitura de payload | **passa duas vezes**: no parse não há container envolvido; e no kernel a guarda (2597) precede a leitura do codebook (2623) | `orientation.rs:2597` vs `:2623` **[F]** |
| 5 | Tensor de saída estruturalmente válido não chega ao `matvec` | **passa**: não existe valor representável com papel de saída; e a política positiva recusaria qualquer não-projeção futura | teste 3 + `kernel_admits_exactly_the_projections` **[F]** |
| 6 | Demais papéis admitidos continuam funcionando | **passa** | `kernel_admits_exactly_the_projections`; caminho feliz coberto por `embedding_contract_e2e` (11), `identity_alias_contract` (16), `orientation_contract` (9), `role_resolution` (52) — todos verdes **[F]** |
| 7 | Rust e Python coerentes | **passa** | vocabulários idênticos e ambos recusam o token: medição em §7.4 **[F]** |

**Sobre a exigência 3 e o futuro (B12g).** Quando A8 for aprovado e a variante
`OutputEmbedding` existir, a propriedade precisa de um teste dedicado que chame
`resolve_vq_layout` com um container cujo papel resolvido seja essa variante e
prove a recusa **mesmo com `allow_unverified = true`**. Esse teste **não é
executável hoje** porque o tipo não existe; ele fica registrado como **B12g**, e a
política positiva é o que garante que ele passará. Isto é declarado como limitação
em §8, não como aprovado.

### 3.5 Coerência Rust/Python

O caminho de kernel (`matvec`) **não existe em Python**; portanto não há divergência
possível de admissão. A coerência exigível é de vocabulário e de validação, e foi
medida:

| Verificação | Resultado |
|---|---|
| `audit_hpsi_container.TENSOR_ROLES` == `architecture_oracle.TENSOR_ROLES` | **idênticos** (5 tokens) |
| Ambos contêm `output_embedding`? | **não** (os dois) |
| `ROLE_ORIENTATIONS` idênticos | **sim** (`linear_projection→linear_out_in`, `conv1d_projection→conv1d_in_out`) |
| Validação Python recusa `output_embedding` | **sim** — `role_token_unknown` |
| Validação Python aceita `other`/`unknown` | **sim** — coerente com o Rust, que os aceita no parse e só os recusa na admissão |

---

## 4. BLK-4 — proposta de API de identidade

### 4.1 Estado atual e o defeito

```rust
pub struct ManifestIdentity {
    pub structural_fingerprint: bool,
    pub payload_sha256: bool,
}
impl ManifestIdentity {
    pub const fn none() -> Self { /* ambos false */ }
    pub fn verified(&self) -> bool { self.structural_fingerprint && self.payload_sha256 }
}
```

| Problema | Evidência |
|---|---|
| **Qualquer chamador pode construir identidade verificada** — os campos são `pub`, e `ArchitectureFacts` também tem campos `pub` | `orientation.rs:330-351`, `:694` **[F]** |
| Não há construtor que ligue a identidade a uma verificação; o único sítio que a torna verdadeira é o caminho v2 | `manifest_v2.rs:1145-1150` **[F]** |
| Não existe estado "declarada mas não verificada" distinguível de "ausente": ambos são `false` | **[F]** |
| Nada impede reutilizar uma identidade após troca de documento ou container | não há vínculo a nenhum dos dois **[F]** |

### 4.2 Contrato proposto (não implementado)

**Quatro estados explícitos**, mutuamente exclusivos:

| Estado | Significado | Como se chega |
|---|---|---|
| `Absent` | nenhum sinal de identidade foi avaliado | construção padrão |
| `Declared` | o documento **afirma** identidade (nomes/shapes), mas nada foi verificado | verificação parcial |
| `Verified` | estrutura conferida contra o perfil **e** todo payload tem `sha256` declarado e conferido | verificação completa |
| `Conflicting` | dois sinais de identidade discordam (ex.: `sha256` declarado ≠ calculado, ou estrutura diverge do perfil) | verificação |

**API mínima proposta:**

```rust
/// Identidade de um documento, cunhada exclusivamente pela verificação.
#[non_exhaustive]
pub enum ManifestIdentity {
    Absent,
    Declared { source: IdentitySource },
    Verified(VerifiedIdentity),   // tipo opaco, sem campos públicos
    Conflicting { detail: IdentityConflict },
}

/// Prova de verificação. Campos privados; sem construtor público.
pub struct VerifiedIdentity {
    structural_fingerprint: bool,      // true por construção
    payload_sha256: bool,              // true por construção
    document_sha256: [u8; 32],         // vínculo ao documento verificado
    container_digest: Option<[u8; 32]>,// vínculo ao container, quando houver
    profile_fingerprint: String,       // vínculo ao perfil usado
}

impl ManifestIdentity {
    pub fn is_verified(&self) -> bool;
    pub fn verified(&self) -> Option<&VerifiedIdentity>;
    /// Só o verificador chama isto.
    pub(crate) fn verified_from_check(...) -> Self;
}
```

**Invariantes exigidos:**

1. `Verified` **não** é construível fora do verificador (campos privados, construtor
   `pub(crate)`), e o teste é de compilação (`compile_fail`/inexistência de
   construtor público).
2. `Verified` carrega `document_sha256` e `profile_fingerprint`; a ponte deve
   **conferir** que o documento e o perfil que recebe são os mesmos que a
   cunharam. Troca de documento ou de container após a verificação ⇒ recusa.
3. Imutabilidade após a cunhagem: `VerifiedIdentity` é `Copy`/imutável e não expõe
   `&mut`.
4. `Declared` nunca satisfaz `verified()`, mesmo com todos os `sha256` presentes,
   se a estrutura não foi conferida.
5. `Conflicting` é terminal: nenhuma transição para `Verified` sem nova verificação.

**Testes negativos propostos:**

| # | Teste |
|---|---|
| ID1 | não existe construtor público que produza `Verified` (teste de compilação) |
| ID2 | `ManifestIdentity` montada à mão com campos `true` não existe mais como API (o enum não tem braço booleano público) |
| ID3 | documento trocado após a verificação ⇒ `document_sha256` diverge ⇒ recusa |
| ID4 | container trocado ⇒ `container_digest` diverge ⇒ recusa |
| ID5 | perfil diferente do usado na verificação ⇒ `profile_fingerprint` diverge ⇒ recusa |
| ID6 | `sha256` declarado ≠ calculado ⇒ `Conflicting`, nunca `Verified` |
| ID7 | estrutura diverge do perfil ⇒ `Conflicting` |
| ID8 | identidade não pode ser reutilizada para outro par (documento, container) |

**Escopo:** mudança de API em `orientation.rs` + `manifest_v3` (novo construtor no
verificador). **Não altera formato físico nem Manifest v3.** Requer aprovação
(A4/A10 adjacentes).

---

## 5. BLK-3 — G-1 e G-3

### 5.1 G-1 — o loader não materializa o par VQ

| Campo | Conteúdo |
|---|---|
| **Garantia que falta** | que os bytes que o kernel consome sejam os mesmos que o loader inspecionou |
| **Caminho afetado** | `loader.rs:818-820` — "Reported, never loaded, so no byte enters" (`plan.quantized.push(QuantizedSource{..})`); o kernel relê via `ModelReader` (`integration.rs:668-669`) **[F]** |
| **Exploração / inconsistência** | não há corrupção no caminho `open_path`: o snapshot possui os bytes de forma imutável. O risco aparece em `open_source` com fonte mutável: dois caminhos leem o mesmo arquivo em momentos diferentes **[F]** |
| **É pré-condição da bridge?** | **Não.** A ponte produz fatos de layout; não move bytes nem depende do loader |
| **A ponte pode excluir formalmente?** | **Sim, com declaração** — a ponte deve dizer que a fidelidade dos bytes não é sua garantia e que Fatos ≠ integridade |
| **Controles compensatórios** | (a) `SafeLoader` recusa materializar sem digest; (b) `ContainerSnapshot::Owned` congela os bytes; (c) documentar que `open_source` transfere a responsabilidade de imutabilidade ao chamador |
| **Teste que comprova o limite** | `the_lookup_outlives_a_rewritten_origin` (existente) + asserção de que o kernel lê do container, não do `LoadedModel` |

### 5.2 G-3 — o par VQ não tem digest próprio

| Campo | Conteúdo |
|---|---|
| **Garantia que falta** | que o par (codebook, índices) consumido seja o par declarado pelo documento |
| **Caminho afetado** | `integration.rs:668-695` lê o par e grava `codebook_sha256`/`indices_sha256` **calculados na abertura**; `confirm_digests` (`:710-731`) compara contra **esses** valores; `declared_source_sha256` é o digest **declarado** e — nas palavras do próprio código — *"recomputed by nobody in this path"* (`:482-483`) **[F]** |
| **Exploração / inconsistência** | `confirm_digests` é defesa **TOCTOU**: detecta alteração **após** a abertura. Uma substituição **antes** da abertura produz um binding autoconsistente e não é detectada. O atacante que reescreve codebook+índices e recompõe CRC32C passa por todas as camadas **[F]** |
| **É pré-condição da bridge?** | **Não** tecnicamente — a ponte não lê o par. **Sim** para qualquer afirmação de que "o par é o declarado" |
| **A ponte pode excluir formalmente?** | **Sim**, e é o que deve fazer: a ponte fecha a **autoridade** da orientação, não a **integridade** dos bytes. Excluir sem afirmações enganosas exige declarar o limite em três lugares: doc-comment da ponte, `FactsProvenance` e relatório de auditoria |
| **Controles compensatórios** | (a) `assurance` confirma **layout**, nunca bytes; (b) `declared_source_sha256` não pode ser promovido a garantia — hoje ninguém o recalcula; (c) consumidor que precise de integridade deve abrir por snapshot próprio e comparar antes/depois |
| **Teste que comprova o limite** | reescrever codebook+índices **antes** da abertura, recompor CRC32C e descritores, e demonstrar que **nada** recusa — o teste documenta o limite em vez de fingir cobertura |

### 5.3 Decisão

**[R] Não fechar G-1 nem G-3.** Ambos continuam **OPEN** (G-3 P1, G-1 P2). A
bridge **exclui formalmente** as duas garantias do seu escopo, com a declaração
explícita de que fatos arquiteturais não são atestado de integridade. Essa
exclusão é segura **se e somente se** as três afirmações abaixo forem mantidas
(texto proposto para o doc-comment):

> A ponte deriva layout, não bytes. Ela não afirma que o par VQ consumido é o par
> declarado (G-3) nem que o kernel leu os mesmos bytes que o loader inspecionou
> (G-1). Um consumidor que exija integridade de payload deve estabelecê-la
> separadamente, por digest externo ao artefato.

**Impacto em Q1–Q4:** nenhum. **Impacto em Manifest v3 / física v0.1:** nenhum.

---

## 6. A1–A11 — matriz de decisão corrigida

Duas colunas de status, deliberadamente separadas: **análise** (o que a evidência
permite concluir) e **decisão** (o que exige autorização do proprietário).

| # | Item | Evidência (atualizada) | Decisão recomendada | Dependências | Q1–Q4 | Manifest v3 | Rust/Python | Análise | Decisão |
|---|---|---|---|---|---|---|---|---|---|
| **A1** | Q1 = C | Obrigação escrita e não implementada; `Slot` sem campo; nenhum `.rs` lê `Entry::orientation` (§B3.4 §3) **[F]** | aprovar C | A2, A3 | **Q1** | nenhuma (C1) | `profile.rs` + `manifest_v3.py` ganham campo | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A2** | C1 vs C2 | 0/94 documentos declaram `orientation`; C2 não muda veredito existente **[F]** | C1 agora, C2 depois | A1, A3 | Q1 | C2: +1 código (71→72) | ambos | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A3** | C2 exige `schema_version` novo? | Formato não muda; só o catálogo **[F]** | não exigir | A2 | Q1 | `version` fica 3 | — | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A4** | V2 + identidade | **Corrigida**: 92/94 sem expectativa de papel ⇒ `Unknown` sob V1 e V2; só 2 entradas mudam, ambas fora do kernel (§2) **[F]** | aprovar V2 **com a justificativa corrigida** | A1, §4 | Q1, Q3 | nenhuma | nenhum | RESOLVED (corrigida) | **REQUIRES_HUMAN_APPROVAL** |
| **A5** | Tensor sem slot | `report` gera achado, não violação; documento pinado usa `reject` **[F]** | recusar (`UncoveredTensor`) | — | — | nenhuma | nenhum | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A6** | Transporte de `role_evidence` | `RoleEvidence::from_json` valida; ambos os lados descartam hoje **[F]** | A6b | A7 | Q3, Q4 | nenhuma | parser Rust+Python | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A7** | Q3 = A + F4 | Contrato diz "informativo"; `Entry` não preserva **[F]** | aprovar A+F4 | A6 | Q3 | nenhuma | `schema.rs` + `manifest_v3.py` | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A8** | Q2 = `OutputEmbedding` | Token v3 válido, ausente em `TensorRole`; **guarda agora é positiva** (§3) **[F]** | aprovar, **com B12g** | A1 | Q2 | nenhuma | `TensorRole` + `TENSOR_ROLES` | RESOLVED (com requisito B12g) | **REQUIRES_HUMAN_APPROVAL** |
| **A9** | Q4 = carregar `aliases` | Válido no schema; 0 fixtures exercitam **[F]** | aprovar sem criar expectativa | A6 | Q4 | nenhuma | nenhum | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A10** | `ProfileConfirmed` | `ArchitecturallyConfirmed` é a única aceita sem flag **[F]** | variante nova | A1 | Q1 | nenhuma | API interna | RESOLVED | **REQUIRES_HUMAN_APPROVAL** |
| **A11** | Ordem | F7 e G-9 fechados; ponte depende de Q2/Q3 **[F]** | aprovar a ordem | todas | — | nenhuma | — | DEFERRED (só verificável na implementação) | **REQUIRES_HUMAN_APPROVAL** |

**Resumo:** 10 itens com análise `RESOLVED`, 1 `DEFERRED`; **nenhum `BLOCKED`**;
**11/11 com decisão `REQUIRES_HUMAN_APPROVAL`**. Nenhuma aprovação é declarada
nesta fase.

---

## 7. Testes e resultados

### 7.1 Correção de BLK-5

| Arquivo | Teste | Resultado |
|---|---|---|
| `crates/hpsi-ops/tests/kernel_admission.rs` | `only_projection_roles_are_admitted` | pass |
| idem | `kernel_admits_exactly_the_projections` | pass |
| idem | `kernel_refuses_every_non_projection_role_except_unknown` | pass |
| idem | `output_embedding_is_not_representable_yet` | pass |
| idem | `role_tokens_round_trip_without_silent_renames` | pass |
| idem | `unknown_is_a_state_not_an_admission` | pass |

`cargo test -p hpsi-ops --test kernel_admission` ⇒ **6 passed, 0 failed** **[F]**.

### 7.2 Suítes afetadas (regressão dirigida)

| Suíte | Resultado |
|---|---|
| `orientation_contract` | 9 passed |
| `role_resolution` | 52 passed |
| `embedding_contract_e2e` | 11 passed |
| `identity_alias_contract` | 16 passed |

### 7.3 Suíte completa do workspace

| Métrica | Valor |
|---|---|
| **Resultado** | **581 passed / 0 failed / 1 ignored** |
| Baseline B3.4/B3.5 | 575 passed / 1 ignored |
| Delta | **+6** — exatamente os 6 testes novos, nenhum outro movimento **[F]** |
| `cargo fmt --all -- --check` | exit 0 **[F]** |

### 7.4 Paridade Rust/Python (BLK-5)

```
audit TENSOR_ROLES: ('linear_projection','conv1d_projection','embedding_table','other','unknown')
oracle TENSOR_ROLES: idêntico
output_embedding presente: False / False
ROLE_ORIENTATIONS idênticos: True
entry_layout_violation(tensor_role="output_embedding") -> ('role_token_unknown', "unknown tensor_role 'output_embedding'")
entry_layout_violation(tensor_role="other") -> None
entry_layout_violation(tensor_role="unknown") -> None
```

Leitura: ambos aceitam `other`/`unknown` na validação de forma e ambos recusam
`output_embedding`; a recusa de `other`/`unknown` no **kernel** é exclusiva do
Rust, porque o Python não tem caminho de kernel **[F]**.

### 7.5 Comandos exatos

| Comando | Resultado |
|---|---|
| `cargo fmt --all -- --check` | exit 0 |
| `cargo test -q -p hpsi-ops --test kernel_admission` | 6 passed |
| `cargo test -q -p hpsi-ops --test orientation_contract --test role_resolution --test embedding_contract_e2e --test identity_alias_contract` | 9 + 52 + 11 + 16 passed |
| `cargo test -q --workspace` | 581 passed / 1 ignored, exit 0 |
| Probes de A4 (JSON do documento + container pinado) | §2.2 |

---

## 8. Limitações e bloqueios restantes

| # | Item | Natureza | Ação concreta |
|---|---|---|---|
| L1 | **B12g não executável** — a variante `OutputEmbedding` não existe; a recusa é provada no parse, não no kernel | limitação de tipo, não de política | ao aprovar A8, adicionar o teste B12g que chama `resolve_vq_layout` com papel de saída e exige `Err` mesmo com `allow_unverified = true` |
| L2 | **API de identidade proposta, não implementada** | escopo | implementar somente após A1/A4/A10 aprovados |
| L3 | **G-1 e G-3 permanecem OPEN** | risco aceito e excluído | exclusão formal (§5.3) deve ser aceita por escrito; G-3 é P1 |
| L4 | **A1–A11 pendentes de aprovação humana** | processual | aprovação do proprietário antes de qualquer implementação |
| L5 | **Matriz quadrada transposta** continua indistinguível pela forma | risco residual | só manifesto externo ou comparação numérica (G-5) |
| L6 | **Bridge não exercitada ponta a ponta** — não existe | escopo | B1/B2/I5 só podem rodar depois da implementação |
| L7 | **`role_evidence` não falsificável** | risco residual | mantido descritivo (Q3=A) |

Nenhuma dessas limitações exige mudança no formato físico v0.1 ou no Manifest v3.

---

## 9. Veredito

### 9.1 Critérios

| # | Critério | Estado |
|---|---|---|
| 1 | A4 corrigida | **SIM** (§2) — premissa refutada e substituída por evidência reproduzível |
| 2 | BLK-5 corrigido e B12 passando | **SIM** no escopo executável — guarda positiva, 6 testes; B12g fica condicionado a A8 (L1) |
| 3 | Contrato de identidade suficientemente definido | **SIM** (§4) — quatro estados, invariantes, 8 testes negativos |
| 4 | G-1/G-3 com pré-condições ou exclusões seguras e explícitas | **SIM** (§5.3) — exclusão formal com texto de não-afirmação |
| 5 | A1–A11 individualmente classificados | **SIM** (§6) — 10 RESOLVED, 1 DEFERRED, 0 BLOCKED |
| 6 | Nenhuma decisão normativa implicitamente aprovada | **SIM** — 11/11 `REQUIRES_HUMAN_APPROVAL` |

### 9.2 Veredito

**`READY_FOR_IMPLEMENTATION_REVIEW`.**

Este veredito autoriza **apenas a revisão humana da implementação proposta**. Ele
**não** autoriza implementar, e não declara aprovada nenhuma das decisões A1–A11.

### 9.3 Condições que acompanham o veredito

1. **Aprovação de A1–A11** é pré-requisito para qualquer linha de código da ponte.
   O veredito aprova a *revisão*, não a implementação.
2. **A8 aprovado obriga B12g**: o teste que prova a recusa de `OutputEmbedding` no
   kernel deve existir no mesmo commit que adiciona a variante. A política positiva
   garante o comportamento; o teste garante que ele não regrida.
3. **A exclusão de G-1/G-3 precisa de aceite escrito.** Sem ele, qualquer
   afirmação de integridade sobre o par VQ volta a ser enganosa.

---

## 10. Encerramento

Nada da bridge foi implementado: não existe `VerifiedDocument`, nem
`ArchitectureFacts::from_verified_document`, nem `FactsProvenance`, nem variante
`OutputEmbedding`, nem teste de ponte. Nenhuma linha de Manifest v3, contrato
normativo, fixture ou formato físico v0.1 foi alterada. Nenhum download, nenhuma
dependência nova. Nenhum untracked removido ou reorganizado.

**Commits desta fase:**

| SHA | Tipo | Conteúdo |
|---|---|---|
| `8c27347cbbd598ce20e481347da54b323fecd77c` | código + teste | `orientation.rs` (guarda positiva de admissão, +14/−4) e `tests/kernel_admission.rs` (6 testes) |
| *(commit deste relatório)* | documental | `docs/audits/2026-11-24-hpsi-b35r-blocker-resolution.md` — SHA obtido em `git log -1`; não é citável dentro do próprio arquivo |

Artefato de evidência desta fase: `.tmp-phase4/phaseB35r/workspace-test.log`
(não rastreado, como nas fases anteriores).

Revisado antes de cada commit: `git status`, `git diff --cached --name-only`,
`git diff --cached --stat`, `git diff --cached --check`. Apenas caminhos explícitos
foram adicionados; nunca `git add -A`.

**Parado para revisão humana.** B3.6, `matvec` e runtime não foram iniciados.
