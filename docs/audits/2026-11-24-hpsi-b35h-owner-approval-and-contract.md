# HPSI v0.2 — B3.5H: aprovação formal do proprietário e congelamento do contrato

**Data:** 2026-11-24
**Fase:** B3.5H (gate de congelamento contratual; **nenhuma implementação**)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada e de saída:** `dd85569cf8820db279418b83b8fc145c7ed372ea`
**Baseline documental:** B3.4 (1202 linhas), B3.5 (738), B3.5R (520) — os três lidos integralmente
**Natureza:** documental. Nenhuma linha de `crates/`, `apps/`, `tools/`, `fuzz/`, `specs/`
ou `docs/format-v0.1.md` foi alterada.

**Veredito do gate: `CONTRACT_NOT_READY`** — §5. Um único bloqueio técnico, novo e
verificado nesta fase (**BLK-6**, §5.2), com três caminhos de resolução para o
proprietário. Todo o resto do pacote satisfaz os critérios de §5.1.

Marcas: **[F]** fato medido nesta fase; **[D]** decisão; **[R]** recomendação;
**[H]** inferência declarada.

---

## 0. Gates

### 0.1 Gate inicial (verificado, não presumido)

| # | Item do gate | Esperado | Encontrado | Estado |
|---|---|---|---|---|
| 1 | Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| 2 | HEAD | `dd85569` | `dd85569cf8820db279418b83b8fc145c7ed372ea` | **confere** |
| 3 | Índice vazio | `git diff --cached` vazio | 0 linhas | **confere** |
| 4 | `git diff HEAD` vazio | vazio | 0 linhas | **confere** |
| 5 | Rastreados modificados | 0 | 0 | **confere** |
| 6 | Untracked | 71 caminhos | **71** (`git ls-files -o --exclude-standard --directory`) | **confere** |
| 7 | Commit `8c27347` presente | sim | `8c27347cbbd598ce20e481347da54b323fecd77c` — `fix(kernel): admitir apenas papeis de projecao no matvec` | **confere** |
| 8 | Commit `dd85569` presente | sim | `dd85569cf882…` — `docs(b3.5r): resolver bloqueios BLK-1 a BLK-5 do readiness` | **confere** |
| 9 | B3.4, B3.5, B3.5R lidos integralmente | sim | 3 relatórios, 2460 linhas | **confere** |
| 10 | Nenhum trabalho de bridge / B3.6 / runtime iniciado | sim | §0.2 | **confere** |

**Nota de métrica (registrada, não bloqueante).** A contagem de untracked só
confere com a regra de colapso de diretório: `git status --porcelain` mostra **69**
entradas, `git ls-files -o --exclude-standard --directory` mostra **71**, que é o
número do gate. A diferença são `.pytest_cache/` e `.venv-capture/`, que
`git status` omite por já conterem arquivos rastreados internamente. Uso a segunda
métrica, a mesma de B3.5/B3.5R, e registro a primeira para rastreabilidade.
Dos 71, um é a evidência desta fase (`.tmp-phase4/phaseB35h/`); o baseline herdado
registrado por B3.5R é **70**, e nenhum caminho pré-existente foi removido,
renomeado ou esvaziado.

### 0.2 Verificação de que nada foi implementado

| Verificação | Comando/medida | Resultado |
|---|---|---|
| `VerifiedDocument` | `grep -rn` em `crates/`, `apps/` | **0 ocorrências** [F] |
| `ArchitectureFacts::from_verified_document` | idem | **0 ocorrências** [F] |
| `FactsProvenance` | idem | **0 ocorrências** [F] |
| `OrientationAssurance::ProfileConfirmed` | idem | **0 ocorrências** [F] |
| `TensorRole::OutputEmbedding` | `grep -rn` em `crates/`, `apps/`, `tools/` | **0 ocorrências** [F] |
| Escopo de `8c27347` | `git show --stat` | `orientation.rs` (+18/−4) e `tests/kernel_admission.rs` (novo, 99 linhas) — **só a guarda de admissão** [F] |
| Escopo de `dd85569` | `git show --stat` | 1 arquivo, 520 inserções, **só documentação** [F] |
| Commits após `dd85569` | `git log --oneline -1` | `dd85569` é HEAD; nenhum B3.6, `matvec` ou runtime [F] |

O commit `8c27347` é a correção do **BLK-5** de B3.5R (guarda positiva de
admissão), não a ponte: ele não cria construtor de fatos, não lê `Entry` e não
menciona o verificador v3. **A ponte, `A8` e `B3.6` continuam não implementados.**

### 0.3 Estado final

| Item | Valor |
|---|---|
| Commits nesta fase | **1, exclusivamente documental** (este relatório) |
| Código alterado | **nenhum** |
| Contratos alterados | **nenhum** |
| Untracked | **71 preservados**; um deles (`.tmp-phase4/phaseB35h/`) é a evidência desta fase; o baseline herdado de B3.5R é **70** |
| Formato físico v0.1 | intocado |

---

## 1. Verificações executadas nesta fase

| Comando | Resultado |
|---|---|
| `cargo test -q -p hpsi-ops --test kernel_admission` | **6 passed**, 0 failed [F] |
| `cargo test -q -p hpsi-ops --test role_resolution` | **9 passed**, 0 failed [F] |
| `cargo test -q -p hpsi-ops --test orientation_contract` | **52 passed**, 0 failed [F] |
| `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` [F] |
| Probe de política (`phaseB35h/probe`, binário Rust contra os artefatos pinados) | §3.1 [F] |
| Leitura do documento pinado | 94 entradas; **92 sem `tensor_role`**, **2 com** (`output_embedding`, `embedding_table`); 0 com `orientation`, `aliases`, `role_evidence` [F] |
| Leitura da proveniência do container pinado | 94/94 `tensor_role = "unknown"`; 26 `quantize_vq` com `weight_orientation = linear_out_in`; 68 `preserve_raw` [F] |

**Correção de registro (não bloqueante).** B3.5R §7.2 rotula `role_resolution` com
52 testes e `orientation_contract` com 9. A medição desta fase dá o inverso:
`role_resolution` = **9**, `orientation_contract` = **52**. Nenhuma conclusão de
B3.5/B3.5R depende do rótulo; registro para que a matriz requisito→teste (§4.17)
aponte para o arquivo certo.

---

## 2. Matriz formal A1–A11

Regras aplicadas, como a missão exige:

- estados permitidos: `APPROVED`, `REJECTED`, `DEFERRED`, `REQUIRES_HUMAN_APPROVAL`;
- **`APPROVED` não é preenchido por inferência**: não houve aprovação expressa do
  proprietário nesta fase, logo **11/11 permanecem `REQUIRES_HUMAN_APPROVAL`**;
- cada decisão recebe tabela própria; nenhuma aprovação combina duas decisões.

### A1 — Q1 = C: o perfil declara orientação e a ponte a exige

| Campo | Conteúdo |
|---|---|
| **Problema original** | `orientation` é informativo, normativo, ou normativo só quando o perfil o exige? |
| **Evidência e localização** | P0-4L §4.1 lista "`orientation` conforme o perfil" nas obrigações da classe `matrix`; §5.3 atribui o valor ao perfil. `profile::Slot` **não tem** campo de orientação (`profile.rs:30-44`) [F]. `compare_slot` compara `tensor_role` (`mod.rs:577`) e **não** compara `orientation` [F]. `grep` por `Entry::orientation` fora do parser: **0 consumidores** (`Entry.orientation` existe em `schema.rs:186`) [F]. Mutação `conv1d_in_out` sobre matriz `linear_out_in` verificava com exit 0 (B3.4 §3.6) [F]. |
| **Recomendação técnica** | **C**: o literal do perfil é a obrigação; o campo do documento é eco conferido. |
| **Alternativas consideradas** | (A) informativo — nenhum portão, mutação aceita; (B) normativo exigindo o campo em toda matriz — recusaria 94/94 do documento pinado e 33/33 dos fixtures; (C) normativo por declaração do perfil. |
| **Consequência de cada uma** | A: 0 mudanças, falso negativo máximo. B: migração de fixtures + produtor novo + quebra de manifests emitidos. C: 0 veredito alterado, obrigação passa a existir. |
| **Impacto Manifest v3** | C1: nenhum. C2: +1 código (71→72), `version` fica 3 (A3). |
| **Impacto Rust/Python** | `Slot`/`profile_slot` ganham `orientation`; paridade obrigatória (PR2). |
| **Impacto na bridge / `ArchitectureFacts`** | `expectation.orientation` passa a vir de `Slot::orientation`, nunca de `Entry::orientation`. |
| **Testes obrigatórios** | PR1, PR2, PR3, PR4, B4; C2: D4, D5 |
| **Dependências** | A2, A3 |
| **Riscos residuais** | matriz quadrada transposta continua indistinguível pela forma (R-01) |
| **Decisão requerida** | aprovar C (e, separadamente, A2) |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A2 — C1 (só ponte) versus C2 (verificador compara o eco)

| Campo | Conteúdo |
|---|---|
| **Problema original** | Aplicar a orientação só na ponte ou também no plano `profile` do verificador? |
| **Evidência** | Nenhum dos 74 casos dourados declara `orientation`; 0/94 no documento pinado [F]. C2 não altera veredito de documento existente; só acrescenta 1 caso (o catálogo exige cobertura de todo código) [F]. C1 mantém `manifest-verify` aceitando a mutação de B3.4 §3.6 [F]. |
| **Recomendação** | **C1 agora, C2 em seguida**, como duas aprovações separáveis. |
| **Alternativas** | (i) só C1; (ii) só C2; (iii) C1→C2. |
| **Consequência** | (i) fecha a autoridade dos fatos, deixa o verificador aceitando eco falso; (ii) fecha o verificador, deixa a ponte sem fonte normativa; (iii) fecha os dois em ordem de risco. |
| **Impacto v3** | C2: catálogo 71→72, +1 caso dourado. |
| **Impacto Rust/Python** | C2 exige o mesmo código nos dois lados. |
| **Impacto bridge** | C1 é pré-requisito; C2 é independente da ponte. |
| **Testes** | D1, D2, D3, D4, D5; suíte dourada inalterada nos 74 |
| **Dependências** | A1, A3 |
| **Riscos** | C1 sozinho deixa o buraco para quem só roda `manifest-verify` |
| **Decisão requerida** | aprovar C1; aprovar ou adiar C2 |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A3 — C2 exige novo `schema_version`?

| Campo | Conteúdo |
|---|---|
| **Problema original** | Uma recusa nova obriga a bumpar `version`? |
| **Evidência** | `orientation` já é campo v3, com token fechado de dois valores e opcional; a obrigação "conforme o perfil" já está escrita [F]. O formato (campos, tipos, obrigatoriedade) **não muda**; muda o catálogo [F]. Nenhum emissor conhecido escreve o campo [F]. |
| **Recomendação** | **Não** exigir versão nova; registrar C2 como *tightening* de v3. |
| **Alternativas** | (i) manter 3; (ii) promover a v4. |
| **Consequência** | (i) custo baixo, aceita-se que o catálogo é parte do contrato de diagnóstico; (ii) todo emissor precisa declarar 4 para ganhar nada. |
| **Impacto v3 / Rust / Python / bridge** | `version` fica 3; catálogo 71→72; nada na ponte. |
| **Testes** | D1 (catálogo sem código não testado), D2 |
| **Dependências** | A2 |
| **Riscos** | se a política do projeto for "toda recusa nova exige versão nova", A2 muda de custo |
| **Decisão requerida** | confirmar que C2 não exige `schema_version` novo |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A4 — `role_policy = V2` + identidade verificada (premissa corrigida)

| Campo | Conteúdo |
|---|---|
| **Problema original** | A ponte deve usar política V2 e exigir identidade estabelecida? |
| **Evidência (corrigida em B3.5 §3.4, reproduzida aqui)** | `resolve_role` escolhe a política por `facts.role_policy`, default **V1** (`orientation.rs:377`) [F]; V2 só é atribuída em `manifest_v2.rs:1144` [F]. O *early return* por expectativa sem papel (`orientation.rs:395-404`) ocorre **antes** do desvio por política, portanto V1 e V2 são idênticas nesse caso [F]. O perfil declara papel em **2** slots (`profile.rs:212-233`); os demais usam `tensor_role: Vec::new()` (`profile.rs:282-288`) [F]. O documento pinado tem **92 sem papel** e **2 com papel**; a proveniência do container diz `unknown` em **94/94** [F]. Probe desta fase, sobre os artefatos pinados: **V1 ⇒ `invalid=2`, `role_conflicts=2`** (apenas `embed_in.weight` e `embed_out.weight`) e **24 matrizes com `RoleState::Unknown` e `assurance=ArchitecturallyConfirmed`**; **V2+identidade ⇒ `invalid=0`, `role_conflicts=0`**, 2 papéis supridos pelo manifesto [F]. |
| **Conclusão** | V2 + identidade é a semântica pretendida e evita conflito espúrio em tabelas, mas **não é o desbloqueio do artefato**: 92 das 94 entradas nunca estiveram bloqueadas, e as 2 afetadas ficam fora do caminho do kernel por desenho. |
| **Recomendação** | **Aprovar V2 + identidade com a justificativa corrigida.** |
| **Alternativas** | (i) V1 na ponte; (ii) V2 sem exigir identidade; (iii) V2 + identidade. |
| **Consequência** | (i) 2 conflitos espúrios e papel suprido indisponível; (ii) papel suprido a partir de `unknown` sem prova de identidade — inaceitável; (iii) conflito zero e substituição condicionada a identidade. |
| **Impacto v3** | nenhum (`role_policy` é estado interno de `ArchitectureFacts`). |
| **Impacto Rust/Python** | nenhum (política não existe no lado Python). |
| **Impacto bridge** | `facts.role_policy = V2` e `facts.identity` derivada da verificação. |
| **Testes** | I7 (V1 vs V2 no artefato pinado: 2 conflitos vs 0), `role_resolution.rs` (9 testes, verdes), B13 |
| **Dependências** | A1; §3.3 (identidade como tipo) |
| **Riscos** | V2 marca `manifest_roles` como `ManifestDeclared`, confiança **menor** que `Agreement` — não pode ser lida como confirmação |
| **Decisão requerida** | reaprovar A4 com a base corrigida |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A5 — Tensor sem slot quando `unknown_tensors = report`

| Campo | Conteúdo |
|---|---|
| **Problema original** | A ponte aceita ou recusa tensor que o perfil não descreve? |
| **Evidência** | `UnknownTensorPolicy::Report` gera **achado**, não violação (`orientation.rs:824-830`) [F]. O documento pinado usa `reject` [F]. Sem slot não existe obrigação de layout. |
| **Recomendação** | **Recusar** com `UncoveredTensor`. |
| **Alternativas** | (i) recusar; (ii) aceitar com `roles: []` e `orientation: None`. |
| **Consequência** | (i) nenhum fato inventado; (ii) um tensor sem obrigação entraria na ponte como se houvesse uma, e o consumidor não distinguiria. |
| **Impacto v3 / Rust / Python** | nenhum |
| **Impacto bridge** | `BridgeError::UncoveredTensor` |
| **Testes** | B10 |
| **Dependências** | nenhuma |
| **Riscos** | artefatos legítimos com tensores extras passam a ser recusados — é o comportamento desejado |
| **Decisão requerida** | aprovar a recusa |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A6 — Transporte de `role_evidence` (A6a vs A6b)

| Campo | Conteúdo |
|---|---|
| **Problema original** | A6a (expectativa vazia; dado só em `Entry`) ou A6b (converter com `RoleEvidence::from_json` e recusar linha incoerente)? |
| **Evidência** | `ArchitectureExpectation.role_evidence` é `Vec<RoleEvidence>` e `RoleEvidence::from_json` valida papel↔layout, `index_axis` só para tabela e alias único (`orientation.rs:570-689`) [F]. Hoje Rust **e** Python descartam o campo (`schema.rs:1154-1170`; `tools/manifest_v3.py:983-991`) [F]. O documento pinado tem 0 linhas [F]. |
| **Recomendação** | **A6b**: a validação é de consumidor, nunca de dialecto; a ponte fica mais estrita que o verificador, nunca mais frouxa. |
| **Alternativas** | A6a perde a única informação não redundante (qual alias carrega qual papel). |
| **Consequência** | A6b pode recusar na ponte um documento que `manifest-verify` aceita — documentado e aceitável; A6a não recusa nada e não entrega a associação. |
| **Impacto v3** | nenhum |
| **Impacto Rust/Python** | o parser Python precisa preservar o campo com a mesma forma (R2) |
| **Impacto bridge** | `BridgeError::IncoherentRoleEvidence` |
| **Testes** | P5, B11, R2 |
| **Dependências** | A7 |
| **Riscos** | como `module`/`module_class` não são falsificáveis, a validação prova coerência, não verdade (R-05) |
| **Decisão requerida** | aprovar A6b |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A7 — Q3 = A + F4 (preservar sem validar)

| Campo | Conteúdo |
|---|---|
| **Problema original** | `role_evidence` permanece informativo e é preservado em `Entry` como JSON bruto? |
| **Evidência** | P0-4L §5.1 chama o campo de **informativo** [F]. `Entry` não o possui (`schema.rs:178-194`) [F]. Evidência absurda e contraditória passam com exit 0 (B3.4 §4.5) [F]. `Document` também não preserva `model.id/revision/license` nem `provenance` [F]. |
| **Recomendação** | **Aprovar A + F4** (`Vec<serde_json::Value>` bruto). |
| **Alternativas** | (i) A+F4; (ii) Q3=B (validar no v3) — estreita o aceito sem comprar evidência e contraria a aditividade prometida em `orientation-policy.md` §8; (iii) Q3=C (níveis de confiança) — exigiria campo novo ou v4. |
| **Consequência** | (i) nada muda de veredito, dado deixa de ser perdido; (ii) e (iii) custo de dialecto sem consumidor. |
| **Impacto v3** | nenhum |
| **Impacto Rust/Python** | `Entry.role_evidence` + chave no dict Python; `Document` ganha `model`/`provenance` |
| **Impacto bridge** | única fonte para A6b |
| **Testes** | P5, P6, R2 |
| **Dependências** | A6 |
| **Riscos** | aumentar `Entry` é mudança de struct pública (`schema.rs`), aditiva |
| **Decisão requerida** | aprovar A + F4 |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A8 — Q2 = variante `TensorRole::OutputEmbedding`

| Campo | Conteúdo |
|---|---|
| **Problema original** | Mapear `output_embedding` como variante nova, como `Other`, ou descartar? |
| **Evidência** | Token válido no v3 (`schema.rs:1001`) e usado em `embed_out.weight` no documento pinado [F]. `TensorRole` tem **5** variantes e não tem `output_embedding` (`orientation.rs:106-118`); `parse` recusa o token [F]. `effective_orientation` não trata `output_embedding` (`orientation.rs:512-526`) [F]. Opção `Other` é **irrepresentável**: `validate_entry_layout` proíbe `index_axis` para papel não indexado [F]. A guarda de admissão do kernel foi convertida em **política positiva** em `8c27347` (`orientation.rs:2597`: `!has_projection && !role.is_projection() && *role != Unknown`) [F]. |
| **Recomendação** | **Aprovar a variante, com B12g como dependência inseparável** (§3.2). |
| **Alternativas** | (a) variante; (b) `Other` — irrepresentável; (c) descartar — o documento pinado não atravessa a ponte. |
| **Consequência** | (a) preserva a distinção "cabeça materializada" e permite bloquear; (b) e (c) perdem a evidência. |
| **Impacto v3** | nenhum (token já existe) |
| **Impacto Rust/Python** | `TensorRole` + `TENSOR_ROLES` (`audit_hpsi_container.py:78`) + `ROLE_ORIENTATIONS` (`:94`) + casos compartilhados |
| **Impacto bridge** | sem a variante, o slot `output_head` não tem mapeamento e B13 falha |
| **Testes** | B12g (obrigatório), B12, B13, R3, R4, R5 |
| **Dependências** | A1 (mapa de papéis); B12g |
| **Riscos** | variante nova em enum público quebra `match` exaustivo externo (aditivo na prática: nenhum produtor de container a escreve) |
| **Decisão requerida** | aprovar A8 **combinada com B12g** — não são aprovações independentes |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A9 — Q4 = carregar `aliases` sem criar expectativas

| Campo | Conteúdo |
|---|---|
| **Problema original** | `aliases` viram expectativas arquiteturais? |
| **Evidência** | O schema valida 0..=64, nome válido e ausência de colisão (`schema.rs:792-848`) [F]. O plano `profile` cobre um slot se o nome **ou** um alias casa [F]. Nenhum fixture v3 tem `aliases` não vazio; 0 no documento pinado [F]. `ArchitectureExpectation.aliases` existe (`orientation.rs:541`) [F]. |
| **Recomendação** | **Carregar como dado**; nunca como chave de identidade nem como expectativa separada. |
| **Alternativas** | (i) carregar; (ii) ignorar; (iii) criar expectativa por alias — partiria a identidade do parâmetro em dois. |
| **Consequência** | (i) aditivo, zero veredito; (ii) caso atado perde a associação; (iii) viola `orientation-policy.md` §8. |
| **Impacto v3** | nenhum |
| **Impacto Rust/Python** | nenhum (já parseado dos dois lados) |
| **Impacto bridge** | `expectation(name)` continua por nome exato; alias consultado devolve `None` (ausência de evidência, não contradição) |
| **Testes** | P7, P8, R5, B1 |
| **Dependências** | A6 |
| **Riscos** | primeiro caminho positivo de alias nunca foi exercitado — cobertura precisa ser criada |
| **Decisão requerida** | aprovar sem criar expectativas |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A10 — `OrientationAssurance::ProfileConfirmed`

| Campo | Conteúdo |
|---|---|
| **Problema original** | Reutilizar `ArchitecturallyConfirmed` ou criar variante para "confirmado pelo perfil"? |
| **Evidência** | `ArchitecturallyConfirmed` é a única assurance aceita por `resolve_vq_layout` sem `allow_unverified` (`orientation.rs:2610`) [F]. Um fato derivado do **perfil registrado** (código) e um derivado de **manifesto externo ao artefato** não são a mesma afirmação [H]. |
| **Recomendação** | **Variante nova**, acompanhada de `FactsProvenance`. |
| **Alternativas** | (i) reutilizar com doc-comment; (ii) variante nova. |
| **Consequência** | (i) o rótulo sobrestata a garantia e nada no código impede a leitura errada; (ii) obriga o consumidor a distinguir as duas origens. |
| **Impacto v3 / Rust / Python** | nenhum / API interna / nenhum |
| **Impacto bridge** | `provenance = RegisteredProfile` e assurance correspondente |
| **Testes** | B2, B3, S3 |
| **Dependências** | A1; §3.3 |
| **Riscos** | duas assurances "confirmadas" coexistem; a distinção precisa estar no doc-comment e no relatório |
| **Decisão requerida** | aprovar a variante |
| **Status** | **REQUIRES_HUMAN_APPROVAL** |

### A11 — Ordem de implementação

| Campo | Conteúdo |
|---|---|
| **Problema original** | F7 → G-9 → (Q1-C1/Q2/Q3-A/Q4) → ponte → C2 → G-3/G-1 |
| **Evidência** | F7 fechado (`9098e5f`); G-9 fechado (`cb3cc87`) [F]. A ponte depende de Q2 (vocabulário), Q3/F4 (preservação) e A4/§3.3 (identidade) [F]. C2 depende de existir consumidor para a obrigação ter efeito prático. |
| **Recomendação** | **Aprovar a ordem**, com um ajuste obrigatório: a **decisão D-12** (§5.2) entra **antes** do passo da ponte. |
| **Alternativas** | implementar a ponte antes do vocabulário (retrabalho garantido) |
| **Consequência** | ordem atual evita retrabalho, exceto se a ponte for ligada à integração sem resolver D-12 |
| **Impacto v3 / Rust / Python / bridge** | nenhum / ordem / ordem / ordem |
| **Testes** | nenhum direto; verificável só durante a implementação |
| **Dependências** | todas as anteriores + D-12 |
| **Riscos** | ordem sem D-12 reproduz o defeito que B3.1 §10.3 evitou |
| **Decisão requerida** | aprovar a ordem com D-12 inserida antes da ponte |
| **Status** | **REQUIRES_HUMAN_APPROVAL** (o estado de análise é `DEFERRED`: só é verificável na implementação) |

### 2.1 Síntese da matriz

| Estado de decisão | Itens | Contagem |
|---|---|---|
| `APPROVED` | — | **0** |
| `REJECTED` | — | **0** |
| `DEFERRED` | — (A11 é `DEFERRED` **em análise**, mas a decisão de aprovar a ordem é requerida) | **0** |
| `REQUIRES_HUMAN_APPROVAL` | A1, A2, A3, A4, A5, A6, A7, A8, A9, A10, A11 | **11** |

**Nenhuma aprovação humana foi presumida.** A coluna "status de análise" de
B3.5/B3.5R (10 `RESOLVED`, 1 `DEFERRED`, 0 `BLOCKED`) descreve a **evidência**, não
a autorização; esta fase mantém as duas colunas separadas.

---

## 3. Condições obrigatórias de segurança

### 3.1 A4 e política V2 — conclusão corrigida (registro normativo)

Fica registrado, como fato medido nesta fase e em B3.5 §3.4:

| Fato | Valor | Fonte |
|---|---|---|
| Entradas no documento v3 pinado | **94** | `tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json` [F] |
| Entradas com papel declarado | **2** — `embed_out.weight` = `output_embedding`; `gpt_neox.embed_in.weight` = `embedding_table` | idem [F] |
| Entradas **sem** papel | **92** | idem [F] |
| Proveniências do container com `unknown` | **94/94** | `.tmp-phase4/phaseV3R/pythia94.hpsi` [F] |
| Slots do perfil com papel | **2** (`profile.rs:212-233`); demais `Vec::new()` (`profile.rs:282-288`) | [F] |
| `resolve_role` com expectativa sem papel | `RoleState::Unknown`, **sem conflito**, idêntico em V1 e V2 (early return `orientation.rs:395-404`) | [F] |
| Conflitos sob V1 no artefato pinado | **2** (`invalid=2`, `role_conflicts=2`), ambos `embed_in`/`embed_out` | probe `phaseB35h/probe` [F] |
| Conflitos sob V2 + identidade | **0** (`invalid=0`), 2 papéis supridos pelo manifesto | idem [F] |

**Enunciado normativo (candidato):**

> **N-1.** A política de resolução de papéis aplicada a fatos derivados de perfil
> registrado é V2. Sob V2, `unknown` (ou ausência) na proveniência do container é
> **ausência de claim**, não papel, e o perfil pode suprir o papel **somente**
> quando a identidade do tensor foi estabelecida pela verificação. Nenhum papel é
> inferido de nome, de forma ou de proximidade.
>
> **N-2.** A ausência de papel na expectativa **não** é contradição: é ausência de
> obrigação, e produz `RoleState::Unknown` sob qualquer política.
>
> **N-3.** V2 **não** é condição de viabilidade do artefato GPT-NeoX pinado. É a
> semântica correta e evita dois conflitos espúrios em tabelas.

### 3.2 A8 e B12g — dependência inseparável

**[D] A aprovação de A8 inclui B12g.** Não é possível aprovar uma sem a outra, e a
política positiva **não** substitui o teste executável.

#### 3.2.1 Estado do código que sustenta a condição

| Componente | Estado verificado | Evidência |
|---|---|---|
| Guarda de admissão do kernel | **política positiva**: `!has_projection && !role.is_projection() && *role != Unknown` | `orientation.rs:2597-2604` [F] |
| Ordem da guarda | papel (2597) **antes** de `logical_shape` (2605), assurance (2610) e leitura do codebook (2623) | [F] |
| `TensorRole` | 5 variantes; `output_embedding` **não** representável; `parse("output_embedding")` ⇒ `Err` | `orientation.rs:106-128` [F] |
| Python | `TENSOR_ROLES` idêntico (5 tokens), `ROLE_ORIENTATIONS` idêntico, `output_embedding` recusado como `role_token_unknown` | `audit_hpsi_container.py:78-99`; `architecture_oracle.py:41-59` [F] |
| Teste dedicado de admissão | `tests/kernel_admission.rs`, **6 testes verdes** | `cargo test -p hpsi-ops --test kernel_admission` [F] |

#### 3.2.2 Os sete pontos que B12g deve demonstrar

B12g é um **único teste** (ou grupo no mesmo commit que adiciona a variante) que
prova, com a variante `OutputEmbedding` já existente:

| # | Exigência | Como B12g a demonstra | Estado hoje |
|---|---|---|---|
| 1 | papel reconhecido pelo parser Rust | `TensorRole::parse("output_embedding")` ⇒ `Ok(OutputEmbedding)` e `as_str` reverso | **não executável** (variante ausente) — hoje o teste prova `Err`, em `output_embedding_is_not_representable_yet` [F] |
| 2 | papel reconhecido pelo parser Python | `TENSOR_ROLES` contém o token; `entry_layout_violation` não devolve `role_token_unknown` | **não executável** [F] |
| 3 | vocabulários coerentes | igualdade de conjuntos Rust×Python (R3), sem sinônimo silencioso | **não executável** [F] |
| 4 | tabela de saída rejeitada explicitamente por `resolve_vq_layout` | `Err` cuja mensagem nomeia `output_embedding` | **não executável**; a política positiva garante por construção [F] |
| 5 | rejeição antes de ler/materializar o codebook | asserção de que o erro ocorre sem leitura de payload (contador de leitura = 0), como já vale para `embedding_table` | **parcialmente garantido** pela ordem 2597 < 2623 [F] |
| 6 | nenhum caminho alternativo leva o tensor ao `matvec` | `resolve_vq_layout` é o único construtor de `HpsiVqLayout` a partir de proveniência; e `validate_entry_layout` proíbe `index_axis` para papel não indexado | **verificado por inspeção** [F] |
| 7 | o teste falha se a guarda positiva for removida | mutação de verificação: remover `!role.is_projection()` faz B12g falhar | **requisito de desenho do teste** |

#### 3.2.3 Enunciado normativo (candidato)

> **N-4.** `output_embedding` é papel de tabela materializada: exige `index_axis`,
> implica a orientação do eixo indexado e **não** é papel de projeção.
>
> **N-5.** A admissão ao kernel VQ é uma **política positiva**: somente papéis de
> projeção são admitidos. `Unknown` é isento da recusa por papel e permanece sujeito
> ao portão de assurance, que é o mecanismo explícito de aceitação. Qualquer papel
> futuro não-projeção é recusado por construção, independentemente de
> `allow_unverified`.
>
> **N-6.** A política positiva **não** dispensa B12g. Aprovar A8 sem B12g deixa a
> propriedade sem prova executável e é considerado incompleto.

### 3.3 Identidade — proposta consolidada (BLK-4)

#### 3.3.1 Defeito atual

| Problema | Evidência |
|---|---|
| Qualquer chamador constrói identidade "verificada": os campos são `pub` | `ManifestIdentity { pub structural_fingerprint, pub payload_sha256 }` (`orientation.rs:330-337`) [F] |
| Não existe construtor ligado a uma verificação | único sítio que a torna verdadeira: `manifest_v2.rs:1145-1150` [F] |
| "Declarada" e "ausente" são indistinguíveis (ambas `false`) | [F] |
| Nenhum vínculo a documento, container ou perfil ⇒ replay livre | [F] |
| **Identidade de tensor quantizado é `Declared`, não recalculada** | `ContainerSource::identity`: `quantize_vq` devolve `Identity::Declared { source_sha256 }` (`container.rs:337-347`) [F]; 26 dos 120 tensores do artefato pinado são `quantize_vq` [F] |

O último item é decisivo para a redação de G-1/G-3 (§3.4): para as **26** tabelas e
matrizes quantizadas — incluindo `embed_in.weight`, o alvo do caminho de lookup —
o sinal `payload_sha256` compara **duas declarações** (documento × proveniência),
não bytes recalculados. Para os 68 `preserve_raw`, o digest é **recomputado** [F].

#### 3.3.2 Proposta de estados (contrato, não implementação)

| Estado | Significado | Como se chega |
|---|---|---|
| `Absent` | nenhum sinal de identidade avaliado | construção padrão |
| `Declared` | o documento afirma identidade por nome/forma/digest; nada foi conferido | verificação parcial |
| `Verified` | estrutura conferida contra o perfil **e** todo payload com `sha256` conferido — recalculado quando possível, declarado-e-confrontado quando quantizado | verificação completa |
| `Conflicting` | dois sinais de identidade discordam | verificação |

#### 3.3.3 Invariantes de `VerifiedIdentity`

| # | Invariante |
|---|---|
| I-1 | Tipo **opaco**: campos privados, sem construtor público; cunhagem exclusiva do verificador autorizado (`pub(crate)`). |
| I-2 | Vínculo a `document_sha256` (os bytes exatos do documento verificado). |
| I-3 | Vínculo a `container_digest` quando houver container (o snapshot cujo digest foi calculado). |
| I-4 | Vínculo a `profile_fingerprint` (o perfil efetivamente usado). |
| I-5 | Não reutilizável após substituição de documento, container ou perfil: a ponte **confere** os três vínculos antes de produzir fatos. |
| I-6 | Imutável após cunhagem (`Copy`/sem `&mut`); `Declared` nunca satisfaz `is_verified()`; `Conflicting` é terminal. |
| I-7 | `Verified` **não** pode ser produzida para um tensor cujo digest seja apenas declarado **sem** ter sido confrontado com o do documento (senão `payload_sha256` seria uma afirmação vazia). |

#### 3.3.4 Testes negativos exigidos

| # | Teste |
|---|---|
| ID1 | não existe construtor público que produza `Verified` (teste de compilação / `compile_fail`) |
| ID2 | montar identidade à mão com campos `true` não é possível pela API |
| ID3 | documento trocado após a verificação ⇒ `document_sha256` diverge ⇒ recusa |
| ID4 | container trocado ⇒ `container_digest` diverge ⇒ recusa |
| ID5 | perfil diferente do usado ⇒ `profile_fingerprint` diverge ⇒ recusa |
| ID6 | `sha256` declarado ≠ calculado (raw) ⇒ `Conflicting`, nunca `Verified` |
| ID7 | estrutura diverge do perfil ⇒ `Conflicting` |
| ID8 | identidade não é reutilizável para outro par (documento, container) |
| ID9 | tensor `quantize_vq` cujo `source_sha256` do container ≠ o do documento ⇒ `Conflicting` |

### 3.4 G-1 e G-3 — texto normativo candidato

**Nenhum dos dois é declarado resolvido.** Ambos seguem `OPEN` (G-3 P1, G-1 P2). O
que se propõe é a **delimitação** do que a bridge garante.

> **N-7 (escopo negativo da bridge).** A bridge deriva **layout**, não bytes, e não
> autentica o checkpoint. Ela **não** afirma:
>
> 1. que os pesos correspondam a um modelo publicado, a um repositório ou a uma
>    revisão (`model.id`, `model.revision`, `model.license` são declarativos e o
>    `Document` nem os preserva hoje; `model.files[]` não é comparado — G-8);
> 2. que `declared_source_sha256` seja prova independente de origem: em tensor
>    `quantize_vq` ele é **declaração do produtor** (`Identity::Declared`), e a
>    conferência do plano `source` apenas confronta duas declarações
>    (documento × proveniência);
> 3. que a confirmação de digest estabeleça autenticidade. Ela protege contra
>    determinadas alterações — payload bruto recalculado contra o digest declarado,
>    CRC32C dos blocos, descritores físicos — e **não** contra um produtor que
>    recalcule todos os artefatos coerentes;
> 4. que o par VQ (codebook, índices) consumido seja o par declarado (G-3), nem que
>    o kernel tenha lido os mesmos bytes que o loader inspecionou (G-1);
> 5. fidelidade arquitetural além das propriedades efetivamente verificadas: a
>    orientação é confirmada para o **slot** do perfil, e uma matriz quadrada
>    transposta na importação continua indistinguível pela forma;
> 6. fidelidade funcional, equivalência numérica ou equivalência de inferência
>    (G-5 continua `BLOCKED`: o `model.safetensors` do Pythia não existe localmente
>    e baixá-lo é proibido).
>
> **N-8.** G-1 e G-3 permanecem `OPEN` **fora** do escopo explicitamente aprovado.
> A exclusão só é considerada aprovada mediante aceite humano **por escrito**;
> sem ele, qualquer afirmação de integridade sobre o par VQ volta a ser enganosa.

---

## 4. Contrato proposto para a implementação futura

Cada requisito tem **identificador estável**, **condição verificável** e **teste
associado**. Classificação: `N` normativo · `I` implementação · `T` teste
obrigatório · `L` limitação conhecida · `P` decisão pendente.

### 4.1 Cunhagem de `VerifiedDocument` (§4.1 do pedido)

| ID | Classe | Requisito | Condição verificável | Teste |
|---|---|---|---|---|
| REQ-VD-01 | N | `VerifiedDocument` só existe se `schema`, `profile` e `source` passaram **sem violação** | `PlanesPassed::supports_facts()` = todos presentes, 0 violações; achados não contam | B8, S4 |
| REQ-VD-02 | N | Em modo container, `content` e `binding` presentes, `binding = Required`, `summary.declared = true` | recusa caso contrário | B9 |
| REQ-VD-03 | N | Sem construtor público: só o verificador cunha | teste de compilação | S4 (`compile_fail`) |
| REQ-VD-04 | N | `identity` é preenchida **pelo verificador** a partir dos planos, nunca do documento | campo privado; §3.3 | ID1–ID9 |
| REQ-VD-05 | N | `fingerprint` não registrado ⇒ nenhum `VerifiedDocument` | `v3.profile.not_registered`, exit 2 | PR4 |
| REQ-VD-06 | I | `VerifiedDocument` carrega `&Document`, `planes`, `binding`, `identity` | inspeção de API | B8 |

### 4.2 Origem e confiabilidade de cada campo (§4.2)

| Campo | Origem | Confiabilidade | ID |
|---|---|---|---|
| `name` | `Entry::name` | preservado; conjunto é do artefato | REQ-FLD-01 |
| `source_shape` | `Entry::shape[0..2]` | preservado **e** já conferido pelo plano `source` | REQ-FLD-02 |
| `aliases` | `Entry::aliases` | preservado; **não** é chave de busca | REQ-FLD-03 |
| `role_evidence` | `Entry::role_evidence` bruto → `RoleEvidence::from_json` | preservado, **não confiável** | REQ-FLD-04 |
| `orientation` | `Slot::orientation` | **derivado do perfil**; `Entry::orientation` só confere | REQ-FLD-05 |
| `roles` | `Slot::tensor_role` | **derivado do perfil** | REQ-FLD-06 |
| `index_axis` | `Slot::index_axis` | derivado | REQ-FLD-07 |
| `model_type`, `rules` | documento | preservado; já igual ao perfil | REQ-FLD-08 |
| `role_policy` | constante `V2` | derivado | REQ-FLD-09 |
| `identity` | verificação | derivado (§3.3) | REQ-FLD-10 |
| `Entry::sha256`, `source_sha256` | — | **não entram** como layout; são identidade | REQ-FLD-11 |
| `architecture.config` | — | **não entra**: é entrada do perfil | REQ-FLD-12 |
| `model.id/revision/license`, `provenance` | — | **não entram** (não confiáveis; hoje nem preservados) | REQ-FLD-13 |

### 4.3 Validação de Manifest v3 (§4.3)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-VER-01 | N | A ponte não revalida o documento; ela recebe prova de verificação | B8 |
| REQ-VER-02 | N | `binding = Required` no modo container | B9 |
| REQ-VER-03 | N | `role_evidence` continua **informativo** no verificador (nenhuma recusa nova) | P3, P4 |
| REQ-VER-04 | N | C1 **não** altera o verificador; C2 (se aprovado) acrescenta `v3.profile.orientation_mismatch` | D4, D5 |

### 4.4 Validação de perfil registrado (§4.4)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-PRF-01 | N | O perfil é derivado de `fingerprint` + `config` do próprio documento | PR2 |
| REQ-PRF-02 | N | A ponte recomputa o perfil e exige igualdade, ou valida a coerência slot a slot | PR2 |
| REQ-PRF-03 | N | Todo slot `matrix` do `gpt_neox/1` declara `orientation = linear_out_in`; `embedding_matrix` deriva de `index_axis` | PR1 |
| REQ-PRF-04 | N | Slot que admite orientação e não a declara ⇒ `ProfileIncomplete` | PR3, PR4 |
| REQ-PRF-05 | I | `Slot` ganha `orientation: Option<WeightOrientation>`; espelho em `tools/manifest_v3.py` | PR1, PR2 |

### 4.5 Binding obrigatório entre documento e container (§4.5)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-BND-01 | N | Sem container vinculado não há fatos | B9 |
| REQ-BND-02 | N | `binding = Optional` ou `Off` ⇒ `UnboundContainer` | B9 |
| REQ-BND-03 | N | Documento alterado após a verificação ⇒ recusa (vínculo `document_sha256`) | ID3, S2 |
| REQ-BND-04 | N | Container substituído ⇒ recusa (vínculo `container_digest`) | ID4, B3 |

### 4.6 Validação de orientação (§4.6)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-ORI-01 | N | `expectation.orientation` vem de `Slot::orientation`, nunca de `Entry::orientation` | B1, B4 |
| REQ-ORI-02 | N | `Entry::orientation` presente e ≠ perfil ⇒ `OrientationContradiction` (**recusa**, não precedência) | B4 |
| REQ-ORI-03 | N | `Entry::orientation` ausente **não** é erro | B1 |
| REQ-ORI-04 | N | Orientação do container é comparada contra o perfil por `audit_entry` | B3, S3 |

### 4.7 Resolução de papéis (§4.7)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-ROL-01 | N | `role_policy = V2` (§3.1, N-1) | I7 |
| REQ-ROL-02 | N | Identidade verificada é pré-requisito para o perfil suprir papel | I7, ID1–ID9 |
| REQ-ROL-03 | N | `expectation.roles` vem de `Slot::tensor_role`; nenhum papel inferido | B13 |
| REQ-ROL-04 | N | Quando `OutputEmbedding` existir, o mapeamento de todo token v3 é explícito e total | B13, R3 |
| REQ-ROL-05 | I | `TensorRole` ganha `OutputEmbedding` com `is_projection() == false` e `effective_orientation()` por `index_axis` | B12, B12g |

### 4.8 `Unknown`, `Conflict`, `Unsupported` (§4.8)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-RSL-01 | N | `Unknown` é ausência de claim: nunca vira `Conflict` e nunca é inferido | I7, B13 |
| REQ-RSL-02 | N | Papel conferido pelo container e pelo perfil ⇒ `Agreement`; suprido pelo perfil ⇒ `ManifestDeclared` (confiança menor) | B13 |
| REQ-RSL-03 | N | `Conflict` ⇒ recusa, nunca escolha de precedente | B4, B10 |
| REQ-RSL-04 | N | Arquitetura sem perfil registrado ⇒ `Unsupported`/`UnregisteredProfile`; a ponte **não** cai de volta para `Entry::orientation` | PR4, §4.11 |

### 4.9 Construção de `ArchitectureFacts` (§4.9)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-EXP-01 | N | Uma expectativa por entrada **com slot**; nenhuma omitida em silêncio | B1, I4, I5 |
| REQ-EXP-02 | N | Tensor sem slot ⇒ `UncoveredTensor` (A5) | B10 |
| REQ-EXP-03 | N | `absent` não vira expectativa | B5, B6 |
| REQ-EXP-04 | N | Determinismo: mesmas entradas ⇒ fatos iguais byte a byte, ordenados por nome em ordem de bytes | B7 |
| REQ-EXP-05 | I | `ArchitectureFacts::from_verified_document(&VerifiedDocument, &Profile) -> Result<Self, BridgeError>` | B1–B13 |

### 4.10 Proveniência das afirmações — `FactsProvenance` (§4.10)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-PRV-01 | N | `ExternalManifest` nos `from_json` existentes; `RegisteredProfile` na ponte | B2 |
| REQ-PRV-02 | N | Nenhum fato derivado de documento é rotulado `ArchitecturallyConfirmed`; a confirmação por perfil tem rótulo próprio (A10) | B2, B3 |
| REQ-PRV-03 | N | O consumidor consegue distinguir as duas origens sem inspecionar strings | B2 |

### 4.11 Arquiteturas não registradas (§4.11)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-UNR-01 | N | `fingerprint` não registrado ⇒ `v3.profile.not_registered` (exit 2) antes de qualquer `VerifiedDocument` | PR4 |
| REQ-UNR-02 | N | Chamada direta com perfil estranho ⇒ `UnregisteredProfile`, sem fallback | PR4 |
| REQ-UNR-03 | N | Orientação de arquitetura desconhecida permanece **sem garantia**, o que ≠ "garantida como declarada" | PR4 |

### 4.12 Tratamento de aliases (§4.12)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-ALS-01 | N | `aliases` carregados em `expectation.aliases`, sem criar expectativa própria | P7, B1 |
| REQ-ALS-02 | N | `expectation(name)` continua busca por nome exato; alias não é chave | P7, B1 |
| REQ-ALS-03 | N | Alias conflitante/ambíguo continua recusado pelo schema (não cria falsa identidade) | P8 |
| REQ-ALS-04 | N | Alias não é usado como identidade de parâmetro para agrupar ou dividir | P8 |

### 4.13 Política de identidade e imutabilidade (§4.13)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-IDN-01 | N | Quatro estados: `Absent`, `Declared`, `Verified`, `Conflicting` (§3.3) | ID1–ID9 |
| REQ-IDN-02 | N | `VerifiedIdentity` opaca, com os cinco vínculos (I-1…I-7) | ID1, ID3–ID5 |
| REQ-IDN-03 | N | `Declared` nunca satisfaz `is_verified()` | ID6 |
| REQ-IDN-04 | N | `Conflicting` é terminal | ID6, ID7, ID9 |
| REQ-IDN-05 | L | Identidade de tensor `quantize_vq` é **declarada**, não recalculada; a ponte não pode apresentá-la como autenticidade | N-7(2), ID9 |

### 4.14 Erros e códigos (§4.14)

| ID | Classe | Erro | Condição | Código de dialecto |
|---|---|---|---|---|
| REQ-ERR-01 | I | `UnregisteredProfile { fingerprint }` | perfil inexistente | nenhum (erro de ponte) |
| REQ-ERR-02 | I | `DocumentNotVerified { missing }` | plano ausente/falhou | nenhum |
| REQ-ERR-03 | I | `UnboundContainer` | `binding != Required` | nenhum |
| REQ-ERR-04 | I | `OrientationContradiction { tensor, declared, required }` | eco ≠ perfil | nenhum |
| REQ-ERR-05 | I | `RoleContradiction { tensor, declared, required }` | papel contraditório | nenhum |
| REQ-ERR-06 | I | `UncoveredTensor { tensor }` | tensor sem slot | nenhum |
| REQ-ERR-07 | I | `IncoherentRoleEvidence { tensor, detail }` | linha incoerente (A6b) | nenhum |
| REQ-ERR-08 | I | `ProfileIncomplete { slot }` | slot sem obrigação declarada | nenhum |
| REQ-ERR-09 | N | **Nenhum** código `v3.*` novo é criado pela ponte | catálogo permanece 71 (72 só se C2) | — |
| REQ-ERR-10 | P | **D-12** (§5.2): como o caminho de lookup obtém layout sem a guarda de `matvec` | ver §5.2 | a decidir |

### 4.15 Testes Rust/Python de paridade (§4.15)

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-PAR-01 | T | Perfil derivado idêntico nos dois lados, incluindo `orientation` | PR2 |
| REQ-PAR-02 | T | Parser Python preserva `role_evidence` e `model`/`provenance` com a mesma forma | R2 |
| REQ-PAR-03 | T | `TENSOR_ROLES`/`ROLE_ORIENTATIONS` idênticos e cobrindo `output_embedding` | R3 |
| REQ-PAR-04 | T | Fixtures compartilhados (`embedding_layout_cases.json`, `identity_alias_cases.json`) ganham casos novos, sem alterar os existentes | R4, R5 |
| REQ-PAR-05 | T | 74 casos dourados continuam 74/0 nas duas linguagens | R6, D6 |

### 4.16 Testes negativos e de regressão (§4.16)

Ver §4.17 e o mapa de cenários de §6.2.

### 4.17 Matriz requisito → teste

| Requisito | Teste primário | Teste secundário |
|---|---|---|
| REQ-VD-01…06 | B8, S4 | I3 |
| REQ-FLD-01…13 | B1, B6 | I4, I5 |
| REQ-VER-01…04 | B8, D4, D5 | P3, P4 |
| REQ-PRF-01…05 | PR1, PR2 | PR3, PR4 |
| REQ-BND-01…04 | B9, B3 | ID3, ID4, S2 |
| REQ-ORI-01…04 | B4, B1 | B3, S3 |
| REQ-ROL-01…05 | I7, B12g | B12, B13, R3 |
| REQ-RSL-01…04 | I7, B13 | PR4 |
| REQ-EXP-01…05 | B1, B7 | B5, B6, B10, I4, I5 |
| REQ-PRV-01…03 | B2, B3 | S3 |
| REQ-UNR-01…03 | PR4 | I3 |
| REQ-ALS-01…04 | P7, P8 | B1, R5 |
| REQ-IDN-01…05 | ID1…ID9 | S1 |
| REQ-ERR-01…10 | B4, B9, B10, B11 | — |
| REQ-PAR-01…05 | PR2, R2…R6 | D3 |
| REQ-LKP-01…03 (**D-12**) | ver §5.2 | bloqueado |

---

## 5. Gate de congelamento

### 5.1 Critérios de `CONTRACT_READY_FOR_OWNER_APPROVAL`

| # | Critério | Estado | Evidência |
|---|---|---|---|
| 1 | A1–A11 documentadas individualmente | **cumprido** | §2 (11 tabelas, 11 estados) |
| 2 | A4 corrigida | **cumprido** | §3.1 (94/2/92; V1 ⇒ 2 conflitos; V2 ⇒ 0) |
| 3 | B12g explicitamente associado a A8 | **cumprido** | §3.2 (7 pontos + N-6) |
| 4 | Contrato de identidade definido | **cumprido** | §3.3 (4 estados, I-1…I-7, ID1…ID9) |
| 5 | Texto de exclusão G-1/G-3 redigido | **cumprido** | §3.4 (N-7, N-8) |
| 6 | Requisitos e testes da bridge rastreáveis | **PARCIAL** | §4 é rastreável, **exceto** o caminho de layout para lookup, que não tem requisito nem teste satisfazível (§5.2) |
| 7 | Nenhuma aprovação humana presumida | **cumprido** | §2.1 (0 `APPROVED`, 11 `REQUIRES_HUMAN_APPROVAL`) |

Seis de sete cumpridos; o sexto falha por **um** motivo localizado.

### 5.2 BLK-6 — o caminho de lookup não tem resolvedor

Esta é a descoberta desta fase. É independente de A4, de B12g e de G-1/G-3.

**Medição** (probe `phaseB35h/probe`, binário Rust contra os artefatos pinados) [F]:

| Fatos com… | `gpt_neox.embed_in.weight` (`embedding_table`, quantizado) | `layers.0.mlp.dense_h_to_4h.weight` (matriz) |
|---|---|---|
| `None` + `allow_unverified = true` (**hoje**, `integration.rs:538`) | `Ok`, assurance `DeclaredNotVerified` | `Ok`, assurance `DeclaredNotVerified` |
| V1 + papéis do perfil | **`Err`**: `role_conflict` | `Ok`, assurance `ArchitecturallyConfirmed` |
| V2 + identidade verificada (§ A4) | **`Err`**: `role embedding_table is not a projection (resolved from manifest) … only linear_projection and conv1d_projection are admitted by the VQ kernel` — **com e sem** `allow_unverified` | `Ok`, assurance `ArchitecturallyConfirmed` |
| V2 sem identidade | `Ok`, papel `Unknown` | `Ok` |

**Por que isto bloqueia o contrato:**

1. O **único** consumidor de `resolve_vq_layout` em produção é
   `EmbeddingBinding::verify` (`integration.rs:538`), e ele serve **exatamente**
   `gpt_neox.embed_in.weight` (`integration.rs:1183`, `EMBEDDING_TABLE`) [F].
2. F9 — "a integração deixa de passar `None, true`" (B3.1 §10, B3.4 §7.6(5),
   B3.5 §6.5 I2) — só pode ser fechado nesse mesmo sítio.
3. Com os fatos que A4 exige, esse sítio **passa a falhar**: a política positiva de
   `8c27347` recusa qualquer papel não-projeção, e a tabela agora é positivamente
   conhecida.
4. Logo o teste **B2** como escrito ("`resolve_vq_layout(reader,
   \"gpt_neox.embed_in.weight\", Some(&facts), false)` ⇒ confirmação por perfil") é
   **insatisfazível** para o tensor que a integração usa; e **I2** quebraria a
   suíte `integration_b26` (I1).
5. A correção já está **nomeada desde B3.1** (G-2, "Evidência"): *"a correção
   natural — um `resolve_vq_lookup_layout` espelhado — é a primeira tarefa de uma
   fase de consolidação"* [F]. Ela não aparece em nenhum dos contratos B3.4, B3.5 ou
   B3.5R, e portanto **não tem requisito nem teste**.

**Caminhos de resolução (decisão do proprietário, D-12):**

| Opção | O que faz | Custo | Efeito no gate |
|---|---|---|---|
| **(a) resolvedor de lookup** | criar `resolve_vq_lookup_layout` (ou um parâmetro de caminho em `resolve_vq_layout`) que aplique a guarda de projeção **apenas** no caminho `matvec`, exigindo em troca: papel de tabela confirmado **ou** `index_axis` conferido contra `logical_shape`, e assurance de perfil; `EmbeddingBinding` migra para ele | médio: 1 função + 2–3 testes + migração do sítio único | **fecha o gate**: vira requisito REQ-LKP-01…03 com B14 |
| **(b) excluir o caminho de lookup do G-2** | declarar que, nesta fase, a integração mantém `None`/fatos sem papel e que F9 **não** é fechado para o lookup; a ponte serve `matvec` | baixo: só texto | **fecha o gate** sem código; F9 permanece aberto e registrado |
| **(c) fatos sem papéis** | a ponte omite `roles` para slots de tabela | baixo, mas **rebaixa A4**: o papel suprido pelo perfil deixa de existir e o `RoleContradiction` nunca protege | **fecha o gate**, mas conflita com A4/A8 e deve ser rejeitada |

**[R] Opção (a)**, com (b) como plano de fuga documentado se o proprietário quiser
congelar o contrato sem nova API. **(c) é rejeitada**: anularia justamente a
propriedade que A4 compra.

**Requisitos e testes que D-12 acrescenta (para qualquer opção escolhida):**

| ID | Classe | Requisito | Teste |
|---|---|---|---|
| REQ-LKP-01 | N | O caminho de lookup **não** pode usar a admissão de `matvec`; a decisão é explícita no código (função ou parâmetro), nunca implícita por papel `unknown` | B14 |
| REQ-LKP-02 | N | Um tensor com papel de projeção confirmado **não** pode ser servido pelo caminho de lookup, e vice-versa (assimetria nos dois sentidos) | B14 |
| REQ-LKP-03 | N | A garantia oferecida ao lookup é declarada: layout do eixo indexado conferido contra o perfil, **não** integridade de bytes (§3.4) | B14, S7 |

### 5.3 Veredito do gate

**`CONTRACT_NOT_READY`.**

Motivo único: **BLK-6** (§5.2) — o contrato não tem requisito nem teste satisfazível
para o caminho de layout que a integração realmente usa, e a decisão técnica que o
resolve (D-12) ainda não foi tomada. Todos os demais critérios de §5.1 estão
cumpridos, e nenhum exige mudança de formato físico, Manifest v3 ou código já
existente.

**O que muda o veredito:** uma decisão do proprietário sobre D-12. Com (a) ou (b),
o pacote passa a `CONTRACT_READY_FOR_OWNER_APPROVAL` na mesma sessão documental —
não é necessário implementar nada para congelar o contrato.

---

## 6. Decisões pendentes e riscos

### 6.1 Decisões que precisam do proprietário

| # | Decisão | Recomendação | Custo de não decidir |
|---|---|---|---|
| D-01 | A1 — Q1 = C | aprovar | G-2 e F1 continuam abertos |
| D-02 | A2 — C1 agora, C2 depois | aprovar C1; C2 em passo separado | `manifest-verify` segue aceitando eco falso |
| D-03 | A3 — C2 sem `schema_version` novo | aprovar | se exigir v4, o custo de C2 sobe |
| D-04 | A4 — V2 + identidade, com a base corrigida | reaprovar | 2 conflitos espúrios; papel suprido indisponível |
| D-05 | A5 — recusar tensor sem slot | aprovar | a ponte inventaria orientação |
| D-06 | A6 — A6b | aprovar | expectativa sem a associação módulo→alias |
| D-07 | A7 — Q3 = A + F4 | aprovar | o dado continua sendo descartado |
| D-08 | A8 — `OutputEmbedding` **+ B12g** | aprovar como um único ato | documento pinado não atravessa; recusa sem prova executável |
| D-09 | A9 — aliases como dado | aprovar | caso atado perde a associação |
| D-10 | A10 — `ProfileConfirmed` | aprovar variante | garantia sobrestatada com rótulo alheio |
| D-11 | A11 — ordem (com D-12 antes da ponte) | aprovar a ordem ajustada | risco de retrabalho e de defeito herdado |
| **D-12** | **Caminho de layout para lookup** (§5.2) | **opção (a)**; (b) como fuga documentada; (c) rejeitada | **bloqueia o congelamento** |
| D-13 | Aceite escrito da exclusão de G-1/G-3 (§3.4, N-8) | aceitar com o texto proposto | qualquer afirmação de integridade volta a ser enganosa |
| D-14 | Aprovação de G-3 como P1 antes de qualquer consumo ampliado do par VQ | manter aberto e priorizado | substituição silenciosa do par não é detectada |

### 6.2 Mapa de cenários → camada → código → teste

| Cenário | Camada responsável | Código/erro | Bridge recusa? | Teste |
|---|---|---|---|---|
| manifest válido + container vinculado | verificação + ponte | — (sucesso) | não | B1, B2 |
| binding ausente | plano `binding` | `v3.binding.*` | sim (`UnboundContainer`) | B9 |
| identidade ausente | verificação | `VerifiedDocument` não cunhado | sim | B8, PR4 |
| `role_policy` V1 na ponte | ponte | `RoleContradiction`/config | sim (não é política da ponte) | I7 |
| `role_policy` V2 + identidade | ponte | — | não | I7, B13 |
| papel desconhecido (`unknown`) | resolução | — (`RoleState::Unknown`) | não (mas exige assurance) | B13, I7 |
| `orientation` contraditória | ponte (C1) / verificação (C2) | `OrientationContradiction` / `v3.profile.orientation_mismatch` | sim | B4, D4 |
| `role_evidence` contraditória | ponte (A6b) | `IncoherentRoleEvidence` | sim | B11 |
| aliases duplicados ou ambíguos | schema v3 | `v3.schema.duplicate_alias` (exit 2) | sim (nem chega) | P8 |
| perfil não registrado | verificação | `v3.profile.not_registered` (exit 2) | sim (nem chega) | PR4 |
| documento alterado após a verificação | vínculo de identidade | `document_sha256` diverge | sim | ID3 |
| container substituído | vínculo de identidade / plano `source` | `container_digest` / `v3.source.sha256_mismatch` | sim | ID4, B3 |
| payload divergente (raw) | plano `source` | `v3.source.sha256_mismatch` | sim (nem chega) | P2/D6 |
| payload divergente (quantizado) | plano `source` | `declared` vs `declared`; **não** protege contra autor coerente | **não detecta** | ID9, N-7(2) |
| matriz quadrada com orientação contraditória | ponte (declaração) | `OrientationContradiction` | sim, se declarada; **não** se omitida | B4, R-01 |
| **tabela com papel resolvido servida ao lookup** | **integração** | **hoje `Err` (não-projeção)** | **BLK-6 / D-12** | **B14** |

### 6.3 Riscos e limitações

| # | Item | Natureza | Tratamento |
|---|---|---|---|
| R-01 | Matriz quadrada transposta é indistinguível pela forma | residual | G-5 ou manifesto externo |
| R-02 | Substituição do par VQ antes da abertura | residual (G-3, P1) | N-7(4); aceite escrito |
| R-03 | Kernel e loader com fontes de bytes distintas | residual (G-1, P2) | N-7(4) |
| R-04 | Identidade do checkpoint não coberta | residual (G-8) | N-7(1) |
| R-05 | `role_evidence` não falsificável | estrutural | N-6/Q3=A; mantida descritiva |
| R-06 | Erro no literal do perfil propaga para todos os fatos | de produto | PR1 + revisão do perfil |
| R-07 | Digest de tensor quantizado é declarado, não recalculado | residual | N-7(2); ID9 |
| R-08 | B12g não executável até A8 | limitação de tipo | executar no **mesmo commit** da variante |
| R-09 | B2/I2 insatisfazíveis com o resolvedor atual | **bloqueio** | **D-12** |
| R-10 | Duas assurances "confirmadas" coexistem | de API | A10 + doc-comment + relatório |

---

## 7. Encerramento

**Nada foi implementado.** Não existe `VerifiedDocument`,
`ArchitectureFacts::from_verified_document`, `FactsProvenance`,
`OrientationAssurance::ProfileConfirmed` nem `TensorRole::OutputEmbedding` — os
quatro primeiros não aparecem em `crates/`/`apps/` e o último não aparece em
`crates/`, `apps/` ou `tools/` [F]. Nenhuma linha de Manifest v3, `ArchitectureFacts`,
fixture normativa, código de erro ou formato físico v0.1 foi alterada. Nenhum
download, nenhuma dependência nova, nenhum untracked removido.

**Entregável:** este relatório.
**Commit:** exclusivamente documental, um arquivo.
**Artefato de evidência:** `.tmp-phase4/phaseB35h/probe/` (não rastreado, como
`phaseB34/` e `phaseB35r/`), contendo o probe Rust que mediu §3.1 e §5.2.

Revisado antes do commit: `git status`, `git diff`, `git diff --cached --name-only`,
`git diff --cached --stat`, `git diff --cached --check`. Apenas caminho explícito
adicionado; nunca `git add -A`.

**Veredito: `CONTRACT_NOT_READY`** (§5.3), bloqueado apenas por **D-12/BLK-6**.
Parado para revisão humana. B3.6, `matvec` e runtime **não** foram iniciados e não
devem começar antes do congelamento.
