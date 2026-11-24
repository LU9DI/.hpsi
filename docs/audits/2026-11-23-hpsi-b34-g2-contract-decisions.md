# HPSI v0.2 — B3.4 / G-2: decisões normativas da ponte Manifest v3 → `ArchitectureFacts`

**Data:** 2026-11-23
**Fase:** B3.4 (gate de decisão; investigação e contrato, sem implementação)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada:** `cb3cc87bb4518d5afc6bf8c9d83790e597f675ea` (`docs(b33)`, G-9 encerrado)
**Natureza:** análise de contrato e proposta. Nenhuma linha de produto alterada.

**Escopo respeitado:** sem implementação da ponte, sem `matvec`, sem runtime, sem
mudança no Manifest v3, em `ArchitectureFacts`, no formato físico v0.1 ou em
fixtures normativas; sem dependência nova; sem download; sem `push`, `merge`,
`rebase`, `tag`, `release`, `deploy`; sem `git add -A`; sem comando destrutivo.
Artefatos de evidência desta fase ficaram em `.tmp-phase4/phaseB34/` (não
rastreado), como em B3.1/B3.3.

Marcas usadas, como no contrato v3: **[F]** fato medido nesta fase ou em fase
anterior citada; **[D]** decisão; **[R]** recomendação; **[H]** inferência
declarada como tal.

---

## 0. Resumo

As quatro decisões da B3.1 §8.4 foram recuperadas sem alteração de formulação
(§2). Duas delas — Q1 (`orientation`) e Q3 (`role_evidence`) — recebem aqui
análise completa; as outras duas — Q2 (`output_embedding`) e Q4 (`aliases`) —
recebem resolução recomendada porque são pré-requisitos da ponte e não ampliam
escopo.

O resultado central é que **as duas decisões abertas não são simétricas**:

1. **`orientation` já é normativo no contrato escrito e não é aplicado em lugar
   nenhum.** O contrato v3 (P0-4L §4.1) lista, na coluna de obrigações da classe
   `matrix`, "`orientation` conforme o perfil"; e §5.3 diz que "qual é o valor
   certo é decisão do perfil". Mas `profile::Slot` não tem campo de orientação,
   `compare_slot` não a compara, e nenhum `.rs` lê `Entry::orientation` [F]. O
   campo é hoje decorativo — a mutação da B3.1 foi reproduzida nesta fase com o
   mesmo resultado: um `orientation: conv1d_in_out` sobre uma matriz cuja
   proveniência diz `linear_out_in` verifica com **0 violações** (exit 0) [F].
   Isso não é uma escolha de política em aberto: é uma obrigação escrita e não
   implementada. A decisão real é *onde* aplicá-la sem quebrar manifests já
   emitidos (§3).
2. **`role_evidence` é explicitamente "informativo" no contrato v3** (P0-4L
   §5.1) e é inerte nas duas implementações: Rust valida só o array e o descarta,
   **e o Python também o descarta** — a tabela F2 da B3.1 afirma que o Python
   "guarda no dict", e isso **não se confirma no HEAD** (§4.6) [F]. Não há
   produtor v3 que o emita, nem consumidor, nem fixture. A recomendação
   preliminar da B3.1 (Q3 = guardar e validar) partiria de duas premissas que
   não valem, e por isso é revista aqui.

Recomendações finais, todas sujeitas a aprovação humana (§10):

| # | Decisão | Recomendação | Dialecto v3 |
|---|---|---|---|
| Q1 | semântica de `orientation` | **C** — normativo quando o perfil o declara; valor vem do perfil (código), não do documento; checagem efetiva na ponte (C1) e, opcionalmente, no plano `profile` (C2) | C1: **nenhuma**; C2: **+1 código** |
| Q2 | mapear `output_embedding` | **resolver agora** — variante nova em `TensorRole` (a) | nenhuma (token v3 já existe) |
| Q3 | semântica de `role_evidence` | **A** — descritivo, preservado em `Entry` (F4), nunca normativo em v3 | nenhuma |
| Q4 | `aliases` viram expectativas | **resolver agora** — carregar como dado, **sem** criar expectativas novas | nenhuma |

A ponte proposta (§7) **não reutiliza** `ArchitecturallyConfirmed` para fatos que
vêm do documento: exige um token de verificação (`VerifiedDocument`), deriva
orientação e papéis do **perfil registrado**, e trata a orientação declarada no
documento como eco a conferir. Nenhuma mudança de dialecto é necessária para
isso.

---

## 1. Baseline e estado Git

### 1.1 Antes de qualquer leitura

| Item | Esperado pela missão | Encontrado | Estado |
|---|---|---|---|
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| HEAD | `cb3cc87` | `cb3cc87bb4518d5afc6bf8c9d83790e597f675ea` | **confere** |
| Índice (`git diff --cached`) | vazio | vazio | **confere** |
| Rastreados modificados | 0 | 0 | **confere** |
| Entradas não rastreadas | preservadas | **66** (as mesmas 66 ao fim de B3.3) | **confere** |
| Stashes | nenhum | 0 | **confere** |
| `.tmp-phase4/` das fases anteriores | preservado | intacto (B31, B32, B33 presentes) | **confere** |

A única entrada não rastreada nova é `.tmp-phase4/phaseB34/`, criada por esta
fase para evidência. Nenhum arquivo pré-existente foi alterado, renomeado ou
removido. Não houve divergência inesperada; a missão prosseguiu.

### 1.2 Fontes lidas integralmente

| Fonte | Papel nesta análise |
|---|---|
| `docs/audits/2026-11-22-hpsi-b31-architecture-consolidation.md` | inventário de gaps, F1/F2/F3/F4/F9, §8 (quatro decisões), §10 (sequência) |
| `docs/audits/2026-11-23-hpsi-b33-g9-lazy-container-digest.md` | fechamento do G-9; baseline de testes; contrato do digest |
| `docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md` | **contrato normativo do Manifest v3** (56 códigos originais; hoje 71) |
| `docs/format-v0.1.md` §4.1 | vocabulário de proveniência (`weight_orientation`, `orientation_source`, `tensor_role`, `index_axis`, `logical_shape`) |
| `docs/orientation-policy.md` | estados de assurance, "orientação nunca é inferida", aditividade de `aliases`/`role_evidence` |
| `crates/hpsi-ops/src/orientation/manifest_v3/{schema,profile,mod,planes,codes}.rs` | parser/validador v3, `Entry`, `Slot`, plano `profile` |
| `crates/hpsi-ops/src/orientation.rs` | `WeightOrientation`, `TensorRole`, `ArchitectureExpectation`, `RoleEvidence`, `ArchitectureFacts`, `audit_entry`, `resolve_vq_layout` |
| `crates/hpsi-ops/src/loader.rs`, `integration.rs` | planejamento, `SafeLoader`, consumidor que hoje contorna a ausência da ponte |
| `tools/manifest_v3.py`, `tools/audit_hpsi_container.py`, `tools/architecture_oracle.py` | implementação Python equivalente e oráculo independente |
| testes listados na §8 | cobertura real dos campos em questão |

### 1.3 Verificações de linha de base executadas

| Comando | Resultado |
|---|---|
| `cargo test -q --workspace` | **575 passed**, 0 failed, 1 ignored (exit 0; 33 blocos de resultado, alguns vazios) |
| `python tools/manifest_v3_suite.py --check` | `casos: 74; falhas: 0` |
| `python -m pytest tests/test_manifest_v3.py tests/test_identity_alias_parity.py tests/test_embedding_layout_parity.py -q` | **101 passed** em 146,13 s |
| Probes desta fase (`.tmp-phase4/phaseB34/`) | §3.6, §4.5, §6.1 |

Nada foi executado com a intenção de alterar fixtures: os probes escrevem cópias
mutadas somente em `.tmp-phase4/phaseB34/` e apontam para os containers
commitados, sem modificá-los.

### 1.4 Profundidade de leitura (limitação declarada)

**[H]** A leitura foi dirigida pelo contrato em decisão, não exaustiva. Li
integralmente o contrato v3, `orientation-policy.md`, §4.1 do formato, `schema.rs`,
`profile.rs`, `codes.rs`, `mod.rs`, a parte de `orientation.rs` que vai de
`TensorRole` a `resolve_vq_layout`, os trechos de `planes.rs` e `container.rs`
que tocam o documento, o fluxo de `load_measured`/`plan` em `loader.rs`, e as
partes correspondentes de `tools/manifest_v3.py` e `tools/audit_hpsi_container.py`.
Não reli as 2 014 linhas de `integration.rs` nem as 1 315 de `loader.rs` linha a
linha; as afirmações sobre eles estão ancoradas nos pontos citados, não em
varredura completa. Nenhuma conclusão desta fase depende de código que eu não
tenha citado com linha.

### 1.5 Estado de saída

| Item | Valor |
|---|---|
| HEAD | `cb3cc87` na entrada; nenhum commit de código nesta fase. O único commit criado é exclusivamente documental e contém este relatório. |
| Rastreados modificados | 0 fora deste relatório (nenhum código, fixture, workflow ou contrato) |
| Não rastreados | 67 (as 66 de B3.3 + `.tmp-phase4/phaseB34/`); este relatório passou a ser rastreado no commit documental |
| Contratos alterados | nenhum |

---

## 2. As quatro decisões originais da B3.1

Reproduzidas **verbatim** de `docs/audits/2026-11-22-hpsi-b31-architecture-consolidation.md`
§8.4. Nenhuma foi reescrita, ampliada ou reinterpretada nesta reprodução.

| # | Questão (formulação original) | Opções (originais) | Recomendação da B3.1 | Justificativa original |
|---|---|---|---|---|
| **Q1** | `Entry.orientation` vira `ArchitectureExpectation.orientation`? | (a) sim, e o plano `source` passa a comparar; (b) sim, como fato sem verificação (assurance `declared`); (c) não | **(a)**, com código novo `v3.source.orientation_mismatch`… **ou** (b) se o contrato v3 estiver congelado | hoje (F1) o campo não vincula nada; ignorá-lo perpetuaria a decoração, mas (a) muda o contrato v3 |
| **Q2** | Como mapear `output_embedding`? | (a) variante nova em `TensorRole`; (b) `Other`; (c) descartar | **(a)** | o documento pinado e o perfil usam o token; descartar perde a única evidência de que a cabeça de saída existe |
| **Q3** | `role_evidence` entra? | (a) guardar em `Entry` e validar; (b) ignorar | **(a)** | é o que o v2 exige e o auditor Python usa; sem isso a ponte é mais fraca que a alternativa já existente |
| **Q4** | `aliases` viram expectativas? | (a) sim; (b) não | **(a)** | o v3 já os valida (dono único, sem colisão) e o v2 os usa para tied embeddings |

### 2.1 Dependências declaradas na B3.1

A B3.1 registrou, no mesmo §8.4 e na §10.2, as dependências abaixo. Elas são
preservadas porque a ordem de resolução depende delas:

| Dependência | Origem |
|---|---|
| Q2 (vocabulário de papéis) e Q3 (`role_evidence`) bloqueiam a implementação da ponte | B3.1 §4 (G-2, "Dependências") e §8.3 |
| Q1 é a única que muda o dialecto (novo código de violação) e não pode ser decidida por implementação | B3.1 §8.4, parágrafo após a tabela |
| Q3 = "validar" **estreita** o conjunto aceito hoje | B3.1 §8.4, "Ressalva honesta" |
| F1 é decidido junto com G-2; F9 desaparece quando a ponte entra | B3.1 §10.2, itens 3 |
| Q4 depende do v3 já validar aliases (dono único, sem colisão) | B3.1 §8.4, Q4 |

### 2.2 Formulação original de Q1, decomposta

A opção (a) da B3.1 mistura duas coisas que esta fase precisa separar:

1. **de onde vem o valor** que vira `ArchitectureExpectation.orientation`;
2. **onde a comparação acontece** (plano `source` do verificador, ou consumidor).

A formulação também pressupõe que "(b) sem verificação" seria a alternativa
barata. A §3.6 mostra que (b) é pior que o status quo, porque batiza de
`ArchitecturallyConfirmed` uma declaração que continua sendo do mesmo artefato.

---

## 3. Q1 — semântica de `orientation`

### 3.1 Onde `orientation` é definido

Há **quatro** portadores do mesmo par de tokens, com **dois** nomes de campo
(mais `orientation_source`, que não é o mesmo claim) [F]:

| # | Portador | Campo | Tokens | Onde |
|---|---|---|---|---|
| 1 | documento v3, por entrada | `orientation` | `linear_out_in`, `conv1d_in_out` | `manifest_v3/schema.rs:186`, parse em `:1021` |
| 2 | proveniência do container (`user.source_tensors[]`) | `weight_orientation` (+ `orientation_source`) | idem | `orientation.rs:2098` (`audit_entry`) |
| 3a | manifesto de arquitetura **v1**, por entrada | `weight_orientation` | idem | `orientation.rs:881` (`ArchitectureFacts::from_json`) |
| 3b | manifesto de arquitetura **v2**, por entrada | `orientation` | idem | `manifest_v2.rs:394` |
| 4 | linha de `role_evidence` (v1/v2) | `weight_orientation` | idem | `orientation.rs:585` (`RoleEvidence::from_json`) |

O enum único é `WeightOrientation` (`crates/hpsi-ops/src/activation.rs:7`), com
`as_str`/`parse` fechados em dois valores. Não há terceiro token, não há
`transpose` inverso e não há alias de token.

**Aliases de nome de campo (não de token)** — relevantes porque um leitor que
confunda os portadores lê o mesmo valor com semânticas diferentes:

| Nome | Onde aparece | É o mesmo claim? |
|---|---|---|
| `orientation` | manifesto v2 **e** documento v3 | sim; no v3 é o único portador sem consumidor |
| `weight_orientation` | container **e** manifesto v1 **e** `role_evidence` | sim; no container é "o eixo que foi agrupado" |
| `orientation_source` | container | **não**; diz *como* a orientação foi decidida (`calibration` / `legacy_default`) |
| `conv1d_projection` | `tensor_role` | **não**; é papel, e *implica* `conv1d_in_out` |

Observação de nomenclatura: o documento v3 herdou de v2 o nome `orientation`
(não `weight_orientation`), o que torna a divergência de nomes **interna ao v3**
— um produtor v3 que emitisse `weight_orientation` seria recusado por
`v3.schema.unknown_field`.

### 3.2 Onde é produzido

| Produtor | O que escreve | Evidência |
|---|---|---|
| `model_import` (import de Safetensors) | `weight_orientation` + `orientation_source` = `calibration` quando o bundle declara `module_type`; `legacy_default` quando não | `model_import.rs` (~500), `model_import_writer.rs` (~880–930) |
| `orientation::ArchitectureFacts::from_json` (v1) | `weight_orientation` por entrada | `orientation.rs:881` |
| gerador de manifesto v2 a partir de Safetensors | `orientation` por entrada | `tools/architecture_manifest_from_safetensors.py:273–290` |
| gerador de manifesto v1 a partir de calibração | `weight_orientation` e linhas de `role_evidence` | `tools/architecture_manifest_from_calibration.py:95–140` |
| **gerador de documento v3** | **não escreve `orientation`** | nenhum produtor em `tools/` emite o campo num documento v3; `tools/manifest_v3_fixtures.py` só o lista na ordem canônica de campos, nunca o preenche [F] |

Consequência medida: o documento pinado do Pythia tem **94 entradas e 94
`orientation` ausentes**; o fixture tiny tem **33 entradas e 0 `orientation`**
[F]. Nenhum documento v3 commitado declara orientação.

### 3.3 Onde é consumido

| Consumidor | Lê `orientation`? | Evidência |
|---|---|---|
| plano `schema` v3 | valida token e classe | `schema.rs:1021–1034`; `v3.schema.orientation` |
| plano `profile` v3 | **não** | `compare_slot` compara class, shape, dtype, layer, tensor_role, index_axis, norm_component, fusion, shared_group, predicate — **sem orientation** (`mod.rs:524–628`; Python `manifest_v3.py:2873`) |
| plano `source`/`content` v3 | **não** | `planes.rs` não referencia o campo |
| `ArchitectureFacts` (v1/v2) | sim, e a partir dela deriva `effective_orientation()` | `orientation.rs:504`, `:2296` |
| `audit_entry` / `resolve_vq_layout` | sim, da **proveniência do container**, não do documento | `orientation.rs:2098`, `:2547` |
| integração experimental | sim, da proveniência, com checagem local `require_lookup_orientation` | `integration.rs:538`, `:841` |
| CLI `inspect` | sim, via `audit_container` | `apps/hpsi-cli/src/orientation.rs` |
| auditor Python | sim, via oráculo/manifesto | `tools/audit_hpsi_container.py:151+` |

**Grep definitivo:** o único uso de `Entry::orientation` em todo o workspace é o
próprio parser; nenhum `.rs` de `hpsi-ops`, `apps/` ou exemplo o lê [F]. Isso
confirma F1 e a frase da B3.1: "o campo é hoje decorativo".

### 3.4 Convenções distintas por arquitetura

| Família | Aparência | Layout real | Fonte |
|---|---|---|---|
| `gpt_neox/1` (Pythia) | nomes `dense_h_to_4h`, `query_key_value` sugerem `Conv1D` | o checkpoint pinado usa `nn.Linear` nas **24 matrizes de projeção** (`[out, in]` = `linear_out_in`) e `nn.Embedding` nas **2 tabelas** (`index_axis` 0) | `payload-digests.json` + header do `model.safetensors` medidos: `dense_h_to_4h` = `[2048, 512]`, `qkv` = `[1536, 512]`, com `hidden=512`, `intermediate=2048` [F] |
| `transformers.Conv1D` genérico | peso `[in, out]` | `conv1d_in_out` | `docs/orientation-policy.md` §8 |
| Llama (v2) | `[out, in]` | `linear_out_in` | `docs/orientation-policy.md`, manifesto v2 |

O ponto operacional: **o nome do módulo não é evidência** e, no caso do Pythia,
o nome engana. O perfil `hpsi-fp/gpt_neox/1` constrói todas as formas de matriz
como `[out, in]` (`profile.rs:282–365`), o que já fixa a orientação para as
matrizes não quadradas. Para as quadradas (`attention.dense.weight`, `[512,512]`)
a forma não discrimina nada.

### 3.5 A informação pode ser derivada de shape + perfil?

| Caso | Derivável? | Por quê |
|---|---|---|
| matriz não quadrada, slot coberto pelo perfil | **sim, implicitamente** | o perfil declara `shape` = `[out, in]`; a transposição teria outra forma e falharia em `v3.profile.shape_mismatch` |
| matriz quadrada, slot coberto | **não pela forma** | `[n,n]` é idêntica nas duas orientações; só o conhecimento da família decide |
| `embedding_matrix` | **sim** | `index_axis` fixa a orientação (`0 → linear_out_in`, `1 → conv1d_in_out`) em `effective_orientation()` e na matriz de layout |
| tensor fora do perfil | **não** | não há slot, logo não há obrigação |

Portanto a orientação **não é derivável de `config` + `shape`** de forma
genérica. Ela é derivável do **conhecimento arquitetural codificado no perfil**.
Isso importa para a decisão: o valor normativo tem de ser um literal do perfil
registrado, não uma função de dados do documento.

### 3.6 Risco de contradição entre orientação declarada e proveniência

**Reprodução da B3.1, medida nesta fase** [F]
(`.tmp-phase4/phaseB34/orientation_binding_probe.py` e `orientation-binding.json`):

| Mutação no documento tiny | Container | Exit | Linhas |
|---|---|---|---|
| `orientation: conv1d_in_out` na matriz `layers.0.mlp.dense_h_to_4h.weight`, cuja proveniência diz `linear_out_in` | `class-only.hpsi` | **0** | `violacoes=0 achados=1` (só `v3.binding.undeclared`) |
| mesma mutação | `legacy.hpsi` | **0** | `violacoes=0 achados=10` (todos `sha256_unverifiable`) |
| `orientation: linear_out_in` (controle) | ambos | **0** | idem |
| `tensor_role: [conv1d_projection]` + `conv1d_in_out` (controle) | ambos | **1** | `violacao v3.profile.role_mismatch` |

A assimetria é a prova: o papel é comparado, a orientação não. Um documento pode
declarar `conv1d_in_out` sobre uma matriz que o perfil deriva como
`linear_out_in` e o verificador não vê nada.

**Por que é aceito hoje:** a cadeia é `schema` (token válido, classe `matrix`) →
`profile` (não olha o campo) → `source` (não olha o campo) → `content` (não olha
o campo) → `binding` (não olha o campo). O campo entra em `Entry`, é guardado, e
morre ali.

**Risco de contradição com a proveniência:** existe e é medido. Se a ponte
copiasse `Entry::orientation` para `ArchitectureExpectation::orientation`, então
`audit_entry` compararia a orientação da proveniência com a do documento e
recusaria a mutação — mas apenas porque duas declarações do **mesmo par
documento+container** discordam. Um forjador que controle os dois as faz
concordar; a ponte então confirmaria a mentira. É exatamente o que §7.1 da missão
proíbe.

### 3.7 Alternativa A — `orientation` é informativo

| Critério | Avaliação |
|---|---|
| Segurança | **a pior**: nenhum portão; um segundo consumidor que confie no campo herda uma afirmação não verificada |
| Compatibilidade | total (nada muda) |
| Determinismo | sim, mas irrelevante: nada é decidido |
| Expressividade | baixa: o campo não expressa obrigação nenhuma |
| Falso positivo | zero |
| Falso negativo | **máximo**: a mutação da §3.6 passa com exit 0 |
| Arquiteturas desconhecidas | campo continua aceito e decorativo |
| Custo | 0 |
| Efeito no dialecto v3 | nenhum — mas **contradiz a obrigação escrita** em P0-4L §4.1 ("`orientation` conforme o perfil") e §5.3 |
| Veredito | **rejeitada**: perpetua exatamente o defeito que F1 registrou |

### 3.8 Alternativa B — `orientation` é normativo e validado contra fatos arquiteturais

| Critério | Avaliação |
|---|---|
| Segurança | alta *se* os fatos forem independentes; **ilusória** se vierem do próprio documento |
| Compatibilidade | **quebrada**: exigir o campo em toda matriz recusa o documento pinado (94/94 sem o campo) e todos os fixtures (0/33) → migração de fixtures + mudança de produtor |
| Determinismo | sim |
| Expressividade | alta |
| Falso positivo | alto: todo produtor legado passa a falhar |
| Falso negativo | baixo para contradições documento×perfil |
| Arquiteturas desconhecidas | **sem resposta**: não há perfil para validar; a alternativa teria de decidir à mão, o que a torna C na prática |
| Custo | alto: novo código, migração de fixtures, novo produtor, golden recapturado |
| Efeito no dialecto v3 | **novo código** e, se o campo se tornar obrigatório, **novo `schema_version`** |
| Veredito | **rejeitada como formulada**: confunde "duas declarações concordam" com "a arquitetura exige", e quebra manifests já emitidos |

### 3.9 Alternativa C — normativo só quando uma regra de perfil o exigir

| Critério | Avaliação |
|---|---|
| Segurança | **alta**: o valor vem de um literal do perfil registrado (código), não de um campo do documento; a proveniência do container é comparada contra ele |
| Compatibilidade | **total** se a comparação for "quando declarado": `entry.orientation == None` continua aceito (documento pinado e todos os fixtures passam sem migração) |
| Determinismo | sim: o valor é constante de código; a comparação é por token |
| Expressividade | alta: o perfil declara a obrigação para cada slot que admite orientação; o documento pode ecoá-la (mesmo padrão do `predicate`, P0-4L §7.4) |
| Falso positivo | zero para documentos que omitem o campo; para quem o declara errado, é recusa correta |
| Falso negativo | resta um: matriz quadrada cuja importação foi transposta e cujo produtor declarou a orientação do perfil (a forma não distingue). Fica registrado como risco residual (§9) |
| Arquiteturas desconhecidas | **explícito**: sem perfil registrado não há fatos; a orientação permanece sem garantia e ninguém pode afirmar o contrário |
| Custo | baixo: `Slot` ganha um campo; `compare_slot` ganha uma comparação opcional; o perfil `gpt_neox/1` passa a declarar `linear_out_in` para todo slot `matrix` (as `embedding_matrix` continuam derivando de `index_axis`) |
| Efeito no dialecto v3 | **nenhum** se aplicado só na ponte (C1); **+1 código** se aplicado no verificador (C2) |

### 3.10 Recomendação Q1 — C, em dois estágios

**[R] Q1 = C.** A obrigação já está escrita no contrato; o que falta é o perfil
declará-la e alguém compará-la. Duas variantes, deliberadamente separadas para
que a aprovação possa aceitar uma e adiar a outra:

**C1 — ponte (sem mudança de dialecto).** O perfil passa a carregar
`orientation: Option<WeightOrientation>` por slot. A ponte deriva
`ArchitectureExpectation.orientation` **do perfil**. Se o documento declarar
`orientation` e ela divergir do perfil, a ponte recusa
(`BridgeError::OrientationContradiction`) antes de produzir fatos. O verificador
v3 não muda; o campo continua opcional e sem efeito no relatório. Zero
documentos existentes mudam de veredito.

**C2 — verificador (requer aprovação explícita).** `compare_slot` compara
`entry.orientation` com `slot.orientation` **quando declarado** e emite
`v3.profile.orientation_mismatch` (código 72). Nenhum fixture existente declara o
campo, então **nenhum dos 74 casos muda de veredito**; a suíte ganha exatamente um
caso novo (o código novo exige cobertura, por contrato §14). É a implementação
fiel de P0-4L §4.1/§5.3 e o único jeito de o `manifest-verify` deixar de aceitar a
mutação da §3.6.

**[R] Não escolher B.** B como formulado exigiria o campo em toda matriz,
recusando o documento pinado e todos os fixtures — uma migração que a missão
proíbe nesta fase e que não compra segurança: para matrizes quadradas, declarar
a orientação do perfil não é evidência de nada.

**[R] Rejeitar (b) da B3.1** ("fato sem verificação, assurance `declared`"). A
assurance resultante seria `ArchitecturallyConfirmed` (`orientation.rs:2327`),
que é a única que `resolve_vq_layout` aceita sem `allow_unverified`. Batizar de
confirmado um valor extraído do próprio documento é exatamente a transformação
que §7.1 da missão proíbe.

---

## 4. Q3 — semântica de `role_evidence`

### 4.1 Origem e significado da evidência

Uma linha de `role_evidence` é a afirmação de **um módulo** sobre **um alias** de
um parâmetro [F] (`orientation.rs:570–689`):

| Campo | Significado | Verificável contra o artefato? |
|---|---|---|
| `alias` | nome que aquele módulo usa para o parâmetro | contra os nomes do manifesto/documento, sim |
| `module` | caminho do módulo no modelo | **não**: nem o container nem o safetensors carregam módulos |
| `module_class` | classe do módulo no capture (`linear`, `conv1d`, `embedding`) | **não** |
| `tensor_role` | papel que a classe implica | coerência interna, sim |
| `weight_orientation` | layout que a classe implica | coerência interna, sim |
| `index_axis` | eixo indexado, para papel indexado | coerência interna, sim |

As linhas de `tensor_role`, `weight_orientation` e `index_axis` só podem ser
checadas **contra outras declarações**, nunca contra bytes do artefato; o `alias`
só contra os nomes. `module` e `module_class` não são falsificáveis por nada que o
sistema possua hoje.

### 4.2 `tensor_role` × `role_evidence`

| | `tensor_role` | `role_evidence` |
|---|---|---|
| O que é | conjunto de papéis do parâmetro | a **associação** que justifica cada papel |
| Cardinalidade | 0..=8 tokens | 0..=64 linhas |
| O que se perde sem ele | nada do conjunto | *qual* alias veio de *qual* módulo com *qual* classe — a única parte que não é recuperável do conjunto |
| Obrigatório em v3? | opcional em `matrix`, exatamente 1 em `embedding_matrix` | opcional |
| Obrigatório em v1/v2? | opcional; o manifesto pode declarar só `weight_orientation` | opcional |

`ArchitectureExpectation.role_evidence` existe para o caso atado: um único
parâmetro alcançado como `embedding_table` (por `nn.Embedding`) e como
`linear_projection` (por `nn.Linear`). O conjunto `{embedding_table,
linear_projection}` sozinho não mostra qual alias carrega qual papel; a linha de
evidência mostra. É a justificativa documentada em
`docs/orientation-policy.md` §8.

### 4.3 Onde a evidência é produzida

| Produtor | Emite `role_evidence`? | Evidência |
|---|---|---|
| `tools/capture_transformer_activations.py` (identity v2) | sim, como linhas de `evidence` no bundle | `docs/transformer-activation-capture.md:125`; `evidence_row` em `:374` |
| `tools/architecture_manifest_from_calibration.py` | sim, em manifesto **v1** (`role_evidence`) | linhas 95–140 |
| `tools/architecture_oracle.py` | sim, para o auditor | linhas 158–213 |
| **produtor de documento v3** | **não** | nenhum escritor em `tools/` emite o campo em documento v3 [F] |
| `model_import_writer.rs` | não (o container não tem campo para isso) | `orientation-policy.md` §8 |

### 4.4 Existe verificação independente?

**Não.** [F] Nada no sistema compara `module` ou `module_class` com o artefato.
A validação possível é apenas de coerência interna:

- `role_evidence[].tensor_role ∈ tensor_role` (v2 faz; v3 não);
- `role_evidence[].alias ∈ aliases` (v2 faz; v3 não);
- `weight_orientation` compatível com o papel (v2 faz; v3 não);
- `index_axis` só com `embedding_table` (v2 faz; v3 não).

Ou seja: mesmo a opção B só conseguiria provar que a evidência **não se
contradiz**, nunca que ela é verdadeira. Ela não é "verificação independente"; é
consistência recursiva.

### 4.5 Pode ser contraditória? (medido)

Sim, e hoje passa [F]
(`.tmp-phase4/phaseB34/evidence_probe.py`, `dialect-probes.json`):

| Documento mutado | Exit | Resultado |
|---|---|---|
| `role_evidence: [{"bogus": 1}]` numa matriz | **0** | `violacoes=0 achados=1` — conteúdo nem é olhado |
| linha completa e coerente em si, mas com `tensor_role: conv1d_projection` e `weight_orientation: conv1d_in_out` numa entrada cujo `tensor_role` é `[]` | **0** | `violacoes=0 achados=1` — nenhuma checagem cruzada |

### 4.6 Por que `Entry` descarta a informação

Três razões convergentes [F]/[H]:

1. **O contrato diz que é informativo.** P0-4L §5.1, linha 221: "`role_evidence`
   | array de objetos | opcional | 0..=64; mesma forma do v2; **informativo**". O
   parser implementa o contrato: valida forma e limite, não guarda conteúdo.
2. **Nenhum dos quatro planos v3 o consome.** `schema` valida o array; `profile`
   compara `tensor_role`; `source`/`content`/`binding` não o veem.
3. **A informação já é redundante no v3.** O perfil fixa `tensor_role` por slot e
   o plano `profile` exige igualdade; o `role_evidence` só acrescentaria a
   associação módulo→alias, que nada no v3 usa.

**Correção de registro da B3.1.** A tabela F2 da B3.1 afirma que
`tools/manifest_v3.py` "guarda no dict". Não guarda: `tools/manifest_v3.py:983–991`
valida só o array e o limite, e o dicionário devolvido em `:993–1009` **não tem a
chave** `role_evidence` [F]. Verificado em execução: as chaves de uma entrada
parseada pelo Python são `aliases, class, dtype, fusion, grouping, index_axis,
layer, name, norm_component, orientation, predicate, sha256, shape,
shared_group, tensor_role` — sem `role_evidence`. `git diff c4ce60c..HEAD` em
`tools/manifest_v3.py` é vazio, logo a afirmação já era incorreta na B3.1 e não
mudou desde então. **Rust e Python têm a mesma paridade: ambos descartam.**

### 4.7 A perda afeta a classificação arquitetural?

| Consumidor | Perde algo? |
|---|---|
| plano `profile` | não: `tensor_role` já é comparado |
| `resolve_vq_layout` / integração | não hoje: usa o papel do container/perfil, não a evidência |
| ponte futura | **potencialmente sim**: a associação módulo→alias é a única justificativa de um parâmetro com dois papéis; sem ela, a ponte só pode dizer "o conjunto é este", não "por quê" |
| auditor Python com `--architecture` | não: ele valida a evidência direto no manifesto v1, não no documento v3 |

Conclusão: a perda **não afeta** nenhuma classificação existente; afeta apenas a
expressividade futura da ponte, e só para o caso atado.

### 4.8 Alternativa A — evidência apenas descritiva

| Critério | Avaliação |
|---|---|
| Confiança | nenhuma nova; é o que o contrato diz ("informativo") |
| Proveniência | declarada, não verificada |
| Possibilidade de falsificação | total, e sem consequência: nada depende dela |
| Consistência Rust/Python | **perfeita hoje**: ambos validam só o array e descartam |
| Compatibilidade | total |
| Perfis desconhecidos | irrelevante: não é consultada |
| Efeito no dialecto | nenhum |
| Veredito | **recomendada**, com a ressalva de F4 (preservar em `Entry` para não obrigar releitura de JSON cru) |

### 4.9 Alternativa B — evidência normativa e validada

| Critério | Avaliação |
|---|---|
| Confiança | ganho **aparente**: valida coerência interna, não verdade |
| Proveniência | continua declarativa; `module`/`module_class` não são falsificáveis |
| Possibilidade de falsificação | inalterada |
| Consistência Rust/Python | exigiria implementar no Rust o que só o auditor Python faz; hoje ambos descartam |
| Compatibilidade | **estreita** o dialecto: documentos com evidência incoerente que hoje passam passariam a falhar |
| Perfis desconhecidos | a validação vale, mas não confirma nada sobre a arquitetura |
| Efeito no dialecto | **recusa nova** sem código novo (reuso de `v3.schema.*`) ou código novo |
| Veredito | **rejeitada**: quebra a aditividade prometida em `orientation-policy.md` §8 ("um leitor que os ignora perde afirmações, nunca ganha uma falsa") e cobra validação que não compra evidência |

### 4.10 Alternativa C — preservada com níveis de confiança e regras por perfil

| Critério | Avaliação |
|---|---|
| Confiança | introduz um vocabulário de confiança que o v3 não tem |
| Proveniência | teria de distinguir capture/calibração/declaração — campos novos |
| Possibilidade de falsificação | inalterada para `module`/`module_class` |
| Consistência Rust/Python | exigiria o mesmo modelo de confiança nas duas linguagens |
| Compatibilidade | aditiva se opcional, mas sem produtor v3 não há o que exercitar |
| Perfis desconhecidos | regras por perfil não se aplicam |
| Efeito no dialecto | **campo novo ou v4** (o v3 não tem onde guardar confiança) |
| Veredito | **adiada**: não há produtor, consumidor nem fixture v3; criar confiança sem uso é superfície inventada |

### 4.11 Recomendação Q3 — A, com preservação (F4)

**[R] Q3 = A.** `role_evidence` permanece informativo no v3, como o contrato já
declara. A única mudança recomendada é a de F4: **guardar** o campo em `Entry`
(e na entrada do parser Python, mantendo paridade) **sem interpretar o
conteúdo**, isto é, como `Vec<serde_json::Value>` bruto. Isso:

- não recusa nada que hoje é aceito (nenhuma mudança de veredito);
- não muda o dialecto (o campo já existe e já é aceito);
- permite que um consumidor veja a associação sem reler o JSON cru;
- mantém a aditividade prometida no documento de política.

**Consequência técnica que precisa ser declarada:** `ArchitectureExpectation.role_evidence`
é tipado (`Vec<RoleEvidence>`, `orientation.rs:570`), e `RoleEvidence::from_json`
**valida** (papel↔layout, `index_axis` só para tabela, alias único). Logo “guardar
bruto em `Entry`” e “carregar tipado na expectativa” são coisas diferentes. Duas
opções, e é preciso escolher uma:

| Opção | O que faz | Custo |
|---|---|---|
| **A6a** | a ponte deixa `ArchitectureExpectation.role_evidence` **vazio**; o dado fica só em `Entry` | zero validação; a ponte perde a associação no limite dos fatos |
| **A6b** | a ponte converte com `RoleEvidence::from_json` e recusa linha incoerente com `BridgeError::IncoherentRoleEvidence` | validação **de consumidor**, não de formato; `manifest-verify` continua aceitando o que aceita hoje |

**[R] A6b**, porque é o único caminho que entrega a associação a
`ArchitectureFacts` sem transformar a validação em regra do dialecto. A diferença
fica visível: um documento pode passar em `manifest-verify` e ser recusado pela
ponte, exatamente como em Q1-C1 — e isso é aceitável porque a ponte é mais
estrita que o verificador, nunca mais frouxa.

**[R] Rejeitar Q3 = B**, contrariando a recomendação preliminar da B3.1. As duas
premissas que a sustentavam não se confirmam: (i) o auditor Python valida a
evidência do **manifesto v1**, não do documento v3; (ii) o parser Python do v3
**não** guarda o campo. Validar no v3 estreitaria o dialecto para ganhar uma
coerência que não é evidência.

Nota de forma: no manifesto v2 o campo de topo é `orientation`, mas as linhas de
`role_evidence` usam `weight_orientation` (`manifest_v2.rs:471` chama
`RoleEvidence::from_json`, que lê `weight_orientation`). O v3 não define forma de
linha nenhuma — o parser nem olha —, então essa inconsistência de v2 não é
herdada por contrato; é herdada apenas se A6b for escolhida.

---

## 5. As outras duas decisões (Q2 e Q4)

### 5.1 Q2 — como mapear `output_embedding`

**Formulação original (B3.1 §8.4):** "Como mapear `output_embedding`? (a) variante
nova em `TensorRole`; (b) `Other`; (c) descartar. Recomendação: (a)."

**Componentes afetados [F]:**

| Componente | Estado hoje |
|---|---|
| vocabulário v3 | seis tokens, inclui `output_embedding` (P0-4L §4.2; `schema.rs:1001`) |
| perfil `gpt_neox/1` | emite `output_embedding` no slot `output_head` quando `tie_word_embeddings=false` (`profile.rs:233`; `manifest_v3.py:1245`) |
| documento pinado do Pythia | declara `["output_embedding"]` em `embed_out.weight` [F] |
| `TensorRole::parse` | **cinco** tokens, sem `output_embedding` (`orientation.rs:118`) |
| `tools/audit_hpsi_container.TENSOR_ROLES` | **cinco** tokens, sem `output_embedding` (linha 78) |
| container `user.source_tensors[].tensor_role` | nunca recebe `output_embedding`: o writer só escreve `TensorRole` (`model_import_writer.rs:907`) |
| `resolve_vq_layout` | bloqueia `EmbeddingTable` e `Other`; não conhece `output_embedding` |

**Dependência com Q1/Q3:** nenhuma direta. É pré-requisito da ponte porque
`ArchitectureFacts::from_json` usa `TensorRole::parse_token`; uma ponte que
reutilize o parser falharia no documento pinado. Depende de Q4 apenas no sentido
de que ambos são campos "descritivos" carregados para a expectativa.

**Exige mudança no dialecto v3?** **Não.** O token já é válido no documento. A
mudança é no vocabulário de `TensorRole` (Rust) e no espelho Python do auditor —
isto é, no lado do *manifesto/container*, não no formato v3.

**Análise das opções:**

| Opção | Efeito | Veredito |
|---|---|---|
| (a) variante nova | preserva a distinção "cabeça de saída materializada"; permite `effective_orientation()` por `index_axis`; exige atualizar todos os `match` e o espelho Python | **recomendada** |
| (b) `Other` | perde a única evidência de que a cabeça existe; `validate_entry_layout` proíbe `index_axis` para papel não indexado, logo a linha com `index_axis: 0` seria recusada — (b) nem sequer é representável | rejeitada |
| (c) descartar | a ponte perde o slot; o documento pinado não atravessa | rejeitada |

**[R] Q2 = (a), resolver agora.** Propriedades recomendadas para a variante:
`is_projection() == false`; `effective_orientation()` derivada de `index_axis`
(0 → `linear_out_in`, 1 → `conv1d_in_out`), como `EmbeddingTable`; `index_axis`
permitido e exigido; **bloqueada de `resolve_vq_layout`** enquanto não houver
kernel de cabeça (hoje não há). Impacto de API: variante nova em enum público
(`TensorRole`) — compatível na prática porque nenhum container a escreve, mas é
mudança de enum e deve ser registrada (§6.3).

### 5.2 Q4 — `aliases` viram expectativas?

**Formulação original (B3.1 §8.4):** "`aliases` viram expectativas? (a) sim; (b)
não. Recomendação: (a)."

**Componentes afetados [F]:**

| Componente | Estado hoje |
|---|---|
| schema v3 | valida 0..=64, nome válido, sem colisão com `name` nem com alias de outra entrada (`v3.schema.duplicate_alias`, `schema.rs:792–848`) |
| plano `profile` | um slot é coberto se `slot.name` casa o `name` **ou** um `alias` da entrada (`mod.rs:491`, `:503`) |
| `ArchitectureExpectation.aliases` | existe e é documentado como "nomes que carregam cada papel" (`orientation.rs:541`) |
| `role_evidence` | em v1/v2, o alias da linha tem de estar em `aliases` |
| fixtures v3 | **nenhum** documento tem `aliases` não vazio; só o caso negativo N31 (alias igual ao `name`) |

**Dependência com Q3:** sim, conceitual. `aliases` e `role_evidence` são dois
lados do mesmo caso atado; carregar um sem o outro deixa a expectativa sem a
associação que a justifica.

**Exige mudança no dialecto v3?** **Não.** O campo já é aceito e validado.

**[R] Q4 = (a), resolver agora, com duas restrições:**

1. `aliases` são carregados **no campo `aliases` da expectativa** da entrada a
   que pertencem. **Não** se cria uma expectativa separada por alias: o
   container tem uma entrada física por payload, e uma expectativa por alias
   partiria a identidade do parâmetro em dois — exatamente o que
   `orientation-policy.md` §8 proíbe ("um tensor é um objeto de parâmetro").
2. `ArchitectureFacts::expectation(name)` continua sendo busca por nome exato;
   um alias **não** vira chave de busca da ponte. Quem consulta com o nome do
   container encontra a entrada; quem consulta com um alias encontra `None`, e
   isso é ausência de evidência, não contradição.

Risco: baixo — nenhum fixture v3 exercita o caminho positivo hoje; a primeira
cobertura positiva precisa ser criada (§8).

---

## 6. Matriz de compatibilidade

### 6.1 Matriz comportamental

Colunas: **hoje** = HEAD `cb3cc87`; **Q1=A** = informativo; **Q1=C1** = perfil na
ponte; **Q1=C2** = perfil no verificador; **Q3=A** = descritivo preservado;
**Q3=B** = validado.

| Cenário | Hoje | Q1=A | Q1=C1 | Q1=C2 | Q3=A | Q3=B |
|---|---|---|---|---|---|---|
| **1.** manifest v3 atual (documento pinado, 94 entradas, 0 `orientation`) | exit 0 | exit 0 | exit 0 | **exit 0** (campo ausente não é comparado) | exit 0 | exit 0 |
| **2.** manifest v3 com `orientation` contraditória (`conv1d_in_out` sobre matriz `linear_out_in`) | **exit 0** [F] | exit 0 | **verificação exit 0; ponte recusa** | **exit 1** (`v3.profile.orientation_mismatch`) | exit 0 | exit 0 |
| **3.** `role_evidence` ausente | exit 0 | exit 0 | exit 0 | exit 0 | exit 0 | exit 0 |
| **4.** `role_evidence` contraditória (papel não declarado em `tensor_role`) | **exit 0** [F] | exit 0 | exit 0 (não usada) | exit 0 | **exit 0** | **exit 1** (recusa nova) |
| **5.** arquitetura conhecida (`hpsi-fp/gpt_neox/1`) | verifica e audita; orientação só da proveniência | sem garantia | **ponte confirma contra o perfil** | idem + verificador compara eco | idem C1 | idem C1 |
| **6.** arquitetura desconhecida (`fingerprint` não registrado) | `v3.profile.not_registered`, exit 2 | exit 2 | exit 2; ponte nem recebe documento verificado | exit 2 | exit 2 | exit 2 |
| **7.** alias válido (`aliases: ["outro.nome"]`) | exit 0 [F] | exit 0 | exit 0; ponte carrega o alias | exit 0 | exit 0 | exit 0 |
| **8.** alias inválido (colide com `name` de outra entrada) | **exit 2** `v3.schema.duplicate_alias` [F] | exit 2 | exit 2 | exit 2 | exit 2 | exit 2 |
| **9.** campo adicional desconhecido | **exit 2** `v3.schema.unknown_field` [F] | exit 2 | exit 2 | exit 2 | exit 2 | exit 2 |
| **10.** dados preservados parcialmente pelas estruturas tipadas (`Entry` sem `role_evidence`; `Document` sem `model.id/revision/license`/`provenance`) | aceito; consumidor relê o JSON cru | aceito | aceito; ponte só usa o que foi preservado | aceito | **aceito; F4 preserva `role_evidence`** | aceito; F4 + validação |

Notas de leitura da matriz:

- A linha 2 é a única em que Q1 muda comportamento; as demais linhas mostram que
  Q1=C não altera nenhum veredito existente.
- A linha 4 é a única em que Q3=B muda comportamento — e muda no sentido de
  **recusar** documentos hoje aceitos.
- As linhas 8 e 9 já são recusas do `schema` e permanecem idênticas em todas as
  alternativas; elas existem na matriz para provar que o endurecimento de Q1/C2
  não se confunde com validação de forma.

### 6.2 Checklist de impacto por mudança proposta

| Mudança | `schema_version` novo? | Dialecto novo? | Migração de fixtures? | Código de erro novo? | Paridade Rust/Python? | Contrato existente alterado? |
|---|---|---|---|---|---|---|
| **Q1-C1** (`Slot.orientation` + checagem na ponte) | **não** | **não** | **não** | não (erro de ponte, não `v3.*`) | sim: o perfil Python precisa declarar a mesma orientação (§8.6) | não; adiciona API nova |
| **Q1-C2** (`compare_slot` + `v3.profile.orientation_mismatch`) | **não** (o campo já existe e é opcional) — ver §6.4 | sim: catálogo 71 → 72 | **não** para os 74 existentes; +1 caso novo | **sim**, 1 | sim: mesmo código no Python | **sim**: catálogo fechado e severidade |
| **Q2** (variante `OutputEmbedding`) | não | não (token v3 já existe) | não | não | **sim**: `TENSOR_ROLES`/`ROLE_ORIENTATIONS` + casos compartilhados | sim: enum público `TensorRole` e matriz de layout |
| **Q3-A + F4** (guardar sem validar) | não | não | não | não | **sim**: o dicionário Python ganha a chave | não |
| **Q3-B** (validar conteúdo) | não | sim (recusa nova) | talvez (caso novo) | não, se reusar `v3.schema.*` | sim | **sim**: estreita o aceito |
| **Q4** (carregar aliases) | não | não | não | não | não (campo já parseado dos dois lados) | não |
| **Ponte** (`VerifiedDocument` + `from_verified_document`) | não | não | não | não | não há consumidor Python equivalente; a paridade exigida é do **perfil**, não da ponte | adiciona API; `ArchitectureFacts` ganha proveniência (§7) |

### 6.3 Mudanças de API (não de formato)

| Mudança | Tipo | Compatibilidade |
|---|---|---|
| `profile::Slot.orientation` | campo novo em struct pública | quebra literal de struct fora da crate; dentro, só `profile.rs` constrói |
| `TensorRole::OutputEmbedding` | variante nova em enum público | quebra `match` exaustivo externo; nenhum produtor de container a escreve |
| `ArchitectureFacts.provenance` | campo novo | idem `Slot`; construtores são `from_json`/`from_verified_document` |
| `OrientationAssurance::ProfileConfirmed` | variante nova | idem; ver §7.6 |
| `VerifiedDocument`, `BridgeError`, `FactsProvenance` | tipos novos | aditivo |
| `manifest_v3::verify_document` (retorna documento verificado) | função nova | aditivo; `verify`/`verify_container` continuam |

Nenhuma dessas mudanças toca formato físico v0.1, CRC32C, `SafeLoader`, limites
ou o significado de um documento v3 já emitido.

### 6.4 Sobre exigir novo `schema_version`

A pergunta da missão é explícita: **não assumir que uma mudança normativa é
compatível com manifests já emitidos.** A resposta por mudança:

| Mudança | Veredito | Argumento |
|---|---|---|
| Q1-C1 | **compatível**, versão 3 | não altera o que qualquer documento significa; só uma API nova recusa produzir fatos |
| Q1-C2 | **compatível para todo documento que omite o campo**; **incompatível para quem declara orientação errada** | o campo é opcional e nenhum emissor conhecido o escreve; a recusa atinge apenas documentos que fazem uma afirmação falsa contra o perfil |
| Q3-B | **incompatível** | recusa documentos hoje aceitos, sem que o formato mude |
| Q2 / Q4 / F4 | compatível | aditivo no lado do consumidor |

**[R]** Manter `version: 3` em C1 e C2 e registrar C2 como *tightening* de v3 —
o formato não muda, o catálogo de diagnósticos muda. **[D a aprovar]** Se a
política do projeto for "toda recusa nova exige `schema_version` novo", então C2
vira v4 e a decisão muda de custo; isso é o item A3 da §10. O argumento técnico
para não bumpar: `orientation` já é campo do v3, já tem token fechado, já é
opcional, e a obrigação "conforme o perfil" já está escrita em P0-4L §4.1.

### 6.5 O que **não** é compatível, e por quê

| Se escolhida | O que quebra |
|---|---|
| Q1 = B (obrigatório em toda matriz) | documento pinado (94/94 sem o campo), fixtures tiny (33/33), `corpus` tied/untied, gerador v3, e todo manifesto já emitido por terceiros |
| Q1 = "(b) declarado" | nenhum teste quebra, mas a assurance `ArchitecturallyConfirmed` passa a significar "o documento concorda consigo mesmo"; a garantia é falsa e não detectável por teste |
| Q3 = B | qualquer documento com evidência incoerente; nenhum fixture atual (nenhum tem o campo), mas o dialecto escrito muda |
| Q3 = C | exigiria campo novo → v4 |
| Q2 = descartar | documento pinado perde o slot `output_head` na ponte |

---

## 7. Contrato da futura ponte

### 7.1 Pré-condições

A ponte recebe **prova de verificação**, não bytes nem um `Document` solto. Um
`Document` é público e construível; um `Report` também. O único jeito de a
precondição ser real é o verificador **cunhar** o token:

```rust
/// Prova de que um documento atravessou os planos que o tornam utilizável como
/// fatos. Não tem construtor público: só o verificador a emite.
pub struct VerifiedDocument<'a> {
    document: &'a Document,
    planes: PlanesPassed,   // schema, profile, source, content, binding
    binding: Option<BindingMode>,
}

impl PlanesPassed {
    /// `schema` + `profile` + `source` no mínimo; `content` e `binding` quando
    /// houver container, e sempre `binding = Required` nesse caso.
    pub fn supports_facts(&self) -> bool;
}
```

Pré-condições normativas:

1. `planes` contém `schema`, `profile` e `source` com **zero violações**.
2. Se a ponte for usada para um container — que é o caso de G-2 —, `planes`
   contém `content` e `binding`, e `binding == BindingMode::Required` com
   `summary.declared == true`. Um documento não vinculado não prova nada sobre o
   container.
3. O `Profile` é o derivado de `document.architecture.fingerprint` +
   `document.architecture.config`; a ponte o recomputa e exige igualdade com o
   que a verificação usou (ou aceita o perfil e valida a coerência slot a slot).
4. `fingerprint` registrado. Não há caminho alternativo.

### 7.2 Assinatura proposta

```rust
/// De onde vieram a orientação e os papéis de um `ArchitectureFacts`.
///
/// Existe para que `audit_entry` nunca batize de `ArchitecturallyConfirmed`
/// um fato derivado do próprio documento.
#[non_exhaustive]
pub enum FactsProvenance {
    /// Manifesto v1/v2 fornecido de fora do artefato (comportamento atual).
    ExternalManifest,
    /// Orientação e papéis vêm do perfil registrado, fixado em código.
    RegisteredProfile { fingerprint: String },
}

pub enum BridgeError {
    /// `fingerprint` sem perfil registrado.
    UnregisteredProfile { fingerprint: String },
    /// O documento não passou os planos necessários.
    DocumentNotVerified { missing: &'static str },
    /// Uso da ponte com container não vinculado.
    UnboundContainer,
    /// O documento declara uma orientação que o perfil não requer.
    OrientationContradiction {
        tensor: String,
        declared: WeightOrientation,
        required: WeightOrientation,
    },
    /// O documento declara um papel que o perfil não requer (não deve ocorrer
    /// depois do plano `profile`; é erro de uso).
    RoleContradiction { tensor: String, declared: Vec<String>, required: Vec<TensorRole> },
    /// Entrada sem slot no perfil: não há obrigação, logo não há fato.
    UncoveredTensor { tensor: String },
    /// Linha de `role_evidence` incoerente ao ser transportada (A6b, §4.11).
    IncoherentRoleEvidence { tensor: String, detail: String },
    /// Slot cuja classe admite orientação e para o qual o perfil não declara uma.
    ProfileIncomplete { slot: String },
}

impl ArchitectureFacts {
    /// Fatos de um documento **já verificado**. A orientação e os papéis vêm do
    /// perfil registrado; `Entry::orientation` é apenas conferida.
    ///
    /// `provenance` sai como `RegisteredProfile`; os dois caminhos `from_json`
    /// existentes continuam produzindo `ExternalManifest`.
    pub fn from_verified_document(
        document: &VerifiedDocument<'_>,
        profile: &Profile,
    ) -> Result<Self, BridgeError>;
}
```

`ArchitectureFacts` ganha `pub provenance: FactsProvenance` (`ExternalManifest`
nos dois caminhos `from_json` existentes; `RegisteredProfile` na ponte). Um
wrapper `BridgedFacts` seria redundante: a proveniência precisa estar visível
para `audit_entry`, que é quem decide a assurance. A assinatura fica, portanto,
mais próxima da proposta pela B3.1 §8.3 do que um tipo novo de retorno.

### 7.3 Fluxo conceitual

```
documento v3 ──verify(schema→profile→source→content)→ binding Required ─┐
                                                                        ▼
                                                          VerifiedDocument
                                                                        │
config ──resolve(fingerprint)──► Profile ───────────────────────────────┤
 (do documento, verificado contra o payload)                            ▼
                                              ArchitectureFacts::from_verified_document
                                                                        │
                              ┌─────────────────────────────────────────┤
                              ▼                                         ▼
                 expectativas por slot do perfil             cross-check do eco
                 (orientation, shape, roles,                 (entry.orientation)
                  index_axis, aliases, role_evidence)
                              │
                              ▼
                    ArchitectureFacts
                    (provenance = RegisteredProfile)
                              │
                              ▼
        resolve_vq_layout(reader, name, Some(&facts), /*allow_unverified=*/false)
                              │
                              ▼
        assurance = ProfileConfirmed  ⟺  proveniência do container == perfil
```

### 7.4 Fonte de verdade, campos preservados, derivados e não confiáveis

| Campo da expectativa | Fonte na ponte | Classificação |
|---|---|---|
| `name` | `Entry::name` (documento) | **preservado**; o conjunto de nomes é do artefato |
| `orientation` | `Slot::orientation` (perfil, código) | **derivado**; `Entry::orientation` só confere |
| `source_shape` | `Entry::shape[0..2]` quando rank 2 | **preservado**, e já conferido contra o shape físico da fonte pelo plano `source` |
| `roles` | `Slot::tensor_role` (perfil) mapeado por Q2 | **derivado** |
| `index_axis` | `Slot::index_axis` (perfil) | **derivado** |
| `aliases` | `Entry::aliases` (documento) | **preservado** (Q4) |
| `role_evidence` | `Entry::role_evidence` bruto (após F4), convertido por A6b | **preservado, não confiável** (Q3=A); a conversão valida coerência, não verdade |
| `facts.model_type` | `document.architecture.model_type` | **preservado**, e já igual ao do perfil por `architecture_mismatch` |
| `facts.rules` | `document.rules` | **preservado** |
| `facts.role_policy` | **V2** (ver §7.5) | **derivado** |
| `facts.identity` | `structural_fingerprint = true`, `payload_sha256 = true` | **derivado da verificação**, não do documento |
| `facts.entry_names` | nomes das entradas (documento) | **preservado** |
| `Entry::sha256`, `source_sha256` | não entram | **não confiáveis como fato de layout**: são identidade, e a verificação já as usou |
| `architecture.config` | não entra como fato | **não confiável**: é entrada do perfil, não obrigação |
| `provenance` do documento | não entra | hoje o `Document` já o descarta |
| `model.id/revision/license`, `model.files[]` | não entram | **não confiáveis** e fora do escopo (G-8) |

### 7.5 Rejeição de conflitos

| Conflito | Comportamento |
|---|---|
| `entry.orientation` presente e ≠ `Slot::orientation` | `OrientationContradiction` — **recusa**, não escolha |
| `entry.tensor_role` ≠ `Slot::tensor_role` | `RoleContradiction` (não deve ocorrer; prova que a ponte não recebeu documento verificado) |
| `entry.class/shape/dtype` ≠ slot | erro de uso (idem) |
| tensor sem slot (`rules.unknown_tensors = report`) | `UncoveredTensor` — a ponte não inventa orientação para um tensor que o perfil não descreve. **Item de aprovação A5** |
| slot com classe que admite orientação e sem `orientation` | `ProfileIncomplete` — falha de construção do perfil, detectada em teste, não em produção |
| linha de `role_evidence` incoerente (A6b) | `IncoherentRoleEvidence` |
| `binding != Required` ou `declared == false` | `UnboundContainer` |
| `absent` | **não** vira expectativa: descreve o que não existe (B3.1 invariante 5) |

### 7.6 Garantias oferecidas

1. `facts.expectations.len() == ` número de entradas com slot no perfil; nenhuma
   entrada é perdida em silêncio (as sem slot são recusadas, não omitidas).
2. Toda expectativa de matriz carrega a orientação que o **perfil registrado**
   exige, e não a que o documento afirma.
3. `resolve_vq_layout(..., Some(&facts), false)` retorna uma assurance de
   confirmação por perfil — `ProfileConfirmed` se A10 for aprovado,
   `ArchitecturallyConfirmed` com a ressalva documentada caso contrário —
   **somente** quando a proveniência do container é igual ao que o perfil exige;
   uma contradição é `Err` mesmo com `allow_unverified = true` (comportamento já
   existente em `audit_entry`).
4. A ponte é determinística: mesmas entradas ⇒ fatos iguais byte a byte
   (expectativas ordenadas por nome em ordem de bytes).
5. `F9` desaparece: a integração passa de `None, true` para `Some(&facts),
   false`.

### 7.7 Limites da garantia

1. **Não prova identidade do modelo.** `model.id/revision/license` são
   declarativos e `model.files[]` não é comparado (G-8); o `config.json` só tem
   identidade verificada quando fornecido (`v3.source.config_file_unverified`).
2. **Não prova fidelidade numérica.** G-5 continua bloqueado.
3. **Não prova integridade do par VQ.** G-1/G-3 continuam abertos: a ponte fecha
   a *autoridade* da orientação, não a *integridade* dos bytes.
4. **Matriz quadrada transposta com a orientação do perfil declarada** continua
   indistinguível pela forma; só um manifesto v1/v2 externo ou comparação
   numérica a distingue (§9.1).
5. **`role_evidence` continua não verificada**; a ponte a transporta como dado.
6. **A confirmação é do layout, não do papel.** Um papel suprido pelo perfil é
   `ManifestDeclared`, não `Agreement` — a proveniência do container diz
   `unknown` em 94/94 entradas do artefato pinado [F].

### 7.8 Arquiteturas não registradas

`profile::resolve` devolve `v3.profile.not_registered` (exit 2) antes de existir
documento verificado; a ponte nunca é chamada. Se for chamada com um perfil
estranho, `from_verified_document` recusa com `UnregisteredProfile` e **não cai
de volta** para `Entry::orientation`. O comportamento é deliberado: uma
arquitetura desconhecida não ganha fatos, e a orientação permanece sem garantia —
o que é diferente de "garantida como declarada".

### 7.9 O que a ponte não pode afirmar sobre o GPT-NeoX

A ponte pode produzir fatos para `hpsi-fp/gpt_neox/1` **apenas** quando:

- o `fingerprint` está registrado e o perfil deriva de `config` com as chaves
  consumidas presentes e tipadas;
- os 94 slots do perfil estão cobertos (ou o `unexpected/missing` foi resolvido);
- o plano `source`/`content` passou e o `binding` está `Required` e declarado;
- o perfil declara orientação para todo slot que a admite.

Ela **não** pode, e não deve, concluir:

- que o arquivo é o Pythia-70M de uma revisão específica;
- que os valores quantizados são fiéis;
- que o par VQ está íntegro;
- que "GPT-NeoX é suportado" além de "estes 94 nomes têm estes fatos de layout
  segundo o perfil registrado `gpt_neox/1`".

### 7.10 Encaixe no planejamento e no `SafeLoader`

A ponte fica **acima** do loader, não dentro dele. [F] O `SafeLoader` consome
apenas documento + container: `plan` usa `Entry::shape` para ancorar `Opaque` e
`Entry::class` para decidir o que é máscara (`loader.rs:730–910`), e não consulta
orientação nem fatos arquiteturais em nenhum portão. Consequências:

1. A ponte **não pode** mudar o comportamento do loader. Se ela fosse colocada
   como portão interno, o loader passaria a depender de fatos que nunca precisou
   e o contrato público de `SafeLoader::load*` mudaria sem necessidade.
2. Um tensor `quantize_vq` continua **não materializado** pelo loader (G-1):
   `plan.quantized` o registra e o par é lido depois pelo consumidor. A ponte
   descreve um tensor cujos bytes o loader deliberadamente não possui.
3. O único consumidor de orientação continua sendo `resolve_vq_layout`, que relê
   a proveniência do container. A ponte existe exatamente para que essa chamada
   receba `Some(&facts)` em vez de `None`.
4. O loader continua sendo o primeiro valor confiável do sistema (B3.1 §2.5); a
   ponte não promove documento a valor confiável, apenas restringe o que os
   fatos podem afirmar.

**[R]** Não alterar `LoaderLimits`, `Plan`, `LoadedTensor`, `LoadedModel` nem os
sete portões por causa de G-2. O escopo da ponte é `orientation.rs` +
`manifest_v3/profile.rs` + o ponto de chamada em `integration.rs`.

---

## 8. Testes de contrato exigidos

### 8.1 Parser v3 (`schema`)

| # | Teste | Tipo | Fixa |
|---|---|---|---|
| P1 | `orientation` aceito só em `matrix`; em `embedding_matrix` é `v3.schema.field_not_allowed` | negativo | §4.3, matriz classe×campo |
| P2 | token desconhecido continua `v3.schema.orientation` | **existente** (`S-orientation`) | inalterado |
| P3 | `role_evidence` com >64 entradas → `v3.schema.limit` | negativo | §8 |
| P4 | `role_evidence` não-array → `v3.schema.type` | negativo | §5.1 |
| P5 | (Q3-A + F4) `Entry::role_evidence` é **preservado como JSON bruto** e igual à entrada | positivo | F4 |
| P6 | (F4) `Document` preserva `model.id/revision/license` e `provenance` | positivo | F4 |
| P7 | aliases válidos não vazios preservados e expostos | positivo | Q4 |
| P8 | alias duplicado entre entradas continua recusado | **existente** (`N31`) | inalterado |
| P9 | campo desconhecido continua recusado | **existente** (`S-unknown-field`) | inalterado |

### 8.2 Dialecto / suíte dourada

| # | Teste | Tipo | Muda? |
|---|---|---|---|
| D1 | `the_catalogue_has_no_untested_code` (Rust) e `test_every_catalogue_code_is_produced_by_a_case` (Python) | mecânico | **muda só se C2 for aprovado** (71 → 72; +1 caso) |
| D2 | `every_case_matches_the_frozen_report` (Rust) e `test_case_matches_the_frozen_report` (Python) | regressivo | **os 74 existentes inalterados**; para C2, `golden-lines.json` ganha só a entrada do caso novo |
| D3 | `test_the_two_implementations_agree_case_by_case` | parity | inalterado (C1); atualizado com o caso novo (C2) |
| D4 | (C2) caso `orientation-mismatch`: `orientation` ≠ perfil ⇒ `v3.profile.orientation_mismatch` | negativo novo | fixa C2 |
| D5 | (C2) caso `orientation-omitted`: `orientation` ausente em matriz ⇒ **sem** violação | positivo novo | prova compatibilidade |
| D6 | `determinism`, `exit codes`, `findings never fail`, `only two downgradable` | regressivo | inalterados |
| D7 | `P2` (documento real, 94 tensores) | positivo | inalterado (0 `orientation` no documento) |

### 8.3 Perfil (Rust × Python)

| # | Teste | Tipo | Fixa |
|---|---|---|---|
| PR1 | todo slot de `matrix` do `gpt_neox/1` declara `orientation = linear_out_in`; `embedding_matrix` deriva de `index_axis` | positivo | Q1-C |
| PR2 | perfil derivado do config do Pythia idêntico em Rust e Python, **incluindo** `orientation` | parity | §8.6 |
| PR3 | `ProfileIncomplete` nunca dispara para `gpt_neox/1` (todos os slots que admitem orientação a declaram) | invariante | §7.5 |
| PR4 | perfil de arquitetura sem orientação declarada não produz fatos (ponte recusa) | negativo | §7.8 |

### 8.4 Ponte (`ArchitectureFacts::from_verified_document`)

| # | Teste | Fixa |
|---|---|---|
| B1 | documento pinado do Pythia + perfil ⇒ 94 expectativas, `output_embedding` e `embedding_table` preservados | Q2, Q4, invariante 1 |
| B2 | `resolve_vq_layout(reader, "gpt_neox.embed_in.weight", Some(&facts), false)` ⇒ confirmação por perfil (A10), sem `allow_unverified` | G-2, F9 |
| B3 | a mesma chamada com a proveniência adulterada para `conv1d_in_out` ⇒ **falha**, mesmo com `allow_unverified = true` | §3.6 |
| B4 | documento com `orientation: conv1d_in_out` numa matriz `linear_out_in` ⇒ `OrientationContradiction`, sem fatos | Q1-C1 |
| B5 | fixture atado (`corpus/manifest-tied.json`): `absent` não vira expectativa; o head não aparece | invariante 5 |
| B6 | fixture não atado: 34 expectativas, `output_embedding` presente | Q2 |
| B7 | determinismo: duas chamadas ⇒ fatos iguais byte a byte | invariante 4 |
| B8 | documento que não passou o plano `profile` não pode cunhar `VerifiedDocument` | pré-condição |
| B9 | container com `binding != Required` ⇒ `UnboundContainer` | pré-condição 2 |
| B10 | tensor com `unexpected_tensor` reportado (regra `report`) ⇒ `UncoveredTensor` | A5 |
| B11 | `role_evidence` transportada idêntica (A6b) e linha incoerente ⇒ recusa; (A6a) expectativa vazia e `Entry` preservado | Q3 |
| B12 | `TensorRole::OutputEmbedding` não entra no caminho `matvec` e não é `is_projection()` | Q2 |
| B13 | todo token de papel do v3 tem mapeamento, sem pânico e sem mapeamento silencioso | Q2 |

### 8.5 Integração

| # | Teste | Fixa |
|---|---|---|
| I1 | `integration_b26` completa continua verde com a ponte (24 testes) | nenhuma regressão |
| I2 | a integração deixa de passar `None, true`; uma asserção verifica que `allow_unverified` não é usado no caminho | F9 fechado |
| I3 | container cujo documento tem orientação contraditória é recusado **na ponte**, antes de o kernel ler o par | defesa em profundidade |
| I4 | fixture tiny (`bound.hpsi` + `manifest-clean.json`) atravessa a ponte com 33 expectativas | compatibilidade |
| I5 | Pythia real (`pythia94.hpsi` + `manifest-v3.json`) atravessa com 94 expectativas (skip se o artefato não existir) | B1 no artefato real |
| I6 | carga sem `allow_unverified` e sem manifesto externo continua **recusando** o uso de layout como confirmado (nada muda no `SafeLoader`) | não relaxar |

### 8.6 Paridade

| # | Teste | Fixa |
|---|---|---|
| R1 | `manifest_v3.py` deriva exatamente as mesmas orientações por slot que `profile.rs` | Q1-C, F2 |
| R2 | o parser Python preserva `role_evidence` e `model` (F4) com a mesma forma que o Rust | Q3-A, F4 |
| R3 | `TENSOR_ROLES` do auditor inclui `output_embedding` e `ROLE_ORIENTATIONS` o mapeia por `index_axis` | Q2 |
| R4 | `tests/fixtures/embedding_layout_cases.json` ganha casos de `output_embedding` (axis 0 e 1), lidos pelos dois suites | Q2 |
| R5 | `tests/fixtures/identity_alias_cases.json` ganha um caso positivo com `output_embedding` e alias | Q2, Q4 |
| R6 | os 74 dourados continuam 74/0 em Rust e Python | regressivo |

### 8.7 Segurança

| # | Teste | Fixa |
|---|---|---|
| S1 | documento + container forjados coerentemente: a ponte **não** afirma identidade de modelo; o relatório diz o que é fato de layout e o que é declaração | §7.7 |
| S2 | mutação de `orientation` no documento (B4) recusada sem exceção e sem pânico | Q1-C1 |
| S3 | mutação de `weight_orientation` na proveniência (B3) recusada mesmo com `allow_unverified` | §7.6(3) |
| S4 | `VerifiedDocument` não é construível fora do verificador (teste de compilação `compile_fail` ou ausência de construtor público) | pré-condição |
| S5 | `role_evidence` gigante (64 linhas de 1 KiB) não causa alocação desproporcional | limite §8 |
| S6 | fuzz `manifest_v3` e `manifest_v3_container` continuam verdes com o campo preservado | F7/B3.2 |
| S7 | `allow_unverified = true` não abre caminho para papel de tabela no kernel (regressão de `resolve_vq_layout`) | G-2 |

### 8.8 Testes existentes: mudam ou permanecem

**Permanecem inalterados** (e são a prova de compatibilidade):

- os 74 casos dourados e `golden-lines.json`: nenhum fixture declara `orientation`
  ou `role_evidence`, e o único caso que toca `aliases` é o negativo `N31`
  (`alias` igual ao `name`);
- `crates/hpsi-ops/tests/orientation_contract.rs` (orientação da proveniência e
  assurance) — nenhuma mudança de comportamento;
- `crates/hpsi-ops/tests/role_resolution.rs` (política V1/V2) — V2 já existe;
- `crates/hpsi-ops/tests/integration_b26.rs` e `integration_g9.rs` — só o ponto
  de chamada da integração muda, não as asserções;
- `crates/hpsi-ops/tests/manifest_v2.rs`, `tests/test_architecture_oracle.py`,
  `tests/fixtures/manifest_v3/golden/smollm2-v2.json` — v2 congelado;
- `tests/test_identity_alias_parity.py` e `fixtures/identity_alias_cases.json` —
  o código de teste permanece; o fixture ganha **casos novos** (R5), sem alterar
  os existentes;
- `tests/fixtures/embedding_layout_cases.json` — ganha casos novos (R4).

**Mudam** (somente se as decisões correspondentes forem aprovadas):

| Arquivo | Mudança | Gatilho |
|---|---|---|
| `crates/hpsi-ops/src/orientation/manifest_v3/codes.rs` | +1 código | Q1-C2 |
| `tests/fixtures/manifest_v3/suite/cases.json` + `golden-lines.json` | +1 caso | Q1-C2 |
| `crates/hpsi-ops/src/orientation/manifest_v3/profile.rs` | +`Slot::orientation` | Q1 |
| `tools/manifest_v3.py` (`profile_slot`/`derive_gpt_neox`) | +`orientation` | Q1 |
| `crates/hpsi-ops/src/orientation.rs` | `TensorRole::OutputEmbedding`, `ArchitectureFacts.provenance`, `from_verified_document` | Q1, Q2 |
| `crates/hpsi-ops/src/orientation/manifest_v3/schema.rs` | guarda `role_evidence` (F4); preserva `model.id/revision/license` e `provenance`; atualiza o literal de `Entry` em `attention_mask.rs` (teste) | Q3-A / F4 |
| `tools/manifest_v3.py` (`parse_entry`) | idem | Q3-A |
| `tools/audit_hpsi_container.py` | `TENSOR_ROLES`/`ROLE_ORIENTATIONS` | Q2 |
| `crates/hpsi-ops/src/integration.rs` | `None, true` → `Some(&facts), false` | ponte |

---

## 9. Riscos residuais

### 9.1 Riscos que a ponte **não** fecha

| # | Risco | Por quê | Mitigação futura |
|---|---|---|---|
| R1 | Matriz quadrada transposta | `[n,n]` é idêntica nas duas orientações; o perfil só diz `linear_out_in`, não prova que o import não transpusesse | comparação numérica contra os pesos originais (G-5) ou manifesto v1/v2 externo |
| R2 | Substituição do par VQ | nenhum digest do par (G-3) | G-3, depois G-1 |
| R3 | Identidade do checkpoint | `model.files[]` não comparado (G-8); `license` não comparado (F8) | G-8/F8 |
| R4 | `config.json` não fornecido | `v3.source.config_file_unverified` é achado, não violação | exigir o arquivo no fluxo de auditoria |
| R5 | `role_evidence` não verificável | `module`/`module_class` não existem no artefato | nenhum caminho; manter descritivo (Q3-A) |
| R6 | Perfil é conhecimento de código | se o literal do perfil estiver errado, todos os fatos herdam o erro | teste PR1 + revisão do perfil; um erro de perfil é um erro de produto, não de artefato |
| R7 | `unexpected_tensor` com regra `report` | documento pode descrever tensor sem slot | A5: a ponte recusa (recomendado) |

### 9.2 Riscos de implementação da ponte

| # | Risco | Controle |
|---|---|---|
| I1 | A ponte recebe um `Document` não verificado | `VerifiedDocument` sem construtor público (S4) |
| I2 | `ManifestIdentity` reinterpretada | documentar e testar que `identity.verified()` só é verdadeiro quando `profile`+`source` passaram; A4 |
| I3 | Assurance inflacionada | `FactsProvenance` + `ProfileConfirmed` (A10); teste B2/B3 |
| I4 | Ordem não determinística | ordenar por nome; teste B7 |
| I5 | Perda de entradas | recusar tensor sem slot; teste B10; invariante 1 |
| I6 | Parser duplicado diverge | teste R1/R2 (perfil e F4 nos dois lados) |

---

## 10. Decisões que precisam de aprovação humana

Nenhuma destas pode ser resolvida por implementação. A recomendação está
indicada; a coluna "custo de recusar" diz o que fica aberto.

| # | Decisão | Recomendação | Custo de recusar |
|---|---|---|---|
| **A1** | Q1 = C (perfil declara orientação; ponte a exige) | **aprovar** | G-2 fica bloqueado; F1 continua aberto |
| **A2** | Q1-C1 (só ponte, dialecto intacto) vs **C2** (verificador compara eco) | **C1 agora, C2 em seguida** | C1 sozinho mantém `manifest-verify` aceitando a mutação da §3.6 |
| **A3** | C2 exige novo `schema_version`? | **não** (formato não muda; só o catálogo) | se exigir, C2 vira v4 e o custo sobe |
| **A4** | Ponte usa `role_policy = V2` + `identity = verified` | **aprovar** | sem isso, as 94 entradas com `tensor_role: unknown` entram em `role_conflict` e a ponte é inutilizável no artefato pinado (V1: `expectation.roles.contains(&Unknown)` é falso → `Err`) |
| **A5** | Tensor sem slot com `unknown_tensors: report` | **recusar** (`UncoveredTensor`) | aceitar exigiria inventar orientação, o que §7.1 proíbe |
| **A6** | Como a ponte transporta `role_evidence`? | **A6b**: converter com `RoleEvidence::from_json` e recusar linha incoerente (validação de consumidor) | A6a deixa a expectativa sem a associação; sem decidir, `Entry` guarda bruto e a ponte não sabe o que fazer |
| **A7** | Q3 = A + F4 (preservar sem validar) | **aprovar** | manter o descarte atual obriga a ponte a reler JSON cru (como a integração já faz para `model`) |
| **A8** | Q2 = variante `OutputEmbedding` | **aprovar** | a ponte não atravessa o documento pinado |
| **A9** | Q4 = carregar aliases sem criar expectativas | **aprovar** | caso atado perde a associação nome→papel |
| **A10** | `OrientationAssurance::ProfileConfirmed` (variante nova) vs reutilizar `ArchitecturallyConfirmed` | **variante nova** | reutilizar mantém o rótulo, mas sobrestata a garantia; exigiria doc-comment explícito |
| **A11** | Ordem de implementação: F7 → G-9 (feito) → Q1-C1/Q2/Q3-A/Q4 → ponte → C2 → G-3/G-1 | **aprovar** | implementar a ponte antes das decisões repete o erro que B3.1 §10.3 evitou |

---

## 11. Propostas de semântica (texto para o contrato)

Formulações curtas, prontas para serem copiadas para o contrato ou para o
doc-comment que as implementa. Cada uma corresponde a uma decisão da §10.

| # | Proposta | Estado |
|---|---|---|
| **S1** (Q1-C1) | “Quando o perfil registrado declara `orientation` para um slot, esse é o layout que a arquitetura exige para o tensor daquele slot. Um consumidor que constrói fatos arquiteturais MUST derivar a orientação do perfil e MUST NOT derivá-la de `Entry::orientation`.” | recomendada |
| **S2** (Q1-C1) | “Se o documento declarar `orientation` e o valor divergir do que o perfil exige, o consumidor MUST recusar a construção de fatos. A ausência do campo não é erro: o perfil é a obrigação, o documento é o eco.” | recomendada |
| **S3** (Q1-C2) | “Um documento v3 cujo `orientation` declarado diverge do perfil é `v3.profile.orientation_mismatch` (violação, saída 1). A ausência do campo não é violação.” | **condicionada a A2/A3** |
| **S4** (Q3) | “`role_evidence` é informativo. Um verificador v3 MUST NOT recusar um documento por causa do conteúdo de `role_evidence`, e um consumidor que o transporte MUST NOT apresentá-lo como evidência verificada.” | recomendada |
| **S5** (Q2) | “`output_embedding` é o papel de uma tabela de saída materializada: exige `index_axis`, implica o layout pelo eixo indexado e MUST NOT ser tratado como papel de projeção por nenhum kernel.” | recomendada |
| **S6** (Q4) | “`aliases` nomeiam o mesmo parâmetro que o `name`; MUST NOT gerar expectativas distintas e MUST NOT ser usado como chave de busca de fatos.” | recomendada |
| **S7** (ponte) | “Fatos arquiteturais de um documento v3 MUST ser derivados do perfil registrado e de um documento verificado, e MUST NOT ser derivados de metadados declarados. Conflito é recusa, nunca precedência.” | recomendada |
| **S8** (arquitetura desconhecida) | “Uma arquitetura sem perfil registrado não produz fatos; a orientação permanece sem garantia, e essa ausência MUST ser explícita em vez de preenchida pelo documento.” | recomendada |

---

## 12. Consequências para o dialecto, em uma tabela

| Item | Efeito da recomendação |
|---|---|
| `format` / `version` | inalterados (`hpsi-architecture-manifest`, `3`) |
| Campos do documento | nenhum campo novo, nenhum removido, nenhuma obrigatoriedade nova |
| Significado de `orientation` | passa a ser "eco opcional de uma obrigação do perfil" (já era a intenção de P0-4L §4.1/§5.3) |
| Significado de `role_evidence` | inalterado: informativo |
| Catálogo de códigos | **71 → 72** apenas se C2 for aprovado |
| `schema_version` | **3** (recomendado); ver A3 |
| Formato físico v0.1 | intocado |
| Fixtures normativas | nenhuma edição; só casos novos |
| Paridade Rust/Python | exigida no perfil (orientação), no parser (F4) e no vocabulário de papéis (Q2) |

---

## 13. Encerramento

**Nada de G-2 foi implementado.** Nenhuma linha de `crates/`, `apps/`, `tools/`,
`fuzz/`, `.github/`, `specs/` ou `docs/format-v0.1.md` foi alterada. Nenhuma
fixture normativa foi modificada. Nenhum `schema_version`, código de erro,
contrato de v1/v2/v3 ou `ArchitectureFacts` foi tocado. O único artefato novo é
este relatório; o único diretório novo é `.tmp-phase4/phaseB34/` (evidência, não
rastreado).

Este relatório é exclusivamente documental: não altera contrato normativo, não
muda veredito de nenhum documento existente e não cria obrigação para produtor
algum. Verificado antes do commit: `git diff` e `git diff --cached --stat`
vazios, e `git diff --cached --name-only` listando apenas este arquivo.

**Próximo passo:** revisão humana das decisões A1–A11. A ordem recomendada de
implementação, se aprovada, é: Q1-C1 + Q2 + Q3-A/F4 + Q4 (todos sem mudança de
dialecto) → ponte → Q1-C2 (com o código 72) → G-3 → G-1. Runtime, `matvec` e B3.5
não foram iniciados e não devem começar antes da ponte.
