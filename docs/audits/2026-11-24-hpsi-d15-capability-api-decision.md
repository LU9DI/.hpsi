# HPSI v0.2 — D-15: auditoria da API pública e isolamento Lookup / Projection

**Data:** 2026-11-24
**Fase:** D-15 (auditoria e decisão; **nenhuma implementação**)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada e de saída:** `b083297343cfed13af202e81a6220597a9f06118`
**Relatório base:** `docs/audits/2026-11-24-hpsi-b35i-d12-lookup-projection-contract.md`
(670 linhas) — lido integralmente
**Natureza:** documental. Nenhuma linha de `crates/`, `apps/`, `tools/`, `tests/`,
`fuzz/`, `specs/`, fixtures ou `docs/format-v0.1.md` foi alterada.

**Veredito do gate: `D15_READY_FOR_OWNER_DECISION`** — §9, com as condições de §9.2
e **sem autorizar implementação**.

Marcas: **[F]** fato medido nesta fase; **[D]** decisão; **[R]** recomendação;
**[H]** inferência declarada.

---

## 0. Gate

### 0.1 Gate inicial (verificado, não presumido)

| # | Item | Esperado | Encontrado | Estado |
|---|---|---|---|---|
| 1 | Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| 2 | HEAD | `b083297` | `b083297343cfed13af202e81a6220597a9f06118` | **confere** |
| 3 | Índice vazio | `git diff --cached` vazio | 0 linhas | **confere** |
| 4 | Árvore rastreada limpa | 0 modificações | 0 | **confere** |
| 5 | Untracked | 72 caminhos | **72** (`git ls-files -o --exclude-standard --directory`) | **confere** |
| 6 | Commits anteriores | `b083297`, `db03ae7`, `dd85569`, `8c27347`, `408ea66` | idem, na ordem | **confere** |
| 7 | Relatório B3.5I presente | sim, íntegro | `docs/audits/2026-11-24-hpsi-b35i-d12-lookup-projection-contract.md`, 670 linhas | **confere** |
| 8 | Código alterado desde B3.5I | nenhum | HEAD **é** o commit de B3.5I; árvore rastreada limpa | **confere** |
| 9 | `resolve_vq_lookup_layout`, `LookupLayout`, `ProjectionLayout` implementados? | não | **0 ocorrências** em `crates/`, `apps/`, `tests/`, `fuzz/`, `tools/` | **confere** |

Nenhuma divergência de estado. A missão prosseguiu sem correção automática.

### 0.2 Sobre a contagem de untracked (72 vs 70) — reconciliada, não é divergência

| Comando | Resultado | Observação |
|---|---|---|
| `git ls-files -o --exclude-standard --directory \| wc -l` | **72** | o comando usado por B3.5H e B3.5I, e o que o enunciado cita; **confere** |
| `git status --porcelain=v1 \| grep -c '^??'` | 70 | `git status` **suprime** `.pytest_cache/` e `.venv-capture/` porque cada um contém um `.gitignore` com `*`, e todos os seus arquivos são ignorados; os dois diretórios continuam listados pelo `ls-files -o` como entradas de diretório |
| `git check-ignore -v .pytest_cache .venv-capture` | sem saída | não são ignorados pelas regras do repositório; a supressão é do `status` sobre diretório cujo conteúdo é integralmente ignorado |

**Conclusão [F]:** os dois números medem a mesma árvore por métodos diferentes. Os
72 caminhos do enunciado existem e estão preservados; nenhum foi removido, movido
ou editado por esta fase (a única adição é `.tmp-phase4/phaseD15/`, §0.5, como nas
fases anteriores).

### 0.3 Confirmação de que nenhum código mudou desde B3.5I

| Verificação | Resultado |
|---|---|
| `git rev-parse HEAD` | `b083297…` = commit documental de B3.5I [F] |
| `git diff --stat` (rastreados) | vazio [F] |
| `git diff --cached --stat` | vazio [F] |
| `git show --stat b083297` | 1 arquivo, 670 inserções, só o relatório B3.5I [F] |
| `git tag -l` | vazio [F] |
| evidência das fases anteriores | `.tmp-phase4/phaseB35i/`, `.tmp-phase4/phaseB35h/`, `.tmp-phase4/phaseB35r/` presentes [F] |

Não houve alteração de `resolve_vq_layout`, de `HpsiVqLayout`, de
`EmbeddingBinding` ou do executor desde B3.5I: não houve **nenhum** commit desde
B3.5I.

### 0.4 Linha de base reexecutada nesta fase (antes de qualquer decisão)

| Suíte | Resultado |
|---|---|
| `kernel_admission` | **6 passed** [F] |
| `orientation_contract` | **52 passed** [F] |
| `role_resolution` | **9 passed** [F] |
| `embedding_contract_e2e` | **11 passed** [F] |
| `identity_alias_contract` | **16 passed** [F] |
| **Subtotal (as cinco suítes de §5.1 de B3.5I)** | **94 passed, 0 failed** [F] |
| `integration_b26` (não estava em §5.1; é regressão de §5.3) | **24 passed, 0 failed** [F] |

Execução `cargo test --offline`, sem download de dependências. As 94 asserções de
projeção de B3.5I continuam verdes; as 24 de `integration_b26` provam que o
caminho de produção **constrói** um `HpsiVqExecutor` a partir do layout da tabela
de embedding (§1.6, F-1b).

### 0.5 Evidência produzida nesta fase

| Artefato | Conteúdo |
|---|---|
| `.tmp-phase4/phaseD15/baseline-suites.log` | as cinco suítes de projeção (94 testes) |
| `.tmp-phase4/phaseD15/integration_b26.log` | `integration_b26` (24 testes) |
| `.tmp-phase4/phaseD15/README.md` | o que foi medido e como |

Nada além disso. Nenhum diretório pré-existente foi tocado.

---

## 1. Mapa completo da API

### 1.1 Os cinco tipos e a superfície pública de cada um

| Item | Sítio | Superfície pública | Observação |
|---|---|---|---|
| `HpsiVqLayout` | `vq.rs:1301-1307` | struct `pub`, **5 campos `pub`**, `Debug + Clone + Copy` (sem `PartialEq`) | `mod vq` é privado, mas o tipo é reexportado na raiz (`lib.rs:57`) |
| `HpsiVqExecutor<'a>` | `vq.rs:1334-1343` | `pub`; `new` (`:1345`), `matvec_rows` (`:1485`), `lookup_rows` (`:1563`) | **um único tipo com as duas capacidades** |
| `ResolvedVqTensor` | `orientation.rs:2525-2527` | `pub struct`, campo **`pub layout: HpsiVqLayout`**, `pub facts` | devolvido por `resolve_vq_layout` |
| `resolve_vq_layout` | `orientation.rs:2547` | `pub fn`, reexportada (`lib.rs:48`) | único construtor de `HpsiVqLayout` a partir de proveniência |
| `EmbeddingBinding` | `integration.rs:470-500` | `pub struct`, **16 campos `pub`**, `Debug + Clone + PartialEq + Eq`; `layout()` (`:503`), `row_bytes()` (`:514`), `confirm_digests()` (`:710`); `verify` é privada (`:518`) | único construtor é `ExperimentalIntegration::open_*` |
| `ExperimentalIntegration` | `integration.rs:1009` | `pub`; `open_path` `:1041`, `open_owned` `:1092`, `open_source` `:1132`; `binding()` `:1262`; `embedding_executor()` `:1286`; `lookup_embeddings()` `:1302` | `embedding_executor` devolve `HpsiVqExecutor` **já construído** |
| `VqMatrixView<'a>` | `vq.rs:1116-1124` | `pub`; `new` (`:1125`), `matvec` (`:1170`) | kernel cru: `(rows, cols, k, codebook, selectors)` |
| `VqMatrix` | `vq.rs:287` | `pub`; `encode`, `view` (`:1031`) | encode a partir de pesos densos |
| funções livres | `vq.rs:1686`, `:1698` | `matvec_hpsi_rows(reader, layout, …)`, `lookup_hpsi_rows(reader, layout, …)` | ambas constroem `HpsiVqExecutor::new` internamente |

**Caminhos públicos reais** [F]: `hpsi_ops::HpsiVqLayout` (raiz),
`hpsi_ops::ResolvedVqTensor.layout`, `hpsi_ops::EmbeddingBinding` (raiz **e**
`hpsi_ops::integration::EmbeddingBinding`, porque `pub mod integration`,
`lib.rs:6`), `hpsi_ops::ExperimentalIntegration`, `hpsi_ops::HpsiVqExecutor`,
`hpsi_ops::VqMatrixView`, `hpsi_ops::{matvec,lookup}_hpsi_rows`.

### 1.2 Consumidores de `EmbeddingBinding::layout()`

| Consumidor | Sítio | Escopo |
|---|---|---|
| `ExperimentalIntegration::open_source` | `integration.rs:1184` | interno ao crate |
| `ExperimentalIntegration::embedding_executor` | `integration.rs:1287` | interno ao crate |
| testes | **nenhum** [F] | `grep -rn "\.layout()" crates apps tests` devolve só as duas linhas acima |
| exemplos | **nenhum** [F] | idem |
| CLI (`apps/hpsi-cli`) | **nenhum** [F] | importa só tipos de orientação/audit (`src/orientation.rs:14-17`) |
| fuzz | **nenhum** [F] | usa `resolve_vq_layout` diretamente (`fuzz_ops_vq.rs:13,42-60`) |

Consequência [F]: restringir `layout()` a `pub(crate)` **não quebra nenhum
consumidor dentro do repositório**. O custo é exclusivamente de contrato público.

### 1.3 Consumidores de `HpsiVqLayout` e do construtor do executor

| Categoria | Sítios | Detalhe |
|---|---|---|
| **Construções literais** de `HpsiVqLayout` | **18** [F] | `orientation.rs:2635` (resolvedor), `integration.rs:504` (`layout()`), `orient_tests.rs:533` (unit test interno); exemplos: `audit_reconstruction.rs:339`, `lookup_bench.rs:73,433`, `lookup_cases.rs:259`, `vq_benchmark.rs:280`; testes: `direct_vq.rs:398`, `embedding_contract_e2e.rs:298`, `identity_alias_contract.rs:349`, `lookup_kernel.rs:166,461,510`, `lookup_precision.rs:91,277,577`, `orientation_contract.rs:198`, `reconstruction_regression.rs:160` |
| **Chamadas** a `HpsiVqExecutor::new` | **43** [F] | 29 em testes de integração, 6 em exemplos, 3 no alvo de fuzz, 5 em `src/` (2 em `integration.rs`, 1 em `orient_tests.rs`, 2 nas funções livres `vq.rs:1693,1704`) |
| `matvec_rows` | **13 chamadas** [F] | `direct_vq` (3), `vq_benchmark` (2), `audit_reconstruction` (1), `embedding_contract_e2e` (1), `identity_alias_contract` (1), `orientation_contract` (1), `reconstruction_regression` (1), `orient_tests` (1), `vq.rs:1693` (função livre), `fuzz_ops_vq` (1) |
| `lookup_rows` | **36 chamadas** [F] | `lookup_precision` (22), `lookup_kernel` (9), `lookup_bench` (2), `lookup_cases` (1), `integration.rs:1356` (1), `vq.rs:1704` (função livre) |

Os 18 sítios de construção concentram-se em **5 helpers**: `Container::new`
(`lookup_kernel.rs:136-175`), `fixture`/`Fixture` (`lookup_precision.rs:52-101`), a
função `layout()` de `lookup_bench.rs:72-80`, o `layout()` do `EmbeddingBinding` e
o literal do resolvedor.

**Nuance que reduz o custo real de migração [F]:** as 43 chamadas não são 43
decisões independentes. Elas funilam em poucos helpers: `Container::new` em
`lookup_kernel.rs:136-175`, `fixture`/`Fixture` em `lookup_precision.rs:52-101`, a
função `layout()` de `lookup_bench.rs:72-80` e o `layout()` de
`EmbeddingBinding`. Mudar o **tipo do campo** nesses helpers resolve a maior parte
dos sítios.

### 1.4 O que o executor valida — e o que ele **não** valida

`HpsiVqExecutor::new` (`vq.rs:1345-1480`) verifica [F]:

| Verificação | Sítio |
|---|---|
| `rows != 0`; forma dos seletores por linha | `:1353-1356` |
| codebook: `F32`, rank 3, `[k,16,8]`, `logical_nbytes`, leitura bloco a bloco, finitude | `:1358-1414` |
| índices: `Opaque`, rank 1, `dimensions[0] == logical_nbytes == rows×k×(cols/8)/2` | `:1419-1434` |
| partição de blocos contígua e alinhada por linha, cobrindo `rows` | `:1438-1476` |

**Não valida** [F]: papel (`tensor_role`), proveniência, `logical_shape`,
orientação, identidade, digests, `ArchitectureFacts`, `EmbeddingBinding`. O
executor é **estrutural**, não semântico — e é exatamente por isso que ele aceita
o layout da tabela de embedding (§1.5).

### 1.5 F-1 revisado: quatro caminhos, não um

B3.5I mediu F-1 como a exposição de `EmbeddingBinding::layout()`. A inspeção
completa mostra **quatro** caminhos independentes para usar a tabela de embedding
como autorização de `matvec`.

| # | Caminho | Evidência | Fecha com A1 (`layout()` → `pub(crate)`)? |
|---|---|---|---|
| **F-1a** | `EmbeddingBinding::layout()` devolve `HpsiVqLayout` | `integration.rs:503-511` | **sim** |
| **F-1b** | `ExperimentalIntegration::embedding_executor()` devolve um `HpsiVqExecutor` **já construído** a partir da tabela; `matvec_rows` está no mesmo tipo | `integration.rs:1286-1297`; uso em `examples/integration_evidence.rs:641`; construção bem-sucedida provada por `integration_b26` (24/24 verdes) | **não** |
| **F-1c** | `HpsiVqLayout` tem 5 campos `pub` e `Copy`: qualquer chamador monta o layout da tabela com 2 ids lidos de `reader.tensor(..)` e as dimensões do documento | `vq.rs:1301-1307`; `ModelReader::tensor` é `pub` (`hpsi-format/src/reader.rs:158`) | **não** |
| **F-1d** | `VqMatrixView::new(rows, cols, k, codebook, selectors)` + `matvec` é público e não passa por layout nenhum; `ModelReader::read_block`/`read_block_into` são públicos | `vq.rs:1116-1170`; `reader.rs:187,205`; `README.md:622` | **não** |

Além disso, os **16 campos `pub`** de `EmbeddingBinding` (`integration.rs:471-499`)
permitem reconstruir o layout a partir do binding em cinco linhas, mesmo sem
`layout()` [F].

**Consequência [F]:** F-1a é o caminho mais curto, não o único. Qualquer decisão que
trate apenas F-1a deixa F-1b e F-1c abertos dentro do próprio crate, e F-1d aberto
por desenho do kernel (Feature 002).

### 1.6 A assimetria real entre os dois resolvedores

| Propriedade | `resolve_vq_layout` (projeção) | Observação |
|---|---|---|
| Papel | aceita projeção; `Unknown` sob assurance; **recusa `EmbeddingTable`** | `orientation.rs:2594-2603` |
| Tipo de retorno | `ResolvedVqTensor { pub layout: HpsiVqLayout, … }` | o layout devolvido **é** a autorização de matvec |
| Consumidores legítimos | `fuzz_ops_vq.rs` (matvec), testes de contrato, nenhum em produção | [F] |

Ou seja: **o único caminho legítimo hoje para obter um `HpsiVqLayout` que
autorize `matvec` é `resolve_vq_layout`.** O defeito não está no resolvedor — está
em os *valores* de layout serem, ao mesmo tempo, dados públicos e autorização, e
em a tabela de embedding conseguir produzir um por três atalhos (F-1a/b/c).

### 1.7 Limite do mapa de consumidores

| Universo | Cobertura |
|---|---|
| Repositório (workspace + `fuzz/` + exemplos + testes + CLI + Python) | **inventariado por símbolo** [F] |
| Consumidores externos | **não inventariáveis offline** [H]. `git tag -l` vazio, versão `0.1.0`, sem artefato de release no repositório; publicação em crates.io não é verificável sem rede e não foi tentada |

---

## 2. Alternativa A — restringir a API existente

### 2.1 A1: `EmbeddingBinding::layout()` → `pub(crate)`

| Dimensão | Medição |
|---|---|
| Consumidores afetados | **2**, ambos internos [F] (§1.2) |
| Consumidores externos no repositório | **0** [F] |
| Quebra de API | **sim**: remoção de um método de um tipo público reexportado (`lib.rs:22`) |
| Alterações necessárias | 0 (os dois sítios já estão no crate) |
| APIs internas preservadas | sim: `pub(crate)` mantém `open_source` e `embedding_executor` funcionando |
| Risco de contorno por outros construtores | **alto**: F-1b, F-1c e F-1d continuam abertos (§1.5) |

**Veredito A1 [F]:** fecha F-1a e **só** F-1a. A propriedade exigida — "um layout
obtido por lookup não serve como autorização de projection/matvec" — continua
falsa, porque o layout continua fabricável a partir de campos públicos e porque o
próprio binding entrega um executor pronto.

### 2.2 A2: A1 + restringir campos públicos

| Item | Efeito |
|---|---|
| `HpsiVqLayout` com campos privados | quebra as **18** construções literais (§1.3); exige construtor público — e um construtor público **reabre** a fabricação, tornando a restrição cosmética |
| `EmbeddingBinding` com campos privados | quebra `examples/integration_evidence.rs:205-219` (leitura de `name/rows/cols/codebook_count/…`); exige acessores, e os acessores devolvem os mesmos números, então F-1c continua resolvível por quem tem os acessores |
| Executor | `HpsiVqExecutor::new(reader, HpsiVqLayout)` continua público e aceitando qualquer layout montado |

**Veredito A2 [F]:** aumenta a quebra de API e **não** aumenta a garantia. Restringir
campos sem um tipo de capacidade separado apenas muda o nome da função que
fabrica o layout.

### 2.3 A3: A2 + mudar o retorno de `embedding_executor()`

| Item | Efeito |
|---|---|
| Necessidade | para fechar F-1b é preciso um tipo de executor que **não** exponha `matvec_rows` — isto é, o embrião da alternativa B |
| Consumidores afetados | `examples/integration_evidence.rs:641` (só mede init; `std::hint::black_box`) [F] |
| Consequência | A3 converge para B, sem os tipos de layout; o resultado é um executor de lookup construído a partir de um `HpsiVqLayout` público, que continua servindo de autorização de matvec em outro sítio |

### 2.4 Veredito da alternativa A

**A não satisfaz o objetivo, em nenhuma de suas variantes** [F]. Ela reduz a
superfície (A1 é barata e correta como parte de uma solução), mas deixa a
autorização alcançável por **F-1b** e **F-1c** dentro do crate e por **F-1d** no
kernel. Como a missão proíbe explicitamente aceitar "verificações redundantes"
enquanto o tipo permitir fabricar a autorização, **A só pode ser recomendada como
componente de B, nunca como decisão isolada**.

---

## 3. Alternativa B — tipos distintos por capacidade

### 3.1 Desenho proposto (esboço, não implementação)

```rust
// hpsi-ops/src/orientation.rs (ou vq.rs) — campos privados, sem construtor público
pub struct ProjectionLayout {
    codebook_tensor_id: u32,
    indices_tensor_id: u32,
    rows: usize,
    cols: usize,
    codebook_count: usize,
}
impl ProjectionLayout {
    pub(crate) fn new(/* … */) -> Self { /* só o crate cunha */ }
    pub fn rows(&self) -> usize { self.rows }     // leitura, não cunhagem
    pub fn cols(&self) -> usize { self.cols }
    // sem `From`, sem `Into`, sem `Deref`, sem `as_*`
}

pub struct LookupLayout { /* os mesmos campos, privados */ }
impl LookupLayout { pub(crate) fn new(/* … */) -> Self; pub fn rows(&self) -> usize; /* … */ }

pub struct ResolvedVqTensor { pub layout: ProjectionLayout, pub facts: TensorOrientationFacts }
pub struct ResolvedVqLookup { pub layout: LookupLayout, pub facts: TensorOrientationFacts, pub axis: u8 }

pub fn resolve_vq_layout(..) -> Result<ResolvedVqTensor, OrientationError>;       // inalterada em política
pub fn resolve_vq_lookup_layout(..) -> Result<ResolvedVqLookup, OrientationError>; // D-12

// Executores separados — obrigatório: um tipo único com `matvec_rows` e
// `lookup_rows` faria o executor de lookup multiplicar.
pub struct ProjectionExecutor<'a> { /* prepared */ }
impl<'a> ProjectionExecutor<'a> {
    pub fn from_projection(reader: &'a ModelReader, layout: ProjectionLayout) -> Result<Self, VqError>;
    pub fn matvec_rows(&self, input: &[f32], first_row: usize, output: &mut [f32]) -> Result<(), VqError>;
}
pub struct LookupExecutor<'a> { /* prepared */ }
impl<'a> LookupExecutor<'a> {
    pub fn from_lookup(reader: &'a ModelReader, layout: LookupLayout) -> Result<Self, VqError>;
    pub fn lookup_rows(&mut self, rows: &[u32], output: &mut [f32]) -> Result<(), VqError>;
}

pub fn matvec_hpsi_rows(reader: &ModelReader, layout: ProjectionLayout, ..) -> Result<(), VqError>;
pub fn lookup_hpsi_rows(reader: &ModelReader, layout: LookupLayout, ..) -> Result<(), VqError>;
```

`HpsiVqLayout` desaparece (ou vira o `ProjectionLayout`, renomeado). Os dois
executores compartilham um struct preparado **privado**; a preparação de codebook
e o mapa de blocos são o mesmo código, sem duplicação de validação.

### 3.2 Mecânica de Rust que sustenta a garantia

| Propriedade necessária | Como B a obtém | Verificação |
|---|---|---|
| `LookupLayout` não vira `ProjectionLayout` | campos privados, `pub(crate) fn new`, nenhum `impl From`/`Into`/`Deref`/`as_*` | revisão + teste de compilação |
| `LookupLayout` não entra no executor de projeção | `from_projection` aceita **só** `ProjectionLayout`; não há genérico nem `impl Into` | teste de compilação |
| `ProjectionLayout` só nasce após validação de projeção | único construtor é `pub(crate) new`, chamado apenas em `resolve_vq_layout` (após P-1…P-11) | teste unitário in-crate + revisão |
| Fabricação externa | struct literal com campo privado é `E0451`; `Default` não existe; `transmute`/`mem::zeroed` exigiriam `unsafe`, que **não existe** no código (`grep -rn unsafe crates apps` = 0) — mas ver F-4: a lint que o proibiria não está em vigor | teste de compilação |
| Executor de lookup não multiplica | tipo separado, sem `matvec_rows` | compilação |
| Binding | `EmbeddingBinding::layout()` deixa de existir; o caminho interno usa `LookupLayout`; `embedding_executor()` devolve `LookupExecutor` | compilação |

`Copy`/`Clone` podem permanecer nos tipos de capacidade: copiar uma autorização
**da mesma capacidade** é legítimo e não cria a capacidade oposta.

### 3.3 O que B garante — e o que B **não** garante

| Propriedade | B |
|---|---|
| Um layout obtido por lookup não é aceito por API de projeção | **garantido por tipo** |
| Um layout de lookup não é convertível em layout de projeção | **garantido por tipo** |
| Autorização de projeção só é cunhada após admissão de projeção | **garantido** (construtor `pub(crate)` único) |
| Fabricação externa de qualquer um dos dois | **impedida** (campos privados) |
| Autorização vinculada ao **conteúdo** (digests/identidade) | **não**: a capacidade carrega forma e ids, não bytes; um layout cunhado sobre o container A serve ao container B se ids e dimensões coincidirem. Vínculo de conteúdo continua no consumidor (`EmbeddingBinding::confirm_digests`, `integration.rs:710`) |
| Nenhum caminho público até `matvec` | **não em termos absolutos**: F-1d permanece (`VqMatrixView::new` + `ModelReader::read_block`), e ele é a primitiva pública da Feature 002 (`README.md:622`) |

**A limitação de F-1d é decisiva para a redação do contrato** [F]: enquanto
`VqMatrixView::new(rows, cols, k, &codebook, &selectors)` e
`ModelReader::read_block` forem públicos, qualquer chamador pode multiplicar pelos
bytes da tabela **sem layout nenhum**. Fechar F-1d exigiria retirar ou restringir
a primitiva pública do kernel — decisão própria (D-18), fora do escopo de D-15 e
não necessária para o objetivo desta fase, que é impedir o uso de **um layout
obtido por lookup** como autorização. Bytes crus não são um layout obtido por
lookup.

### 3.4 Compatibilidade com `EmbeddingBinding` e com D-17

| Item | Efeito |
|---|---|
| Campos `pub` do binding | **podem permanecer** (recomendação de D-17): números não são capacidade; o exemplo `integration_evidence.rs:205-219` continua compilando |
| `layout()` | vira `pub(crate) fn lookup_layout(&self) -> LookupLayout` ou desaparece em favor do resolvedor de D-12 |
| `embedding_executor()` | devolve `LookupExecutor<'_>`; o único consumidor (`integration_evidence.rs:641`) só mede init |
| `lookup_embeddings()` | inalterada (usa o executor internamente, `integration.rs:1355`) |
| `resolve_vq_layout` | **política intacta** (P-1…P-11 de B3.5I); muda apenas o tipo do campo devolvido |
| duplicação de checagens | nenhuma nova: B é tipo, não validação |

### 3.5 Custo de migração medido

| Categoria | Sítios | Trabalho |
|---|---|---|
| Resolvedor de projeção | `orientation.rs:2635` | 1 linha (`ProjectionLayout::new` → `pub(crate)`) |
| Binding | `integration.rs:503-511` | reescrever `layout()`; `1184`, `1287` passam a usar `LookupExecutor` |
| Funções livres | `vq.rs:1686,1698` | mudar assinatura para os dois tipos |
| Testes internos | `orient_tests.rs:533` | usa `pub(crate) new`, sem custo |
| **Helpers** de teste | `lookup_kernel.rs:136-175`, `lookup_precision.rs:52-101`, `lookup_cases.rs` | trocar o tipo do campo `layout` e cunhar pelo resolvedor **ou** mover o teste para `src/` |
| Testes com container sintético | `direct_vq`, `vq_benchmark`, `audit_reconstruction`, `lookup_cases`, `reconstruction_regression`, `orientation_contract`, `identity_alias_contract`, `embedding_contract_e2e` | esses containers **não têm proveniência** (`ModelWriter::write` sem `user.source_tensors`), então **não podem cunhar `ProjectionLayout`** sem ganhar proveniência/fatos; é o custo real de B |
| Fuzz | `fuzz_ops_vq.rs:42-60` | renomear para `from_projection`; o layout vem de `resolve_vq_layout`, logo é legítimo |
| Exemplos | 4 arquivos, 5 literais | idem: ou ganham proveniência, ou o exemplo passa a usar o resolvedor |

**Duas saídas para o custo dos containers sintéticos:**

1. **Estrita:** nenhum construtor público de capacidade. Os testes que fabricam
   container sintético ganham uma entrada de proveniência mínima (`tensor_role`,
   `logical_shape`, `disposition`) e passam pelo resolvedor; os testes que exercitam
   só o kernel (não a política) migram para `src/vq_tests.rs`, onde `pub(crate) new`
   é visível. Custo: 8–10 arquivos, nenhuma asserção enfraquecida.
2. **Pragmática:** manter um `pub fn from_raw_parts(...)` **documentado como
   contorno de kernel**. Custo baixo, garantia rebaixada de "impossível" para
   "não acidental" — e é exatamente o tipo de atalho que a missão manda não aceitar
   como solução.

**[R] Recomendação dentro de B: saída 1 (estrita).** A saída 2 preserva a
fabricação que D-15 existe para fechar.

### 3.6 Compatibilidade com Rust e Python

| Alvo | Efeito |
|---|---|
| Rust (workspace) | quebra de API interna e de exemplos/testes; nenhum consumidor externo inventariável (§1.7) |
| Rust (fuzz) | crate separado, `exclude` do workspace (`Cargo.toml`), alvo do job noturno (`fuzz.yml:37-43`); migração de 3 linhas |
| Python | **nenhuma mudança de código** [F]: os testes Python de paridade invocam os exemplos Rust e comparam **JSON** (`tests/test_lookup_kernel_parity.py:79-95`, `tests/test_b26_integration_parity.py:94-130`); não importam tipos. O contrato de papéis/eixos (`tools/audit_hpsi_container.py`) não é tocado por B |
| Paridade de vocabulário | inalterada: B não muda `TENSOR_ROLES`, `ROLE_ORIENTATIONS` nem a regra `index_axis 0 ⇒ linear_out_in` |

### 3.7 Veredito da alternativa B

**B é tecnicamente viável e é a única das três que transforma a separação
contratual de D-12 em separação verificável pelo compilador** [F]. Ela exige
quebra de API pública, migração de ~8–10 arquivos de teste/exemplo e uma decisão
explícita sobre o contorno de kernel (§3.3). Ela **não** garante vínculo de
conteúdo (§3.3) — isso é outra capacidade, que D-15 não cria.

---

## 4. Alternativa C — controles no executor

### 4.1 Verificações candidatas

| # | Verificação | Onde | Problema |
|---|---|---|---|
| C-1 | rejeitar `embedding_table` dentro de `new` | executor consultaria `audit_container`/proveniência | o executor passaria a depender de `ArchitectureFacts`/Manifest, que hoje ele não recebe (`vq.rs:1345`); e o caso **atado** (`{embedding_table, linear_projection}`) é aceito por P-1 — C-1 recusaria um uso legítimo de projeção |
| C-2 | exigir que os ids coincidam com um par cujo nome case com um papel de projeção | idem | mesma dependência; e uma tabela pode ser legítima como projeção (pesos atados), então a recusa quebraria P-1 |
| C-3 | comparar o layout com o `EmbeddingBinding` conhecido e recusar se for igual | executor | o executor não conhece bindings; passar o binding ao executor reintroduz F-1a como parâmetro |
| C-4 | exigir um token de autorização (nonce/assinatura) no layout | executor | o token seria um campo público a mais; quem fabrica o layout fabrica o token. Sem segredo, é teatro |
| C-5 | contar/limitar chamadas a `matvec` por layout | executor | não distingue origem; qualquer layout montado à mão passa |

### 4.2 Por que C não elimina o que a missão pede

| Exigência | C elimina? |
|---|---|
| fabricação manual de layouts | **não**: C valida valores, e a fabricação produz valores válidos |
| modificação de campos públicos | **não**: o layout é `Copy`, os campos são `pub`; C vê o valor final |
| reutilização de layout de lookup | **não**: um layout de lookup e um de projeção têm os mesmos cinco números; C não tem como saber a origem |
| chamadas diretas a `matvec` | **não**: `matvec_rows` continua público no mesmo tipo |
| bypass de `EmbeddingBinding` | **não**: F-1c/F-1d continuam |

**Veredito C [F]:** C não distingue proveniência de um valor imutável e copiável;
suas verificações são redundantes com o que o executor já faz (estrutura) e, na
melhor variante (C-1/C-2), quebrariam o caso atado que a política positiva de
`resolve_vq_layout` admite de propósito. **Rejeitada** — inclusive como
complemento: acrescentar C a A não fecha nenhum dos quatro caminhos de §1.5.

---

## 5. Matriz de segurança obrigatória

Dez exigências da missão, com camada de teste e o que cada uma pode de fato
afirmar. Nenhum teste foi escrito (não há implementação); todos são **exigidos** da
implementação futura.

| # | Exigência | Teste proposto | Camada | Mecanismo | Asserção mínima | B satisfaz? |
|---|---|---|---|---|---|---|
| 1 | `LookupLayout` não pode ir ao executor de projeção | `a_lookup_layout_is_not_a_projection_input` | **compilação** | doctest `compile_fail` chamando `ProjectionExecutor::from_projection(reader, lookup)` | falha em compilar (`E0308`) | **sim** |
| 2 | `LookupLayout` não converte em `ProjectionLayout` | `no_conversion_from_lookup_to_projection` | **compilação** + API | doctest `compile_fail` (`ProjectionLayout::from(lookup)`, `let p: ProjectionLayout = lookup.into()`) e revisão de que não existe `impl From`/`Into`/`Deref` | falha em compilar | **sim** |
| 3 | `ProjectionLayout` só é cunhado após validação de projeção | `projection_capability_requires_projection_admission` | **unitário** (in-crate) | teste em `src/`: `resolve_vq_layout` sobre tabela ⇒ `Err` e nenhum `ProjectionLayout` produzido; sobre projeção ⇒ `Ok` | `Err` com `is not a projection`; sucesso só no papel de projeção | **sim** |
| 4 | Campos privados impedem fabricação externa | `a_verified_layout_cannot_be_built_by_hand` | **compilação** | doctest `compile_fail` com struct literal | `E0451` (campo privado) | **sim** |
| 5 | Identidade/binding inválidos invalidam a autorização | `a_layout_does_not_carry_content_identity` **e** `embedding_binding_rechecks_digests` | **integração** | (a) provar que a capacidade carrega só forma/ids; (b) `confirm_digests` recusa bytes trocados; (c) executor recusa ids cujo descritor não casa | (a) documenta o limite; (b)/(c) recusam | **parcial** — ver §5.2 |
| 6 | `EmbeddingTable` continua recusada por projection | `the_projection_executor_refuses_tables_and_accepts_projections` | **integração** (existente) | `tests/embedding_contract_e2e.rs:449-470` | mantém `contains("is not a projection")` e ausência de `allow-unverified` na mensagem | **sim**, sem edição |
| 7 | `EmbeddingTable` válida continua aceita pelo lookup | `lookup_accepts_a_confirmed_table` (B14a) | **integração** | após D-12: `resolve_vq_lookup_layout` ⇒ `Ok`, `axis == 0` | `rows/cols` do slot; `codebook_count` do par | **sim** |
| 8 | `Unknown` e `Conflict` não ganham admissão por atalho | `lookup_refuses_unknown_and_conflicted_roles` (B14d/B14e) + `unknown_is_a_state_not_an_admission` (existente) | **unitário + integração** | recusa por `LookupRoleNotEstablished`; `Conflict` recusado antes de payload | 0 leituras de payload | **sim** |
| 9 | Não existe caminho alternativo público até `matvec` | `no_layout_mediated_path_from_lookup_to_matvec` | **API pública** | doctest `compile_fail` + inventário de superfície (§1.1) | "nenhum caminho **mediado por layout**"; F-1d declarado | **parcial** — ver §5.3 |
| 10 | Testes existentes de projeção continuam válidos | as cinco suítes de §0.4 | **integração** | nenhuma edição de asserção | 94/94 verdes + `integration_b26` 24/24 | **sim**, é critério |

### 5.1 Infraestrutura de teste que falta hoje (fato medido)

| Fato | Evidência | Consequência |
|---|---|---|
| CI roda `cargo test --workspace --all-targets` | `.github/workflows/ci.yml:65` | `--all-targets` **não inclui doctests** |
| Doctests hoje | `cargo test -p hpsi-ops --doc` ⇒ **0 testes** [F] | não há `compile_fail` no projeto |
| `trybuild` | não é dependência | adotá-lo exigiria baixar dependência — proibido nesta fase e um custo novo |

**[R]** Os testes de compilação de #1/#2/#4/#9 devem ser doctests `compile_fail`
(sem dependência nova), o que exige **acrescentar** `cargo test --workspace --doc`
ao CI — mudança de CI, não de contrato, e pré-requisito da matriz.

### 5.2 O que o teste #5 pode e não pode afirmar

| Afirmação | Sustentável? |
|---|---|
| "modificar a identidade invalida a autorização" | **não como propriedade do tipo**: `ProjectionLayout` não carrega digest nem identidade; é forma + ids |
| "o consumidor recusa bytes cuja identidade mudou" | **sim**: `EmbeddingBinding::confirm_digests` (`integration.rs:710`) e os 24 testes de `integration_b26` já o provam |
| "o executor recusa um par cujo descritor não casa com o layout" | **sim**: `vq.rs:1358-1434` |

Se o proprietário quiser "capacidade vinculada ao conteúdo", isso exige um campo
de digest/fingerprint no tipo e uma decisão própria (D-19 sugerida), não uma
consequência de B.

### 5.3 O que o teste #9 pode e não pode afirmar

| Formulação | Sustentável? |
|---|---|
| "não existe caminho público até `matvec`" | **não**: F-1d (`VqMatrixView::new` + `ModelReader::read_block`) é público e é a primitiva da Feature 002 (`README.md:622`) |
| "não existe caminho público **mediado por layout** de lookup até `matvec`" | **sim**, com B estrita |
| "fechar também o caminho cru" | decisão separada (D-18): restringir/retirar `VqMatrixView::new` quebra a API pública do kernel e o `README.md:622` |

**[D]** A propriedade contratual deve ser escrita na forma mediada por layout,
com F-1d declarado como fronteira de kernel. Declarar "impossível" sem fechar
F-1d seria falso.

---

## 6. Compatibilidade e versionamento

### 6.1 Quebra de API por alternativa

| Item público | A1 | A2 | B |
|---|---|---|---|
| `EmbeddingBinding::layout()` | **removido/restrito** | idem | **removido** (substituído por `LookupLayout`) |
| `EmbeddingBinding` campos | intactos | **16 campos** mudam | **intactos** (D-17) |
| `HpsiVqLayout` | intacto | campos privados + construtor | **removido/renomeado** |
| `ResolvedVqTensor.layout` | intacto | intacto | tipo muda para `ProjectionLayout` |
| `HpsiVqExecutor::new` | intacto | intacto | substituído por `from_projection` + `from_lookup` |
| `HpsiVqExecutor::{matvec_rows,lookup_rows}` | intactos | intactos | separados em dois tipos |
| `{matvec,lookup}_hpsi_rows` | intactas | intactas | assinaturas tipadas |
| `ExperimentalIntegration::embedding_executor` | devolve executor com matvec | idem | devolve `LookupExecutor` |

### 6.2 Versão semântica

| Fato | Evidência |
|---|---|
| versão do workspace e dos crates | `0.1.0` (`Cargo.toml:7`, `crates/hpsi-ops/Cargo.toml:3`) |
| tags | **nenhuma** (`git tag -l` vazio) [F] |
| release publicado | nenhum artefato no repositório; publicação em crates.io **não verificável offline** [H] |
| consumidores externos | não inventariáveis offline [H] |

**[R]** Em `0.x`, remoção de método público e mudança de tipo de retorno são
**breaking** pela convenção do Cargo (minor bump: `0.1.0 → 0.2.0`). Como não há
tag nem release no repositório, **não há evidência de consumidor externo a
migrar** — mas isso não pode ser declarado como certeza sem confirmar a
publicação. O proprietário deve confirmar antes de o bump ser decidido.

### 6.3 O que **não** muda em nenhuma alternativa

| Artefato | Motivo |
|---|---|
| Manifest v3 (`docs/audits/2026-11-16-hpsi-p04o…`, `crates/hpsi-ops/src/orientation/manifest_v3/**`) | B é tipo de API Rust; não escreve nem lê campo de documento |
| `ArchitectureFacts` / `TensorOrientationFacts` | intocados; `resolve_vq_layout` não muda de política |
| Formato físico v0.1 (`docs/format-v0.1.md`) | nenhum byte de container muda |
| Vocabulário de papéis e eixos (Rust ↔ Python) | intocado |
| Fixtures (`tests/fixtures/**`) | nenhuma alteração |
| Catálogo de códigos `v3.*` | nenhum código novo |

### 6.4 Achados documentais e de configuração (registrados, não corrigidos)

**F-3 — documentação obsoleta.** `docs/orientation-policy.md:68-72` afirma que
"this contract ships no lookup
kernel" [F]. A frase está obsoleta desde B2.1: `lookup_hpsi_rows`
(`vq.rs:1698`), `HpsiVqExecutor::lookup_rows` (`vq.rs:1563`) e
`EmbeddingBinding` existem e são usados em produção (`integration.rs:1302`) e em
24 testes. Não é um defeito de código nem de contrato de D-15, mas é uma
contradição documental que a implementação de D-12 tornará mais visível.

**F-4 — a proibição de `unsafe` está declarada, mas não em vigor [F].** O
workspace declara `unsafe_code = "forbid"` (`Cargo.toml:18-19`), porém **nenhum**
manifesto de membro contém `[lints] workspace = true`
(`crates/hpsi-ops/Cargo.toml`, `crates/hpsi-format/Cargo.toml`,
`apps/hpsi-cli/Cargo.toml`); a tabela `[workspace.lints]` só se aplica a membros
que a herdam. `cargo clippy --workspace --all-targets -- -D warnings`
(`.github/workflows/ci.yml:62`) também não ativa `unsafe_code` (é lint do
compilador, não do grupo `all` do Clippy). Hoje há **0** ocorrências de `unsafe`
no código [F], mas isso é convenção, não configuração.

**Consequência para D-15 [F]:** a garantia de B contra fabricação é "não há
construção **segura** fora do crate"; `transmute`/`mem::zeroed` continuam
possíveis em Rust e ficam **fora do contrato**. A afirmação "impossível" deve ser
lida nesse sentido. Reativar a lint (acrescentar `[lints] workspace = true` aos
três manifestos) é mudança própria, não de D-15 — e não substitui o tipo de
capacidade, porque `unsafe` sempre pode contornar campos privados.

---

## 7. Decisão recomendada

### 7.1 Alternativa preferida: **B, na forma estrita**

**Justificativa [F]/[R]:**

1. É a única alternativa que faz a separação de D-12 ser **verificável pelo
   compilador**: um layout de lookup não é aceito onde se exige layout de
   projeção, e não existe conversão.
2. Fecha os três caminhos internos de §1.5 de uma vez (F-1a, F-1b, F-1c) com
   **uma** mudança de desenho, em vez de três restrições independentes que, juntas,
   ainda deixariam a fabricação possível.
3. Preserva integralmente a política positiva de `resolve_vq_layout`
   (P-1…P-11): B muda o **tipo** do resultado, não a admissão.
4. É compatível com a recomendação D-17 de B3.5I (binding mantém primitivos) e
   com a migração de `EmbeddingBinding` prevista em REQ-LKP-05.
5. Não toca Manifest v3, `ArchitectureFacts`, formato v0.1 nem Python.

**Custo declarado:** quebra de API pública, migração de 18 construções literais e
43 chamadas concentradas em ~5 helpers, e a necessidade de decisão sobre o
contorno de kernel (§3.3).

### 7.2 Decisões que o proprietário precisa tomar (nenhuma é aprovada aqui)

| # | Decisão | Opções | Recomendação | Por que não pode ser presumida |
|---|---|---|---|---|
| **D-15a** | `EmbeddingBinding::layout()` | remover / `pub(crate)` / manter | **remover**, substituindo por `LookupLayout` interno | quebra de API pública |
| **D-15b** | `embedding_executor()` | devolver `LookupExecutor` / remover / manter | **`LookupExecutor`** | muda tipo de retorno público |
| **D-15c** | `HpsiVqLayout` | remover / renomear para `ProjectionLayout` / manter como tipo de kernel | **renomear para `ProjectionLayout`** (um tipo, um significado) | remove um nome público |
| **D-15d** | Contorno de kernel | estrito (nenhum construtor público) / `from_raw_parts` público documentado | **estrito** | a opção pragmática preserva a fabricação que D-15 fecha; exige aceitar migração de testes |
| **D-15e** | Fronteira F-1d (`VqMatrixView::new`) | declarar residual / abrir D-18 para restringir | **declarar residual agora; D-18 separada** | restringir quebra a primitiva pública da Feature 002 |
| **D-15f** | Vínculo de conteúdo na capacidade | não (B puro) / campo de digest (D-19) | **não nesta decisão** | muda o que "autorização" significa; exige contrato próprio |

### 7.3 Impacto

| Área | Impacto |
|---|---|
| Contrato | o layout deixa de ser dado público e passa a ser capacidade tipada; N-12 de B3.5I ganha mecanismo |
| Código (`/src`) | `vq.rs` (tipos + 2 executores), `orientation.rs` (cunhagem), `integration.rs` (3 sítios), `lib.rs` (exports) |
| Testes/exemplos | 8–10 arquivos; nenhuma asserção enfraquecida |
| Fuzz | 3 linhas renomeadas; cobertura preservada |
| CLI | **nenhum** impacto [F] |
| Python | **nenhum** impacto [F] |
| CI | acrescentar `cargo test --workspace --doc` para os testes de compilação |
| Docs | README §Feature 002 e `docs/orientation-policy.md` §3 precisam refletir os tipos novos (F-3) |

### 7.4 Riscos

| # | Risco | Severidade | Mitigação |
|---|---|---|---|
| R-1 | migração dos testes de container sintético (sem proveniência) subestimada | média | contar no gate de implementação; helpers são poucos (§1.3) |
| R-2 | contorno `from_raw_parts` ser escolhido por conveniência | **alta** | D-15d explícita; se escolhido, a garantia deve ser reescrita como "não acidental" |
| R-3 | F-1d interpretado como "resolvido" | **alta** | declarar a fronteira no contrato (§5.3) |
| R-4 | identificação de proveniência ausente em testes levar a atalhos que enfraqueçam asserções | média | REQ-LKP-09 / §5.2 de B3.5I proíbem remoção de checagens |
| R-5 | a capacidade não vincular conteúdo ser lida como vínculo | média | §3.3 e teste #5 honesto |
| R-6 | quebra de API sem bump | baixa | §6.2; confirmar publicação antes do bump |

### 7.5 Testes obrigatórios da implementação

A matriz de §5 (#1–#10) é a lista fechada, com duas exigências de infraestrutura:
`cargo test --workspace --doc` no CI e ausência de dependência nova. Nenhum teste
de §5 foi executado ou aprovado nesta fase; as 118 asserções de §0.4 são linha de
base, não aprovação.

---

## 8. O que D-15 não autoriza

Implementar `LookupLayout`, `ProjectionLayout`, `ProjectionExecutor`,
`LookupExecutor`, `resolve_vq_lookup_layout` ou qualquer alteração em
`HpsiVqLayout`, `EmbeddingBinding` ou no executor; alterar Rust, Python, CLI ou
fuzz; tocar Manifest v3, `ArchitectureFacts`, fixtures ou formato físico v0.1;
iniciar B3.6, `matvec` ou runtime; baixar dependências ou modelos; corrigir F-3;
abrir ou resolver D-18/D-19.

---

## 9. Gate final

### 9.1 Critérios de `D15_READY_FOR_OWNER_DECISION`

| # | Critério | Estado | Evidência |
|---|---|---|---|
| 1 | Gate inicial verificado, com a contagem de untracked reconciliada | **cumprido** | §0.1, §0.2 |
| 2 | Nenhum código alterado desde B3.5I | **cumprido** | §0.3 (HEAD = commit de B3.5I) |
| 3 | Mapa da API completo, incluindo caminhos alternativos | **cumprido** | §1.1–§1.7 (F-1a…F-1d) |
| 4 | Alternativa A avaliada com consumidores medidos | **cumprido** | §2 (A1/A2/A3) |
| 5 | Alternativa B avaliada quanto a viabilidade, mecânica, custo e residuais | **cumprido** | §3 |
| 6 | Alternativa C avaliada e rejeitada com motivo técnico | **cumprido** | §4 |
| 7 | Matriz de segurança com as 10 exigências, por camada de teste | **cumprido** | §5 |
| 8 | Compatibilidade/versionamento com evidência, sem declarar o não medido | **cumprido** | §6 (+ F-3, F-4) |
| 9 | Recomendação sustentada por evidência e decisão deixada ao proprietário | **cumprido** | §7 |
| 10 | Nenhuma alteração de código, fixture, formato ou dependência | **cumprido** | §0.3, §8 |

### 9.2 Veredito

**`D15_READY_FOR_OWNER_DECISION`.**

A auditoria está completa no universo mensurável. O veredito **não** aprova B, nem
qualquer alternativa: registra que **B é a única que satisfaz o objetivo** e que
ela exige seis decisões do proprietário (§7.2), duas das quais têm custo de
contrato (D-15d, D-15e).

**Condições que acompanham o veredito:**

1. **A propriedade "nenhum caminho público até `matvec`" não pode ser declarada
   sem qualificação.** F-1d (`VqMatrixView::new` + `ModelReader::read_block`) é
   público e é a primitiva da Feature 002. A formulação sustentável é "nenhum
   caminho **mediado por layout** de lookup até `matvec`", com F-1d declarado como
   fronteira de kernel (§3.3, §5.3).
2. **A capacidade de B não vincula conteúdo.** Ela vincula forma, ids e, por
   construção, a admissão de papel. Vínculo de conteúdo continua no consumidor
   (`confirm_digests`) ou exige D-19 (§3.3, §5.2).
3. **Os testes de compilação exigem mudança de CI.** Hoje `--all-targets` não
   executa doctests e não há nenhum `compile_fail` no projeto (§5.1). Sem
   `cargo test --workspace --doc`, a matriz de §5 não é executável.
4. **O mapa de consumidores externos é limitado pelo ambiente offline.** Não há
   tag nem release no repositório; a publicação em crates.io não foi verificada e
   não pode ser afirmada nem negada (§1.7, §6.2).

### 9.3 O que continua proibido

Ver §8. B3.5I permanece em vigor: o contrato de D-12 está congelado e D-15 não o
altera.

---

## 10. Encerramento

| Item | Valor |
|---|---|
| Arquivo criado | `docs/audits/2026-11-24-hpsi-d15-capability-api-decision.md` |
| Commit | exclusivamente documental, 1 arquivo (**SHA em `git log -1`; não auto-referenciável aqui**) |
| Código alterado | nenhum |
| `HpsiVqLayout` / `EmbeddingBinding` / executor | intocados |
| Alternativas avaliadas | **A, B, C** — §2, §3, §4 |
| Caminhos alternativos inventariados | **4** (F-1a…F-1d) — §1.5 |
| Testes executados nesta fase | 94 (projeção) + 24 (`integration_b26`), **0 failed** — §0.4 |
| Testes de §5 | **não executados** (exigem implementação); nenhum é declarado aprovado |
| Untracked | **72 preservados** + `.tmp-phase4/phaseD15/` (evidência, §0.5) |
| Veredito | **`D15_READY_FOR_OWNER_DECISION`** |

Revisado antes do commit: `git status`, `git diff`, `git diff --cached --name-only`,
`git diff --cached --stat`, `git diff --cached --check`. Apenas o caminho explícito
deste relatório foi adicionado; nunca `git add -A`. Sem `push`, `merge`, `rebase`,
`tag`, `release`, publicação ou deploy.

**Parado para decisão expressa do proprietário.** Bloqueio único para a
implementação: resposta a **D-15a…D-15f** (§7.2).
