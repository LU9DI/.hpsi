# HPSI v0.2 — B3.1: consolidação arquitetural e auditoria de lacunas

**Data:** 2026-11-22
**Fase:** B3.1 (auditoria read-only + uma correção isolada)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**SHA de entrada:** `c4ce60c08a90c5b889df3fa8a735dc5582a4c536` (`docs(b2.6)`)
**SHA de saída:** `ee90b87` (correção) + commit deste relatório
**Escopo respeitado:** sem runtime, sem `matvec`, sem download, sem dependência nova,
sem mudança no formato físico v0.1, sem alteração dos contratos v1/v2/v3, sem push,
sem `git add -A`, nenhum comando destrutivo.

---

## 0. Resumo

B2.1–B2.6 construíram sete camadas que funcionam juntas sobre o container real do
Pythia-70M. Esta fase perguntou o que acontece quando se olha para elas como uma
arquitetura, e não como uma sequência de entregas concluídas. O resultado é:

1. **O caminho de carga não é um pipeline de sete camadas; são dois caminhos
   independentes que nunca se cruzam.** O import (`safetensors → ArchitectureFacts
   (v1/v2) → plan → writer → container`) e a carga (`documento v3 + container →
   quatro planos → SafeLoader → integração`) compartilham o formato físico e nada
   mais. Não existe nenhum código que valide um container contra *ambos* um
   `ArchitectureFacts` e um `Document` v3, e nenhuma função converte um no outro.
   Essa é a G-2, e ela não é uma função que falta: é a ausência de uma representação
   arquitetural única.
2. **Existem três representações arquiteturais com campos diferentes, e uma delas é
   lossy.** `ArchitectureExpectation` (v1/v2) tem `orientation`, `aliases` e
   `role_evidence` e não tem `class`, `dtype` nem `sha256`. `manifest_v3::Entry` tem
   `class`, `dtype`, `sha256` e *não guarda* `role_evidence`. `profile::Slot` tem
   `class`, `shape`, `dtype` e *não tem* `orientation` nem `aliases`. O `Document`
   tipado também descarta `model.id`, `model.revision` e `model.license`, e a
   integração de B2.6 precisou reler o JSON cru para obtê-los — o próprio código
   diz isso.
3. **O dialecto v3 não vincula `orientation` a nada.** Provado por mutação
   reproduzível: um documento com `orientation: "conv1d_in_out"` numa matriz cuja
   proveniência diz `linear_out_in` verifica com **zero violações** (exit 0),
   enquanto a mesma troca de `tensor_role` é recusada por `v3.profile.role_mismatch`.
   O campo é hoje decorativo; um consumidor futuro que confie nele herda uma
   afirmação não verificada.
4. **A única divergência Rust/Python encontrada no código de produção deste escopo
   estava no consumidor mais novo.** Três implementações da aritmética de seletores
   existiam; duas (matriz de layout e auditor Python) eram *por linha*, alinhadas ao
   kernel; a terceira (`integration.rs`) arredondava o total e aceitava tabelas que
   o kernel não consegue endereçar. Medido: **112 de 448 formas** discordavam.
   Corrigido nesta fase, com 0 discordâncias depois.

9 gaps herdados (G-1…G-9) foram classificados com evidência; 8 continuam abertos,
1 foi fechado parcialmente pela correção (a divergência que o alimentava), e 6
achados novos (F1…F9) foram registrados. Nenhum é P0. A primeira correção
implementada é a de menor risco e maior clareza de teste entre as P1: a aritmética
de seletores.

O que esta fase **não** entrega, de propósito: a bridge v3 → `ArchitectureFacts`
(projetada na §8, não implementada, porque cria vocabulário e política novos), a
mudança do digest de container (decidida na §9, não implementada, porque altera API
pública), e qualquer runtime.

---

## 1. Estado de referência e pré-check

### 1.1 Antes de qualquer ação

| Item | Valor observado | Esperado pela missão | Estado |
| --- | --- | --- | --- |
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| HEAD | `c4ce60c08a90c5b889df3fa8a735dc5582a4c536` | `c4ce60c` | **confere** |
| Rastreados modificados | 0 | 0 | **confere** |
| Não rastreados | 63 | preservados | **confere** |
| Stashes | nenhum | — | — |
| Operações destrutivas | nenhuma | nenhuma | — |

O estado divergia em nada; a auditoria prosseguiu.

### 1.2 Depois

| Item | Valor |
| --- | --- |
| HEAD | `ee90b87` (correção) + este relatório |
| Rastreados modificados | 0 ao fim |
| Não rastreados | 64 (os 63 + `.tmp-phase4/phaseB31/`, evidência desta fase) |
| Arquivos rastreados alterados | `crates/hpsi-ops/src/integration.rs`, `crates/hpsi-ops/src/orientation.rs`, este relatório |

---

## 2. Arquitetura real, camada por camada

Os números de linha são os do commit de entrada. Onde a linha é "quem chama quem",
está indicado.

### 2.1 Container e `ModelReader` (camada 1)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Abrir o arquivo HPSI v0.1, parsear header, região de metadados, diretório de tensores, diretório de blocos e registros de integridade; expor descritores e leitura de payload por `RandomAccessSource`. |
| **Arquivos** | `crates/hpsi-format/src/{reader.rs 1266, header.rs 291, metadata.rs 184, tensor.rs 180, block.rs 89, region.rs 47, limits.rs 56, source.rs 133, integrity.rs 58, error.rs 76, writer.rs 1538}` |
| **Entradas** | `Arc<dyn RandomAccessSource>` + `ReaderLimits` |
| **Saídas** | `ModelReader` (header, metadata `serde_json::Value`, descritores, contagens) e `BlockData` por leitura |
| **Invariantes** | limites aplicados *durante* o parse (não depois); cada descritor deriva bytes de dtype×dims (exceto `Opaque`, isento por desenho); CRC32C por bloco verificado sob demanda |
| **Fronteira de confiança** | **entrada não confiável**, a primeira. Tudo que vem do arquivo é hostil até ser limitado. |
| **Ownership** | não possui bytes: lê pela fonte do chamador. O `Vec<u8>` de metadados é próprio. |
| **Lifecycle** | criado por quem carrega, vive enquanto o `Arc` da fonte viver |
| **Dependências** | nenhuma de `hpsi-ops` |
| **API pública** | `ModelReader`, `ReaderLimits`, `RandomAccessSource`, `SafeTensorFile` (leitor separado) |
| **Duplicação** | sim: `tools/audit_hpsi_container.py` reimplementa header/descritores/CRC32C em Python (é a referência independente, por desenho) |
| **Risco de inconsistência** | dois leitores do mesmo formato; a divergência aparece só em casos fora da fixture |
| **Rust × Python** | paridade coberta por `tests/test_audit_hpsi_container.py` e `tests/test_manifest_v3_container_parity.py` |

### 2.2 Manifest v3 e verificação de identidade (camada 2)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Parsear o documento v3 (schema plano), derivar o `Profile` do config e do fingerprint (plano profile), comparar documento × arquivo (planos source e content) e documento × declaração do container (plano binding). |
| **Arquivos** | `orientation/manifest_v3/{mod.rs 826, schema.rs 1671, profile.rs 519, planes.rs 702, container.rs 1360, codes.rs 356}` |
| **Entradas** | bytes do documento (≤ 64 MiB), `&dyn TensorSource` ou `ContainerSource`, config opcional, `BindingMode` |
| **Saídas** | `Document` (tipado), `Report` (linhas ordenadas, contagens, exit code), `Failure` |
| **Invariantes** | ordem de planos fixa (schema → profile → source → content → binding); 71 códigos fechados; documento é a única fonte de verdade sobre *o que* o container deve conter; nome de tensor nunca prova identidade |
| **Fronteira de confiança** | documento e container são **ambos** não confiáveis; a única coisa confiável é o código |
| **Ownership** | `Report` e `Document` próprios; `Document` é **lossy** (§6.3) |
| **Lifecycle** | por verificação; reprocessado a cada chamada (4× por carga, §6.5) |
| **Dependências** | `hpsi-format` (leitura), `sha256` |
| **API pública** | `manifest_v3::{parse, verify, verify_container, verify_paths, Report, Line, Failure, Document, Entry, Class, DType, Profile, Slot}` |
| **Duplicação** | **total**: `tools/manifest_v3.py` (3226 linhas) reimplementa o dialecto inteiro, incluindo a derivação do perfil GPT-NeoX |
| **Risco de inconsistência** | dois dialetos na prática; a suíte de 74 casos dourados é o que os mantém juntos |
| **Rust × Python** | catálogo de códigos idêntico (71 = 71, conjuntos iguais); paridade caso a caso em `tests/test_manifest_v3.py` |

### 2.3 Binding e proveniência (camada 3)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Ligar um documento a um artefato: o container declara `architecture.{fingerprint, schema_version, manifest_bytes, manifest_sha256}` e, por tensor, `class` e `source_sha256` (só para `quantize_vq`). |
| **Arquivos** | `orientation/manifest_v3/container.rs` (plano), `model_import_writer.rs` (`ManifestBinding`, escrita) |
| **Entradas** | `metadata.model.architecture` do container + bytes do documento |
| **Saídas** | `ContainerSummary` (modo, declarado, digests, contagens) + linhas `v3.binding.*` |
| **Invariantes** | `manifest_sha256` recalculado do documento; `schema_version` exato; nenhuma outra parte do documento é copiada para o container |
| **Fronteira de confiança** | a declaração de binding é do container (não confiável) e é *comparada*, não obedecida |
| **Ownership** | o container guarda 4 campos + mapa de classes + digests declarados |
| **Lifecycle** | escrito uma vez pelo writer; lido a cada verificação |
| **Dependências** | camada 2 |
| **API pública** | `BindingMode`, `check_binding`, `ManifestBinding` |
| **Duplicação** | sim (Python `check_binding`) |
| **Risco de inconsistência** | o binding prova *qual documento*, nunca *qual arquivo*: não há digest do container envolvido |
| **Rust × Python** | `tests/test_manifest_v3_container_parity.py` |

### 2.4 Planning e resolução de `ShapeAnchor` (camada 4)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Antes de ler um byte de payload: percorrer **todas** as identidades que o container anuncia, limitar cada dimensão, decidir a âncora de cada `Opaque` e projetar a memória residente. |
| **Arquivos** | `loader.rs::plan` (≈ 180 linhas), `ShapeAnchor`, `bound_elements`, `resolve_anchor` |
| **Entradas** | `Document` + `ContainerSource` |
| **Saídas** | `Plan { entries, quantized, mask_entries, projected_bytes }` |
| **Invariantes** | um `Opaque` sem âncora é recusado mesmo quando o documento o omite; nome duplicado na proveniência é recusado; `quantize_vq` com payload próprio é recusado; total projetado comparado ao teto **antes** da primeira leitura e antes do snapshot de máscaras |
| **Fronteira de confiança** | container e documento; a âncora `Provenance` é tratada como *alegação limitada*, nunca substitui o documento |
| **Ownership** | empresta do `Document` (vida do `Plan` = vida da chamada) |
| **Lifecycle** | uma vez por carga |
| **Dependências** | camadas 1–3 |
| **API pública** | `ShapeAnchor` (exposto no `LoadedTensor`) |
| **Duplicação** | a mesma regra existe no v3 (`class_rank`, `v3.source.shape_mismatch`), em Python e no loader: três lugares que precisam concordar |
| **Risco de inconsistência** | uma regra de rank/forma triplicada; hoje coberta por fixtures, não por um teste de equivalência |
| **Rust × Python** | indireta (via relatórios v3) |

### 2.5 `SafeLoader` (camada 5)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Orquestrar os portões 0–7 e produzir um `LoadedModel` completo ou nada. |
| **Arquivos** | `loader.rs 1315` |
| **Entradas** | bytes do documento, `Arc<dyn RandomAccessSource>`, config opcional, `LoaderLimits` |
| **Saídas** | `LoadedModel` + `LoadPhases` (sete estágios medidos por dentro) |
| **Invariantes** | ordem de portões fixa (documento → abertura → parse → plano → budget → verificação → máscaras → payloads); `Result`, nunca construção parcial; `BindingMode::Required` sempre |
| **Fronteira de confiança** | tudo até aqui é não confiável; a saída é o primeiro valor confiável do sistema |
| **Ownership** | possui payloads (`Vec<u8>`) e o `MaskSet`; não possui a fonte |
| **Lifecycle** | uma vez por modelo; `LoadedModel` não é `Clone` |
| **Dependências** | camadas 1–4 + `attention_mask` |
| **API pública** | `SafeLoader`, `LoaderLimits`, `LoadedModel`, `LoadedTensor`, `LoadPhases`, `QuantizedSource`, `LoadFailure` |
| **Duplicação** | o documento é parseado de novo aqui e em duas camadas abaixo (§6.5) |
| **Risco de inconsistência** | o budget não inclui a fonte que o chamador segura (§6.6) |
| **Rust × Python** | o Python não tem loader; ele audita bytes, não carrega |

### 2.6 Projeção de memória residente e limites (camada 6)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Um teto único para tudo que fica residente; limites de parser traduzidos do mesmo perfil. |
| **Arquivos** | `loader.rs::LoaderLimits`, `MAX_RESIDENT_BYTES`, `attention_mask::MAX_SNAPSHOT_BYTES` |
| **Entradas** | documento + container (projeção), constantes (tetos) |
| **Saídas** | `Budget` / `Limits` / nenhum erro |
| **Invariantes** | a projeção é conservadora e acontece antes de qualquer alocação de payload; o total é reconferido *durante* o carregamento |
| **Fronteira de confiança** | o container não decide alocação |
| **Ownership** | n/a |
| **Lifecycle** | n/a |
| **Dependências** | camada 4 |
| **API pública** | `LoaderLimits` (todos os campos públicos), `MAX_RESIDENT_BYTES` |
| **Duplicação** | dois tetos independentes para o mesmo processo: `max_resident_bytes` (256 MiB) e `IntegrationLimits::max_container_bytes` |
| **Risco de inconsistência** | `MAX_RESIDENT_BYTES == MAX_SNAPSHOT_BYTES` (256 MiB): uma constante com dois significados; um modelo cujas máscaras saturam o teto não deixa espaço para payload |
| **Rust × Python** | n/a |

### 2.7 Verificação e binding dos payloads (camada 7)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Uma leitura, um digest, um dono por payload; o digest é comparado ao que o documento declara. |
| **Arquivos** | `loader.rs` (passo 7), `sha256.rs 246` |
| **Entradas** | descritores + `RandomAccessSource` |
| **Saídas** | `LoadedTensor { payload, sha256, shape, anchor }` |
| **Invariantes** | o digest é calculado sobre o mesmo buffer que é entregue; `Clone` não é implementado; o índice de nomes é único |
| **Fronteira de confiança** | o digest declarado é a única âncora externa de conteúdo |
| **Ownership** | payload próprio, exatamente uma vez |
| **Lifecycle** | vida do `LoadedModel` |
| **Dependências** | camadas 1, 5 |
| **API pública** | `LoadedTensor::{payload, sha256, shape, anchor, scalar_bytes}` |
| **Duplicação** | `expected_payload_bytes` em `integration.rs` re-deriva o mapeamento de `tensor.rs` |
| **Risco de inconsistência** | pares VQ **não** passam por aqui (G-1/G-3) |
| **Rust × Python** | o Python recalcula digests de payload em `audit_hpsi_container.py` |

### 2.8 `MaskSet` e snapshots imutáveis (camada 8)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Verificar as máscaras causais contra o predicado declarado e guardar um snapshot imutável que nenhum caminho de payload alcança. |
| **Arquivos** | `attention_mask.rs 1414` |
| **Entradas** | documento, container, config, membros esperados |
| **Saídas** | `MaskSet { snapshot, identity por máscara }`, erros `MaskFailure` |
| **Invariantes** | uma cópia imutável; leitura por janela; bytes fora de `read_window` inalcançáveis; teto de snapshot antes de alocar |
| **Fronteira de confiança** | o predicado é avaliado contra os bytes; nada é confiado |
| **Ownership** | possui o snapshot (24 MiB no Pythia) |
| **Lifecycle** | vida do `LoadedModel`, compartilhável |
| **Dependências** | camadas 1–2 |
| **API pública** | `MaskSet`, `MaskIdentity`, `MaskFailure` |
| **Duplicação** | `check_predicate` existe em Rust e Python |
| **Risco de inconsistência** | o snapshot é ~99,7% da memória residente do Pythia (24,00 de 24,08 MiB) |
| **Rust × Python** | `tests/test_attention_mask_parity.py` |

### 2.9 Representação VQ e codebook (camada 9)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | O único interpretador da representação: `codebook [k,16,8] f32`, seletores 4 bits empacotados, 8 valores por grupo, chave de 12 bytes por seleção. |
| **Arquivos** | `vq.rs 2494`, `orientation.rs::index_payload_bytes`, `resolve_vq_layout` |
| **Entradas** | descritores + proveniência (+ `ArchitectureFacts` opcional) |
| **Saídas** | `HpsiVqLayout`, `HpsiVqExecutor`, `VqMatrix`, `VqMatrixView`, `ResolvedVqTensor` |
| **Invariantes** | endereçamento por linha exige contagem par de seletores por linha; codebooks 1..=4; `rows × bytes_per_row` = bytes de índices |
| **Fronteira de confiança** | a proveniência guia, nunca decide sozinha (assurance explícita) |
| **Ownership** | o executor empresta o `ModelReader`; não possui bytes |
| **Lifecycle** | por consulta/lote |
| **Dependências** | camadas 1, 9 (orientação/proveniência) |
| **API pública** | `HpsiVqExecutor`, `HpsiVqLayout`, `VqMatrixView`, `lookup_hpsi_rows`, `matvec_hpsi_rows`, `resolve_vq_layout` |
| **Duplicação** | ver §6.4 e a divergência corrigida nesta fase |
| **Risco de inconsistência** | gate de papel escrito para `matvec` (G-2) |
| **Rust × Python** | `reconstruct_matrix` (numpy) × `VqMatrixView`; `tests/test_lookup_kernel_parity.py`, `test_lookup_b22_differential.py` |

### 2.10 Executor de lookup CPU (camada 10)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Decodificar linhas por id absoluto, `O(cols)` por linha, sem materializar a matriz. |
| **Arquivos** | `vq.rs::HpsiVqExecutor::lookup_rows` |
| **Entradas** | `&[u32]` de ids + `&mut [f32]` |
| **Saídas** | linhas `f32` |
| **Invariantes** | id `< rows`; saída de tamanho exato; arredondamento f32 por adição (sem FMA, sem reordenação) |
| **Fronteira de confiança** | opera só sobre o que o layout já validou |
| **Ownership** | empresta reader e sai por buffer do chamador |
| **Lifecycle** | por chamada |
| **Dependências** | camada 9 |
| **API pública** | `lookup_rows`, `matvec_rows` (este último existe para VQ em geral) |
| **Duplicação** | o Python decodifica inteiro (`reconstruct_matrix`) — não é o mesmo algoritmo, é a referência |
| **Risco de inconsistência** | nenhum identificado |
| **Rust × Python** | bit a bit em B2.2/B2.6 |

### 2.11 Implementação de referência em Python (camada 11)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Segunda implementação, independente, do formato, do dialecto v3, da matriz de layout, da resolução de papéis e da decodificação VQ. |
| **Arquivos** | `tools/audit_hpsi_container.py 2957`, `tools/manifest_v3.py 3226`, `tools/architecture_oracle.py 356`, `tools/manifest_v3_fixtures.py 592`, `tools/manifest_v3_suite.py 358`, `tools/eval_hpsi_parity.py 476` |
| **Entradas** | arquivos `.hpsi`, documentos, configurações, fixtures |
| **Saídas** | relatórios JSON/markdown, códigos de saída, veredictos |
| **Invariantes** | nunca chama o Rust; nunca importa o crate; reporta o mesmo código nomeado |
| **Fronteira de confiança** | é a testemunha, não o guardião: não protege nada em produção |
| **Ownership** | n/a |
| **Lifecycle** | por execução de teste/auditoria |
| **Dependências** | `numpy`, `pytest` (só em teste) |
| **API pública** | funções de módulo |
| **Duplicação** | **é** a duplicação, deliberada |
| **Risco de inconsistência** | quando o Rust diverge, o Python é o oráculo — mas o oráculo só é consultado nos casos das fixtures (§6.4) |
| **Rust × Python** | ver §6 |

### 2.12 Instrumentação e benchmark (camada 12)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Medir o caminho vertical: matriz de cobertura, caminho completo, lookup, benchmark. |
| **Arquivos** | `crates/hpsi-ops/examples/integration_evidence.rs 655`, `examples/vq_benchmark.rs`, `examples/audit_reconstruction.rs` |
| **Entradas** | caminhos das fixtures/artefatos |
| **Saídas** | JSON (matriz, fases, digests, batches) |
| **Invariantes** | medir não altera o resultado; warm-up descartado; liberação do modelo anterior fora da janela |
| **Fronteira de confiança** | n/a |
| **Ownership** | n/a |
| **Lifecycle** | por execução |
| **Dependências** | camadas 5–10 |
| **API pública** | exemplos (não são API) |
| **Duplicação** | `scripts`/PowerShell externos para working set (não entregues) |
| **Risco de inconsistência** | medições de host sem isolamento (§7.1 do relatório B2.6) |
| **Rust × Python** | n/a |

### 2.13 CLI e APIs públicas (camada 13)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Superfície de linha de comando: `inspect`, `verify`, `calibrate`, `safetensors-inspect`, `safetensors-import`, `manifest-verify`. |
| **Arquivos** | `apps/hpsi-cli/src/{main.rs 831, manifest_v3.rs 139, orientation.rs 295}` |
| **Entradas** | argv + arquivos |
| **Saídas** | texto + exit code (0/1/2 conforme contrato) |
| **Invariantes** | `--architecture` aceita v1/v2 (`ArchitectureFacts`) ou v3 (`ManifestBinding`) por dialecto declarado, nunca por adivinhação; exit codes fixos |
| **Fronteira de confiança** | argv é do usuário; os arquivos continuam não confiáveis |
| **Ownership** | n/a |
| **Lifecycle** | por processo |
| **Dependências** | camadas 1–10 |
| **API pública** | a CLI; e as reexportações de `hpsi_ops::*` (15 `pub use`/`pub mod` no `lib.rs`) |
| **Duplicação** | a CLI reimplementa a distinção de dialectos que o parser já faz |
| **Risco de inconsistência** | um import com v3 não tem o preflight de orientação que o v1/v2 tem (§6.7) |
| **Rust × Python** | `manifest_v3.py` é a CLI de referência para o dialecto |

### 2.14 Fuzzing e CI de segurança (camada 14)

| Campo | Conteúdo |
| --- | --- |
| **Responsabilidade** | Alvos por componente, smoke determinístico com cobertura, gates de dependência e licença. |
| **Arquivos** | `fuzz/fuzz_targets/*.rs` (9 alvos), `fuzz/regressions/**`, `.github/workflows/{ci,fuzz}.yml` |
| **Entradas** | bytes arbitrários (e pares documento+container) |
| **Saídas** | execução sem panic + relatório de cobertura |
| **Invariantes** | todo alvo deve compilar e rodar no smoke; a suíte de testes é a que fixa os veredictos |
| **Fronteira de confiança** | é a camada que prova que as outras não confiam |
| **Ownership** | n/a |
| **Lifecycle** | CI |
| **Dependências** | camadas 1–9 |
| **API pública** | n/a |
| **Duplicação** | n/a |
| **Risco de inconsistência** | **4 de 9 alvos nunca são construídos nem executados no CI** (§6.8, F7) |
| **Rust × Python** | n/a |

---

## 3. Fluxo real

Dois caminhos, um formato. Nada os liga além dos bytes do container.

```
                 safetensors (pesos originais)
                            │
                            │  SafeTensorFile
                            ▼
   ┌──────────────────────────────────────────────────────────────────────┐
   │ A. IMPORT                                                            │
   │  ModelImportPlan ── orientation ──┐                                  │
   │  (calibração ou default legado)   │                                  │
   │  ArchitectureFacts (v1/v2) ───────┴─► check_plan_orientation (CLI)   │
   │  ManifestBinding (v3: fingerprint, classes, source_sha256)           │
   │        │                                                             │
   │        ▼                                                             │
   │  write_model_import_to_hpsi_path_bound ──► container .hpsi v0.1      │
   └──────────────────────────────────────────────────────────────────────┘
                            │
                            │  bytes (arquivo, memória ou Arc)
        ┌───────────────────┴────────────────────┐
        │                                        │
        ▼                                        ▼
┌──────────────────────────────┐   ┌──────────────────────────────────────┐
│ B. VERIFY (CLI)              │   │ C. LOAD (biblioteca)                 │
│  manifest-verify             │   │  Experiment... / SafeLoader::load     │
│  schema → profile → source   │   │  documento ≤ teto                     │
│  → content → binding         │   │  parse (1)                            │
│  ⇒ Report (71 códigos)       │   │  verify_container ⇒ parse (2)         │
└──────────────────────────────┘   │  MaskSet::verify ⇒ parse (3)          │
                                   │  plan (âncoras, budget)               │
                                   │  payloads: 1 leitura = 1 digest = 1   │
                                   │  ⇒ LoadedModel                         │
                                   └──────────────────────────────────────┘
                                                   │
                                                   ▼
                                   ┌──────────────────────────────────────┐
                                   │ D. INTEGRAÇÃO (experimental)          │
                                   │  parse (4) · identidade do checkpoint │
                                   │  resolve_vq_layout(None, allow=true)  │
                                   │  selector arithmetic · digests do par │
                                   │  HpsiVqExecutor::new                  │
                                   │  ⇒ lookup_rows / mask_row / coverage   │
                                   └──────────────────────────────────────┘
```

Sete observações sobre o que este diagrama mostra e o desenho ideal não mostraria:

1. **`ArchitectureFacts` não aparece no caminho de carga.** Ele só é construído no
   import (e em exemplos/testes). Nenhum byte de container é verificado contra ele
   depois que o container existe.
2. **O `Profile` derivado do config não aparece no caminho de carga de forma
   explícita**: ele existe dentro de `verify_container` e morre ali. A integração
   redescobre `vocab_size`/`hidden_size` lendo o config por conta própria.
3. **O documento é parseado 4 vezes** por carga (§6.5), em quatro módulos que não
   compartilham o resultado.
4. **O par VQ atravessa o loader sem ser carregado** (G-1) e é lido de novo pela
   integração, do mesmo buffer.
5. **`role_evidence` e `model.id/revision/license` são validados e descartados**
   pelo `Document` (§6.3).
6. **`orientation` do documento não é comparada com nada** (§6.1, F1).
7. **O digest do container** só existe no caminho C/D e não ancora decisão alguma
   (§6.2, G-9).

### 3.1 Fronteiras de confiança

| Fronteira | Do lado não confiável | Do lado confiável | O que a cruza |
| --- | --- | --- | --- |
| **T1** arquivo → parser | header, metadados, diretórios, payloads | `ModelReader` limitado | bytes |
| **T2** documento → schema | JSON do documento | `Document` tipado | bytes ≤ 64 MiB |
| **T3** container → plano v3 | proveniência, classes, digests declarados | `Report` sem violações | comparações |
| **T4** documento+container → loader | tudo acima | `LoadedModel` | portões |
| **T5** loader → integração | nada (já verificado) | `ExperimentalIntegration` | valores |
| **T6** container → identidade do checkpoint | `model.id/revision/license` | pin do chamador | comparação exata |

A T5 é a única que não cruza nada não confiável — e é exatamente por isso que ela
não pode ser a única: o valor de segurança está em T1–T4.

---

## 4. Inventário de gaps

Formato fixo por gap: definição original (texto fiel ao relatório de B2.6), status,
evidência, impacto, dependências, risco, correção necessária, teste de fechamento,
prioridade e escopo. Prioridades: P0 = explorável hoje; P1 = quebra de garantia ou
de consistência entre camadas; P2 = estrutura/duplicidade com risco de regressão;
P3 = desempenho/medição.

### G-1 — o loader não materializa o par VQ; o kernel relê o container

> "B2.5 recusa carregar pares VQ porque não existe digest declarado do payload
> gerado, e isso continua correto. Consequência: o único jeito de usar o kernel
> sobre o par é um `ModelReader`, que lê o container de novo. O caminho vertical
> fecha o TOCTOU possuindo o arquivo inteiro uma vez, **não** fazendo o loader
> poss possuir o par. Um chamador que use `open_source` é responsável pela
> imutabilidade da fonte, e `ContainerSnapshot` diz isso explicitamente."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN** (por desenho; não é regressão) |
| **Evidência** | `loader.rs` passo 2 do plano: `None if quantized => plan.quantized.push(QuantizedSource{..}); continue` — comentário "no byte enters a consumable structure without a declared digest behind it". `integration.rs::EmbeddingBinding::verify` lê o par via `read_payload(reader, …)` a partir do mesmo `ModelReader`. Teste `the_lookup_outlives_a_rewritten_origin`. |
| **Impacto** | Arquitetura e desempenho: o kernel e o loader têm fontes distintas de bytes (mesmo buffer, caminhos diferentes); sem risco de correção, porque o buffer é imutável no caminho `open_path`. |
| **Dependências** | G-3 (sem âncora de digest, materializar o par só moveria o problema) |
| **Risco se aberto** | um chamador que use `open_source` com fonte mutável pode servir bytes diferentes aos dois caminhos; o `IntegrationLimits::max_container_bytes` não o protege |
| **Correção necessária** | dar ao par um digest verificável (G-3) e então `LoadedTensor`-izar codebook/índices como `VqPair { codebook: LoadedTensor, indices: LoadedTensor, layout }` |
| **Teste de fechamento** | carregar um container cujo par foi adulterado no arquivo *após* o loader abrir, e o loader recusar por digest; e o kernel consumir do `LoadedModel` sem reabrir (leitura contada = 0 na fonte depois do load) |
| **Prioridade** | **P2** (bloqueado por G-3) |
| **Escopo** | `loader.rs`, `integration.rs`, `attention_mask.rs` (padrão de snapshot), possivelmente `hpsi-format` (sem mudar formato) |

### G-2 — não há ponte v3 → `ArchitectureFacts`, e o resolvedor é de `matvec`

> "`resolve_vq_layout` recusa papéis que não são projeção com a mensagem "no lookup
> kernel is implemented", que B2.1 invalidou; e não existe conversão de documento v3
> para `ArchitectureFacts` (só v1/v2). O binding desta fase usa
> `resolve_vq_layout(..., None, allow_unverified = true)` e **reconfirma** a
> orientação pelo papel/`index_axis` do documento e pelas duas dimensões da
> configuração. Não corrigi `orientation.rs` porque isso mudaria um módulo auditado
> fora do escopo desta fase; a correção natural — um `resolve_vq_lookup_layout`
> espelhado — é a primeira tarefa de uma fase de consolidação."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN** — é o maior gap da arquitetura. Design completo na §8; **não implementado** nesta fase. |
| **Evidência** | `ArchitectureFacts::from_json` aceita só `version` 1 e 2 (`orientation.rs:898`); nenhum chamador passa um `Document` v3. `resolve_vq_layout(reader, name, facts: Option<&ArchitectureFacts>, allow_unverified)` — `integration.rs:528` chama com `None, true`. A mensagem obsoleta está em `orientation.rs:2590` ("no lookup kernel is implemented"). Nenhum `.rs` consome `Entry::orientation` (grep). Mutação reproduzível (§6.1) mostra que um `orientation` invertido passa com 0 violações. |
| **Impacto** | **Segurança e correção**: hoje a orientação que o kernel usa vem da proveniência do container, auto-atestada; o documento não a corrobora, e `allow_unverified=true` desliga o portão de assurance que existia para isso. O consumidor (integração) recria uma regra própria (`require_lookup_orientation`), o que funciona mas não é uma garantia da camada. |
| **Dependências** | nenhuma para o design; para implementar: F2 (role_evidence descartado) e F3 (vocabulário `output_embedding`) |
| **Risco se aberto** | um segundo consumidor que esqueça a checagem própria herda uma orientação não verificada; e o vocabulário de papéis continua ambíguo entre dialectos |
| **Correção necessária** | `ArchitectureFacts::from_document(&Document, &Profile)` — só a partir de documento já verificado, rejeitando conflitos, com mapa explícito de papéis (incluindo `output_embedding`) e sem inventar campos que o v3 não tem. Detalhe na §8. |
| **Teste de fechamento** | (a) documento v3 verificado + container ⇒ `facts` com N expectativas e 0 conflitos; (b) `resolve_vq_layout(reader, "gpt_neox.embed_in.weight", Some(&facts), false)` retorna `assurance=Confirmed`; (c) a mesma chamada com a proveniência adulterada em `orientation` **falha**; (d) o documento real do Pythia (com `output_embedding`) atravessa a bridge sem perder papéis; (e) um documento v3 não verificado (com 1 violação) não produz `facts` |
| **Prioridade** | **P1** (é o gap que habilita tudo o resto) |
| **Escopo** | `orientation.rs` (novo construtor, ~150 linhas), `orientation/manifest_v3/schema.rs` (`Entry::role_evidence`, ~15 linhas), `integration.rs` (trocar `None, true` por `Some(&facts), false`), testes novos; sem mudar formato nem códigos de erro |

### G-3 — o par VQ não tem digest próprio

> "`source_sha256` é uma identidade declarada, e o v3 a reporta como `declared` (26
> de 26). O que protege o par é o CRC32C do container, os descritores físicos e o
> digest declarado do tensor lógico — nenhum dos três é um digest recalculado do
> par. Um atacante que reescrevesse codebook e índices e recompusesse os CRCs
> passaria pelo v3; o binding o detectaria apenas contra o digest que **ele mesmo**
> registrou na abertura, não contra uma referência externa."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN** |
| **Evidência** | `grep` por digest de codebook/índices fora de `integration.rs`: nenhum produtor. `EmbeddingBinding::confirm_digests` compara contra `self.codebook_sha256`, gravado na abertura. CLI: `identidade: recomputada=68 declarada=26 indisponivel=0`. |
| **Impacto** | **Integridade**: um atacante com escrita no container e no documento de binding (ou com o documento original e CRC32C recomputável) não é detectado por nenhuma camada. |
| **Dependências** | G-1 (é o que impede materializar o par), G-2 (a bridge daria o `source_sha256` explícito como referência se o formato o declarasse) |
| **Risco se aberto** | substituição silenciosa do par; a única defesa é o digest que o próprio processo registrou, que não sobrevive a reinício |
| **Correção necessária** | declarar no container o digest do par (metadado aditivo em `metadata.model.architecture` ou `source_tensors[]`, sem tocar no layout físico v0.1) **ou** um campo v4 do documento; o primeiro é aditivo e não muda o formato |
| **Teste de fechamento** | reescrever codebook+índices, recompor CRC32C e os descritores, e o loader/binding recusar citando o digest declarado do par; e o caminho feliz continuar bit a bit idêntico |
| **Prioridade** | **P1** |
| **Escopo** | `model_import_writer.rs` (escrever), `loader.rs`/`integration.rs` (verificar), plano v3 (declarar) — decisão de formato primeiro |

### G-4 — 25 fontes VQ e 62 payloads não têm consumidor

> "Sem `matvec`, atenção, RoPE, layer norm, split QKV e logits, os bytes estão
> prontos e o runtime não existe. A matriz de §3 é a medida dessa distância: não é
> uma lacuna de integração, é o escopo de B3."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN** (fora do escopo desta fase por missão) |
| **Evidência** | matriz de B2.6: 62 `loaded_payload`, 25 `quantized_not_consumed`, 1 `quantized_consumed` |
| **Impacto** | Escopo, não defeito |
| **Dependências** | G-2 (qualquer runtime quer fatos arquiteturais verificados) |
| **Risco se aberto** | nenhum de segurança; o risco é construir o runtime sobre uma base sem bridge |
| **Correção necessária** | B3.2+: `matvec` sobre `VqMatrixView`, split QKV, RoPE, layer norm |
| **Teste de fechamento** | n/a nesta fase |
| **Prioridade** | **P3** |
| **Escopo** | futuro |

### G-5 — sem fonte densa do Pythia, não há alegação de fidelidade

> "Uma fase futura que receba o `model.safetensors` pode executar exatamente o teste
> da fixture (bits do denso × bits do lookup) e reportar a divergência legítima da
> quantização; esta fase não a estima."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **BLOCKED** (o arquivo não existe localmente e baixá-lo é proibido) |
| **Evidência** | B2.6 §5.2; `tests/fixtures/manifest_v3/corpus/tiny-tied.safetensors` é a única fonte densa commitada (38 894 B) |
| **Impacto** | Nenhum na arquitetura; limita a força de qualquer afirmação sobre o checkpoint |
| **Dependências** | decisão do usuário de fornecer o arquivo |
| **Risco se aberto** | ninguém pode afirmar fidelidade ao Pythia; a documentação deve continuar dizendo isso |
| **Correção necessária** | nenhuma de código: receber o arquivo e rodar o teste da fixture contra ele |
| **Teste de fechamento** | `integration_b26` com `PYTHIA_SAFETENSORS=…` reportando `max |Δ|` por tensor |
| **Prioridade** | **P3** |
| **Escopo** | teste condicional |

### G-6 — pico de memória amostrado, não atômico

> "1 ms de amostragem sobre ~1 s a ~18 s de processo; um pico mais curto escapa — a
> mesma ressalva de B2.5."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN** |
| **Evidência** | B2.6 §7.4; script PowerShell externo (não entregue) |
| **Impacto** | Só a confiança da medição |
| **Dependências** | nenhuma |
| **Risco se aberto** | superestimar a folga de memória |
| **Correção necessária** | contabilizar o pico dentro do processo (soma dos buffers vivos), o que exigiria instrumentar alocações |
| **Teste de fechamento** | comparação entre pico interno e externo dentro de 5% |
| **Prioridade** | **P3** |
| **Escopo** | instrumentação |

### G-7 — `MAX_LOOKUP_ROWS` acoplado a 64 MiB e à largura do Pythia

> "Para uma tabela mais larga, o teto de bytes é o que recusa primeiro; os dois
> limites se cobrem e nenhum é derivado do outro."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN** (comportamento correto, política redundante) |
| **Evidência** | `integration.rs::MAX_LOOKUP_ROWS = 1<<15`, `MAX_LOOKUP_OUTPUT_BYTES = 64 MiB`; teste `a_lookup_above_the_profile_is_refused_without_building_an_executor` |
| **Impacto** | Manutenção: dois números para uma política |
| **Dependências** | nenhuma |
| **Risco se aberto** | um limite de linhas escolhido para 512 colunas fica apertado ou frouxo em outra largura |
| **Correção necessária** | derivar o número de linhas do teto de bytes: `max_rows = max_bytes / (cols*4)` e manter o teto de bytes como único |
| **Teste de fechamento** | para 512, 2048 e 4096 colunas, `max_rows*cols*4 ≤ max_bytes` e o maior lote aceito é `floor` |
| **Prioridade** | **P3** |
| **Escopo** | `integration.rs` (API pública dos limites mudaria de forma compatível) |

### G-8 — a identidade do checkpoint não cobre o `model.files[]`

> "O caminho compara id, revisão, classe, tipo, fingerprint e o digest da
> configuração, mas não lê o `safetensors` original (que não existe aqui). O teste
> da fixture faz essa checagem de forma independente para o caso tiny; para o
> Pythia, ela fica registrada como não executável."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN** (parcialmente coberto na fixture) |
| **Evidência** | `CheckpointIdentity { model_id, revision, license, fingerprint, class, model_type, config_sha256, … }` — nenhum campo dos `model.files[]`. O documento real declara 1 arquivo: `model.safetensors`, 166 029 852 B, `sha256 3da38833…`. |
| **Impacto** | Correção: o pin do chamador identifica o *documento*, não os pesos de origem |
| **Dependências** | G-5 (mesma ausência de arquivo) |
| **Risco se aberto** | trocar o safetensors por outro com o mesmo documento (impossível sem o documento, mas o ponto é que a cadeia para no documento) |
| **Correção necessária** | incluir `model_files` em `CheckpointExpectation`, opcionalmente; o teste da fixture já compara o denso commitado |
| **Teste de fechamento** | expectativa com digest errado ⇒ `Identity` antes de abrir o container |
| **Prioridade** | **P2** |
| **Escopo** | `integration.rs` (struct e `require`) |

### G-9 — o digest do container é incondicional e custa 27% da carga

> "O SHA-256 do snapshot (197,9 ms para 29,8 MB) é o preço de poder nomear
> exatamente os bytes consumidos; ele não é exigido por nenhuma garantia de B2.1–B2.5
> e um caminho de produção o tornaria opcional. Nesta fase ele fica porque a
> evidência e o teste de paridade dependem dele."

| Campo | Conteúdo |
| --- | --- |
| **Status** | **OPEN**; decisão tomada na §9, implementação **não** feita nesta fase (muda API pública) |
| **Evidência** | B2.6 §7.2: `container_digest` 197,92 ms de 743,55 ms (26,6%). Consumidores de `ContainerSnapshot::Owned.sha256`: só `examples/integration_evidence.rs` (campo `container_sha256`) e um `assert` em `tests/integration_b26.rs`. Nenhuma comparação com referência declarada; nenhum portão o consulta. |
| **Impacto** | Performance (27% da carga) e **clareza de garantia**: um digest que ninguém compara pode ser lido como controle de integridade sem ser |
| **Dependências** | nenhuma |
| **Risco se aberto** | custo permanente em todo carregamento; risco de alguém tratá-lo como âncora de integridade |
| **Correção necessária** | tornar o digest opcional/lazy e documentar que ele **não** é uma garantia (§9) |
| **Teste de fechamento** | carga sem pedir digest não gasta tempo de hash (fase = 0 ns) e continua idêntica em resultado; carga com pedido devolve o mesmo valor de hoje |
| **Prioridade** | **P1** (custo e semântica), mas a correção muda API pública → proposta, não implementação |
| **Escopo** | `integration.rs` (`ContainerSnapshot`), `examples/integration_evidence.rs`, `tests/integration_b26.rs` |

---

## 5. Achados novos (F1…F9)

Estes não estavam no inventário de B2.6; saíram desta auditoria.

### 5.1 F1 — `orientation` do documento v3 não é vinculada a nada

**Evidência (reproduzível).** `hpsi manifest-verify` com o documento da fixture
tiny mutado em `tensor_role` e em `orientation`, contra `class-only.hpsi` e
`legacy.hpsi` (containers sem declaração de manifesto, para não tropeçar antes no
plano de binding):

| Mutação | Exit | Linhas |
| --- | --- | --- |
| `orientation: conv1d_in_out` numa matriz cuja proveniência diz `linear_out_in` | **0** | `violacoes=0 achados=1` (só `v3.binding.undeclared`) |
| `orientation: linear_out_in` (controle) | 0 | idem |
| `tensor_role: [conv1d_projection]` + `conv1d_out_in` | **1** | `violacao v3.profile.role_mismatch` |

Script e saídas em `.tmp-phase4/phaseB31/` (`orientation_binding_probe.py`,
`manifest-orientation-*.json`, `orientation-binding.json`).

**Causa.** O plano `profile` compara `class`, `shape`, `dtype`, `tensor_role`,
`index_axis`, `layer`, `fusion`, `norm_component`, `shared_group`, `predicate` — e
`Slot` **não tem** campo de orientação. Não existe código `v3.source.orientation_mismatch`
no catálogo de 71. O plano `source` compara forma, dtype, digest, disposição e
codebook — não orientação.

**Consequência.** `Entry::orientation` é hoje dado inerte. A orientação que o kernel
usa vem da proveniência e é corroborada apenas pelo consumidor (integração) e pela
configuração. Uma bridge que a torne autoritativa precisa decidir isto explicitamente
(§8.4) — é uma das razões para o design vir antes do código.

**Classificação.** Pertence a G-2; prioridade P1; correção exige decisão de contrato
(novo código de diagnóstico ou checagem no consumidor), portanto **proposta**.

### 5.2 F2 — `role_evidence` é validado só como array, e o Rust o descarta

| Implementação | O que faz com `role_evidence` |
| --- | --- |
| `manifest_v3/schema.rs` | valida que é array e ≤ 64 entradas; **não guarda** em `Entry` |
| `tools/manifest_v3.py` | valida array e ≤ `MAX_EVIDENCE`; **guarda** no dict |
| `tools/audit_hpsi_container.py` | valida o conteúdo de cada linha (`role_evidence_expectation`), exige que o papel da linha esteja na lista e que alias não repita |
| `orientation.rs` (v2) | valida o conteúdo (`RoleEvidence::from_json`): papel ↔ orientação, `index_axis` só para `embedding_table` |
| `manifest_v2.rs` | valida e **guarda** |

Ou seja: o dialecto v3 **permite** um campo cujo conteúdo ninguém valida nos
parsers v3, mas que o auditor Python usa e o v2 exige que seja coerente. Nenhuma
fixture v3 carrega `role_evidence`, então a suíte de 74 casos não vê a diferença.

**Classificação.** Bloqueia a paridade da bridge (G-2); prioridade P1; correção:
guardar o campo em `Entry` e validá-lo com `RoleEvidence::from_json` (reuso, sem
código novo de diagnóstico) — mas isso **estreita** o dialecto aceito, logo é
decisão de contrato. Proposta.

### 5.3 F3 — vocabulário de papéis difere entre v3 e `TensorRole`

`v3` aceita seis tokens: `linear_projection`, `conv1d_projection`, `embedding_table`,
`output_embedding`, `other`, `unknown`. `TensorRole::parse` aceita cinco (sem
`output_embedding`) e é usado pelo v2 e por `resolve_vq_layout`.

Consequência concreta e medida: **o documento real do Pythia declara
`output_embedding` para `embed_out.weight`** — e o perfil `hpsi-fp/gpt_neox/1`
também o exige. Uma bridge que reutilize `TensorRole::parse` falharia no documento
pinado.

**Classificação.** G-2; P1; correção: variante nova em `TensorRole` (aditiva) com
mapeamento explícito, ou papel `Other` documentado — decisão de contrato.

### 5.4 F4 — o `Document` v3 é lossy

Campos validados e não guardados: `model.id`, `model.revision`, `model.license`,
`role_evidence`, `provenance[].source_sha256` (consultado via `ContainerSource`, não
pelo `Document`). A integração já contorna o primeiro grupo relendo o JSON cru com
`serde_json`, e o próprio código diz por quê ("the v3 `Document` validates them and
does not keep them"). O segundo grupo ficou sem contorno.

**Classificação.** Consolidação estrutural; P1 para a bridge, P2 em geral; correção:
guardar o que os consumidores comprovadamente precisam (`model`, `role_evidence`),
sem mudar o dialecto.

### 5.5 F5 — quatro parses do mesmo documento por carga

`integration::open_path` → `parse` (`integration.rs:1110`); `SafeLoader::load_measured`
→ `parse` (`loader.rs:537`); `verify_container` → `schema::parse` (`mod.rs:226`);
`MaskSet::verify` → `parse` (`attention_mask.rs:265`). Quatro `Document` alocados
para os mesmos 34 KB, ~1,09 ms cada ⇒ ~4,4 ms dos 743,55 ms.

Não é TOCTOU (os bytes são `&[u8]` imutáveis durante a chamada), e não é uma
garantia: é trabalho repetido com quatro oportunidades de interpretação
independente. **P2**; correção: as camadas de baixo aceitarem `&Document`, com as
variantes por bytes mantidas como fachada (`parse` uma vez no topo). Escopo:
`loader.rs`, `attention_mask.rs`, `manifest_v3/mod.rs` — mudança de assinatura
interna; proposta.

### 5.6 F6 — dois tetos de memória e uma constante com dois significados

`LoaderLimits::max_resident_bytes` conta máscaras + payloads, **não** a fonte que o
chamador segura (o `Arc<[u8]>` de 29,8 MB no caminho `open_path`).
`IntegrationLimits::max_container_bytes` cobre a fonte. Nada soma os dois. Além
disso `MAX_RESIDENT_BYTES == MAX_SNAPSHOT_BYTES == 256 MiB`: um modelo cujas
máscaras saturarem o teto de snapshot não deixa byte para payload, e o erro que
aparece é de `Budget` (correto) mas a causa é o acoplamento.

**P2**; correção: documentar a soma como responsabilidade de quem compõe (já está,
em B2.6 §7.4) e desacoplar as duas constantes (`MAX_RESIDENT_BYTES` derivado de
`MAX_SNAPSHOT_BYTES + margem` explícita). Proposta.

### 5.7 F7 — 4 de 9 alvos de fuzz nunca são construídos nem executados no CI

| Alvo | Arquivo | Em `ci.yml` | Em `fuzz.yml` | Seeds rastreados |
| --- | --- | --- | --- | --- |
| `fuzz_header` | sim | sim | sim | 1 |
| `fuzz_model_reader` | sim | sim | sim | 1 |
| `fuzz_ops_audit` | sim | sim | sim | 8 |
| `fuzz_ops_vq` | sim | sim | sim | 4 |
| `fuzz_entry_layout` | sim | sim | sim | 5 |
| `fuzz_manifest_v2` | sim | **não** | **não** | — (usa `regressions/manifests`, 15) |
| `fuzz_manifest_v3` | sim | **não** | **não** | — |
| `fuzz_manifest_audit` | sim | **não** | **não** | — (usa `regressions/manifests`) |
| `fuzz_manifest_v3_container` | sim | **não** | **não** | **6, ninguém os roda** |

`ci.yml` lista os mesmos cinco alvos em quatro lugares (preparo de corpus, build,
smoke, validação). `fuzz/README.md` lista oito alvos, diz que o workflow "runs both
targets" e fala em "catálogo de 56" códigos — o catálogo real tem **71**
(confirmado: 71 em Rust, 71 em Python, conjuntos idênticos).

Os dois alvos não executados que mais importam são `fuzz_manifest_v3` (o verificador
do dialecto) e `fuzz_manifest_v3_container` (o plano de binding, exatamente o que
B2.5/B2.6 usam) — o segundo tem seis seeds versionados que nada executa.

**Classificação.** Verificação de segurança; **P1**; correção: acrescentar os quatro
alvos às duas matrizes, usar o padrão tolerante de `fuzz.yml` (`if [ -d regressions/$target ]`)
para os que não têm conjunto próprio, apontar `fuzz_manifest_v2`/`fuzz_manifest_audit`
para `regressions/manifests/` e corrigir o README. **Não implementado nesta fase**
(seria a segunda correção simultânea); é o próximo passo recomendado (§11).

### 5.8 F8 — `CheckpointIdentity.license` é lido e nunca comparado

`require` compara cinco campos (`model.id`, `model.revision`, `fingerprint`,
`class`, `model_type`); `license` é carregado no struct e não entra na comparação.
**P3**; correção: compará-lo ou removê-lo (mudança de API pública → proposta).

### 5.9 F9 — o `allow_unverified = true` da integração desliga um portão

`EmbeddingBinding::verify` chama `resolve_vq_layout(reader, name, None, true)`; o
`true` é `allow_unverified`, que existe para que o chamador *aceite* uma orientação
não confirmada. A segurança atual vem de duas checagens posteriores da própria
integração (`require_lookup_orientation` e as duas dimensões da configuração). É
defensável, mas a garantia mora no consumidor e não na camada — exatamente o que a
bridge da §8 elimina. **P1**, dentro de G-2.

---

## 6. Comparação Rust × Python

### 6.1 O que é duplicado, e onde

| Contrato | Rust | Python | Teste de paridade |
| --- | --- | --- | --- |
| Dialecto v3 (schema + 4 planos + perfil) | `manifest_v3/*` (5 434 linhas) | `tools/manifest_v3.py` (3 226) | `tests/test_manifest_v3.py` (74 casos dourados) |
| Leitor do container (header, descritores, CRC32C) | `hpsi-format/reader.rs` | `audit_hpsi_container.py` | `tests/test_audit_hpsi_container.py` |
| Matriz de layout (papel ↔ orientação ↔ eixo) | `validate_entry_layout` | `entry_layout_violation` | `tests/test_embedding_layout_parity.py`, `fixtures/embedding_layout_cases.json` |
| Resolução de papel e assurance | `resolve_role`/`RoleResolution` | `resolve_role`/`role_assurance` | `tests/test_architecture_oracle.py` |
| Aritmética de seletores | `orientation::index_payload_bytes` | `selector_payload_bytes` | **nenhum até esta fase** (ver 6.4) |
| Decodificação VQ | `vq.rs` | `reconstruct_matrix`/`unpack_selectors` | `test_lookup_kernel_parity.py`, `test_lookup_b22_differential.py` |
| Predicado de máscara | `attention_mask.rs` | `check_predicate` | `test_attention_mask_parity.py` |
| Bridging e classes | `container.rs` | `check_binding` | `test_manifest_v3_container_parity.py` |

### 6.2 Onde os dois concordam (verificado nesta fase)

- Catálogo de 71 códigos: conjuntos **idênticos** em Rust e Python (diff vazio).
- 74 casos dourados: `casos: 74; falhas: 0`.
- Paridade da integração e do layout: 15 testes passando.

### 6.3 Onde um guarda o que o outro descarta

`role_evidence` (F2): Python guarda e valida o conteúdo no auditor; Rust valida só a
forma no v3 e guarda no v2. `model.id/revision/license` (F4): nenhum dos dois
guarda no `Document`; o Rust relê o JSON cru.

### 6.4 A divergência que existia — e a correção

Três implementações da mesma aritmética:

| Implementação | Regra |
| --- | --- |
| `orientation::index_payload_bytes` | por linha: `groups×k` precisa ser par; `bytes = rows × (groups×k)/2` |
| `audit_hpsi_container.selector_payload_bytes` | idem |
| `integration::selector_bytes` (antes) | total: `bytes = (rows×groups×k + 1)/2` |

Para toda tabela com contagem **ímpar** de seletores por linha (por exemplo `[rows, 8]`
com um codebook), o binding aceitava um stream que `HpsiVqExecutor::new` recusa: a
falha aparecia na camada errada, depois de ler e digerir o par. Medido numa grade de
448 formas (1–4 codebooks × 1–16 grupos × 7 contagens de linhas): **112 discordâncias
antes, 0 depois**. Nenhuma fixture existente tem contagem ímpar, que é por que a
suíte nunca tinha visto.

### 6.5 Divergências que permanecem (por decisão, não por defeito)

- O Python **não** tem loader: ele audita bytes. Não há paridade a exigir.
- O Python **não** tem integração nem identidade de checkpoint.
- `fuzz_manifest_v3` afirma "catálogo de 71" no comentário e o README diz 56
  (F7): documentação desatualizada, não divergência de código.

---

## 7. Decisões desta fase

| # | Decisão | Razão |
| --- | --- | --- |
| D1 | Auditar sem alterar nenhum contrato v1/v2/v3, formato v0.1, codecs ou limites de segurança | missão §2 |
| D2 | Implementar **uma** correção: a aritmética de seletores | é a única P1 com escopo isolado, teste local executável e zero risco a v0.1 |
| D3 | **Não** implementar a bridge da §8 | cria vocabulário e política novos; missão §5 manda projetar antes |
| D4 | **Não** mudar `ContainerSnapshot` (§9) | altera API pública; missão §7 manda propor |
| D5 | **Não** tocar em CI nesta fase (F7) | não implementar várias correções simultaneamente |
| D6 | Não usar `allow_unverified=true` como solução | ele desliga um portão; a correção é a bridge, não o flag |
| D7 | Registrar F1 com prova por mutação, e não só por leitura | uma afirmação de auditoria precisa de um caso que a mostre |

---

## 8. B3.2 — design da ponte v3 → `ArchitectureFacts` (não implementado)

### 8.1 O problema, em uma frase

O sistema sabe *verificar* um container contra um documento, e sabe *usar* fatos
arquiteturais de um manifesto v1/v2, mas não sabe transformar o primeiro no
segundo — então todo consumidor que precisa de fatos os obtém por conta própria
(hoje: só a integração, com duas checagens locais).

### 8.2 Requisitos

1. **Só de documento verificado.** A ponte recebe um `Document` que já atravessou o
   plano `schema` (e, quando houver container, os quatro planos até `exit 0`). Ela
   não revalida o dialecto e não aceita bytes crus.
2. **Nada de metadado declarativo sem verificação.** `source_sha256` declarado não
   entra como fato de layout; `orientation` só entra se a §8.4 decidir que sim.
3. **Conflito é recusa, não escolha.** Se o documento e o perfil derivado do config
   discordarem em `class`, `shape`, `dtype`, `tensor_role` ou `index_axis`, a ponte
   falha — mas isso só pode acontecer com um `Document` que não passou pelo plano
   `profile`, então a ponte trata como erro de uso.
4. **Códigos e semântica preservados.** A ponte não inventa `v3.*`; ela devolve
   `OrientationError` com o vocabulário que `resolve_vq_layout` já reporta.
5. **Uma fonte de verdade.** Depois da ponte, `ArchitectureFacts` é a única coisa que
   os consumidores de layout leem.
6. **Sem suporte fictício.** Um `model_type` sem perfil registrado não produz fatos.
7. **Testável isoladamente.** A ponte é uma função pura de `(&Document, &Profile)`.

### 8.3 Assinatura proposta

```rust
impl ArchitectureFacts {
    /// Fatos arquiteturais de um documento v3 já verificado.
    ///
    /// O perfil é obrigatório: é o que declara o que a arquitetura *deve* ter, e
    /// é a única fonte de `class/shape/dtype` esperados. O documento diz o que o
    /// artefato *tem*; a ponte exige que os dois concordem.
    pub fn from_verified_document(
        document: &Document,
        profile: &Profile,
    ) -> Result<Self, OrientationError>;
}
```

### 8.4 As quatro decisões que a ponte força

| # | Questão | Opções | Recomendação | Por quê |
| --- | --- | --- | --- | --- |
| Q1 | `Entry.orientation` vira `ArchitectureExpectation.orientation`? | (a) sim, e o plano `source` passa a comparar; (b) sim, como fato sem verificação (assurance `declared`); (c) não | **(a)**, com código novo `v3.source.orientation_mismatch`... **ou** (b) se o contrato v3 estiver congelado | hoje (F1) o campo não vincula nada; ignorá-lo perpetuaria a decoração, mas (a) muda o contrato v3 |
| Q2 | Como mapear `output_embedding`? | (a) variante nova em `TensorRole`; (b) `Other`; (c) descartar | **(a)** | o documento pinado e o perfil usam o token; descartar perde a única evidência de que a cabeça de saída existe |
| Q3 | `role_evidence` entra? | (a) guardar em `Entry` e validar; (b) ignorar | **(a)** | é o que o v2 exige e o auditor Python usa; sem isso a ponte é mais fraca que a alternativa já existente |
| Q4 | `aliases` viram expectativas? | (a) sim; (b) não | **(a)** | o v3 já os valida (dono único, sem colisão) e o v2 os usa para tied embeddings |

Q1 é a única que **muda o dialecto** (novo código de violação) e portanto não pode
ser decidida por implementação: fica como pergunta ao revisor. Q2 e Q3 são aditivas
(não recusam nada que hoje seja aceito, exceto `role_evidence` incoerente — o que
*é* uma recusa nova, se Q3 = "validar").

Ressalva honesta: Q3 = validar **estreita** o conjunto aceito hoje (um documento com
`role_evidence` incoerente passa no v3 e passaria a falhar). Se o dialecto for
imutável, a alternativa é guardar sem validar e deixar a ponte recusar — mas então
a ponte herda a obrigação de validar, e o Python continua sendo a única
implementação que checa conteúdo.

### 8.5 Invariantes da ponte

1. `facts.expectations.len() == document.tensors.len()` — nenhuma entrada é perdida.
2. Para toda entrada: `facts.expectation(name).source_shape == Some(entry.shape[..2])`
   quando a entrada é rank 2, e `None` caso contrário.
3. `facts.model_type == Some(document.architecture.model_type.clone())`.
4. `facts.rules` reflete `document.rules` (inclusive `require_sha256`).
5. `facts.identity` é `ManifestIdentity::none()` — um documento v3 não estabelece
   identidade de manifesto v2, e a ponte não pode fingir que estabelece.
6. A ponte é **determinística**: a mesma dupla (documento, perfil) produz fatos iguais
   byte a byte (ordenados por nome).
7. Nenhuma expectativa carrega um campo que o documento não declarou.

### 8.6 Testes previstos

| Teste | O que fixa |
| --- | --- |
| `the_pinned_pythia_document_bridges_to_facts` | 94 expectativas, `embedding_table` + `output_embedding` preservados |
| `the_bridged_pythia_facts_confirm_the_embedding_orientation` | `resolve_vq_layout(..., Some(&facts), false)` ⇒ `Confirmed`, sem `allow_unverified` |
| `a_bridged_document_with_a_stale_orientation_is_refused` | proveniência adulterada ⇒ erro de orientação, não aceite |
| `a_tied_fixture_bridges_with_the_output_embedding_absent` | `absent` não vira expectativa |
| `the_bridge_is_deterministic` | duas chamadas, fatos idênticos |
| `a_document_that_did_not_pass_the_profile_plane_cannot_bridge` | ponte exige documento + perfil coerentes |
| `every_registered_role_token_has_a_mapping` | tokens do v3 sem pânico nem mapeamento silencioso |

### 8.7 O que a ponte **não** resolve

G-1 e G-3 continuam abertos: mesmo com fatos verificados, o par VQ não tem digest
próprio e o loader não o materializa. A ponte fecha a *autoridade* da orientação, não
a *integridade* do par.

---

## 9. G-9: decisão sobre o digest do container

### 9.1 O que o digest é, e o que ele não é

| Pergunta | Resposta com evidência |
| --- | --- |
| Alguém compara esse digest com uma referência externa? | **Não.** Nenhum campo de documento ou container nomeia o digest do container. O documento declara digests dos *pesos de origem*, não do `.hpsi`. |
| Algum portão o consulta? | **Não.** `open_path` calcula e guarda; `audit_boundaries` não o usa; o loader não o vê. |
| Ele protege contra TOCTOU? | **Não.** O que protege é o buffer único (`Arc<[u8]>`), provado por `the_lookup_outlives_a_rewritten_origin`. |
| Ele protege contra substituição do arquivo entre aberturas? | **Parcialmente e sem referência**: só permite comparar duas aberturas no mesmo processo, comparando com o que o próprio processo registrou. |
| Alguém consome? | `examples/integration_evidence.rs` (campo `container_sha256`) e um `assert` de teste. |

Conclusão: é **um rótulo de auditoria**, não um controle. O custo de 197,92 ms
(26,6% da carga) compra reprodutibilidade de relatório.

### 9.2 Opções

| Opção | Custo | Garantia | Compatibilidade | Veredito |
| --- | --- | --- | --- | --- |
| (A) manter obrigatório | 197,92 ms sempre | nenhuma adicional | nenhuma mudança | rejeitada: paga-se em toda carga por um rótulo |
| (B) opcional/lazy, calculado sob pedido | 0 por padrão; 197,92 ms quando pedido | nenhuma adicional | muda `ContainerSnapshot::Owned.sha256` para `Option`/método | **recomendada** |
| (C) cacheável em disco | 0 após a primeira | nenhuma (o cache não é autenticado) | arquivo novo, sem dono | rejeitada: cria estado mutável que ninguém valida |
| (D) etapa separada (`hpsi container-digest`) | 0 no caminho quente | nenhuma | nova subcomando | aceitável, mas (B) já a contém |

### 9.3 Desenho recomendado (B)

```rust
pub enum ContainerSnapshot {
    /// Bytes possuídos pelo caminho; o digest é calculado apenas se pedido.
    Owned { bytes: u64 },
    CallerProvided,
}

impl ExperimentalIntegration {
    /// SHA-256 dos bytes que este caminho leu. Não é garantia de integridade:
    /// é o nome do buffer, para relatório e comparação de duas aberturas.
    pub fn container_digest(&self) -> Result<String, IntegrationError>;
}
```

Com cache interno (`OnceLock<String>`) para que duas chamadas não custem duas vezes.
O doc-comment deve dizer, sem rodeio, que **nenhuma garantia depende dele** — que é a
parte que hoje falta.

### 9.4 Threat model que justifica a mudança

| Cenário | Antes | Depois |
| --- | --- | --- |
| Atacante troca o `.hpsi` entre a abertura e o uso | buffer único já impede | igual |
| Atacante troca o `.hpsi` antes da abertura, mantendo o documento | v3 recusa por digests de payload/`source_sha256` declarado | igual |
| Atacante troca o container **e** o documento de binding | nada detecta (G-3) | igual — o digest não ajudaria, porque o atacante o recalcularia |
| Auditor quer citar "os bytes exatos desta execução" | digest disponível | digest disponível, sob pedido |

Em nenhuma linha o digest altera o resultado de um portão. Por isso torná-lo
opcional **não relaxa verificação**: não havia verificação.

### 9.5 Testes de fechamento

1. `load_without_a_digest_costs_nothing`: `container_digest_nanos == 0` e
   `resident_bytes`/`binding` idênticos aos de hoje.
2. `the_digest_is_the_same_when_asked`: valor igual ao de hoje
   (`b55d0b6e…` para `pythia94.hpsi`).
3. `the_digest_is_computed_once`: segunda chamada custa 0 ns.
4. `a_caller_provided_snapshot_has_no_digest`: `CallerProvided` ⇒ erro explícito, não
   digest inventado.

---

## 10. B3.3 — plano de fechamento

### 10.1 Grupos

**Grupo A — correções antes de qualquer runtime** (segurança, consistência,
trust boundary, determinismo, correctness)

| Gap | Prioridade | Por que antes de um runtime |
| --- | --- | --- |
| G-2 + F1/F2/F3/F9 | P1 | é a autoridade de orientação; um runtime construído sobre `allow_unverified` herda uma garantia que mora no consumidor |
| G-3 | P1 | integridade do par VQ; sem ela, todo consumo é sobre bytes sem âncora |
| G-9 | P1 | semântica (um digest que não é garantia) e 27% do custo |
| F7 | P1 | os dois alvos de fuzz que cobrem v3 e binding não rodam |

**Grupo B — consolidação estrutural**

| Gap | Prioridade | Conteúdo |
| --- | --- | --- |
| G-1 | P2 | materializar o par (depende de G-3) |
| F4 | P2 | `Document` deixar de ser lossy |
| F5 | P2 | um parse por carga |
| F6 | P2 | desacoplar os dois tetos de memória |
| G-8 | P2 | identidade cobrir `model.files[]` |
| F8 | P3 | `license` comparado ou removido |

**Grupo C — otimização opcional**

| Gap | Prioridade | Conteúdo |
| --- | --- | --- |
| G-6 | P3 | pico de memória atômico |
| G-7 | P3 | derivar o teto de linhas do teto de bytes |
| G-4 | P3 | runtime (B3.2+, fora desta trilha) |
| G-5 | P3/BLOCKED | fidelidade ao Pythia |

### 10.2 Sequência, com dependências

```
1. F7  (CI: 9 alvos no smoke)                      — sem dependências, hoje
2. G-9 (digest opcional/lazy)                      — sem dependências, muda API
3. G-2 (bridge v3 → ArchitectureFacts)             — depende de Q2/Q3 (vocabulário)
   └── F1 fica decidido junto (Q1: vincular orientation ou documentar que não)
   └── F9 desaparece (a integração passa a `Some(&facts), false`)
4. G-3 (digest do par)                             — depende de decisão de formato
5. G-1 (loader materializa o par)                  — depende de 4
6. F5 (um parse por carga)                         — depende de 3 (a bridge quer &Document)
7. F4 (Document completo)                          — depende de 3
8. F6, G-8, F8                                     — independentes
9. B3.2+ (runtime: matvec, split QKV, RoPE, norm)  — depende de 3 e 5
```

A ordem é por dependência real, não por prioridade: F7 e G-9 podem começar hoje;
a bridge é o eixo de tudo o mais; G-3/G-1 formam um par; o runtime é o último.

### 10.3 Por que a primeira correção não foi a bridge

A bridge é o gap de maior impacto e o mais fácil de *descrever*, mas a §8.4 mostra
quatro decisões que ela força, duas delas alterando o dialecto v3 (Q1 e Q3). A missão
proíbe implementar antes de apresentar o design; e implementar a ponte "com as
decisões que eu preferir" seria exatamente o que a auditoria não deve fazer.

---

## 11. A correção implementada

### 11.1 O problema

`crates/hpsi-ops/src/integration.rs` calculava o tamanho do stream de seletores
arredondando o **total** (`(rows×groups×k + 1) / 2`). O kernel de B2.1 endereça
**linhas**, e `vq::selectors_per_row` recusa qualquer linha com contagem ímpar. O
auditor Python (`selector_payload_bytes`) e a matriz de layout
(`orientation::index_payload_bytes`) já usavam a regra por linha.

Efeito: para uma tabela cujo número de seletores por linha é ímpar (por exemplo
`[rows, 8]` com um codebook), o binding declarava "representável", lia e digeria o
par e só então `HpsiVqExecutor::new` recusava — a camada errada, depois do trabalho.

### 11.2 A correção

| Antes | Depois |
| --- | --- |
| `selector_bytes` calculava localmente, arredondando o total | delega à única aritmética da crate, `orientation::index_payload_bytes` (agora `pub(crate)`), mantendo apenas o limite `1..=4` de codebooks que é do kernel |
| mensagem "has no representable selector stream" | "has no row-addressable selector stream, so the lookup kernel cannot index it" |
| sem teste do caso | dois testes novos |

`orientation.rs` mudou em duas linhas de código (`fn` → `pub(crate) fn`) e nove de
documentação; nenhuma assinatura pública mudou.

### 11.3 Testes que reproduzem o problema

| Teste | O que prova |
| --- | --- |
| `a_table_the_kernel_cannot_row_address_is_refused_by_the_binding` | `[4,8]` k=1, `[4,8]` k=3 e `[4,24]` k=1 são recusados (antes: aceitos como 2, 6 e 6 bytes); `[2,8]` k=2 e `[4,16]` k=3 continuam aceitos com os valores certos |
| `every_accepted_shape_has_a_byte_aligned_row` | para 448 formas (4 codebooks × 16 grupos × 7 contagens), todo aceito tem contagem par por linha e `bytes == rows × per_row/2` — a invariante que estava violada |
| `the_selector_arithmetic_is_the_packed_stream_and_refuses_invalid_shapes` (ajustado) | Pythia 50 304×512 ⇒ 1 609 728; transposta simétrica; bordas |

### 11.4 Paridade com o Python

Grade de 448 formas comparada com `tools/audit_hpsi_container.selector_payload_bytes`:

| Antes | Depois |
| --- | --- |
| **112 discordâncias** (todas em contagem ímpar por linha) | **0 discordâncias** |

Nenhuma fixture do repositório tem contagem ímpar, então os 74 casos dourados e os
759 testes Python não mudam — e é por isso que a divergência sobreviveu a B2.6.

### 11.5 O que a correção não faz

Não muda o formato, não muda códigos de erro (`Binding` continua sendo o código),
não altera nenhum binding existente (Pythia e fixture tiny têm contagem par: 64 e 4
seletores por linha), e não fecha G-1/G-3 — o par continua sem âncora de digest.

---

## 12. Testes executados

| Comando | Resultado |
| --- | --- |
| `cargo test -q -p hpsi-ops --lib integration::` | **8 passed**, 0 failed (6 antigos + 2 novos) |
| `cargo test -q -p hpsi-ops --test integration_b26` | **24 passed**, 0 failed (16,56 s) |
| `cargo test -q --workspace` | **563 passed**, 0 failed, 32 blocos (`561` antes + 2) |
| `cargo clippy --workspace --all-targets -- -D warnings` | **0 warnings** |
| `cargo fmt --all --check` | limpo |
| `python -m pytest tests -q` | **759 passed**, 0 failed (939,00 s) |
| `python -m pytest tests/test_b26_integration_parity.py tests/test_embedding_layout_parity.py -q` | **15 passed** (222,59 s; subconjunto rodado antes da suíte completa) |
| `python tools/manifest_v3_suite.py --check` | **`casos: 74; falhas: 0`** |
| Differential de seletores (scratch, 448 formas) | **0 discordâncias** contra o Python |
| Mutação de `orientation` (scratch, 6 execuções) | resultado registrado na §5.1 |

Não executados, e por quê:

- Nada da suíte ficou de fora: `cargo test`, `pytest` completo, os 74 dourados,
  clippy e fmt foram executados depois da correção.
- Fuzz: exigiria nightly + `cargo-fuzz`, e instalar toolchain é proibido pela missão.
  É justamente o que F7 pede (e o motivo de F7 ser o próximo passo).
- Benchmarks: a correção não altera caminho quente (nenhuma fixture tem contagem
  ímpar); repetir os 743 ms não produziria informação nova, e a missão pede para não
  repetir benchmarks sem necessidade.

---

## 13. Arquivos alterados, commits e SHAs

### 13.1 Diffstat

```
 crates/hpsi-ops/src/integration.rs | 80 +++++++++++++++++++++++++++++++++-----
 crates/hpsi-ops/src/orientation.rs | 10 ++++-
 2 files changed, 80 insertions(+), 10 deletions(-)
```

Mais este relatório (não contado acima).

### 13.2 Commits

| SHA | Mensagem |
| --- | --- |
| `ee90b87` | `fix(integration): recusar tabelas que o kernel de lookup nao consegue enderecar` |
| *(este relatório)* | `docs(b3.1): auditoria arquitetural e inventario de lacunas` |

Base: `c4ce60c`. Nenhum `push`, `merge`, `rebase`, `reset`, `clean`, `tag`, `release`
ou `deploy`; nenhum `git add -A`; nenhuma dependência nova; nenhum `unsafe` (o
workspace declara `unsafe_code = "forbid"`).

---

## 14. Estado dos não rastreados

| Momento | Não rastreados |
| --- | --- |
| Entrada | 63 |
| Saída | 64 (`.tmp-phase4/phaseB31/` é novo) |

O diretório novo contém apenas evidência desta fase: `orientation_binding_probe.py`,
os três documentos mutados, `orientation-binding.json` e os logs de teste. Nenhum
arquivo pré-existente mudou de estado; `.tmp-phase4/phaseV3R/pythia94.hpsi` foi
apenas lido.

---

## 15. Limitações desta auditoria

1. **A leitura foi dirigida por risco, não exaustiva.** Li as interfaces e os
   caminhos de dados de todas as 14 camadas, mas não reli as 16 186 linhas de
   `hpsi-ops` nem as 11 113 linhas de `tools/*.py`. Achar F1 e a divergência de seletores
   exigiu ler código específico; pode haver mais casos como esses fora do caminho
   que segui.
2. **A suíte Python foi reexecutada depois da correção** (759 passed), mas nenhuma
   verificação Python foi escrita *para* a correção: a paridade dos seletores foi
   medida em script de scratch, não virou teste permanente. Fechá-la como teste
   permanente exige expor a predicao ao Python, o que é mudança de API.
3. **A paridade Rust/Python é medida nos casos que existem**, não no espaço todo. A
   divergência de seletores é a prova: 448 formas revelaram 112 discordâncias que
   nenhuma fixture continha.
4. **F7 não foi corrigido nem executado**: sem nightly, não há como provar localmente
   que os quatro alvos compilam. A evidência é estrutural (arquivos existem, CI não
   os lista, seeds existem e não são usados).
5. **A bridge da §8 não tem protótipo.** As assinaturas e invariantes são propostas;
   Q1 e Q3 mudam o dialecto e precisam de decisão.
6. **G-6 continua amostrado**: os números de memória são high-water marks externos.
7. **Nenhuma afirmação sobre o Pythia real foi feita além do que o container prova**:
   G-5 e G-8 continuam bloqueados pela ausência do `model.safetensors`.

---

## 16. Próximo gate recomendado

**Revisar esta auditoria e autorizar, nesta ordem:**

1. **F7** — CI passa a construir e executar os 9 alvos, com seeds de
   `regressions/manifests` para os dois manifestos e os 6 de
   `fuzz_manifest_v3_container`; README corrigido (9 alvos, 71 códigos). Escopo:
   `.github/workflows/{ci,fuzz}.yml`, `fuzz/README.md`. Risco: nenhum sobre v0.1.
2. **G-9** — `ContainerSnapshot` perde o digest obrigatório; `container_digest()`
   sob pedido, com o doc-comment dizendo que não é garantia. Escopo:
   `integration.rs` + exemplo + teste. Risco: API experimental de uma fase.
3. **G-2** — decidir Q1 (vincular `orientation` ou declarar que não) e Q3
   (`role_evidence` valida ou não), e então implementar
   `ArchitectureFacts::from_verified_document` com os sete testes da §8.6.

Não recomendo começar o runtime (G-4) antes de 3: seria construir sobre a única
camada cuja autoridade ainda não é verificada.

**Nenhuma nova fase foi iniciada. B3.2 e B3.3 não foram implementados.**
