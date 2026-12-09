# HPSI D-15AC — Plano de Prontidão para Implementação da R-2

**Missão:** DSV4 — HPSI D-15AC: R-2 Implementation Readiness Plan.  
**Data:** 2026-12-04.  
**Natureza:** planejamento documental; nenhuma implementação, teste, fixture, schema, contrato, workflow ou dependência foi alterado.  
**Veredito deste plano:** `PLAN_READY_WITH_RESTRICTIONS`.  
**Autorização de implementação:** `NOT_AUTHORIZED`.  
**R-2:** `OPEN`. **R-2a:** `OPEN` (alternativa A aprovada). **R-2b:** `OPEN`. **R-2c:** `OPEN`. **B3.6:** `BLOCKED`.

> Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria.

Este documento é um plano. Ele não é autorização, não é prova de execução e não altera o estado dos riscos. A conclusão de qualquer gate descrito aqui também não é autorização para o gate seguinte.

---

## 0. Sumário executivo

O escopo da R-2 é uma única regra de admissão documental: **um nome de parâmetro não pode pertencer a duas identidades em um mesmo manifesto**. A decisão D1-A restringe essa regra à fronteira do parser de manifestos; ela não protege `ArchitectureFacts` construído diretamente, `ArchitectureOracle.__init__`, `apply_architecture_roles` ou qualquer chamador que monte fatos sem passar pelo parser.

O plano consolida seis entregas verificáveis:

1. **AC1:** matriz de lacunas dos sete casos exigidos, com fixture, versões afetadas, resultado normativo, código, teste positivo/negativo e risco de regressão.
2. **AC2:** D1-A e D4 para colisão literal cross-entry, sem código novo, preservando o diagnóstico alias-alias e excluindo `role_evidence` da varredura cross.
3. **AC3:** caracterização e preservação da assimetria intra-entrada, sem mudança de runtime; R-2b permanece aberto.
4. **AC4:** `CONV-EQUIV` somente para `T15-C1`; nenhuma conversão automática, normalização ou correção silenciosa.
5. **AC5:** alternativa A da R-2a, preservando a aceitação histórica de self-alias no v1 e mantendo o risco residual aberto.
6. **AC6:** matriz executável T01–T20, casos G, paridade Rust/Python, códigos de saída, mensagens normativas, inversão de ordem e os 21 manifestos D6-B.

| AC | Onde está neste plano | Gates |
|---|---|---|
| AC1 | §3 | G1, G3 |
| AC2 | §4 | G2, G3 |
| AC3 | §5 | G4 |
| AC4 | §6 | G5 |
| AC5 | §7 | G6 |
| AC6 | §10 | G7 |

**O que está pronto:** a especificação de comportamento, a ordem segura, os pontos de código, os testes e os critérios de parada estão definidos abaixo. **O que impede o veredito sem restrições:** decisões do proprietário sobre o envelope exato da mensagem, ausência de conversor de produção, variação de mensagem do v3 por ordem, residuals R-2a/b/c e a divergência documental da contagem T18. Nenhum desses pontos autoriza implementação por si.

**Baseline usado:** branch `feat/hpsi-v0.2-p0-4-smollm2-t0`, HEAD `7fefc8408efa9a7a2521c25b37b267f4a35f9936`, 95 entradas não rastreadas, 0 staged, 0 diff rastreado, 0 stash. O artefato alvo não existia antes desta missão.

---

## 1. Baseline, hashes e evidência

### 1.1 Estado Git inicial

| Item | Valor |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Staged | 0 |
| Diff rastreado | 0 |
| Não rastreados (contagem padrão) | 95 |
| Stash | 0 |
| Artefato D-15AC | ausente antes da escrita |

O diretório de trabalho do shell não é usado como âncora: todos os caminhos deste plano são absolutos ou relativos à raiz `C:/Users/lucas/HPSI`.

### 1.2 Hashes dos predecessores

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15AA — owner decisions record | 19.082 | 438 | `99EC9F605F0A8FB1B26073B182460C9AD39249DD33C115E85125994785BA4CE1` |
| D-15AB — D6-B local reconciliation | 31.772 | 547 | `3A71C78ED77247C12A4B170B58F69C91B57331C35C2089D274A394E96C9167B2` |
| D-15Z revision 01 | 8.561 | — | `D14323A14286652FB894B1F9B6C6E31301AABE8B144ECEAA5A842B8719BD6958` |
| D-15Q — v1 local inventory | 28.002 | 427 | `19FE7A0B96E96F7413E70AECE09FB990C67064CCC5FDFFFBB1D8F74917AC96A2` |
| D-15Z dossier | 48.618 | 805 | `F70DE3D5FE29AD4FB3B8E6073946AAE8F07787C4821DF164E00E4604AB154E8C` |
| D-15Z matrix | 28.760 | 450 | `05177A4F12A1A6637BA1F3966C0988CAC855E39115A73D753167293A185FD7AE` |

### 1.3 Corpus e fixtures de referência

| Universo | Caminho | Total | Aceitos | Rejeitados | Uso neste plano |
|---|---|---:|---:|---:|---|
| v1 embutido | `tests/fixtures/identity_alias_cases.json` (15.571 bytes; SHA-256 `2ABE3823E73F36F097A367259604209C12AD3849AC3FF44CB04A6324EE05E727`) | 19 | 6 | 13 | T16; 19 dos 21 D6-B |
| v2 seeds | `fuzz/regressions/manifests/*.json` | 15 | 6 | 9 | T17; golden em `tests/fixtures/manifest_v3/golden/manifest-seeds.json` |
| v3 suite | `tests/fixtures/manifest_v3/suite/cases.json` | 74 | — | — | T18; cada caso tem `expect_codes` e golden-lines |
| D6-B local | 19 embutidos + 2 standalone | 21 | 8 | 13 | T19; 21/21 AGREE na D-15AB |
| v1 standalone | `fuzz/regressions/manifests/seed_v1_legacy.json` (432 bytes; SHA-256 `A9C6858D2765000B438A785EE6023412EAB4C8A2B57BD247F477FB469029796A`) | 1 | — | — | T19 |
| v1 standalone | `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` (147 bytes; SHA-256 `E004B3382597D41127E1B74AAF2AC373576F2DBAF20641E2EADFCE92C6EC3953`) | 1 | — | — | T19 |

**Contagens medidas que não podem regredir:** T16 `6/13`; T17 `6/9`; T19 `8/13`, com 21/21 AGREE. A D-15AB registrou ainda `DECLARED_ALIAS_ALIAS=0`, `EFFECTIVE_ALIAS_ALIAS=1`, `CROSS_LITERAL=1`, `INTRA_ALIAS=1`, `DUPLICATE_NAME=0` no corpus local.

**Observação sobre T18:** a D-15Y registra 74 rejeitados, mas `cases.json` contém casos com `expect_codes: []` (por exemplo P2, P3, P4, P5). O golden e o campo `expect_codes` são a autoridade por caso; a contagem agregada `0/74` não deve ser usada como asserção cega. O gate G7 deve reconciliar essa contagem documental antes de repeti-la em relatório. Isso é uma restrição de documentação, não uma autorização para mudar a suíte.

### 1.4 O que não foi executado

Nesta missão não houve `cargo test`, `pytest`, fuzz, benchmark, build, instalação de dependência, acesso à rede, rerun da D6-B, B3.6, commit, push, merge, rebase, tag, release ou deploy. Nenhum teste citado abaixo foi executado agora; as tabelas de expectativa são normativas para a implementação futura.

---

## 2. Escopo, fronteira e definições

### 2.1 Escopo D1-A

A unicidade documental vale **somente** na admissão de um manifesto pelo parser:

- Rust v1/v2: `ArchitectureFacts::from_json` (`crates/hpsi-ops/src/orientation.rs:881`), que despacha o v2 para `manifest_v2::facts_from_object`.
- Rust v3: a admissão do documento v3 pelo caminho de `manifest_v3` usado pelo CLI `manifest-verify` e pelos testes de schema.
- Python v1/v2: `ArchitectureOracle.load_document` / `ArchitectureOracle.load` (`tools/audit_hpsi_container.py:537`).
- Python v3: o caminho de `tools/manifest_v3.py` usado pelo CLI e pela suíte v3.

**Fora da fronteira:** construção direta de `ArchitectureFacts { .. }`, `ArchitectureOracle(...)`, `ArchitectureOracle.__init__`, `apply_architecture_roles` (`crates/hpsi-ops/src/model_import.rs:342`) e qualquer API pública que receba fatos já montados. A R-2c permanece aberta e este plano não promete cobertura total do sistema.

### 2.2 Termos

| Termo | Definição operacional |
|---|---|
| `A(e)` | Conjunto efetivo de aliases da entrada `e`, depois da decodificação JSON e da deduplicação específica da versão. |
| `DECLARED_ALIAS_ALIAS` | Dois aliases explícitos de entradas distintas são iguais. |
| `EFFECTIVE_ALIAS_ALIAS` | Dois aliases efetivos, inclusive derivados no v1, são iguais. |
| `CROSS_LITERAL` | Um alias efetivo de `e` é igual ao `name` canônico de outra entrada. |
| `INTRA_ALIAS` | O mesmo alias aparece mais de uma vez dentro da mesma entrada, em `aliases` ou em `role_evidence`. |
| `SELF_ALIAS_EXPLICIT` | `name` aparece na própria lista `aliases`. |
| `SELF_ALIAS_DERIVED` | No v1, um alias derivado de `role_evidence` é igual ao próprio `name`. |
| `DUPLICATE_NAME` | Dois `name` canônicos iguais. |

### 2.3 `A(e)` por versão

| Versão | `A(e)` | Observação |
|---|---|---|
| v1 | Se `aliases` explícito não vazio: aliases explícitos ordenados e deduplicados. Se vazio/ausente: aliases de `role_evidence`, ordenados e deduplicados. | A derivação é a fonte de `EFFECTIVE_ALIAS_ALIAS` e de cross derivado. |
| v2 | Aliases explícitos ordenados e deduplicados, removendo `alias == name`. | Não deriva de `role_evidence`; self explícito é descartado. |
| v3 | Aliases declarados validados; sem derivação. | `role_evidence` só é validado como array/limite. |

### 2.4 Colisões e códigos

| Caso | v1 | v2 | v3 | Código v3 |
|---|---|---|---|---|
| Cross literal | Passa a rejeitar após D1-A | Já rejeita; texto será normalizado por D4 | Já rejeita | `v3.schema.duplicate_alias` |
| Alias-alias declarado | Rejeita; texto existente | Rejeita; texto existente | Rejeita | `v3.schema.duplicate_alias` |
| Alias-alias efetivo derivado | Rejeita | Aceita (sem derivação) | Aceita (sem derivação) | — |
| Intra `aliases` | Deduplica e aceita | Deduplica e aceita | Rejeita | `v3.schema.duplicate_alias` |
| Intra `role_evidence` | Rejeita | Rejeita na entrada relevante; ver §5.3 | Ignora e aceita | — |
| Self explícito | Aceita e preserva | Aceita e descarta | Rejeita | `v3.schema.duplicate_alias` |
| Self derivado | Aceita e preserva | Aceita (sem derivação) | Aceita (sem derivação) | — |
| Nome canônico duplicado | Rejeita | Rejeita | Rejeita | `v3.schema.duplicate_name` |

**Nenhum código novo será criado.** v1 e v2 continuam com `OrientationError(String)` / `HpsiFormatError`; v3 reutiliza exclusivamente o catálogo fechado.

---

## 3. AC1 — Matriz de lacunas

### 3.1 Regra de leitura

Cada linha abaixo informa o caso, a evidência existente, o que falta, as versões afetadas, o resultado normativo, o código/fragmento, o tipo de teste e o risco de regressão. `Gnn` é o identificador novo no fixture `tests/fixtures/identity_uniqueness_cases.json`. Casos existentes não são renomeados nem removidos.

| ID | Caso | Evidência existente | Lacuna / fixture necessária | Versões do manifesto | Resultado normativo | Código esperado / diagnóstico | Teste | Risco de regressão |
|---|---|---|---|---|---|---|---|---|
| G01 | Cross literal puro, ordem canônica primeiro: A `name=dense.weight`, sem alias; B `name=other.weight`, alias `dense.weight`. | Nenhuma fixture persistente; D-15R só teve evidência temporária O1. | Criar G01 nos três dialetos. | v1, v2, v3 | Rejeita em todas. v1 passa de aceitação para rejeição. | v1/v2: `TMPL(dense.weight, other.weight, dense.weight)`; v3: `v3.schema.duplicate_alias`. | Negativo novo + companheiro positivo G16. | Alto no v1: é a mudança de comportamento central. |
| G02 | Cross literal puro, ordem invertida: alias primeiro, canônico depois. | Nenhuma fixture persistente; D-15R só teve evidência temporária O2. | Criar G02; mesma dupla de G01 com ordem trocada. | v1, v2, v3 | Mesmo veredito de G01. | Mesmo `TMPL` de G01, com os mesmos papéis; v3 mesmo código. | Negativo novo + inversão T13. | Alto: não pode depender da ordem nem inverter `alias_entry`/`canonical_entry`. |
| G03 | Alias-alias declarado puro: duas entradas, mesmo alias explícito, sem colisão de nome. | `DECLARED_ALIAS_ALIAS=0` no corpus local; T20 ainda não materializado. | Criar G03. | v1, v2, v3 | Rejeita em todas. | v1: `AA1` existente; v2: `AA2` existente; v3: `v3.schema.duplicate_alias` com mensagem atual. | Negativo novo T20. | Médio: nova checagem cross não pode preceder nem alterar o texto alias-alias. |
| G04 | Intra `aliases`: a mesma entrada repete um alias na própria lista. | Nenhuma fixture local com lista duplicada; T11 só documental. | Criar G04. | v1, v2, v3 | v1/v2 aceitam após sort/dedup; v3 rejeita. | v1/v2: nenhum erro; v3: `v3.schema.duplicate_alias` (self/intra). | Positivo v1/v2 + negativo v3. | Médio: não corrigir a assimetria; R-2b aberto. |
| G05 | Intra `role_evidence`: a mesma entrada repete o mesmo alias em duas linhas de evidência. | `duplicate_evidence_alias` existe no fixture v1; v2/v3 não têm fixture dedicada. | Criar G05 com entrada relevante (com `tensor_role`/orientação) nos três dialetos e um subcaso de entrada descartada. | v1, v2, v3 | v1 rejeita. v2 rejeita na entrada relevante; Rust chega ao v1 pelo bridge e Python rejeita no v2. v3 aceita/ignora. Subcaso de entrada descartada: Rust v2 aceita, Python v2 rejeita (divergência conhecida, R-2b). | v1/v2: `alias ... appears twice in role_evidence` (texto existente por dialeto); v3: nenhum erro. | Negativo v1/v2 + positivo v3 + caracterização da divergência. | Alto: D2 não cobre `role_evidence`; não aplicar dedup e aceita automaticamente. |
| G06 | Self-alias explícito: uma entrada, `alias == name`. | Quatro casos v1 com self explícito; T05; `tied`/`untied` locais. | Criar G06 para v2 e v3; o v1 pode reutilizar os quatro existentes. | v1, v2, v3 | v1 aceita e preserva; v2 aceita e descarta; v3 rejeita. | v1/v2: nenhum erro; v3: `v3.schema.duplicate_alias`. | Positivo v1/v2 + negativo v3. | Alto: a checagem cross deve excluir `alias == próprio name`. |
| G07 | Self-alias derivado: `aliases` vazio, evidência com alias igual ao `name`. | Doze casos v1 de self derivado; T06. | Criar G07 para v2/v3; v1 pode reutilizar. | v1, v2, v3 | v1 aceita/preserva; v2/v3 aceitam sem derivar (não há self efetivo a checar). | Nenhum erro de identidade. | Positivo nas três. | Alto: não introduzir derivação no v2/v3 nem cross a partir de `role_evidence`. |
| G08 | Cross derivado, canônico primeiro: A tem `name`; B omite `aliases`, evidência de B é o `name` de A. | Nenhuma fixture persistente além dos casos v1 de derivação. | Criar G08. | v1, v2, v3 | v1 rejeita cross; v2/v3 aceitam (sem derivação). | v1: `TMPL`; v2/v3: sem erro de identidade. | Negativo v1 + positivo v2/v3. | Alto: a derivação v1 precisa alimentar `A(e)`, mas não pode contaminar v2/v3. |
| G09 | Cross derivado, alias primeiro. | Nenhuma fixture persistente. | Criar G09; inversão de G08. | v1, v2, v3 | v1 rejeita; v2/v3 aceitam. | Mesmo `TMPL`; v2/v3 sem erro. | Negativo v1 + positivo v2/v3 + inversão. | Alto: mesma regra de G08, sem primeiro vencedor. |
| G10 | `shared_alias_across_identities`: alias-alias efetivo + cross literal + self derivado em e2. | Caso existe no fixture v1; D-15AB o classificou como `EFFECTIVE_ALIAS_ALIAS=1` e `CROSS_LITERAL=1`. | Criar as variantes v2/v3 equivalentes; v1 permanece o caso histórico. | v1, v2, v3 | v1 rejeita alias-alias; v2 rejeita cross com `TMPL`; v3 rejeita `duplicate_alias`. | v1: `AA1`; v2: `TMPL`; v3: código atual. | Regressão em três versões. | Muito alto: precedência e classificação não podem mudar. |
| G11 | Nome canônico duplicado. | `seed_v2_duplicate_name.json`; v3 N30. | Criar G11 para v1; v2/v3 podem reutilizar os existentes. | v1, v2, v3 | Rejeita em todas. | v1/v2: mensagem existente de nome duplicado (divergente entre dialetos); v3: `v3.schema.duplicate_name`. | Negativo em três. | Médio: não converter nome duplicado em `duplicate_alias`; preservar mensagens. |
| G12 | Alias-alias efetivo derivado: A omite `aliases`, evidência de A é alias de B. | Nenhuma fixture dedicada; T04 documental. | Criar G12. | v1, v2, v3 | v1 rejeita alias-alias; v2/v3 aceitam. | v1: `AA1`; v2/v3: nenhum erro. | Negativo v1 + positivo v2/v3. | Alto: o cross do v1 não pode capturar antes do alias-alias. |
| G13 | Self explícito + cross no mesmo manifesto: e1 `name=a`, aliases `[a,b]`; e2 `name=b`. | T12 documental; nenhuma fixture dedicada. | Criar G13. | v1, v2, v3 | v1/v2 rejeitam cross; v3 rejeita self antes do cross. | v1/v2: `TMPL(b, a, b)`; v3: `v3.schema.duplicate_alias` (self/intra). | Negativo em três. | Alto: v3 precisa preservar a precedência self/intra; v1/v2 precisam ignorar self e ainda pegar `b`. |
| G14 | Inversão de ordem de todo par negativo: O1/O2, nome duplicado, alias-alias. | T13 documental; D-15AB não teve corpus suficiente. | Derivar G14 de G01/G02/G03/G11, invertendo entradas. | v1, v2, v3 | Veredito invariante; `TMPL` invariante para cross; alias-alias e nome duplicado preservam o texto existente por ordem. | Cross: `TMPL`; AA: `AA1`/`AA2`; v3: código atual. | Paridade de ordem. | Alto: testar que o texto cross não usa primeiro/segundo. |
| G15 | Serialização de mensagem: aspas, barras invertidas, C0, DEL, C1, Unicode, U+2028, combining. | Nenhuma fixture. | Criar G15 com nomes/aliases patológicos e mensagens esperadas codificadas em JSON. | v1, v2, v3 | Cross v1/v2 idêntico byte a byte entre Rust/Python; v3 mantém mensagem atual. | `TMPL` com `q(...)`; v3 código atual. | Paridade exata. | Muito alto: `repr`/`Debug` não são JSON canônico. |
| G16 | Companheiro positivo: aliases disjuntos válidos, sem self/cross. | T07; casos aceitos existentes. | Reutilizar/expandir um positivo por dialeto. | v1, v2, v3 | Aceita; nenhum alias vira chave de payload. | Nenhum erro. | Positivo de controle. | Médio: prova que a nova regra não rejeita o caso feliz. |
| G17 | Evidência não efetiva não é cross: B tem `aliases` não vazio sem o alias de A, mas `role_evidence` de B contém o `name` de A. | Nenhuma fixture; G17 só documental em D-15Y. | Criar G17. | v1, v2, v3 | v1 rejeita por pertinência, não por `TMPL`; v2/v3 não emitem cross; v3 ignora a evidência. | v1: erro de pertinência existente; v2/v3: nenhum `TMPL`. | Negativo v1 + positivo v2/v3. | Alto: prova que `role_evidence` não é fonte independente. |

**Código esperado:** em todas as linhas G01–G17, o v1 e o v2 **não têm código de erro**; a coluna mostra o diagnóstico textual (`TMPL`, `AA1`, `AA2`, `DN1`, `DN2`) ou `OK`. O v3 usa `v3.schema.duplicate_alias` para cross/self/intra e `v3.schema.duplicate_name` para nome duplicado; nenhum código novo é criado. A coluna `Versões do manifesto` não é a linguagem de implementação: todos os casos são exigidos em **Rust e Python**, salvo a divergência v2 de entrada descartada, que é caracterizada como R-2b e não conta como paridade estrita.

### 3.2 Leitura dos sete casos obrigatórios

| Caso exigido pela AC1 | Onde está coberto |
|---|---|
| Cross literal puro | G01, G02 |
| Alias-alias explícito-explícito | G03 |
| INTRA em `aliases` | G04 |
| INTRA em `role_evidence` | G05 |
| Self-alias explícito e derivado | G06, G07 |
| Colisões de identidade | G10, G11, G12, G13 |
| Colisões dependentes de ordem | G02, G09, G14 |

### 3.3 Regra de precedência

Para o v1 e o v2, a ordem normativa é:

1. nome canônico duplicado;
2. alias-alias (declarado ou efetivo, conforme a versão);
3. cross literal;
4. inserção da entrada.

No v3, a ordem existente é preservada: nome duplicado; self/intra `aliases`; alias-owner; nome contra alias anterior. O cross do v3 não usa o template D4.

**Consequência prática:** `shared` no v1 continua produzindo o alias-alias existente, não o novo template. A checagem cross do v1 é uma segunda passagem, depois que todas as entradas foram parseadas e depois que duplicatas/AA já retornaram. Isso também permite detectar alias de entrada anterior contra nome de entrada futura sem inverter papéis.

---

## 4. AC2 — D1-A e D4

### 4.1 Requisitos normativos

| ID | Requisito | Verificação |
|---|---|---|
| REQ-01 | A unicidade documental vale somente na admissão do parser, na fronteira D1-A. | Testes de parser; nenhum teste deve afirmar proteção de construtor direto ou `apply_architecture_roles`. |
| REQ-02 | Toda colisão entre um alias efetivo e o `name` de outra entrada é rejeitada no v1, v2 e v3. | G01, G02, G08, G09, G13, T13. |
| REQ-03 | No v1, `A(e)` é a lista explícita (se não vazia) ou a derivada de `role_evidence`; a comparação é sobre valores decodificados. | G08, G09, G12; fixture v1. |
| REQ-04 | No v1, o self-alias não é cross: `alias == e.name` é ignorado pela regra cross. | G06, G07, G13. |
| REQ-05 | No v2, alias-alias e cross são checagens separadas; o texto alias-alias existente não muda. | G03, G10, T20. |
| REQ-06 | No v3, nenhum código ou mensagem de identidade muda. | N30, N31, G01/G02/G06/G11. |
| REQ-07 | Nenhum código de erro novo; v3 só usa `v3.schema.duplicate_alias`/`duplicate_name` já existentes. | Catálogo v3 e testes de código. |
| REQ-08 | O diagnóstico cross v1/v2 é exatamente o template D4, sem prefixo adicional. | G15; comparação exata. |
| REQ-09 | Os três valores do template são JSON strings canônicas; não há trim, case folding nem normalização Unicode. | G15. |
| REQ-10 | `role_evidence` não é varrido como fonte independente de cross; só entra via `A(e)` no v1. | G05, G07, G08, G17. |
| REQ-11 | Intra `aliases` permanece: v1/v2 deduplicam e aceitam; v3 rejeita. | G04, T11. |
| REQ-12 | Intra `role_evidence` permanece: v1 rejeita; v2 rejeita na entrada relevante e tem a divergência conhecida na entrada descartada; v3 aceita. | G05. |
| REQ-13 | Nenhuma conversão, normalização, mutação ou correção automática de documento. | G18; revisão de diff. |
| REQ-14 | Nenhuma promessa de compatibilidade externa. | Documento e relatório final. |
| REQ-15 | A matriz é executável em Rust e Python, com veredito, código e mensagem comparados. | AC6. |

### 4.2 Algoritmo v1 (Rust e Python)

O parser v1 já possui, em ordem: parse de `aliases` com sort/dedup; parse de `role_evidence` com rejeição de alias repetido; checagem de papel/pertinência; derivação quando `aliases` está vazio; rejeição de nome duplicado; rejeição de alias-alias; inserção. A alteração é **aditiva e posterior**:

```text
1. Parsear todas as entradas e construir A(e), preservando os erros existentes.
2. Manter as checagens existentes de nome duplicado e alias-alias durante o parse.
3. Depois que todas as entradas foram aceitas, construir names = [e.name].
4. Para cada entrada e, na ordem do documento:
     para cada alias em A(e), na ordem ordenada:
       se alias == e.name: continuar
       se alias pertence a names:
         retornar o template cross com alias_entry=e.name e canonical_entry=owner(alias)
5. Inserir as expectativas e retornar.
```

`owner(alias)` é a entrada cujo `name` é exatamente `alias`; como nomes duplicados já foram rejeitados, há no máximo um. A comparação é por igualdade de string decodificada, não por substring, trim ou caixa.

**Por que duas passagens:** a passagem única atual só conhece nomes anteriores. Uma segunda passagem sobre `names` completo detecta O1 e O2 com o mesmo template, sem inverter `alias_entry` e `canonical_entry`. O template é simétrico na identificação dos papéis, mas não na escolha de quem é alias e quem é canônico.

**Não fazer:**

- não adicionar nomes canônicos como aliases sintéticos; isso corromperia alias-alias;
- não rodar a checagem cross antes de alias-alias; `shared` mudaria de diagnóstico;
- não varrer `role_evidence` diretamente; `A(e)` já contém o que é efetivo;
- não usar `sort`/`dedup` para resolver o cross; a colisão é erro, não escolha;
- não usar `HashSet` cuja iteração escolha um vencedor não determinístico; a ordem de varredura é documento + alias ordenado.

### 4.3 Algoritmo v2 (Rust e Python)

O v2 atual mistura, na primeira passagem, alias-alias e alias contra nome anterior; a segunda passagem tem outra mensagem cross. A normalização D4 separa as responsabilidades:

```text
1. Passagem 1: nomes canônicos duplicados e require_sha256 (como hoje).
2. Passagem 2: para cada alias explícito, se já existe alias_owner[alias],
   retornar o texto alias-alias existente (AA2). Não consultar names nesta passagem.
3. Passagem 3: para cada entrada e cada alias explícito,
   se alias pertence a names e alias != e.name, retornar TMPL.
4. Passagem 4: inserir name em names e alias em alias_owner; retornar.
```

O v2 remove self (`aliases.retain(|a| a != &name)`) antes da validação; a condição `alias != e.name` é defesa em profundidade, não uma segunda regra.

**Mudança de comportamento:** apenas o texto do cross v2. O veredito continua rejeitado. `AA2` e a mensagem de nome duplicado não mudam. A antiga mensagem `alias ... names another manifest entry` deixa de existir no caminho cross; não há consumidor legítimo documentado para ela.

### 4.4 Template D4 e serialização

**Template normativo, mensagem inteira, sem prefixo `{entrada}: `:**

~~~text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
~~~

Onde:

- `alias` é o literal em disputa, depois de decodificado do JSON;
- `alias_entry` é a entrada que declarou o alias;
- `canonical_entry` é a entrada cujo `name` é o literal;
- `q(x)` é a codificação JSON string canônica de `x`; o template usa `q(alias)`, `q(alias_entry)` e `q(canonical_entry)`, cada um com aspas duplas.

**Decisão de envelope:** a D-15AA aprovou o template exato e a D-15Y exige comparação exata. Este plano interpreta exato como a mensagem inteira, sem o prefixo `{name}: ` que outros erros do v1/v2 usam. O `alias_entry` no corpo já identifica a entrada. Se o proprietário pretendia o envelope `{alias_entry}: `, isso é a decisão pendente OD-01 e precisa ser resolvida antes do gate G2; não se pode ter as duas formas.

**Codificação canônica `q`:**

| Caractere | Saída |
|---|---|
| aspas duplas | barra invertida + aspas duplas |
| barra invertida | duas barras invertidas |
| backspace, form feed, newline, carriage return, tab | `\b`, `\f`, `\n`, `\r`, `\t` |
| outros C0 (`U+0000`–`U+001F`) | `\u00xx` minúsculo |
| DEL (`U+007F`) e C1 (`U+0080`–`U+009F`) | bruto em UTF-8, como fazem os encoders stock com `ensure_ascii=False`; não escapar |
| demais escalares Unicode, incluindo `U+2028`, `U+2029`, combining e não-BMP | bruto em UTF-8 |

**Implementação de referência:** Rust `serde_json::to_string(value)`; Python `json.dumps(value, ensure_ascii=False)`. Para uma única string, ambos produzem a mesma forma acima quando o valor é uma sequência válida de escalares Unicode. Não usar `Debug`/`{:?}` no Rust nem `repr` no Python para o template. Não usar `ensure_ascii=True` (escaparia Unicode e quebraria a paridade com o Rust).

**Restrições:**

- nada de `trim`, `strip`, `lower`, `casefold`, NFC, NFD ou substituição de aspas;
- nada de decodificar e recodificar o documento inteiro; só os três valores vão para `q`;
- comparação de colisão usa os valores decodificados; a mensagem usa a mesma string;
- valores com surrogate isolado não são escalares Unicode válidos. O parser deve rejeitá-los antes da identidade; se um dialeto os aceitar, o gate para e abre decisão, em vez de normalizar;
- o texto v3 não usa `q` nem este template; suas mensagens atuais com backticks permanecem.

### 4.5 Exclusão de `role_evidence`

A regra cross olha somente `A(e)`:

- v1 com `aliases` não vazio: `A(e)` é a lista explícita. Uma linha de evidência com alias igual ao nome de outra entrada **não** é cross independente; se o alias não está em `aliases`, o erro existente `role_evidence alias ... is not among aliases` tem precedência. Se está em `aliases`, ele é efetivo e o cross se aplica.
- v1 com `aliases` vazio: as evidências viram `A(e)` e podem gerar cross derivado (G08/G09). Duplicata de evidência já é rejeitada antes.
- v2/v3: não há derivação; `role_evidence` não participa da identidade cross. v3 só valida array/limite e ignora o conteúdo para este diagnóstico.

Teste G17: evidência de B aponta para o `name` de A, mas `aliases` de B é não vazio e não contém esse alias. v1 deve falhar com o erro de pertinência, não com `TMPL`; v2/v3 não devem emitir cross.

---

## 5. AC3 — Assimetria intra-entrada

### 5.1 Matriz preservada

| Situação | v1 | v2 | v3 | Ação R-2 |
|---|---|---|---|---|
| Alias repetido em `aliases` da mesma entrada | Sort/dedup; aceita | Sort/dedup; aceita | Rejeita com `v3.schema.duplicate_alias` | Nenhuma mudança de runtime; documentar e testar. |
| Alias repetido em `role_evidence` da mesma entrada, entrada relevante | Rejeita com `appears twice in role_evidence` | Rejeita; Rust via bridge v1, Python no próprio v2 | Ignora o conteúdo; aceita (array/limite apenas) | Nenhuma mudança de runtime; documentar e testar. |
| Alias repetido em `role_evidence` de entrada sem orientação/papel | Rejeita (duplicata antes da regra de orientação/papel; o v1 não descarta) | Rust aceita; Python rejeita | Aceita | Divergência conhecida; R-2b aberto; não corrigir na R-2. |
| Self-alias explícito | Aceita e preserva | Aceita e descarta | Rejeita | R-2a; nenhuma mudança. |
| Self-alias derivado | Aceita e preserva | Aceita sem derivar | Aceita sem derivar | R-2a; nenhuma mudança. |

### 5.2 Regra de preservação

A R-2 não é uma autorização para uniformizar `INTRA_ALIAS`. A D-15AA/`D2`/`INTRA-3` preserva a assimetria v1/v2 contra v3. A D-15AA também não decidiu que `role_evidence` segue a mesma regra de `aliases`; o comportamento observado é outro: v1 rejeita evidência duplicada, v2 relevante também termina rejeitando, v3 ignora. Este plano não transforma isso em uma regra nova.

**Requisitos:**

- nenhum código de produção deve ser alterado para deduplicar, rejeitar ou normalizar intra-entrada;
- nenhuma decisão `DEC-INTRA` é tomada por inferência;
- R-2b permanece `OPEN`;
- a documentação deve declarar a assimetria e a divergência Rust/Python da entrada descartada;
- os testes G04/G05 são de caracterização, não de correção.

### 5.3 Divergência Rust/Python no v2

O Rust v2 não checa duplicata de `role_evidence` no parse; ele serializa a entrada e chama o parser v1, que rejeita a duplicata. Se a entrada não tem orientação nem papel, `build_v1_facts` a descarta antes de serializar e o Rust v2 aceita. O Python v2 rejeita a duplicata no próprio parse, antes de qualquer descarte. Resultado:

| Caso v2 | Rust | Python |
|---|---|---|
| Entrada relevante com evidência duplicada | Rejeita (erro vindo do bridge v1) | Rejeita (erro v2) |
| Entrada descartada com evidência duplicada | Aceita | Rejeita |

Essa divergência não é coberta por D1-A e não será corrigida na R-2. O teste G05 deve marcar o subcaso descartado como `R2B_KNOWN_DIVERGENCE`, fora da asserção de paridade estrita, e o relatório deve listá-lo. Qualquer tentativa de corrigi-lo exige decisão do proprietário e teste próprio.

### 5.4 Documentação

`docs/orientation-policy.md` §8 deve ganhar uma subseção curta, em linguagem de política, com a matriz de §5.1, a fronteira D1-A e a frase de que a R-2 não uniformiza intra-entrada. A documentação não pode afirmar que v1/v2/v3 têm o mesmo comportamento para `role_evidence`.

---

## 6. AC4 — `CONV-EQUIV` e `T15-C1`

### 6.1 Fato do código

O único caminho de conversão existente é `build_v1_facts` (`crates/hpsi-ops/src/orientation/manifest_v2.rs:921–988`), chamado por `facts_from_object` em `:1140`. Ele não é uma API pública de conversão: é o bridge interno que monta `ArchitectureFacts` para um documento v2 e depois marca `facts.role_policy = RoleResolutionPolicy::V2`. O Python v2 constrói expectativas próprias e não chama o parser v1 para o documento inteiro.

**Não existe conversor público v2→v1.** Criar um nesta missão seria escopo novo, com nova API e nova compatibilidade. A R-2 não cria esse conversor.

### 6.2 Condições `T15-C1`

Um documento v2 só é considerado equivalente a um v1 quando todas as condições valem:

1. `aliases` não vazio;
2. todo `role_evidence.alias` pertence a `aliases`;
3. nenhuma evidência é self-alias;
4. nenhum cross literal declarado ou derivado;
5. nenhuma entrada relevante é descartada pela reconstrução.

**Fora de `T15-C1`:** a conversão é recusada. Não há promessa de equivalência global, não há correção do documento, não há normalização, não há preenchimento de `aliases` e não há descarte silencioso.

### 6.3 Implementação permitida na R-2

A R-2 implementa apenas um **oráculo de teste** de equivalência, em Rust e Python:

- lê o documento v2 já aceito;
- verifica `T15-C1` antes de construir qualquer v1;
- se `T15-C1` falhar, retorna `REFUSED_T15C1` e não emite documento;
- se `T15-C1` passar, reconstrói o objeto v1 com as mesmas regras de `build_v1_facts` e o entrega ao parser v1;
- compara veredito e mensagem com o v2;
- não altera o documento de entrada nem o comportamento de `facts_from_object`.

O oráculo é código de teste, não produção. Não há CLI de conversão, não há arquivo convertido e não há mutação de manifesto.

**Se o proprietário quiser converter documentos reais**, isso é a decisão pendente OD-03 e exige autorização separada. A R-2 não a presume.

### 6.4 Matriz de equivalência Rust/Python

| ID | Cenário v2 | `T15-C1`? | v2 | v1 reconstruído | Resultado do oráculo | Rust/Python |
|---|---|---|---|---|---|---|
| C1 | `aliases` completo; toda evidência declarada; sem self; sem cross; nenhuma entrada descartada. | Sim | Aceita | Aceita | `EQUIVALENT` | Ambos iguais. |
| C2 | `aliases` vazio, evidência presente, entrada relevante. | Não (1) | Aceita | v1 deriva aliases | `REFUSED_T15C1`; nenhum v1 emitido | Ambos recusam. |
| C3 | Evidência com alias fora de `aliases`. | Não (2) | Aceita | v1 rejeita pertinência | `REFUSED_T15C1`; sem v1 | Ambos recusam. |
| C4 | Evidência self. | Não (3) | Aceita (v2 não deriva) | v1 aceita ou rejeita conforme `aliases` | `REFUSED_T15C1`; sem v1 | Ambos recusam. |
| C5 | Cross literal declarado. | Não (4) | Rejeita no v2 | Não se aplica | `REFUSED_T15C1`; não há v2 aceito | Ambos recusam. |
| C6 | Entrada sem orientação/papel é descartada. | Não (5) | Aceita | v1 omite a entrada | `REFUSED_T15C1`; sem v1 | Ambos recusam. |
| C7 | Evidência duplicada em entrada descartada. | Não (2/5) | Rust aceita; Python rejeita | Não se aplica | `REFUSED_T15C1`; caracterizar divergência R-2b | Divergência conhecida. |
| C8 | C1 com ordem de entradas invertida. | Sim | Aceita | Aceita | `EQUIVALENT` | Ambos iguais; ordem não afeta. |

**Critérios:** nenhum caso fora de C1/C8 pode produzir documento v1; C1/C8 precisam de paridade exata de veredito e mensagem; C7 não conta como equivalência e deve ser marcado no relatório.

---

## 7. AC5 — R-2a, alternativa A

### 7.1 Decisão preservada

A alternativa A mantém o comportamento histórico do v1:

| Caso | v1 | v2 | v3 |
|---|---|---|---|
| Self explícito | Aceita e preserva o alias | Aceita e descarta | Rejeita |
| Self derivado | Aceita e preserva o alias derivado | Aceita sem derivar | Aceita sem derivar |

O v1 não sofre migração, não é reescrito e não perde documentos antigos por causa da R-2. A regra cross **exclui** `alias == e.name`; sem essa exclusão, o self explícito viraria cross e a alternativa A seria violada.

### 7.2 O que não se pode afirmar

- não há compatibilidade externa demonstrada; o inventário é local e não é universal;
- não há garantia de que manifestos v1 externos com self-alias sejam raros;
- não há promessa de que o v3 aceitará esses documentos;
- não há correção automática de self em v1;
- R-2a permanece `OPEN` com risco residual documentado.

### 7.3 Testes de preservação

- G06/G07 nas três versões;
- T05/T06;
- reutilização dos casos v1 com self explícito (4) e derivado (12), com 5 aceitos no total;
- G13 prova que self não impede o cross de outro alias;
- nenhum teste pode exigir que o v1 rejeite self ou que o v2 derive self.

---

## 8. Mapa de arquivos

### 8.1 Produção e documentação

| Caminho | Ação | Conteúdo | Obrigatório? |
|---|---|---|---|
| `crates/hpsi-ops/src/orientation.rs` | Alterar | v1: segunda passagem cross, exclusão de self, template e q; preservar parse/AA/derivação. | Sim, AC2. |
| `crates/hpsi-ops/src/orientation/manifest_v2.rs` | Alterar | v2: separar AA de cross, template e q; preservar `build_v1_facts` e o bridge. | Sim, AC2. |
| `crates/hpsi-ops/src/orientation/manifest_v3/schema.rs` | Não alterar | Nenhuma mudança de identidade, código ou mensagem. | Não; teste apenas. |
| `tools/audit_hpsi_container.py` | Alterar | v1/v2: cross, template e q; preservar intra e self; sem conversão. | Sim, AC2. |
| `tools/manifest_v3.py` | Não alterar | Nenhuma mudança de identidade. | Não; teste apenas. |
| `apps/hpsi-cli/src/main.rs` | Não alterar | Exit codes e wrapper de erro existentes. | Não. |
| `apps/hpsi-cli/src/manifest_v3.rs` | Não alterar | Código v3 e exit codes existentes. | Não. |
| `docs/orientation-policy.md` | Alterar | Política de unicidade, template, fronteira D1-A, assimetria intra, residuals. | Sim, AC2/AC3/AC5. |
| `docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md` | Este arquivo | Plano. | Sim. |
| `docs/audits/2026-...-hpsi-d15ad-r2-implementation.md` | Criar somente na execução | Relatório de implementação e evidência dos gates. Nome provisório. | Sim, na execução. |

**Proibido:** alterar documentos predecessores D-15AA, D-15AB, D-15Y, D-15W, D-15X, D-15Z, D-15Q, D-15R/S/U ou o contrato v3 histórico. Eles são evidência, não área de edição.

### 8.2 Fixtures e testes

| Caminho | Ação | Conteúdo | Obrigatório? |
|---|---|---|---|
| `tests/fixtures/identity_uniqueness_cases.json` | Criar | G01–G17, com documentos v1/v2/v3 e expectativas por versão. | Sim, AC1/AC6. |
| `tests/fixtures/identity_message_encoding_cases.json` | Criar | G15: aspas, barras, C0, DEL, C1, Unicode, U+2028, combining. | Sim, AC6. |
| `tests/fixtures/identity_corpus_baseline.json` | Criar | 21 caminhos D6-B, hashes, veredito e mensagem congelada. | Sim, AC6. |
| `crates/hpsi-ops/tests/identity_uniqueness.rs` | Criar | Runner Rust dos G e da matriz. | Sim. |
| `crates/hpsi-ops/tests/identity_corpus_baseline.rs` | Criar | 21 manifestos no parser v1. | Sim. |
| `crates/hpsi-ops/tests/identity_alias_parity.rs` | Não alterar expectativas históricas | 19 casos v1; pode ganhar um teste de hash, sem mudar casos. | Não. |
| `crates/hpsi-ops/tests/identity_alias_contract.rs` | Estender | Testes diretos de cross/self/intra e mensagens. | Sim. |
| `crates/hpsi-ops/tests/manifest_v2.rs` | Estender | Cross v2, AA preservado, ordem. | Sim. |
| `crates/hpsi-ops/tests/manifest_v3.rs` | Estender | Cross/self/intra v3; sem golden novo se usar fixture própria. | Sim. |
| `crates/hpsi-ops/tests/manifest_fuzz_regressions.rs` | Não alterar | 22 regressões existentes. | Não. |
| `tests/test_identity_uniqueness.py` | Criar | Runner Python dos G e da matriz. | Sim. |
| `tests/test_identity_corpus_baseline.py` | Criar | 21 manifestos no parser Python. | Sim. |
| `tests/test_identity_alias_parity.py` | Não alterar expectativas históricas | 8 testes v1. | Não. |
| `tests/test_manifest_corpus_parity.py` | Estender | 21 D6-B e paridade CLI já existente. | Sim. |
| `tests/test_manifest_v3.py` | Estender | Cross/self/intra v3 e código. | Sim. |
| `tests/test_manifest_v3_fixtures.py` | Não alterar | Inventário/golden v3. | Não. |
| `apps/hpsi-cli/tests/identity_uniqueness_exit.rs` | Criar | Exit 0/1 v1/v2 e 0/2 v3, sem panic. | Sim, AC6. |

### 8.3 Fixtures históricas intocadas

`tests/fixtures/identity_alias_cases.json`, `tests/fixtures/manifest_v3/suite/cases.json`, `tests/fixtures/manifest_v3/suite/golden-lines.json`, os 15 seeds v2 e os 2 seeds v1 standalone não são editados, renomeados ou removidos. O delta novo vive nos três fixtures novos. Se um teste exigir mudar um histórico, o gate para e o proprietário decide.

### 8.4 CI

| Workflow | Ação | Motivo |
|---|---|---|
| `.github/workflows/ci.yml` | Nenhuma mudança obrigatória | `cargo test --workspace --all-targets` coleta os testes novos; `python -m pytest tests -q` coleta os testes novos. |
| `.github/workflows/fuzz.yml` | Nenhuma mudança | Não há novo alvo de fuzz nem campanha nesta missão. |
| `.github/workflows/ci.yml` | Opcional, somente com autorização | Job dedicado de contrato de identidade para diagnóstico rápido; não é necessário para cobertura. |

Se um teste novo depender de CLI compilado, ele deve usar o padrão já existente de `CARGO_BIN_EXE`/`RUST_CLI` e fazer skip explícito quando o binário não existir. Não se adiciona dependência, action ou download.

---

## 9. Sequência de implementação e gates

### 9.0 Regra de avanço

A sequência é deliberadamente conservadora. Cada gate tem pré-condições, artefatos, testes, critérios de aceitação e condições de parada. **A conclusão de um gate não autoriza o seguinte.** Uma autorização de implementação futura deve nomear os gates que cobre; silêncio significa nenhum. G8 e G9 nunca são cobertos por uma autorização de código.

| Gate | Nome | Produção? | Depende de |
|---|---|---|---|
| G0 | Baseline e autorização | Não | Proprietário |
| G1 | Fixtures e inventário AC1 | Não | G0 |
| G2 | D4 e v2 | Sim | G1 |
| G3 | D1-A no v1 | Sim | G2 |
| G4 | AC3 intra | Não (docs/testes) | G3 |
| G5 | AC4 `T15-C1` | Não (oráculo de teste) | G4 |
| G6 | AC5 self | Não (docs/testes) | G5 |
| G7 | AC6 matriz completa | Testes | G6 |
| G8 | Auditoria independente | Não | G7 |
| G9 | Decisão do proprietário | Não | G8 |

### 9.1 G0 — Baseline e autorização

**Pré-condições:**

- autorização escrita do proprietário, com missão e gates cobertos;
- branch `feat/hpsi-v0.2-p0-4-smollm2-t0`, HEAD `7fefc8408efa9a7a2521c25b37b267f4a35f9936`, ou divergência explicitamente aceita;
- nenhuma alteração de código/fixture pendente que possa contaminar o baseline;
- nenhum predecessor modificado.

**Artefatos:**

- relatório de baseline, provisoriamente `docs/audits/2026-...-hpsi-d15ad-r2-baseline.md`;
- hashes e contagens dos 21 D6-B, 19 v1, 15 v2, 74 v3;
- snapshots integrais das mensagens atuais dos 21 e dos casos de identidade;
- lista de arquivos e comandos usados, sem rede.

**Testes futuros (não executados nesta missão):**

```text
cargo test -p hpsi-ops --test identity_alias_parity
cargo test -p hpsi-ops --test manifest_fuzz_regressions
cargo test -p hpsi-ops --test manifest_v2
cargo test -p hpsi-ops --test manifest_v3
python -m pytest tests/test_identity_alias_parity.py -q
python -m pytest tests/test_manifest_corpus_parity.py -q
python -m pytest tests/test_manifest_v3.py tests/test_manifest_v3_fixtures.py -q
```

**Aceitação:** os números T16/T17/T19 fecham; o golden v3 fecha; Rust 5+22 e Python 8+18 permanecem verdes; os hashes dos fixtures históricos batem; nenhum arquivo fora do baseline aparece.

**Parada:** qualquer divergência de contagem, hash, build, teste, fixture ausente, branch/HEAD diferente ou ausência de autorização. Não se corrige o baseline para fazer o gate passar.

### 9.2 G1 — Fixtures e inventário AC1

**Pré-condições:** G0 aceito; autorização cobre G1.

**Artefatos:**

- `tests/fixtures/identity_uniqueness_cases.json`, com `format: hpsi-identity-uniqueness-cases`, `version: 1` e casos G01–G17;
- cada caso com `id`, `category`, `order`, `documents.v1/v2/v3`, `expect.v1/v2/v3` (`verdict`, `code`, `message`) e `notes`;
- `tests/fixtures/identity_message_encoding_cases.json` para G15;
- `tests/fixtures/identity_corpus_baseline.json` para os 21 D6-B;
- runners Rust/Python que apenas leem e validam o schema do fixture.

**Testes:**

- carregar o fixture em Rust e Python e comparar IDs, categorias e documentos;
- caracterizar o comportamento **atual** dos casos que não mudam;
- para G01/G02/G08/G09/G13, o alvo pós-D1 fica registrado no fixture, mas só G2/G3 o tornam executável;
- G18 é uma invariante de não mutação executada pelo runner, não uma linha de fixture;
- nenhum teste de produção novo é necessário neste gate.

**Aceitação:** todos os sete casos da AC1 têm pelo menos uma linha; cada linha tem positivo e/ou negativo; IDs únicos; nenhuma fixture histórica alterada; o fixture é JSON válido e legível pelos dois dialetos.

**Parada:** caso sem fixture, caso ambíguo, fixture que exige mudar parser para ser lido, ID duplicado, necessidade de editar histórico.

### 9.3 G2 — D4 e normalização do v2

**Pré-condições:** G1 aceito; OD-01 resolvida (envelope); autorização cobre G2.

**Artefatos:** diff de código v2, helper de mensagem/q, testes v2 e relatório do gate.

**Arquivos:** `crates/hpsi-ops/src/orientation/manifest_v2.rs`, `tools/audit_hpsi_container.py`; helper de mensagem/q compartilhado no Rust e espelhado no Python; testes v2.

**Implementação:**

- separar alias-alias de cross em `validate_identity`;
- preservar `AA2` e a mensagem de nome duplicado;
- produzir `TMPL` exato no cross, com `q`;
- não tocar `build_v1_facts`, `facts_from_object`, `RoleResolutionPolicy::V2` ou a conversão;
- não varrer `role_evidence`.

**Testes:** G03/G10/T20 para AA; G01/G02/G13 para cross; G15 para encoding; T03/T12; ordem; paridade Rust/Python; 15 seeds v2 (6/9).

**Aceitação:** v2 continua rejeitando os mesmos casos e aceitando os mesmos; o texto AA está byte a byte preservado; o cross é exatamente o template; nenhum código novo; 15/15 paridade.

**Parada:** mudança de veredito v2, AA alterado, prefixo inesperado, cross ainda com duas mensagens, encoding divergente, seed histórico alterado.

### 9.4 G3 — D1-A no v1

**Pré-condições:** G2 aceito; autorização cobre G3.

**Artefatos:** diff de código v1, testes v1/corpus, baseline dos 21 e relatório do gate.

**Arquivos:** `crates/hpsi-ops/src/orientation.rs`, `tools/audit_hpsi_container.py`; testes v1 e corpus.

**Implementação:**

- adicionar a segunda passagem cross depois do parse e das checagens existentes;
- usar `A(e)` e `names` completo;
- excluir `alias == e.name`;
- emitir `TMPL` exato;
- manter nome duplicado, AA, derivação, self e intra exatamente como estão;
- nenhuma mudança no v2/v3.

**Testes:** G01/G02/G06/G07/G08/G09/G10/G12/G13/G14; T01/T02/T04/T05/T06/T08/T12/T13/T20; 19 v1 (6/13); 21 D6-B (8/13, 21/21 AGREE); `shared` mantém AA.

**Aceitação:** cross puro v1 rejeitado; self v1 aceito; intra `aliases` aceito; intra `role_evidence` rejeitado; `shared` AA preservado; 6/13 e 8/13 sem flips; Rust/Python iguais no template.

**Parada:** qualquer caso aceito que vire rejeitado além dos cross; self rejeitado; `shared` com template; AA alterado; contagem 6/13 ou 8/13 mudando; qualquer diferença de mensagem no cross.

### 9.5 G4 — AC3 intra e documentação

**Pré-condições:** G3 aceito; autorização cobre G4.

**Artefatos:** seção de política atualizada, testes de caracterização e relatório do gate.

**Arquivos:** `docs/orientation-policy.md`; testes G04/G05; nenhum código de produção.

**Testes:** G04 (v1/v2 aceitam, v3 rejeita), G05 (v1/v2 relevante rejeitam, v3 aceita, descartado Rust/Python diverge), T11; mensagens existentes por dialeto.

**Aceitação:** matriz §5.1 documentada; testes de caracterização passam; nenhum `DEC-INTRA`; R-2b aberto; divergência descartada registrada.

**Parada:** qualquer alteração de runtime para uniformizar intra; teste que exija novo código; documentação afirmando paridade que não existe.

### 9.6 G5 — AC4 `T15-C1`

**Pré-condições:** G4 aceito; autorização cobre G5.

**Artefatos:** oráculo de teste, fixtures C1–C8, documentação da recusa e relatório do gate.

**Arquivos:** oráculo de teste Rust/Python; documentação; nenhuma API de produção, nenhum CLI, nenhuma mutação.

**Testes:** C1–C8; T15; equivalência exata em C1/C8; `REFUSED_T15C1` em C2–C7; C7 marcado como divergência R-2b; `build_v1_facts` sem mudança.

**Aceitação:** nenhum caso fora de C1/C8 emite v1; C1/C8 com veredito/mensagem iguais; nenhum documento de entrada alterado; nenhuma conversão automática.

**Parada:** necessidade de alterar `build_v1_facts` para o teste passar; criação de API/CLI de conversão; normalização de `aliases`; promessa de equivalência global.

### 9.7 G6 — AC5 self

**Pré-condições:** G5 aceito; autorização cobre G6.

**Artefatos:** testes de self, documentação do residual e relatório do gate.

**Arquivos:** testes/docs; nenhum código de produção.

**Testes:** G06/G07/T05/T06 nas três versões; 4 casos v1 com self explícito, 12 com self derivado e 5 aceitos no total; G13; nenhuma checagem cross em self.

**Aceitação:** v1 aceita/preserva self explícito e derivado; v2 aceita/descarta; v3 rejeita; R-2a aberto; nenhuma alegação externa.

**Parada:** self rejeitado no v1; self tratado como cross; v2/v3 derivando; tentativa de migrar documentos históricos.

### 9.8 G7 — AC6 matriz completa

**Pré-condições:** G6 aceito; autorização cobre G7; CLI construído no ambiente de teste.

**Artefatos:** logs das matrizes Rust/Python/CLI, baseline dos 21, reconciliação T18 e relatório do gate.

**Testes:**

```text
cargo test -p hpsi-ops --test identity_uniqueness
cargo test -p hpsi-ops --test identity_alias_parity
cargo test -p hpsi-ops --test identity_alias_contract
cargo test -p hpsi-ops --test identity_corpus_baseline
cargo test -p hpsi-ops --test manifest_v2
cargo test -p hpsi-ops --test manifest_v3
cargo test -p hpsi-ops --test manifest_fuzz_regressions
cargo test -p hpsi-cli --test identity_uniqueness_exit
python -m pytest tests/test_identity_uniqueness.py tests/test_identity_corpus_baseline.py tests/test_identity_alias_parity.py tests/test_manifest_corpus_parity.py tests/test_manifest_v3.py -q
```

**Aceitação:** T01–T20 executados nas versões aplicáveis; G01–G18 verdes; Rust/Python com mesmo veredito, código e mensagem; exit codes conferidos; 19 v1 6/13; 15 v2 6/9; 74 v3 conforme golden/`expect_codes`; 21 D6-B 8/13 e 21/21 AGREE; encoding G15 exato; nenhum flake de ordem.

**Parada:** qualquer contagem divergente, qualquer mensagem cross diferente, qualquer exit code inesperado, qualquer caso de ordem instável, T18 agregado ainda ambíguo sem reconciliação documental, qualquer fixture histórica alterada.

### 9.9 G8 — Auditoria independente

**Pré-condições:** G7 aceito; autorização específica para auditoria; auditor não é o implementador.

**Artefatos:** relatório de auditoria independente, leitura do diff completo, execução ou reprodução dos testes, conferência de hashes e da matriz.

**Aceitação:** nenhum achado bloqueante; achados menores com disposição; confirmação de que D1-A não foi ampliada para API pública; confirmação de que R-2a/b/c continuam abertos; confirmação de que nenhum predecessor foi alterado.

**Parada:** achado bloqueante, teste não reproduzido, evidência ausente, escopo ampliado, promessa externa.

### 9.10 G9 — Decisão do proprietário

**Pré-condições:** G8 aceito; relatório final disponível; nenhuma pendência de implementação.

**Artefatos:** decisão registrada do proprietário, com residuals e limites; nenhum código.

**Decisão possível:** fechar R-2 com residuals explicitamente aceitos, manter R-2 aberto, ou pedir nova rodada. O proprietário decide D1–D7 e a eventual liberação de B3.6 em etapa própria.

**Proibição:** este plano, o implementador, o auditor ou qualquer teste não podem executar G9. Fechar R-2 não é consequência automática de G7/G8.

---

## 10. AC6 — Matriz de testes executável

### 10.1 Abreviações normativas

| Símbolo | Significado |
|---|---|
| `TMPL(a, ae, ce)` | `alias q(a) of q(ae) names the canonical tensor q(ce); one name belongs to one parameter`, mensagem inteira, sem prefixo. |
| `AA1` | Diagnóstico alias-alias existente do v1: `alias <a> is declared twice, by <x> and <y>; one name belongs to one parameter`, com a notação de string já existente no dialeto (`{:?}` no Rust, `repr` no Python) e o prefixo atual do parser. |
| `AA2` | Diagnóstico alias-alias existente do v2: `alias <a> is declared more than once`, com a notação de string já existente no dialeto e o prefixo atual. |
| `DUP3` | `v3.schema.duplicate_alias`, com a mensagem atual do v3 (self/intra, alias-owner ou nome contra alias). |
| `DN1`/`DN2`/`DN3` | Mensagem existente de nome duplicado no v1/v2 e código `v3.schema.duplicate_name` no v3. |
| `OK` | Aceitação; nenhum erro de identidade. |
| `PAYLOAD` | Rejeição por payload/config/regra posterior, sem diagnóstico de alias. |

`AA1`, `AA2` e `DN1`/`DN2` são preservados **por dialeto**. Este plano não promete paridade textual entre Rust e Python para eles; promete paridade para o template cross e para o código v3. A D-15AA proíbe alterar o diagnóstico alias-alias.

### 10.2 Matriz T01–T20

| ID | Cenário | v1 | v2 | v3 | Fixture / verificação |
|---|---|---|---|---|---|
| T01 | Cross puro O1: A canônico, B alias. | Rejeita `TMPL` | Rejeita `TMPL` | Rejeita `DUP3` | G01; mensagem exata. |
| T02 | Cross puro O2: B alias, A canônico depois. | Rejeita `TMPL` | Rejeita `TMPL` | Rejeita `DUP3` | G02; mesmo `TMPL` de T01. |
| T03 | `shared_alias_across_identities`. | Rejeita `AA1` | Rejeita `TMPL` | Rejeita `DUP3` | G10; precedência. |
| T04 | Alias-alias efetivo derivado. | Rejeita `AA1` | `OK` (sem derivação) | `OK` (sem derivação) | G12. |
| T05 | Self explícito. | `OK` (preserva) | `OK` (descarta) | Rejeita `DUP3` | G06; quatro v1 explícitos. |
| T06 | Self derivado. | `OK` (preserva) | `OK` (sem derivar) | `OK` (sem derivar) | G07. |
| T07 | Aliases disjuntos válidos. | `OK` | `OK` | `OK` | G16; positivo de controle. |
| T07-P | Identidade válida, payload duplicado/inválido. | n/a | `PAYLOAD` | `PAYLOAD` | Suíte v2/v3 existente; nenhum diagnóstico de alias. |
| T08a | Cross derivado, canônico primeiro. | Rejeita `TMPL` | `OK` | `OK` | G08. |
| T08b | Cross derivado, alias primeiro. | Rejeita `TMPL` | `OK` | `OK` | G09; mesmo `TMPL`. |
| T09 | Nome canônico duplicado. | Rejeita `DN1` | Rejeita `DN2` | Rejeita `DN3` | G11; seed v2 e N30. |
| T10 | v3: alias cobre slot de profile. | n/a | n/a | `OK` | Suíte v3 existente. |
| T11 | Intra `aliases`. | `OK` (dedup) | `OK` (dedup) | Rejeita `DUP3` | G04. |
| T12 | Self explícito + cross literal. | Rejeita `TMPL` | Rejeita `TMPL` | Rejeita `DUP3` (self primeiro) | G13. |
| T13 | Inversão de ordem de todo par cross. | Mesmo veredito/`TMPL` | Mesmo veredito/`TMPL` | Mesmo código | G02/G09/G14. |
| T14 | Paridade Rust/Python de T01–T13/T20. | Exata no cross; AA/DN por dialeto | Exata no cross; AA/DN por dialeto | Código e mensagem atuais | G01–G14. |
| T15 | Caminhos alternativos e conversão. | n/a | `T15-C1` (oráculo) | n/a | C1–C8; oráculo G5. |
| T16 | Corpus histórico v1. | 19: 6/13 | n/a | n/a | Fixture histórica intocada. |
| T17 | Seeds históricos v2. | n/a | 15: 6/9 | n/a | Golden `manifest-seeds.json`. |
| T18 | Suíte histórica v3. | n/a | n/a | 74 casos; golden/`expect_codes` | Reconciliação agregada pendente; §1.3. |
| T19 | Manifestos locais v1. | 21: 8/13; 21/21 AGREE | n/a | n/a | 19 embutidos + 2 standalone. |
| T20 | Alias-alias declarado puro. | Rejeita `AA1` | Rejeita `AA2` | Rejeita `DUP3` | G03. |

**Subcasos:** T07-P, T08a e T08b são subcasos, não IDs novos. A matriz tem exatamente 20 IDs. T18 não é usado para declarar 0/74 sem reconciliar o golden; os casos com `expect_codes: []` são positivos e contam como tais.

### 10.3 Casos G e asserções

| ID | Asserção principal | Rust | Python |
|---|---|---|---|
| G01 | v1/v2 rejeitam com `TMPL`; v3 `DUP3`. | Sim | Sim |
| G02 | Mesmo `TMPL` de G01 na ordem inversa. | Sim | Sim |
| G03 | AA preservado; nenhum `TMPL`. | Sim | Sim |
| G04 | v1/v2 aceitam; v3 `DUP3`. | Sim | Sim |
| G05 | v1/v2 relevante rejeitam; v3 aceita; descartado diverge. | Sim | Sim |
| G06 | v1/v2 aceitam; v3 `DUP3`; sem cross. | Sim | Sim |
| G07 | v1 aceita; v2/v3 sem derivação; sem cross. | Sim | Sim |
| G08/G09 | v1 `TMPL`; v2/v3 aceitam. | Sim | Sim |
| G10 | v1 `AA1`; v2 `TMPL`; v3 `DUP3`. | Sim | Sim |
| G11 | Nome duplicado por dialeto; sem `DUP3` no v1/v2. | Sim | Sim |
| G12 | v1 `AA1`; v2/v3 aceitam. | Sim | Sim |
| G13 | v1/v2 `TMPL`; v3 self primeiro. | Sim | Sim |
| G14 | Veredito invariante; `TMPL` invariante; AA/DN por ordem. | Sim | Sim |
| G15 | `q` exato em todos os caracteres. | Sim | Sim |
| G16 | Positivo de controle. | Sim | Sim |
| G17 | Evidência não efetiva não vira cross; erro de pertinência quando aplicável. | Sim | Sim |
| G18 | Nenhum documento é mutado; nenhuma conversão fora de C1/C8. | Sim | Sim |

### 10.4 G15 — vetores de serialização

Na coluna Valor, `U+XXXX` denota o code point e `+` concatena. A notação evita inserir caracteres de controle no próprio fixture de leitura.

| Valor no nome/alias | Asserção |
|---|---|
| `he said "x"` | aspas viram `\"`; nenhuma aspa simples é convertida. |
| `a` + U+005C + `b` | barra invertida vira `\\`; não se remove escape. |
| `line` + U+000A + `break` | newline vira `\n`; não se usa quebra literal. |
| `tab` + U+0009 + `here` | tab vira `\t`. |
| `nul` + U+0000 + `x` | NUL vira `\u0000`. |
| `del` + U+007F + `x` | DEL permanece bruto em UTF-8 nos dois dialetos. |
| `c1` + U+0085 + `x` | C1 permanece bruto em UTF-8 nos dois dialetos. |
| `café` (U+00E9) | `é` permanece bruto; não vira `\u00e9`. |
| `漢字` | bruto; sem escape ASCII. |
| `😀` (U+1F600) | bruto; sem surrogate escape. |
| `a` + U+2028 + `b` | U+2028 bruto; nenhum escape específico de JavaScript. |
| `e` + U+0301 vs `é` (U+00E9) | strings distintas; nenhuma NFC/NFD; ambas preservadas. |

**Falha de paridade:** se `serde_json` e `json.dumps(ensure_ascii=False)` divergirem em qualquer vetor, o teste falha. A correção é implementar `q` canônico nos dois dialetos, nunca normalizar o valor. O gate para se a correção exigir mudar a colisão ou o veredito.

### 10.5 Códigos de saída

| Entrada | Aceitação | Rejeição de manifesto | Observação |
|---|---|---|---|
| Harness Rust direto (`from_json`) | 0 | 3 | Convenção de harness usada pela D-15R; não é exit code de produção. |
| Harness Python direto (`load_document`) | 0 | 3 | Mesma convenção, para comparar veredito. |
| CLI v1/v2 `inspect`/`verify` com `--architecture <manifest>` | 0 | 1 | `main` converte `Err` em `ExitCode::FAILURE`; stderr tem `hpsi:` e o caminho. |
| CLI v3 `manifest-verify` | 0 | 2 | `report.exit_code()`; schema inválido é 2. |

Os testes de CLI usam um container válido já existente para isolar a falha de manifesto. Não se cria container novo nem se altera o CLI. O stderr do v1/v2 inclui `hpsi: {path}: `; o teste compara o corpo depois desse envelope, sem confundir com o prefixo D4 (que não existe no template).

### 10.6 Corpus dos 21 D6-B

| Grupo | Caminhos | Total | Esperado |
|---|---|---:|---|
| Embutidos | `tests/fixtures/identity_alias_cases.json` | 19 | 6 aceitos, 13 rejeitados |
| Standalone | `fuzz/regressions/manifests/seed_v1_legacy.json` | 1 | aceito |
| Standalone | `fuzz/regressions/fuzz_entry_layout/seed_manifest_valid.json` | 1 | aceito |
| Total | 19 + 2 | 21 | 8 aceitos, 13 rejeitados, 21/21 AGREE |

O fixture `identity_corpus_baseline.json` deve enumerar os 21 com `id` C01–C21, caminho relativo, SHA-256, veredito e mensagem congelada. `shared` continua rejeitado por `AA1`; `duplicate_evidence_alias` continua rejeitado por evidência duplicada. A regra cross do v1 não pode alterar nenhum dos 21, porque não há cross puro neles.

**Observação:** os dois standalone são manifestos v1 de seeds de fuzz; o segundo vive em `fuzz/regressions/fuzz_entry_layout/`, não em `fuzz/regressions/manifests/`. O allowlist é exatamente esse; nenhum arquivo fora dele entra na contagem.

### 10.7 Comandos de execução futura

```text
cargo test -p hpsi-ops --test identity_uniqueness
cargo test -p hpsi-ops --test identity_corpus_baseline
cargo test -p hpsi-ops --test identity_alias_parity
cargo test -p hpsi-ops --test identity_alias_contract
cargo test -p hpsi-ops --test manifest_v2
cargo test -p hpsi-ops --test manifest_v3
cargo test -p hpsi-ops --test manifest_fuzz_regressions
cargo test -p hpsi-cli --test identity_uniqueness_exit
python -m pytest tests/test_identity_uniqueness.py tests/test_identity_corpus_baseline.py tests/test_identity_alias_parity.py tests/test_manifest_corpus_parity.py tests/test_manifest_v3.py -q
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
```

**Nenhum desses comandos foi executado nesta missão.** Eles pertencem a G0/G7 e exigem autorização própria.

---

## 11. Riscos, dependências e decisões pendentes

### 11.1 Riscos

| ID | Risco | Prob. | Impacto | Mitigação / resposta |
|---|---|---|---|---|
| R01 | A nova regra cross do v1 rejeitar documentos históricos que antes passavam. | Alta (é o objetivo) | Alto | Mudança intencional e documentada; T16/T19 medem exatamente 6/13 e 8/13; nenhum caso histórico além dos cross pode flipar. |
| R02 | Ambiguidade do envelope D4: com ou sem `{alias_entry}: `. | Média | Alto | OD-01 antes de G2; o plano adota mensagem inteira sem prefixo; testes comparam a string completa. |
| R03 | `Debug`/`repr` produzirem escape diferente de JSON. | Média | Alto | Usar `serde_json::to_string` e `json.dumps(ensure_ascii=False)`; G15 compara bytes; nenhuma normalização. |
| R04 | Divergência v2 em evidência duplicada de entrada descartada. | Alta | Médio | Caracterizar como R-2b; não corrigir na R-2; excluir da paridade estrita; decisão OD-05. |
| R05 | Mensagens v3 dependem da ordem (alias-owner vs nome-owner). | Alta | Médio | Não normalizar; preservar código e texto; testar O1/O2 por ramo; OD-02. |
| R06 | Self-alias v1 residual e sem compatibilidade externa comprovada. | Média | Alto | Alternativa A; não migrar; declarar risco; OD-04; testes de preservação. |
| R07 | Escopo virar conversor v2→v1 de produção. | Média | Alto | A R-2 só tem oráculo de teste `T15-C1`; OD-03; nenhuma API/CLI nova. |
| R08 | Fixtures históricas alteradas para fazer teste passar. | Baixa | Alto | Hashes no G0; edição proibida; auditoria G8; allowlist de 21. |
| R09 | Contagem T18 0/74 usada incorretamente. | Alta | Médio | Golden/`expect_codes` por caso; reconciliar no G7; OD-07. |
| R10 | Testes novos não descobertos pelo CI. | Baixa | Médio | Nomes e diretórios padrão; `cargo test --workspace --all-targets`; `pytest tests -q`; job dedicado é opcional. |
| R11 | D1-A ser lida como proteção de API pública. | Média | Alto | Documento e testes dizem explicitamente que não; R-2c aberto; nenhum teste de construtor direto. |
| R12 | Predecessores editados por engano. | Baixa | Alto | Auditoria de diff; somente o artefato novo e, na execução, arquivos listados. |
| R13 | Bridge v2→v1 mascarar ou duplicar diagnóstico. | Média | Médio | G2 testa antes/depois do bridge; G5 não altera `build_v1_facts`; C7 caracteriza. |
| R14 | Surrogate isolado ou Unicode inválido. | Baixa | Médio | Parser rejeita antes da identidade; se um dialeto aceitar, parada e decisão; nenhuma normalização. |
| R15 | Testes citados não foram executados neste plano. | Certa | Médio | Nenhuma alegação de verde; G0/G7 executam e registram; veredito limitado a plano. |

### 11.2 Dependências

| Dependência | Estado | Efeito se ausente |
|---|---|---|
| D-15AA (D1–D7) | disponível e hasheada | sem critério de aceitação |
| D-15AB (21 D6-B) | disponível; 21/21 AGREE | sem baseline de corpus |
| D-15Y (T01–T20, D4) | disponível | sem matriz e template |
| D-15Z rev01 (decisões e limites) | disponível e hasheada | sem fechamento de escopo |
| D-15R (harness e evidência O1/O2) | disponível | sem convenção de exit 3 |
| D-15Q (v1 local) | disponível | sem inventário de self |
| Branch/HEAD esperados | confirmados no início | baseline inválido |
| Fixtures históricas | íntegras e hasheadas | T16/T17/T18/T19 inválidos |
| CLI construído | não verificado nesta missão | G7 de exit code bloqueado |
| Auditor independente | não designado | G8 bloqueado |
| Decisão do proprietário | ausente | G9 bloqueado; R-2 aberto |

### 11.3 Decisões pendentes do proprietário

| ID | Decisão | Recomendação do plano | Bloqueia |
|---|---|---|---|
| OD-01 | O template D4 é a mensagem inteira ou tem prefixo `{alias_entry}: `? | Mensagem inteira, sem prefixo, conforme D-15AA/D-15Y. | G2 |
| OD-02 | Aceitar que o v3 mantenha mensagens dependentes da ordem e não use D4? | Sim; não normalizar o v3 nesta R-2. | G7 |
| OD-03 | Criar conversor v2→v1 de produção ou manter apenas oráculo de teste `T15-C1`? | Manter apenas teste; conversor real exige autorização separada. | G5 |
| OD-04 | Registrar a aceitação do risco residual da R-2a (self v1) sem compatibilidade externa? | Sim, no fechamento, com risco aberto e sem promessa externa. | G9 |
| OD-05 | Preservar a divergência v2 de evidência duplicada em entrada descartada? | Sim na R-2; abrir correção própria se desejado. | G7/G9 |
| OD-06 | Aceitar que a R-2c (API pública) permaneça fora do escopo? | Sim; não expandir para construtores/`apply_architecture_roles`. | G9 |
| OD-07 | Reconciliar a contagem T18 e permitir casos positivos com `expect_codes: []`? | Sim; golden por caso é a autoridade. | G7 |
| OD-08 | Autorizar rerun D6-B ou novo corpus? | Não nesta R-2; usar D-15AB e baseline congelado. | G0/G7 |
| OD-09 | Autorizar G0/G1 apenas, ou G0–G7? | Autorizar G0/G1 primeiro; produção depois de OD-01. | G0 |
| OD-10 | Liberar B3.6? | Não; B3.6 continua `BLOCKED` e exige etapa própria. | G9 |

**Nenhuma dessas decisões é tomada por este documento.** Elas estão listadas para que o proprietário veja o custo de cada autorização.

---

## 12. Critérios de encerramento

### 12.1 Encerramento técnico da implementação

A implementação da R-2 só pode ser considerada tecnicamente concluída quando **todos** os itens abaixo forem verdadeiros e comprovados por evidência reproduzível:

1. G0–G7 aceitos, cada um com relatório e comandos registrados;
2. G01–G18 verdes em Rust e Python, com veredito, código e mensagem;
3. T01–T20 aplicáveis verdes;
4. T16 `6/13`, T17 `6/9`, T19 `8/13` e 21/21 AGREE;
5. T18 reconciliado por caso, sem usar 0/74 cegamente;
6. exit codes 0/1 e 0/2 comprovados;
7. G15 sem divergência de encoding;
8. nenhuma fixture histórica alterada;
9. `cargo fmt --check` e `clippy -D warnings` limpos;
10. documentação atualizada com D1-A, D4, intra, self e residuals;
11. nenhuma API pública, schema, contrato, workflow ou dependência nova;
12. R-2a, R-2b e R-2c explicitamente ainda abertos.

### 12.2 Encerramento independente

G8 deve produzir um relatório com:

- leitura do diff completo;
- reprodução ou verificação dos testes;
- conferência dos hashes das fixtures;
- confirmação de que a regra está na admissão documental, não na API pública;
- confirmação de que nenhum predecessor foi alterado;
- lista de achados e disposição;
- recomendação `AUDIT_PASS`, `AUDIT_PASS_WITH_FINDINGS` ou `AUDIT_BLOCKED`.

### 12.3 Encerramento da R-2

R-2 só fecha por decisão registrada do proprietário, depois de G8, com:

- aceitação explícita dos residuals R-2a/b/c;
- declaração do que foi provado e do que não foi;
- nenhuma promessa de compatibilidade externa;
- B3.6 tratado em etapa separada;
- registro de que o fechamento não é automático.

**Este plano não fecha R-2.** Estado final: `R-2 OPEN`, `R-2a OPEN`, `R-2b OPEN`, `R-2c OPEN`, `B3.6 BLOCKED`.

---

## 13. Declaração de autorização

**A implementação permanece `NOT_AUTHORIZED`.**

Nada neste documento autoriza:

- alterar código de produção, testes, fixtures, schema, contrato, workflow ou dependência;
- executar `cargo test`, `pytest`, fuzz, benchmark ou build;
- instalar ou baixar qualquer coisa;
- acessar rede;
- rerun da D6-B;
- iniciar ou liberar B3.6;
- commit, push, merge, rebase, tag, release ou deploy;
- fechar R-2 ou qualquer residual;
- declarar compatibilidade externa.

**Próxima autorização recomendada:** uma missão separada, provisoriamente `D-15AD — R-2 baseline e caracterização`, cobrindo somente G0 e G1 (baseline, fixtures novas e testes de caracterização, sem alteração de produção). A produção (G2/G3) deve esperar a decisão OD-01 e autorização própria. Se o proprietário preferir autorizar G0–G7 de uma vez, a autorização deve nomear os gates e aceitar explicitamente OD-01–OD-08; ainda assim G8/G9 ficam fora.

---

## 14. Checklist de prontidão

| Item | Estado |
|---|---|
| AC1 com os sete casos e metadados | `DONE` neste plano |
| AC2 com D1-A, D4, código e encoding | `DONE` neste plano |
| AC3 com assimetria e R-2b | `DONE` neste plano |
| AC4 com `T15-C1` e recusa fora | `DONE` neste plano |
| AC5 com alternativa A e residual | `DONE` neste plano |
| AC6 com T01–T20, G, 21 D6-B e exit codes | `DONE` neste plano |
| Mapa de arquivos e fixtures | `DONE` |
| Sequência com gates, testes, aceitação e parada | `DONE` |
| Riscos, dependências e decisões pendentes | `DONE` |
| Critérios de encerramento | `DONE` |
| Implementação | `NOT_AUTHORIZED` |
| Testes executados nesta missão | `NONE` |
| R-2 fechada | `NO` |
| B3.6 liberada | `NO` |

**Veredito:** `PLAN_READY_WITH_RESTRICTIONS`.

As restrições são as decisões OD-01/OD-03/OD-04/OD-05/OD-06/OD-07, a ausência de autorização de implementação, a divergência conhecida do v2 em entrada descartada e a variação de mensagem do v3 por ordem. Nenhuma delas impede a execução de G0/G1 como caracterização; todas impedem declarar a R-2 pronta para produção sem decisão do proprietário.

---

## 15. Nota de método e limites

Este plano foi produzido por leitura de documentos predecessores, código, testes, fixtures e estado Git. Não houve execução de teste, build, fuzz, benchmark, rede ou D6-B. As contagens citadas vêm dos relatórios predecessores e dos hashes medidos; não são uma re-execução independente. Onde a evidência é documental e não executada, o texto diz isso.

A contagem de linhas, bytes e o SHA-256 deste arquivo são medidos após a última edição e reportados no relatório final da missão; o documento não contém o próprio hash integral, para não criar autorreferência.

