# D-15Z — Matriz de decisões do proprietário — Revisão 01 (D-15AA)

- **Data da revisão:** 2026-12-04 (America/Sao_Paulo)
- **Data da aprovação registrada:** 2026-12-04
- **Status:** `DECISION_MATRIX_REVISED`
- **Base:** D-15Z matriz original, `2026-12-03-hpsi-d15z-owner-decision-matrix.md`
- **Registro formal:** D-15AA, `2026-12-04-hpsi-d15aa-owner-decisions-record.md`
- **R-2:** `OPEN`
- **R-2a:** `OPEN` — alternativa A aprovada, residual preservado
- **R-2b:** `OPEN`
- **R-2c:** `OPEN`
- **B3.6:** `BLOCKED`
- **Implementação:** `NOT_AUTHORIZED`
- **Execução de D6-B:** `NOT_AUTHORIZED`
- **Testes de implementação:** `NOT_AUTHORIZED`

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."

---

## 1. Natureza desta revisão

Esta é uma **revisão nova** da matriz D-15Z. O arquivo original não é sobrescrito, renomeado ou removido. A revisão registra somente o delta das seis decisões aprovadas em 2026-12-04 e mantém explícitos os estados residuais.

A matriz original permanece a fonte dos mappings técnicos `C1–C9`, `C-01–C-15` e `T01–T20`. Esta revisão **não recalcula**, **não reatribui** e **não executa** esses mappings. [C]

### 1.1 Documentos de referência

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15Z matriz original | 28760 | 450 | `05177a4f12a1a6637ba1f3966c0988cac855e39115a73d753167293a185fd7ae` |
| D-15Z dossiê | 48618 | 805 | `f70de3d5fe29ad4fb3b8e6073946aae8f07787c4821df164e00e4604ab154e8c` |
| D-15AA registro de decisões | 19082 | 438 | `99ec9f605f0a8fb1b26073b182460c9ad39249dd33c115e85125994785ba4ce1` |

---

## 2. Delta em relação à matriz original

| Linha | Estado na D-15Z | Estado nesta revisão | Decisão |
|---|---|---|---|
| D1 | `PENDING_OWNER_DECISION` (`D1-A` vs `D1-S`) | `APPROVED_2026-12-04` | `D1-A` — garantia limitada à admissão documental |
| D2 | `PENDING_OWNER_DECISION` (`DEC-INTRA`) | `APPROVED_2026-12-04` | `INTRA-3` — assimetria documentada, sem mudança de runtime |
| D3 | `APPROVED_TEXT_PENDING` (template D4) | `APPROVED_2026-12-04` | template cross literal confirmado |
| D4 | conversão pendente | `APPROVED_2026-12-04` | `CONV-EQUIV`, somente `T15-C1` |
| D5 | `PENDING_OWNER_DECISION` (R-2a A–E) | `APPROVED_2026-12-04`; R-2a `OPEN` | alternativa A — preservar self-alias em v1 |
| D6 | `PENDING_OWNER_DECISION` / `PENDING_AUTHORIZATION` | `APPROVED_2026-12-04`; execução `NOT_AUTHORIZED` | `D6-B` — segunda reconciliação local, somente leitura |

**Nenhuma linha desta tabela autoriza execução ou implementação.** [C]

---

## 3. As seis decisões

| Seq. | Identificador original | `OWNER_DECISION` | `EXECUTION_AUTHORIZATION` | `IMPLEMENTATION_AUTHORIZATION` | Residual |
|---|---|---|---|---|---|
| D1 | `D1-A` | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | R-2c `OPEN` |
| D2 | `DEC-INTRA` / `INTRA-3` | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | R-2b `OPEN` |
| D3 | `D4` — template | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | texto não executado |
| D4 | `CONV-EQUIV` | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | `T15-C1` não executado |
| D5 | `R-2a` — alternativa A | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | R-2a `OPEN` |
| D6 | `D6-B` | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | 21 manifests locais; execução futura |

### 3.1 D1 — `D1-A`

A unicidade de nomes e aliases é invariante da **admissão documental pelos parsers**. A decisão não afirma garantia sobre toda a superfície pública.

Fora do escopo: construção pública direta de `ArchitectureFacts`, `ArchitectureOracle.__init__` e chamadas públicas de `apply_architecture_roles`. **R-2c continua `OPEN`.**

### 3.2 D2 — `INTRA-3`

A assimetria entre v1/v2 (deduplicam e aceitam) e v3 (rejeita com `v3.schema.duplicate_alias`) fica documentada. **Não há mudança de comportamento em runtime nesta etapa.** **R-2b continua `OPEN`.**

### 3.3 D3 — template `D4`

Template confirmado:

~~~text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
~~~

Regras: reutilizar `v3.schema.duplicate_alias`; não criar novo código; não alterar o diagnóstico de alias-alias; não ampliar para `role_evidence`. A validação futura deve cobrir aspas, barras invertidas, caracteres de controle e Unicode, com comparação exata Rust/Python. **Nada disso foi executado nesta etapa.**

### 3.4 D4 — `CONV-EQUIV`

A equivalência de conversão é admitida **somente** no subconjunto `T15-C1`. Casos fora dele devem ser recusados. Não há equivalência global v2/v1, conversão automática, correção de documento ou normalização nesta etapa. A aceitação operacional depende de validação futura Rust/Python.

### 3.5 D5 — `R-2a` alternativa A

A aceitação histórica de self-alias em v1 é preservada. v1 aceita e preserva self explícito/derivado; v2 descarta; v3 rejeita. **R-2a continua `OPEN` como risco residual.** Não há afirmação de compatibilidade externa e não há alteração de parser ou fixture.

### 3.6 D6 — `D6-B`

`D6-B` seleciona uma segunda reconciliação **local, somente leitura**, dos 21 manifests já inventariados, com hashes e classificações. **A execução não está autorizada agora.** Não há acesso a rede, serviços externos, repositórios remotos ou fontes externas. O resultado futuro será evidência local, não cobertura externa.

---

## 4. Estados residuais visíveis

| Item | Estado | Observação |
|---|---|---|
| R-2 | `OPEN` | não foi fechado por nenhuma das seis decisões |
| R-2a | `OPEN` | alternativa A aprovada; risco residual preservado |
| R-2b | `OPEN` | `INTRA-3` documenta a assimetria; não a resolve |
| R-2c | `OPEN` | `D1-A` deixa a superfície pública fora do escopo |
| B3.6 | `BLOCKED` | não foi iniciado |
| Implementação | `NOT_AUTHORIZED` | nenhuma alteração de código/contrato |
| Execução de D6-B | `NOT_AUTHORIZED` | exige autorização explícita separada |
| Testes de implementação | `NOT_AUTHORIZED` | nenhum teste foi executado |

---

## 5. O que permanece aprovado e não é reaberto

- D2 = `V1-IN`; D3 = `V3-TARGET`; D5 = `T-FULL`; D7 = `AUTH-LATER`.
- D1 = `A — unicidade cross-entry`, agora com escopo `D1-A` formalizado.
- D4 = `E-REUSE`, agora com template confirmado.
- A matriz original e seus mappings técnicos permanecem preservados.

---

## 6. Matriz de autorização

| Ação | Autorizada? |
|---|---|
| Alterar código, testes, fixtures, schemas, parsers ou contratos | `NO` |
| Executar testes, benchmarks, fuzz ou CLI | `NO` |
| Executar D6-B | `NO` |
| Implementar conversão `CONV-EQUIV` | `NO` |
| Acessar rede ou serviços externos | `NO` |
| Fazer commit, push, merge, rebase, tag ou release | `NO` |
| Fechar R-2 | `NO` |
| Liberar B3.6 | `NO` |

---

## 7. Limitações e leitura correta

1. Não existe inventário externo suficiente; nenhuma compatibilidade externa pode ser afirmada.
2. `D1-A` cobre a admissão documental, não a API pública inteira.
3. `INTRA-3` é decisão documental; não é correção de runtime.
4. O template D3 não foi executado nem verificado em paridade Rust/Python.
5. `CONV-EQUIV` é uma condição restrita a `T15-C1`, não um resultado executado.
6. A alternativa A preserva o comportamento de v1, mas não fecha R-2a.
7. `D6-B` foi selecionado como escopo; a execução continua não autorizada.
8. Não houve auditoria independente nesta etapa.

---

## 8. Integridade e preservação

- A matriz D-15Z original permanece com 28760 bytes, 450 linhas e SHA-256 `05177a4f12a1a6637ba1f3966c0988cac855e39115a73d753167293a185fd7ae`.
- O dossiê D-15Z permanece com 48618 bytes, 805 linhas e SHA-256 `f70de3d5fe29ad4fb3b8e6073946aae8f07787c4821df164e00e4604ab154e8c`.
- O registro D-15AA tem 19082 bytes, 438 linhas e SHA-256 `99ec9f605f0a8fb1b26073b182460c9ad39249dd33c115e85125994785ba4ce1`.
- Esta revisão é um arquivo novo; seus bytes, linhas e SHA-256 são medidos no relatório de entrega D-15AA.

---

## 9. Veredito

**`DOCUMENTARY_DECISIONS_RECORDED`**

As seis decisões estão refletidas nesta revisão. R-2, R-2a, R-2b e R-2c permanecem abertos; B3.6 permanece bloqueado; implementação, execução de D6-B e testes permanecem não autorizados.

> "Não fechar R-2 nem liberar B3.6 automaticamente. A decisão D1–D7 continua pertencendo ao proprietário e exige etapa própria."
