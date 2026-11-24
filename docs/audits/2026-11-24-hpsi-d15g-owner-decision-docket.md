# HPSI v0.2 — D-15G: docket de decisão do proprietário

**Data:** 2026-11-24
**Fase:** D-15G (consolidação documental; **nenhuma implementação, nenhuma
aprovação**)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada:** `b42ebfc36c385ca35e7bda6027d8cbdc1d3383ed`
**Relatório consolidado:** `docs/audits/2026-11-24-hpsi-d15-capability-api-decision.md`
(708 linhas, SHA-256 `80f793cfbe99ddc1ff0a848ca357da57b013180b31b9a4ba4ab175c9572c41ab`)
— lido integralmente, com §7.2 e todas as seções por ela referenciadas
**Natureza:** documental. Nenhuma linha de `crates/`, `apps/`, `tools/`, `tests/`,
`fuzz/`, `specs/`, fixtures, workflows ou `docs/format-v0.1.md` foi alterada.

**Veredito do gate: `READY_FOR_OWNER_DECISION`** — §6, com as condições de §6.2.
**Nenhuma das seis decisões está aprovada.** Todas permanecem
`PENDING_OWNER_DECISION`.

Marcas: **[F]** fato medido (nesta fase ou no D-15, com sítio); **[D]** decisão
(do D-15 ou de contrato anterior); **[R]** recomendação técnica; **[H]** inferência
declarada, não medida.

---

## 0. Gate

### 0.1 Verificações

| # | Item | Esperado | Encontrado | Estado |
|---|---|---|---|---|
| 1 | Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| 2 | HEAD | `b42ebfc` (estado final informado em D-15) | `b42ebfc36c385ca35e7bda6027d8cbdc1d3383ed` | **confere** |
| 3 | Índice vazio | `git diff --cached` vazio | 0 linhas | **confere** |
| 4 | Árvore rastreada limpa | 0 modificações | 0 | **confere** |
| 5 | Untracked (comando canônico) | 73 = 72 preservados + `.tmp-phase4/phaseD15/` | **73** | **confere** |
| 6 | Relatório D-15 íntegro | presente, 708 linhas | 46 071 B, 708 linhas, SHA-256 `80f793cf…c41ab` | **confere** |
| 7 | D-15 commitado e igual à árvore | `git diff HEAD -- <arquivo>` vazio | vazio | **confere** |
| 8 | Evidências citadas existem | `baseline-suites.log`, `integration_b26.log`, `README.md` | presentes em `.tmp-phase4/phaseD15/` | **confere** |
| 9 | Evidências dizem o que o D-15 afirma | 94 + 24, 0 failed | 11+16+6+52+9 = 94; 24 | **confere** |
| 10 | Código alterado desde `b42ebfc` | nenhum | nenhum commit posterior; árvore limpa | **confere** |

Nenhuma divergência inesperada. A missão prosseguiu sem correção automática.

### 0.2 O que foi lido (e em que extensão)

| Fonte | Extensão |
|---|---|
| D-15 §7.2 (tabela das seis decisões) | integral, citada verbatim em §2 |
| D-15 §1.5 (F-1a…F-1d), §1.6, §1.7 | integral |
| D-15 §2 (A1/A2/A3 e veredito de A), §3.1–§3.7 (desenho B, garantias, custo, residuais) | integral |
| D-15 §5 (matriz de 10 testes, §5.1–§5.3), §6 (compatibilidade, F-3, F-4) | integral |
| D-15 §7.1, §7.3, §7.4, §7.5, §8, §9, §10 | integral |
| Código referenciado (apenas leitura, para conferência de sítios) | `vq.rs`, `integration.rs`, `orientation.rs`, `lib.rs`, `hpsi-format/src/reader.rs` |

### 0.3 Nada foi alterado

Nenhum arquivo rastreado foi modificado, nenhum teste executado nesta fase (não
há código novo), nenhum workflow tocado, nenhuma dependência baixada. A única
criação é este docket.

---

## 1. Tabela consolidada das seis decisões

| ID | Pergunta (§7.2 do D-15) | Alternativas propostas | Recomendação [R] | Impacto principal | Decisão do proprietário |
|---|---|---|---|---|---|
| **D-15a** | O que fazer com `EmbeddingBinding::layout()`? | remover / `pub(crate)` / manter | **remover**, substituindo por `LookupLayout` interno | quebra de API pública; fecha **F-1a** | `PENDING_OWNER_DECISION` |
| **D-15b** | O que fazer com `embedding_executor()`? | devolver `LookupExecutor` / remover / manter | **`LookupExecutor`** | muda tipo de retorno público; fecha **F-1b** | `PENDING_OWNER_DECISION` |
| **D-15c** | Qual o destino de `HpsiVqLayout`? | remover / renomear para `ProjectionLayout` / manter como tipo de kernel | **renomear para `ProjectionLayout`** (um tipo, um significado) | remove um nome público; condiciona **F-1c** | `PENDING_OWNER_DECISION` |
| **D-15d** | O contorno de kernel é estrito ou público? | estrito (nenhum construtor público) / `from_raw_parts` público documentado | **estrito** | define se a garantia é "impossível" ou "não acidental"; condiciona **F-1c** | `PENDING_OWNER_DECISION` |
| **D-15e** | Como tratar a fronteira F-1d (`VqMatrixView::new`)? | declarar residual / abrir D-18 para restringir | **declarar residual agora; D-18 separada** | fixa a redação do contrato (fronteira de kernel) | `PENDING_OWNER_DECISION` |
| **D-15f** | A capacidade deve vincular conteúdo? | não (B puro) / campo de digest (D-19) | **não nesta decisão** | define o significado de "autorização"; condiciona o teste #5 | `PENDING_OWNER_DECISION` |

**Regra de leitura [D]:** as opções acima são exatamente as que o D-15 propôs em
§7.2. Este docket não acrescenta alternativas; onde o D-15 não mediu a consequência
de uma opção, a consequência aparece marcada **[H]** e derivada das seções citadas.

---

## 2. Docket por decisão

### 2.1 D-15a — `EmbeddingBinding::layout()`

**Texto original (§7.2):**

```
| **D-15a** | `EmbeddingBinding::layout()` | remover / `pub(crate)` / manter | **remover**, substituindo por `LookupLayout` interno | quebra de API pública |
```

| Campo | Conteúdo |
|---|---|
| **Pergunta** | A tabela de embedding continua podendo entregar, por API pública, um valor de layout ao executor? |
| **Recomendação [R]** | remover, substituindo por `LookupLayout` interno |
| **Exige aprovação explícita?** | **sim** — remoção de método de tipo público reexportado (`lib.rs:22`) |

**Alternativas e consequências**

| Alternativa | Consequência documentada | Fonte | Fecha F-1a? |
|---|---|---|---|
| **a1 remover** | os 2 sítios internos (`integration.rs:1184`, `:1287`) passam a usar o layout de lookup; o método desaparece da superfície pública; o caminho interno continua funcionando | D-15 §1.2, §2.1, §3.4 | **sim** |
| **a2 `pub(crate)`** | mesma quebra de superfície pública (o método deixa de existir para terceiros), com 0 alterações de chamada | D-15 §2.1 | **sim** |
| **a3 manter** | nenhuma quebra; F-1a permanece; a propriedade de §1.5 continua falsa | D-15 §1.5, §2.1 | **não** |

**Observações [H] que o D-15 não fixa e que o proprietário deve considerar**

1. a1 e a2 são **equivalentes em quebra de API**; a diferença é semântica: a1
   obriga o consumidor interno a obter o layout pelo resolvedor de lookup (D-12),
   a2 permite um atalho interno que não passa por resolução. a1 é mais coerente
   com "o layout nasce de um resolvedor", a2 é mais barato.
2. Nenhuma das três fecha F-1b/F-1c/F-1d (D-15 §1.5): D-15a é **necessária e
   insuficiente** isoladamente.
3. Se D-15c mantiver um tipo público de kernel com construtor público, a1/a2 não
   impedem a reconstrução do layout a partir dos 16 campos públicos do binding
   (`integration.rs:471-499`) [F].

**Impacto**

| Dimensão | Efeito |
|---|---|
| API pública | remove (a1) ou restringe (a2) um método de `EmbeddingBinding` |
| Compatibilidade | breaking em `0.x` (minor bump pela convenção do Cargo); sem consumidor externo inventariável (§1.7 do D-15); **0** consumidores no repositório fora do crate [F] |
| Segurança | fecha F-1a; não toca F-1b/c/d |
| Python / CLI / fixturas | nenhum [F] |

**Testes/evidências exigidos para validar a escolha**

| # | Verificação | Camada |
|---|---|---|
| a.i | não existe método público em `EmbeddingBinding` que devolva tipo aceito por API de projeção/matvec | API pública (doctest `compile_fail` + inventário de superfície) |
| a.ii | `embedding_contract_e2e` (11) e `identity_alias_contract` (16) verdes **sem edição** | integração (linha de base 94) |
| a.iii | `integration_b26` (24) verde sem edição | integração |
| a.iv | B14j de B3.5I (nenhuma conversão lookup→projeção) | API |

**Dependências**

| Depende de | Por quê |
|---|---|
| implementação de D-12 (`LookupLayout`, REQ-LKP-01) | a opção recomendada substitui o retorno por `LookupLayout` |
| D-15b | `layout()` e `embedding_executor()` são os dois lados do mesmo caminho interno |
| D-15c | define o nome/identidade do tipo de projeção que o `LookupLayout` não pode virar |
| **não** depende de D-15e/D-15f | são decisões de fronteira e de conteúdo |

**Decisão do proprietário:** `PENDING_OWNER_DECISION`

---

### 2.2 D-15b — `embedding_executor()`

**Texto original (§7.2):**

```
| **D-15b** | `embedding_executor()` | devolver `LookupExecutor` / remover / manter | **`LookupExecutor`** | muda tipo de retorno público |
```

| Campo | Conteúdo |
|---|---|
| **Pergunta** | A integração pode entregar um executor pronto que, por ser do tipo único atual, expõe `matvec_rows` sobre a tabela de embedding? |
| **Recomendação [R]** | devolver `LookupExecutor` |
| **Exige aprovação explícita?** | **sim** — muda tipo de retorno público e o conjunto de métodos alcançáveis |

**Alternativas e consequências**

| Alternativa | Consequência documentada | Fonte | Fecha F-1b? |
|---|---|---|---|
| **b1 devolver `LookupExecutor`** | o executor devolvido só tem `lookup_rows`; o único consumidor no repositório (`examples/integration_evidence.rs:641`) compila sem alteração porque só mede init e faz `black_box` | D-15 §3.4, §2.3 [F] | **sim** |
| **b2 remover** | F-1b fecha por ausência; o exemplo precisa passar a usar `lookup_embeddings`; o "seam" de benchmark de init do executor desaparece; **não há consumidor de produção** | D-15 §1.2, §3.4 [F] + consequência [H] | **sim** |
| **b3 manter** | nenhuma quebra; F-1b permanece; `matvec_rows` alcançável a partir do executor entregue | D-15 §1.5 | **não** |

**Observação [H]:** b2 é a opção de menor superfície (um método público a menos) e
maior quebra (o exemplo de evidência perde a medição de init, que é citada em
`docs/benchmark-vq.md`). O D-15 não avaliou b2 explicitamente; a consequência acima
é derivada dos consumidores medidos, não medida.

**Impacto**

| Dimensão | Efeito |
|---|---|
| API pública | b1 muda o tipo de retorno; b2 remove o método |
| Compatibilidade | breaking em `0.x`; 1 exemplo afetado (b2) e 0 em b1 [F] |
| Segurança | fecha F-1b em b1/b2 |
| Python | nenhum: a paridade usa `lookup_embeddings`/exemplos, não o executor [F] |

**Testes/evidências exigidos**

| # | Verificação | Camada |
|---|---|---|
| b.i | o tipo devolvido por `embedding_executor()` não possui `matvec_rows` (ou o método não existe, em b2) | API (doctest `compile_fail` + inventário) |
| b.ii | `lookup_embeddings` inalterada e `integration_b26` 24/24 | integração |
| b.iii | exemplo de evidência compila e produz o JSON esperado (paridade Python) | exemplo + paridade |

**Dependências**

| Depende de | Por quê |
|---|---|
| D-15c/D-15d | o tipo `LookupExecutor` só existe no desenho B; com D-15d pragmático, um `ProjectionLayout::from_raw_parts` público reabriria a escalada por outro sítio |
| D-15a | mesma migração interna |

**Decisão do proprietário:** `PENDING_OWNER_DECISION`

---

### 2.3 D-15c — destino de `HpsiVqLayout`

**Texto original (§7.2):**

```
| **D-15c** | `HpsiVqLayout` | remover / renomear para `ProjectionLayout` / manter como tipo de kernel | **renomear para `ProjectionLayout`** (um tipo, um significado) | remove um nome público |
```

| Campo | Conteúdo |
|---|---|
| **Pergunta** | O tipo de layout atual continua existindo como valor público, é renomeado para expressar uma capacidade, ou desaparece? |
| **Recomendação [R]** | renomear para `ProjectionLayout` |
| **Exige aprovação explícita?** | **sim** — remove um nome público e muda `ResolvedVqTensor.layout` |

**Alternativas e consequências**

| Alternativa | Consequência documentada | Fonte | Fecha F-1c? |
|---|---|---|---|
| **c1 renomear para `ProjectionLayout`** | um tipo, um significado; 18 construções literais migram; `ResolvedVqTensor.layout` passa a esse tipo; `HpsiVqLayout` deixa de existir | D-15 §3.1, §3.5, §6.1 | **sim, se** D-15d estrito |
| **c2 remover** | mesma migração de c1, sem nome de substituição herdado; `ProjectionLayout` e `LookupLayout` passam a ser os únicos tipos de layout | D-15 §3.1 ("desaparece") + [H] | **sim, se** D-15d estrito |
| **c3 manter como tipo de kernel** | migração mínima (testes/exemplos que constroem layout seguem compilando); o tipo continua sendo valor público com campos públicos | D-15 §1.5, §2.2 | **não** enquanto houver construtor público de matvec |

**Conflito que o D-15 não declara explicitamente [H]:** c3 e D-15d **estrito** são
incoerentes. Um "tipo de kernel" público só tem utilidade se houver um construtor
público que o aceite; esse construtor é exatamente o `from_raw_parts` que o D-15d
estrito proíbe. Portanto:

| Combinação | Coerente? |
|---|---|
| c1/c2 + D-15d estrito | **sim** — a única que satisfaz o objetivo de D-15 |
| c3 + D-15d pragmático | **sim** — mas a garantia cai para "não acidental" (R-2) |
| c3 + D-15d estrito | **não** — não há como usar o tipo de kernel sem um construtor público |

**Impacto**

| Dimensão | Efeito |
|---|---|
| API pública | c1/c2 removem `HpsiVqLayout` (breaking); c3 mantém tudo |
| Compatibilidade | c1/c2 exigem migrar 18 construções literais e 43 chamadas (§1.3 do D-15) [F] |
| Segurança | só c1/c2 (com D-15d estrito) fecham F-1c |
| Semver | c1/c2 breaking em `0.x` |

**Testes/evidências exigidos**

| # | Verificação | Camada |
|---|---|---|
| c.i | `ProjectionLayout` não é construível por struct literal fora do crate (`E0451`) | compilação (doctest `compile_fail`) |
| c.ii | `resolve_vq_layout` sobre `embedding_table` ⇒ `Err` e nenhum `ProjectionLayout` produzido | unitário in-crate |
| c.iii | 94 + 24 verdes sem edição de asserção | integração |
| c.iv | inventário de superfície: `HpsiVqLayout` ausente (c1/c2) | API |

**Dependências**

| Depende de | Por quê |
|---|---|
| D-15d | c1/c2 só entregam a garantia se não houver construtor público; c3 depende de D-15d pragmático |
| D-15a/D-15b | fornece o tipo de projeção que o caminho de lookup não pode produzir |
| D-15f | se houver campo de digest, ele entra neste tipo |

**Decisão do proprietário:** `PENDING_OWNER_DECISION`

---

### 2.4 D-15d — contorno de kernel

**Texto original (§7.2):**

```
| **D-15d** | Contorno de kernel | estrito (nenhum construtor público) / `from_raw_parts` público documentado | **estrito** | a opção pragmática preserva a fabricação que D-15 fecha; exige aceitar migração de testes |
```

| Campo | Conteúdo |
|---|---|
| **Pergunta** | Existe uma construção pública de layout que não passou por resolvedor? |
| **Recomendação [R]** | estrito (nenhum construtor público de capacidade) |
| **Exige aprovação explícita?** | **sim** — define o nível de garantia que o contrato poderá afirmar |

**Alternativas e consequências**

| Alternativa | Consequência documentada | Fonte |
|---|---|---|
| **d1 estrito** | nenhum construtor público de `ProjectionLayout`/`LookupLayout`; testes que fabricam container sintético ganham proveniência mínima (`tensor_role`, `logical_shape`, `disposition`) **ou** migram para `src/` (onde `pub(crate) new` é visível); custo: 8–10 arquivos | D-15 §3.5 (saída 1) |
| **d2 `from_raw_parts` público documentado** | custo baixo; a garantia cai de "impossível" para "não acidental"; preserva precisamente a fabricação que D-15 fecha | D-15 §3.5 (saída 2), R-2 |

**Sub-decisão contida em d1 [F]:** a migração pode ser feita por (i) proveniência
mínima nos fixtures sintéticos, ou (ii) mover os testes de kernel para `src/`.
O D-15 recomenda d1 sem escolher (i) ou (ii); a escolha é de implementação, não de
proprietário, desde que nenhuma asserção seja enfraquecida (REQ-LKP-09 de B3.5I).

**Limite de honestidade (F-4 do D-15) [F]:** mesmo d1 garante apenas "não há
construção **segura** fora do crate". `unsafe`/`transmute` é sempre possível em
Rust e fica **fora do contrato**; além disso a lint `unsafe_code = "forbid"` está
declarada no workspace (`Cargo.toml:18-19`) mas **nenhum** membro herda
`[lints] workspace = true` — ela não está em vigor. Reativá-la é decisão à parte,
não incluída nas seis.

**Impacto**

| Dimensão | Efeito |
|---|---|
| API pública | d1 não expõe construtor; d2 expõe um |
| Compatibilidade | d1 exige migração de 8–10 arquivos de teste/exemplo; d2 não |
| Segurança | d1 fecha a fabricação externa (no sentido seguro); d2 a mantém |
| Contrato | d1 permite escrever "impossível por API pública segura"; d2 obriga "não acidental" |

**Testes/evidências exigidos**

| # | Verificação | Camada |
|---|---|---|
| d.i | struct literal externo falha (`E0451`) e não existe `pub fn` de cunhagem na superfície | compilação + inventário |
| d.ii | nenhuma asserção de kernel é removida na migração | revisão + 94/24 sem edição |
| d.iii | teste de que a cunhagem só ocorre após admissão (teste #3 do D-15) | unitário |

**Dependências**

| Depende de | Por quê |
|---|---|
| D-15c | c3 torna d1 inaplicável; c1/c2 tornam d1 aplicável |
| D-15e | se d2, o residual é maior do que F-1d e a redação de D-15e muda |

**Decisão do proprietário:** `PENDING_OWNER_DECISION`

---

### 2.5 D-15e — fronteira F-1d

**Texto original (§7.2):**

```
| **D-15e** | Fronteira F-1d (`VqMatrixView::new`) | declarar residual / abrir D-18 para restringir | **declarar residual agora; D-18 separada** | restringir quebra a primitiva pública da Feature 002 |
```

| Campo | Conteúdo |
|---|---|
| **Pergunta** | A propriedade "nenhum caminho público até `matvec`" é reivindicada em termos absolutos ou qualificada pela fronteira de kernel? |
| **Recomendação [R]** | declarar residual agora; eventual restrição vira D-18 |
| **Exige aprovação explícita?** | **sim** — fixa o que o contrato afirma |

**Fato que sustenta a decisão [F]:** `VqMatrixView::new` (`vq.rs:1125`) e
`matvec` (`vq.rs:1170`) são públicos e não recebem layout; `ModelReader::read_block`
(`hpsi-format/src/reader.rs:205`) e `read_block_into` (`:187`) são públicos;
`README.md:622` documenta a primitiva como parte da Feature 002. Logo, qualquer
chamador pode multiplicar pelos bytes da tabela **sem passar por layout nenhum**.

**Alternativas e consequências**

| Alternativa | Consequência documentada | Fonte |
|---|---|---|
| **e1 declarar residual** | nenhuma mudança de código; a propriedade passa a ser "nenhum caminho **mediado por layout** de lookup até `matvec`"; risco R-3 se lida como "resolvido" | D-15 §5.3, §9.2 |
| **e2 abrir D-18** | restringir/retirar `VqMatrixView::new` quebra a primitiva pública da Feature 002 (`README.md:622`); exige decisão e gate próprios; não é pré-requisito do objetivo de D-15 | D-15 §3.3, §5.3 |

**Impacto**

| Dimensão | Efeito |
|---|---|
| API pública | e1 nenhum; e2 quebra a primitiva do kernel |
| Compatibilidade | e1 nenhum; e2 breaking e retrabalho de exemplos/testes de kernel |
| Segurança | e1 torna o limite explícito; e2 o fecharia |
| Contrato | e1 exige qualificar N-12/§1.5; e2 permitiria afirmação absoluta |

**Testes/evidências exigidos**

| # | Verificação | Camada |
|---|---|---|
| e.i | teste #9 do D-15, na forma "mediado por layout" | API (doctest `compile_fail` + inventário) |
| e.ii | inventário que liste explicitamente `VqMatrixView::new`/`read_block` como caminho de kernel permitido | API |
| e.iii | revisão de que nenhum documento afirma "impossível" sem qualificação | documentação |

**Dependências**

| Depende de | Por quê |
|---|---|
| D-15d | o residual cresce se houver `from_raw_parts` público; a redação deve citá-lo |
| **independente** de D-15a/D-15b/D-15c | a fronteira existe hoje e existirá depois de qualquer uma delas |
| D-18 (futura, se e2) | D-18 depende desta decisão, não o contrário |

**Decisão do proprietário:** `PENDING_OWNER_DECISION`

---

### 2.6 D-15f — vínculo de conteúdo

**Texto original (§7.2):**

```
| **D-15f** | Vínculo de conteúdo na capacidade | não (B puro) / campo de digest (D-19) | **não nesta decisão** | muda o que "autorização" significa; exige contrato próprio |
```

| Campo | Conteúdo |
|---|---|
| **Pergunta** | A capacidade de projeção deve provar **quais bytes** autoriza, ou apenas a forma/papel que foi admitido? |
| **Recomendação [R]** | não nesta decisão (B puro) |
| **Exige aprovação explícita?** | **sim** — muda semântica de autorização e o que o teste #5 pode afirmar |

**Alternativas e consequências**

| Alternativa | Consequência documentada | Fonte |
|---|---|---|
| **f1 não (B puro)** | a capacidade carrega forma + ids; um layout cunhado sobre o container A serve ao container B se ids e dimensões coincidirem; vínculo de conteúdo continua no consumidor (`confirm_digests`, `integration.rs:710`); teste #5 fica **parcial** | D-15 §3.3, §5.2 |
| **f2 campo de digest (D-19)** | a capacidade passaria a vincular bytes; exige definir qual identidade (par? documento?), verificar na cunhagem e/ou no executor, e contrato próprio (D-19); depende da identidade-como-tipo de B3.5H §3.3, **não aprovada** (R-LKP-2: identidade hoje é `bool` forjável) | D-15 §5.2, §7.2; B3.5I §6.6 |

**Observação [H]:** f2 não é apenas "um campo a mais": muda o custo de construção
do executor (re-verificação de digest) e o conjunto de testes; e, como a
identidade de B3.5H §3.3 não está aprovada, f2 hoje só poderia vincular um digest
calculado, não uma identidade provada. O D-15 registra isso como "exige contrato
próprio", sem custear a alternativa.

**Impacto**

| Dimensão | Efeito |
|---|---|
| API pública | f1 nenhum; f2 acrescenta campo/param privado e, se público, nova superfície |
| Compatibilidade | f1 nenhum; f2 muda comportamento (capacidade de A recusada em B) |
| Segurança | f1 mantém o vínculo no consumidor; f2 o move para o tipo |
| Teste #5 | f1 parcial (documenta o limite); f2 permitiria a forma forte |

**Testes/evidências exigidos**

| # | Verificação | Camada |
|---|---|---|
| f.i | com f1: teste que demonstra e documenta a ausência de vínculo de conteúdo | integração |
| f.ii | com f1: `confirm_digests` continua recusando bytes trocados | integração (24 de `integration_b26`) |
| f.iii | com f2 (se algum dia aprovado): capacidade de A recusada em B | integração |

**Dependências**

| Depende de | Por quê |
|---|---|
| D-15c | o campo de digest entraria no tipo de capacidade |
| B3.5H §3.3 (identidade como tipo) | sem ela, f2 vincula digest, não identidade — decisão de outra fase |
| **independente** de D-15a/D-15b/D-15e | f1 pode ser adotado sozinho |
| D-19 (futura, se f2) | D-19 depende desta decisão |

**Decisão do proprietário:** `PENDING_OWNER_DECISION`

---

## 3. Confronto das recomendações técnicas (sem presumir aprovação)

Cada recomendação do D-15 é confrontada com o que foi **medido**. "Sustentada"
significa "a evidência disponível a apoia"; não significa aprovada.

### 3.1 Separação entre `LookupLayout` e `ProjectionLayout`

| Aspecto | Resultado |
|---|---|
| Evidência a favor [F] | hoje existe **um** tipo de layout (`HpsiVqLayout`, `vq.rs:1301-1307`) e **um** executor com as duas operações (`matvec_rows` `:1485`, `lookup_rows` `:1563`); a tabela de embedding produz um layout por três atalhos (F-1a/b/c) |
| Limite | a separação **não existe** no código; é desenho, não fato; só cobre o caminho mediado por layout (F-1d permanece) |
| Veredito | **sustentada como necessidade**, não como resultado medido; verificação exige implementação + testes de compilação |

### 3.2 Ausência de conversões implícitas `From`/`Into`

| Aspecto | Resultado |
|---|---|
| Evidência a favor [F] | não há `impl From<HpsiVqLayout>` nem `for HpsiVqLayout` no repositório (grep = 0); a superfície começa sem conversões |
| Limite | ausência de `From` é **necessária e insuficiente**: `HpsiVqLayout` é `Copy` e tem campos `pub`, então hoje a "conversão" é a reconstrução manual; a garantia só vale com campos privados (D-15c/D-15d) e sem acessor que devolva o outro tipo |
| Veredito | **sustentada com qualificação** — a propriedade é do conjunto c+d, não da ausência de `impl` isolada |

### 3.3 Executores separados

| Aspecto | Resultado |
|---|---|
| Evidência a favor [F] | o tipo único expõe `matvec_rows` e `lookup_rows`; um executor construído a partir de `LookupLayout` continuaria multiplicando se o tipo fosse único |
| Limite | a separação de executores, sozinha, não impede fabricar um `ProjectionLayout` (D-15c/D-15d) |
| Custo medido [F] | 43 chamadas a `HpsiVqExecutor::new` (29 em testes, 6 em exemplos, 3 no fuzz, 5 em `src/`), 13 de `matvec_rows`, 36 de `lookup_rows` |
| Veredito | **sustentada como obrigatória**; é condição necessária, não suficiente |

### 3.4 Campos privados e construtores controlados após validação

| Aspecto | Resultado |
|---|---|
| Evidência a favor [F] | struct literal com campo privado é `E0451`; não há `Default`; a cunhagem pode ser `pub(crate) fn new` chamada só em `resolve_vq_layout` (após P-1…P-11) |
| Limite [F] | F-4: `unsafe_code = "forbid"` **não está em vigor** (nenhum membro herda `[lints] workspace = true`), e `transmute` é sempre possível — a garantia é "nenhuma construção **segura** fora do crate" |
| Limite [F] | os testes de compilação dependem de `cargo test --workspace --doc`, que o CI **não** executa hoje (`ci.yml:65`, `--all-targets`); hoje há **0** doctests |
| Veredito | **sustentada com qualificação** e com pré-requisito de CI |

### 3.5 Tratamento de `layout()` e `embedding_executor()`

| Aspecto | Resultado |
|---|---|
| Evidência a favor [F] | `layout()` tem **2** consumidores, ambos internos (`integration.rs:1184`, `:1287`); `embedding_executor()` tem **1** consumidor no repositório (`examples/integration_evidence.rs:641`, só `black_box`); 0 no CLI, 0 no Python, 0 no fuzz |
| Limite [H] | remover/restringir os dois é **cosmético** se qualquer caminho público valor→capacidade continuar existindo: um `from_raw_parts` (D-15d pragmático) ou um `HpsiVqLayout` público com construtor (D-15c c3). Os 16 campos `pub` do binding e `binding()` permanecem, e são inofensivos **somente** nesse cenário |
| Veredito | **sustentada apenas em conjunto com D-15c/D-15d**; isolada, não fecha F-1b/F-1c |

### 3.6 `VqMatrixView::new` / `ModelReader::read_block` como fronteira de kernel

| Aspecto | Resultado |
|---|---|
| Evidência a favor [F] | `VqMatrixView::new` (`vq.rs:1125`), `matvec` (`vq.rs:1170`), `ModelReader::read_block`/`read_block_into` (`reader.rs:205`/`:187`) são públicos; `README.md:622` os apresenta como primitiva da Feature 002 |
| Limite | enquanto existirem, a afirmação "não existe caminho público até `matvec`" é **falsa**; o máximo sustentável é "não existe caminho **mediado por layout**" |
| Veredito | **sustentada como fronteira declarada** (F-1d); a alternativa de fechar é D-18, com quebra da API pública do kernel |

### 3.7 Síntese do confronto

| Recomendação | Estado |
|---|---|
| D-15a remover `layout()` | sustentada como necessária; insuficiente isolada |
| D-15b `LookupExecutor` | sustentada; custo de 1 exemplo |
| D-15c renomear para `ProjectionLayout` | sustentada **se** D-15d estrito |
| D-15d estrito | sustentada; exige migração de 8–10 arquivos e CI de doctests |
| D-15e declarar residual | **obrigatória** para que o contrato seja verdadeiro |
| D-15f não vincular conteúdo | sustentada para esta fase; deixa o teste #5 parcial |

---

## 4. Inconsistências e lacunas encontradas no D-15

Registradas, **não corrigidas** (o D-15 está commitado e congelado; correção exigiria
decisão própria).

| # | Tipo | Descrição | Efeito sobre as seis decisões |
|---|---|---|---|
| **I-1** | inconsistência editorial | §1.1 intitula-se "Os **cinco** tipos" mas a tabela lista 7 tipos (`HpsiVqLayout`, `HpsiVqExecutor`, `ResolvedVqTensor`, `EmbeddingBinding`, `ExperimentalIntegration`, `VqMatrixView`, `VqMatrix`) e 2 linhas de funções | nenhum; o mapa em si está correto |
| **I-2** | imprecisão | §9.2 diz que "duas [decisões] têm custo de contrato (D-15d, D-15e)", mas §6.1 mostra que D-15a/b/c também removem ou mudam API pública | pode subestimar o custo de contrato de a/b/c; este docket o registra por decisão (§2) |
| **I-3** | tensão de redação | §3.3 afirma que a fabricação externa é "**impedida** (campos privados)"; §6.4 (F-4) qualifica para "não há construção **segura** fora do crate" | a garantia de D-15c/D-15d deve ser lida com a qualificação de F-4 |
| **I-4** | imprecisão de cabeçalho | o cabeçalho do D-15 registra "HEAD de entrada e de saída: `b083297`", mas o commit da própria fase é `b42ebfc`; §10 explica que o SHA não é auto-referenciável | nenhum sobre as decisões; o encadeamento de gates deve usar `b42ebfc` (como este docket faz) |
| **G-1** | lacuna | D-15b lista a opção "remover", mas §3.4 só descreve "devolver `LookupExecutor`" | a consequência de "remover" em §2.2 deste docket é **[H]**, derivada dos consumidores medidos |
| **G-2** | lacuna | D-15c lista "manter como tipo de kernel", mas §3.1 só descreve "desaparece (ou vira `ProjectionLayout`)" | o conflito c3 × D-15d estrito não está no D-15; este docket o explicita (§2.3) |
| **G-3** | lacuna | o D-15 não estabelece ordem/grafo de dependência entre as seis decisões | suprido por §5.2 deste docket |
| **G-4** | lacuna | o D-15 não declara se as opções "manter" são compatíveis com o objetivo; a incompatibilidade está implícita em §2.4 | explicitado como "não fecha F-1x" em §2.1–§2.3 |

**Itens adjacentes, fora das seis decisões** (não votam aqui):

| Item | Origem | Por que fora |
|---|---|---|
| reativar `[lints] workspace = true` (F-4) | D-15 §6.4 | configuração de build, não capacidade |
| corrigir F-3 (`docs/orientation-policy.md:68-72`) | D-15 §6.4 | documentação obsoleta; decisão própria |
| bump semântico / publicação | D-15 §6.2 | depende de confirmar publicação; não é capacidade |

---

## 5. Consolidação

### 5.1 Decisões que podem ser tomadas independentemente

| Decisão | Opção independente | Por quê |
|---|---|---|
| **D-15e** | `e1 declarar residual` | é redação de contrato; não altera código nem depende de tipo novo. (Se `e2`, abre D-18 — também independente, mas com escopo próprio) |
| **D-15f** | `f1 não nesta decisão` | manter o vínculo de conteúdo no consumidor não depende de nenhum tipo novo; `f2` **não** é independente (§5.2) |

**Nenhuma de D-15a–D-15d é independente** no sentido forte: cada uma muda a
superfície pública e só é implementável em combinação coerente com as outras.

### 5.2 Dependências entre as decisões

| Decisão | Requer | Requisito é de coerência ou de ordem? |
|---|---|---|
| D-15a | D-15b, D-15c, implementação de D-12 (`LookupLayout`) | **coerência** (o substituto precisa existir) |
| D-15b | D-15c, D-15d (o executor de lookup e a política de cunhagem) | **coerência** |
| D-15c | D-15d (estrito ⇔ c1/c2; pragmático ⇔ c3) | **coerência forte** (duas das quatro combinações são inviáveis) |
| D-15d | D-15c (ver acima); D-15e (redação do residual) | **coerência** |
| D-15e | D-15d para a redação; independente para a escolha | **coerência de redação** |
| D-15f | D-15c se `f2`; B3.5H §3.3 se `f2`; independente se `f1` | **coerência** |

**Combinações coerentes (matriz)**

| D-15c ↓ / D-15d → | estrito | `from_raw_parts` |
|---|---|---|
| renomear `ProjectionLayout` (c1) | **coerente e satisfaz o objetivo** | coerente; garantia "não acidental" |
| remover (c2) | **coerente e satisfaz o objetivo** | coerente; garantia "não acidental" |
| manter tipo de kernel (c3) | **incoerente** (não há como usar o tipo) | coerente; F-1c permanece |

### 5.3 Riscos que permanecem mesmo com todas as recomendações aprovadas

| # | Risco residual | Origem | Severidade |
|---|---|---|---|
| RR-1 | caminho cru até `matvec` (`VqMatrixView::new` + `read_block`) continua público | F-1d / D-15e e1 | **alta** (declarado, não fechado) |
| RR-2 | capacidade não vincula conteúdo: layout cunhado em A serve em B se ids/dimensões coincidirem | D-15f f1 | média |
| RR-3 | `unsafe`/`transmute` sempre pode contornar campos privados; a lint não está em vigor | F-4 | média |
| RR-4 | consumidores externos não inventariáveis offline; publicação em crates.io não verificada | D-15 §1.7, §6.2 | média |
| RR-5 | lookup fica inoperante no artefato pinado até A1/A4 (L-1 recusa `Unknown`) | B3.5I R-LKP-6, §6.4 | alta para o produto, não para a API |
| RR-6 | ausência de etapa de doctests no CI torna os testes de compilação inexequíveis | D-15 §5.1 | **alta** para a matriz de testes |
| RR-7 | migração dos testes de container sintético pode enfraquecer asserções se mal executada | R-1, R-4 | média |
| RR-8 | documentação obsoleta (F-3) continua contradizendo o código | D-15 §6.4 | baixa |

### 5.4 O que fica bloqueado até aprovação

| Bloqueado | Por quê |
|---|---|
| implementação de D-12 (`LookupLayout`, `resolve_vq_lookup_layout`, REQ-LKP-01…11) | D-15/G não autorizam; D-12 só tem contrato aprovado |
| qualquer alteração em `HpsiVqLayout`, `EmbeddingBinding` ou `HpsiVqExecutor` | é objeto de D-15a–D-15d |
| `VerifiedDocument`, bridge, B3.6, `matvec` de produção, runtime | fora do escopo de D-15/D-15G (D-15 §8) |
| testes #1–#10 da matriz | não há tipos para exercitar; e #1/#2/#4/#9 exigem CI de doctests |
| mudança de workflow (adicionar `cargo test --workspace --doc`) | exige aprovação e fase própria |
| bump semântico / release / publicação | D-15 §6.2; publicação não confirmada |
| D-18 (fronteira de kernel) e D-19 (vínculo de conteúdo) | dependem de D-15e e D-15f |
| correção de F-3 e reativação da lint de `unsafe` (F-4) | itens adjacentes, fora das seis |

### 5.5 Declaração expressa

**Nenhuma decisão foi aprovada nesta missão.** As seis decisões (D-15a, D-15b,
D-15c, D-15d, D-15e, D-15f) permanecem `PENDING_OWNER_DECISION`. As recomendações
registradas são **técnicas** e não substituem aprovação; o D-15 já as apresentava
como recomendação (§7.2: "nenhuma é aprovada aqui") e esta fase apenas as
consolidou, confrontou e explicitou dependências, consequências e riscos.

### 5.6 Ordem de votação sugerida (técnica, não aprovação)

| Ordem | Decisão | Motivo |
|---|---|---|
| 1 | **D-15c** | define o vocabulário de tipos das demais |
| 2 | **D-15d** | a coerência de c3 depende dela; define o nível de garantia |
| 3 | **D-15a** e **D-15b** | mesma migração interna; podem ser votadas juntas |
| 4 | **D-15e** | redação do residual, com D-15d já conhecido |
| 5 | **D-15f** | independente; pode ser antecipada se a resposta for `f1` |

---

## 6. Gate final

### 6.1 Critérios de `READY_FOR_OWNER_DECISION`

| # | Critério | Estado | Evidência |
|---|---|---|---|
| 1 | Gate inicial verificado (ramo, HEAD, índice, árvore, untracked) | **cumprido** | §0.1 |
| 2 | Integridade do D-15 e das evidências citadas | **cumprido** | §0.1 (itens 6–9) |
| 3 | §7.2 e seções referenciadas lidas integralmente | **cumprido** | §0.2 |
| 4 | As seis decisões recuperadas com texto e pergunta originais | **cumprido** | §2 (campo "Texto original") |
| 5 | Todas as alternativas efetivamente propostas, sem invenção | **cumprido** | §2 (opções de §7.2; inferências marcadas [H]) |
| 6 | Recomendação técnica registrada como recomendação, não aprovação | **cumprido** | §1, §2, §5.5 |
| 7 | Consequências, impacto (API/compat/segurança), testes e dependências por decisão | **cumprido** | §2.1–§2.6 |
| 8 | Recomendações técnicas confrontadas com evidência | **cumprido** | §3 |
| 9 | Inconsistências e lacunas do D-15 reportadas | **cumprido** | §4 (I-1…I-4, G-1…G-4) |
| 10 | Tabela consolidada com campo `PENDING_OWNER_DECISION` | **cumprido** | §1 |
| 11 | Independência, dependências, riscos residuais, bloqueios e declaração de não aprovação | **cumprido** | §5 |
| 12 | Nenhuma alteração de código, teste, contrato, workflow ou dependência | **cumprido** | §0.3, §7 |

### 6.2 Veredito

**`READY_FOR_OWNER_DECISION`.**

O docket está completo: as seis decisões, suas alternativas reais, consequências,
impactos, testes, dependências e riscos estão registrados; as recomendações
técnicas foram confrontadas com evidência; e as inconsistências do D-15 foram
reportadas sem corrigi-las.

**Condições que acompanham o veredito:**

1. **D-15c e D-15d devem ser votadas de forma coerente.** Três das quatro
   combinações são implementáveis; `c3 + estrito` não é (§2.3, §5.2). Votar as
   duas isoladamente pode produzir um conjunto inviável.
2. **A aprovação de D-15a–D-15d não basta para a propriedade absoluta.** F-1d
   (RR-1) permanece público; o contrato só pode afirmar a forma "mediado por
   layout" (§3.6, §5.3).
3. **A matriz de testes depende de mudança de CI.** Sem
   `cargo test --workspace --doc`, os testes de compilação de #1/#2/#4/#9 não são
   executados (RR-6).
4. **Duas consequências são inferidas, não medidas:** a de D-15b "remover" (G-1)
   e o conflito c3 × estrito (G-2) — ambas marcadas [H] em §2.
5. **O custo de contrato de D-15a/b/c é real**, apesar da redação de §9.2 do D-15
   (I-2); o proprietário deve considerá-lo ao votar.

### 6.3 O que continua proibido

Ver §5.4. O D-15 e o B3.5I permanecem em vigor; este docket não os altera.

---

## 7. Encerramento

| Item | Valor |
|---|---|
| Arquivo criado | `docs/audits/2026-11-24-hpsi-d15g-owner-decision-docket.md` |
| Commit | exclusivamente documental, 1 arquivo (**SHA em `git log -1`; não auto-referenciável aqui**) |
| SHA-256 do arquivo | registrado no relatório da fase, após o commit |
| Código alterado | nenhum |
| Testes executados nesta fase | nenhum (fase documental; a linha de base de 94+24 é a do D-15, verificada em §0.1) |
| Untracked | **73 no início** (72 preservados + `.tmp-phase4/phaseD15/`); **74 durante a fase** (este docket, ainda não rastreado); **73 após o commit**. Nenhum item existente foi tocado |
| Decisões aprovadas | **nenhuma** — 6 × `PENDING_OWNER_DECISION` |
| Veredito | **`READY_FOR_OWNER_DECISION`** |

Revisado antes do commit: `git status`, `git diff`, `git diff --cached --name-only`,
`git diff --cached --stat`, `git diff --cached --check`. Apenas o caminho explícito
deste docket foi adicionado; nunca `git add -A`. Sem `push`, `merge`, `rebase`,
`tag`, `release`, publicação ou deploy. Nenhum dos 72 itens não rastreados
originais foi modificado.

**Parado para decisão expressa do proprietário.** Nenhuma das seis decisões está
aprovada; o próximo passo é a votação de D-15a…D-15f (§1, §2).
