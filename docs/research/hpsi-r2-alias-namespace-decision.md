# HPSI R-2 — Aliases e nomes canônicos: análise de contrato

**Data:** 2026-12-01 (America/Sao_Paulo)

**Repositório:** `C:\Users\lucas\HPSI`

**Baseline:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`

**Status:** `ANALYSIS_ONLY_OWNER_DECISION_REQUIRED`

**Recomendação inicial:** alternativa **A**, com escopo *cross-entry*, condicionada às decisões D1–D7 da §10.

**Decisão:** não tomada. Nenhum código, teste, workflow ou contrato foi alterado.

## 1. Questão

R-2 é a ambiguidade entre o `name` canônico de uma entrada e um `alias` de outra
entrada do mesmo manifesto. O caso mínimo:

```json
{ "name": "dense.weight" }
{ "name": "other.weight", "aliases": ["dense.weight"] }
```

A pergunta de contrato é: o mesmo namespace de nomes vale para as duas entradas,
ou aliases são metadados consultivos que podem colidir com nomes canônicos?

Este documento compara três alternativas:

- **A — namespace único:** todo `name` e todo `alias` pertencem a um único namespace;
  nenhum alias pode coincidir com `name` ou alias de outra entrada.
- **B — aliases consultivos:** aliases podem coincidir com nomes canônicos; a
  resolução normativa usa apenas o `name` canônico.
- **C — precedência canônica:** a colisão é aceita, mas o `name` canônico tem
  precedência normativa sobre qualquer alias.

R-2 não é uma decisão sobre bytes, payloads ou VQ. É uma decisão sobre identidade
nominal e sobre qual nome um consumidor pode tratar como autoritativo.

---

## 2. Evidência observada

### 2.1 Observação executada

O harness de D-15N-R, em `C:\Users\lucas\AppData\Local\Temp\hpsi-d15n\d15nr-harness.log`
(3.518 bytes, SHA-256 `92E25EF8A8A8F39066CDC1C8D50F1A53303C97AC2CC3293DF5562FBF31EBA190`,
exit marker 0), produziu:

```text
ALIAS_CANONICAL=ACCEPTED
ALIAS_DUPLICATE=ERR b.weight: alias "shared" is declared twice, by "b.weight" and "a.weight"; one name belongs to one parameter
```

O caso `ALIAS_CANONICAL` declara `dense.weight` primeiro e `other.weight` com
`aliases: ["dense.weight"]` depois. Ele demonstra a aceitação na ordem
canônico-primeiro. A ordem inversa **não foi executada** por esse harness; ela é
inspecionada em §2.2 e classificada como inferência de código, não como evidência
executada.

O caso `ALIAS_DUPLICATE` é alias-alias (`shared` em duas entradas) e já é rejeitado.
R-2 é especificamente alias-versus-`name` canônico, que o mesmo parser não rejeita.

### 2.2 Comportamento atual por implementação

Inspeção no baseline `7fefc84`:

| Formato / implementação | alias→`name` de outra entrada | `name`→alias de outra entrada | alias→alias | alias igual ao próprio `name` |
|---|---|---|---|---|
| v1 Rust (`ArchitectureFacts::from_json`) | aceita | aceita (por inspeção) | rejeita | aceita e preserva |
| v1 Python (`ArchitectureOracle`) | aceita | aceita (por inspeção) | rejeita | aceita e preserva |
| v2 Rust (`validate_identity`) | rejeita | rejeita | rejeita | descarta antes de validar |
| v2 Python | rejeita | rejeita | rejeita | descarta antes de validar |
| v3 Rust (`schema::parse_entry`) | rejeita | rejeita | rejeita | rejeita (`duplicate_alias`) |
| v3 Python (`tools/manifest_v3.py`) | rejeita | rejeita | rejeita | rejeita (`duplicate_alias`) |

Evidência de código:

- v1 Rust: `crates/hpsi-ops/src/orientation.rs:1169–1187`. O parser compara `name`
  apenas com `name` anteriores e `alias` apenas com `alias` anteriores; não há
  interseção entre os dois conjuntos. A aceitação nas duas ordens é consequência
  direta dessa ausência de checagem.
- v1 Python: `tools/audit_hpsi_container.py:689–707`. Mesma estrutura: o laço de
  alias consulta somente `other["aliases"]`; o `name` canônico não entra na
  comparação.
- v2 Rust: `crates/hpsi-ops/src/orientation/manifest_v2.rs:505–540`. Dois passes:
  primeiro coleta names/aliases, depois recusa qualquer alias que caia no conjunto
  de names; a ordem de declaração não altera o resultado.
- v2 Python: `tools/audit_hpsi_container.py:1121–1128`. Compara contra `names` e
  `alias_owner` depois de construir todas as entradas.
- v3 Rust: `crates/hpsi-ops/src/orientation/manifest_v3/schema.rs:782–848`.
  `alias_owner` é consultado para aliases e para names; a colisão falha nas duas
  ordens. Alias igual ao próprio name falha em 823–830.
- v3 Python: `tools/manifest_v3.py:786–803`. Mesma regra, incluindo
  `if name in alias_owner` depois de processar os aliases.

### 2.3 Contrato documental

Os documentos já normativos não tratam R-2 como questão em aberto para v2/v3:

1. **Contrato v3, §5.1, linha 207:**
   `aliases` são “distintas entre si e do `name`; nenhuma colide com `name`/alias de
   outra entrada”. Isso é A estrito, incluindo self-alias.
2. **`docs/orientation-policy.md:294–296`:** um manifesto “that names an alias
   belonging to another identity — is refused by both auditors, in the same words”.
   A política afirma recusa, não precedência nem consultividade.
3. **B3.4 Q4, `docs/audits/2026-11-23-hpsi-b34-g2-contract-decisions.md:611–645`:**
   aliases são carregados como dados da entrada, **não** viram expectativas separadas
   e **não** viram chave de busca; `ArchitectureFacts::expectation(name)` continua
   sendo busca por nome exato. O próprio documento registra que v3 valida “sem
   colisão” e que nenhum fixture v3 exercita o caminho positivo.
4. **v3 é um dialeto fechado na versão 3:** `manifest_v3/schema.rs:32` define
   `VERSION: i64 = 3`, e 1621–1624 recusa outra versão. Mudar a semântica de
   aliases em v3 não é um ajuste local: exige revisão de contrato e, na prática,
   nova versão de dialeto ou emenda explícita.

### 2.4 Leitura da evidência

R-2 não é uma lacuna de contrato para v2/v3. É uma **divergência de implementação
v1** em relação a um contrato que v2/v3 já aplicam e que a política já enuncia. O
v1 aceita uma colisão que os outros dois dialetos recusam, e o faz nas duas ordens
por omissão de checagem cruzada.

Também não é uma ambiguidade de resolução de payload hoje: o resolvedor VQ usa nome
canônico exato e não consulta aliases; `expectation(name)` também é exato. O risco
é de **identidade nominal e metadados**: o mesmo nome aparece como canônico de uma
entrada e como alias de outra, e qualquer consumidor que trate `architecture_aliases`
como nomes do mesmo parâmetro pode atribuir o nome ao parâmetro errado.

---

## 3. Semântica de referência

| Nome | Papel atual |
|---|---|
| `name` | identidade canônica da entrada; chave de `expectation(name)`; nome do tensor no payload |
| `alias` | nome adicional exposto pela entrada; metadado de identidade; em v3, também cobre slot de profile |
| `role_evidence[].alias` | nome pelo qual um módulo evidencia um papel; precisa pertencer aos aliases da entrada |
| `architecture_aliases` | lista reportada ao lado de `architecture_roles`; não é chave de resolução VQ |

Em v3, a cobertura de slot usa `entry.name == slot.name || entry.aliases.contains(slot.name)`
(`manifest_v3/mod.rs:486–515`; equivalente Python em `manifest_v3.py:3009,3023`).
Portanto alias não é meramente decorativo em v3: ele participa da cobertura de
profile. Em v1, alias não participa de `expectation(name)`.

### 3.1 Cenário de referência para as duas ordens

Sejam:

```text
C = { name: "dense.weight" }
X = { name: "other.weight", aliases: ["dense.weight"] }
```

| Ordem | Sequência |
|---|---|
| O1 | C declarado primeiro; X depois |
| O2 | X declarado primeiro; C depois |

As tabelas de A/B/C usam O1 e O2 explicitamente.

---

## 4. Alternativa A — namespace único

**Definição:** `name` e `alias` compartilham um único namespace por manifesto. Um
alias não pode coincidir com o `name` de outra entrada, nem com um alias de outra
entrada, em nenhuma ordem. A política de self-alias é a decisão D3; o núcleo
cross-entry de A não depende dela.

### 4.1 Critérios

| Critério | Avaliação |
|---|---|
| Compatibilidade com Manifest v3 | **Total.** v3 já implementa A em Rust e Python, incluindo as duas ordens. Nenhuma mudança v3 é necessária para o núcleo cross-entry. |
| Documentos existentes | **Alinhada.** p04l:207 e policy:294–296 já dizem que a colisão cross-entry é recusada. A cross-entry não exige reescrever contrato; exige cumprir o que já está escrito. |
| Fixtures existentes | **Nenhuma remoção para o núcleo cross-entry.** Não há fixture positivo de colisão cross-entry. Os positivos v1 usam self-alias (ver §4.3), não alias de outra entrada. |
| Consumidores | **Fail-closed no parse v1.** CLI `--architecture` (`apps/hpsi-cli/src/main.rs:304`) passa a recusar um manifesto v1 hoje aceito; payload não é lido. v2/v3 não mudam. `expectation(name)` exato não muda. |
| Ordem O1 | X é recusado ao declarar alias `dense.weight`, que já pertence a C. |
| Ordem O2 | C é recusado ao declarar `name` que já pertence ao alias de X. |
| Ambiguidade | **Eliminada no parse.** Não há primeiro-vencedor, sombra ou alias órfão. |
| Migração | **Sem migração de dados ou schema.** Manifestos v1 externos que usam a colisão precisam ser corrigidos; nenhum fixture do repositório depende dela. |
| Custo de teste | Médio: casos novos nas duas ordens, no fixture compartilhado de paridade e na suíte v3; nenhuma mudança de código v2/v3. |

### 4.2 As duas ordens

| Ordem | Resultado sob A | Ponto de erro |
|---|---|---|
| O1 (C→X) | recusa X | alias `dense.weight` já é `name` de C |
| O2 (X→C) | recusa C | `name` `dense.weight` já é alias de X |

A mensagem deve nomear as duas entradas e o nome disputado, para que a ordem não
altere a compreensão do erro. O código de erro v3 já é `v3.schema.duplicate_alias`;
v1 usa erro textual e não tem código estruturado. A decisão D4 fixa a forma.

### 4.3 Self-alias: a incompatibilidade não resolvida

Self-alias é `alias == own name`. O comportamento diverge entre dialetos:

| Dialeto | Comportamento | Evidência |
|---|---|---|
| v1 Rust/Python | aceita e preserva | `orientation.rs:998–1020`; `audit_hpsi_container.py:685–705` |
| v2 Rust/Python | descarta antes de validar | `manifest_v2.rs:470`; `audit_hpsi_container.py:1087` |
| v3 Rust/Python | rejeita | `schema.rs:823–830`; `manifest_v3.py:786–789`; fixture N31 |

Os positivos v1 `tied_both_roles_with_pairing` e
`untied_equal_values_stay_two_entries`, em `tests/fixtures/identity_alias_cases.json`,
dependem de self-alias aceito; o teste `identity_alias_parity.rs` verifica os dois
lados. O único caso `duplicate_alias` da suíte v3, N31, é exatamente self-alias
(`tests/fixtures/manifest_v3/suite/cases.json:302–321`).

Consequência: A no sentido literal de p04l:207 (alias distinto do próprio `name`)
não é compatível com dois fixtures v1 aceitos. A no sentido cross-entry é compatível
com todos os fixtures atuais. O proprietário precisa decidir se R-2 inclui
self-alias (D3) ou se self-alias permanece uma divergência separada (R-2a).

### 4.4 Testes positivos e negativos

Positivos:

- entrada com `name` e aliases distintos, todos em namespace livre;
- duas entradas com nomes e aliases disjuntos;
- alias que cobre slot v3, provando que a cobertura por alias continua funcionando;
- self-alias, **se** D3 permitir, com expectativa explícita por dialeto;
- paridade Rust/Python nos mesmos casos.

Negativos:

- O1: C primeiro, X com alias `dense.weight` → recusa;
- O2: X primeiro, C com `name` `dense.weight` → recusa;
- alias-alias (`shared`) → recusa (já coberto);
- `name`-`name` duplicado → recusa (já coberto);
- self-alias → recusa, se D3 escolher v3; aceitação explícita, se D3 escolher v1;
- paridade: as duas implementações devem recusar/aceitar com o mesmo resultado.

### 4.5 Veredito da alternativa

**Núcleo cross-entry: compatível e recomendado.** É o único caminho cujo núcleo cross-entry não
contradiz p04l:207, a política e as implementações v2/v3. **Self-alias: incompatível
sem decisão.** Não se pode declarar A “pronto” enquanto D3 não fixar se o escopo
inclui self-alias e o que acontece com os dois fixtures v1.

---

## 5. Alternativa B — aliases consultivos

**Definição:** aliases são metadados; colisões com nomes canônicos são permitidas;
a resolução normativa usa somente `name`. Um alias não é chave de identidade, não
cobre slot e não participa de `expectation`.

### 5.1 Critérios

| Critério | Avaliação |
|---|---|
| Compatibilidade com Manifest v3 | **Incompatível como está.** p04l:207 proíbe a colisão; `schema.rs` a recusa; e `manifest_v3/mod.rs:486–515` usa alias para cobertura de slot. Para B valer, seria preciso reescrever o contrato, remover a recusa e alterar a cobertura. |
| Documentos existentes | **Contradiz** p04l:207 e policy:294–296. Exigiria emenda explícita, não interpretação. |
| Fixtures existentes | N31 (self-alias) continuaria negativo se self for mantido; casos cross-entry não existem. Seria preciso criar positivos de colisão e provar que alias não resolve. |
| Consumidores | **Alto impacto.** Em v3, remover alias da cobertura pode fazer parâmetros atados deixarem de cobrir slots; relatórios perdem a associação que `role_evidence` justifica. Em v1, a mudança é mais cosmética, mas o alias deixa de ser nome exposto. |
| Ordem O1 | aceita; `dense.weight` continua resolvendo C; X declara um alias que não é identidade. |
| Ordem O2 | aceita; o mesmo estado, com X antes de C. Nenhuma das ordens falha. |
| Ambiguidade | **Alta.** O nome `dense.weight` tem dois donos declarados; qualquer mapa alias→entrada depende de primeiro-vencedor. Se v3 continuar casando slot por alias, `.position` escolhe a primeira entrada e a ordem passa a importar. |
| Migração | **Contrato + código + testes.** Sem migração de dados, mas com mudança semântica em v3; exige nova versão/emenda e atualização dos dois auditores. |
| Custo de teste | Alto: provar que alias nunca é normativo, que slot não é coberto por alias e que nenhum consumidor cria mapa ambíguo; testes negativos teriam de aceitar a colisão. |

### 5.2 As duas ordens

| Ordem | Resultado sob B | Risco |
|---|---|---|
| O1 (C→X) | aceita | alias de X duplica o nome de C; mapa alias→entrada pode ficar com C ou X |
| O2 (X→C) | aceita | mesmo estado; se o mapa for construído na ordem, o vencedor muda |

B não elimina a ambiguidade; ela apenas decide não usá-la. O problema é que v3
**usa** alias na cobertura de slot, então “não usar” não é o status quo.

### 5.3 Testes positivos e negativos

Positivos:

- colisão cross-entry aceita nas duas ordens;
- `expectation("dense.weight")` continua retornando C;
- alias não aparece como chave de resolução;
- relatórios continuam listando aliases como metadado, sem promovê-los a identidade.

Negativos:

- alias não pode cobrir slot v3 (teste teria de mudar a semântica atual);
- alias não pode ser usado para resolver payload;
- nenhum consumidor pode construir mapa com dois donos e escolher por ordem;
- se alias-alias continuar proibido, manter esse negativo; se B também o relaxar,
  documentar e testar a nova regra.

### 5.4 Veredito da alternativa

**Incompatível com o contrato v3 vigente e com a política.** É a alternativa de maior
impacto e a que mais depende de redefinir o que “alias” significa. Não é uma opção
de baixo custo para fechar R-2; é uma reabertura de contrato.

---

## 6. Alternativa C — precedência canônica

**Definição:** a colisão é aceita, mas o `name` canônico vence qualquer alias. Se X
declara `dense.weight`, a resolução de `dense.weight` continua sendo C; o alias de X
é sombreado e não pode ser usado para identificar outro parâmetro.

### 6.1 Critérios

| Critério | Avaliação |
|---|---|
| Compatibilidade com Manifest v3 | **Incompatível como está.** p04l:207 proíbe a colisão e `schema.rs` a recusa com `duplicate_alias`; não existe regra de precedência. Para C valer, seria preciso remover a recusa, definir sombreamento e revisar a cobertura de slot. |
| Documentos existentes | **Contradiz** p04l:207 e policy:294–296. Exigiria emenda e uma seção nova sobre precedência; não é interpretação de texto existente. |
| Fixtures existentes | N31 continua negativo para self-alias, se mantido. Seria preciso criar positivos cross-entry nas duas ordens e provar que o canônico vence, além de decidir o que acontece com o alias sombreado. |
| Consumidores | **Alto impacto semântico.** O lookup canônico fica estável, mas qualquer consumidor que resolva por alias precisa implementar a mesma precedência; relatórios podem esconder que X reivindicou um nome alheio. v3 profile precisaria de canonical-first. |
| Ordem O1 | aceita; C vence; alias de X é ignorado. |
| Ordem O2 | aceita; C vence; alias de X é ignorado. O resultado é o mesmo, mas só se todos os consumidores aplicarem a regra. |
| Ambiguidade | **Resolvida por convenção, não por validade.** O documento continua afirmando duas identidades para o mesmo nome; a precedência escolhe uma silenciosamente. |
| Migração | **Contrato + código + testes + consumidores.** Sem migração de dados, mas com mudança semântica em v3 e necessidade de nova versão/emenda. |
| Custo de teste | Alto: positivos de precedência nas duas ordens, negativos de sombreamento, paridade Rust/Python e testes de cobertura de slot canônico-primeiro. |

### 6.2 As duas ordens

| Ordem | Resultado sob C | Ponto a definir |
|---|---|---|
| O1 (C→X) | aceita; C vence; alias de X sombreado | o alias de X é descartado, reportado ou mantido como metadado inerte? |
| O2 (X→C) | aceita; C vence; alias de X sombreado | a precedência não pode depender de X ter sido visto antes |

C é determinística apenas se a precedência for global e implementada em todos os
pontos de resolução. Se um consumidor montar um mapa alias→entrada em ordem de
declaração e outro consultar o canônico primeiro, os dois divergem. Esse é o risco
central: a regra precisa ser onipresente, não local ao parser.

### 6.3 Testes positivos e negativos

Positivos:

- O1 e O2 aceitos, com C sempre vencendo;
- `expectation("dense.weight")` retorna C;
- slot v3 coberto por C, não por X;
- alias sombreado ainda reportado como metadado, se essa for a decisão.

Negativos:

- alias nunca pode deslocar o canônico;
- nenhum lookup por alias pode retornar X para `dense.weight`;
- alias-alias continua recusado, salvo decisão explícita em contrário;
- self-alias continua conforme D3;
- paridade Rust/Python e testes de consumidor.

### 6.4 Veredito da alternativa

**Incompatível com o contrato v3 vigente.** Tecnicamente implementável, mas troca
uma recusa barata por uma precedência que precisa ser replicada em todos os
consumidores. Aumenta o custo de teste e esconde o erro de autoria em vez de
recusá-lo.

---

## 7. Matriz comparativa

| Critério | A (cross-entry) | B (consultivo) | C (precedência) |
|---|---|---|---|
| v3 atual | já conforme | exige reescrever contrato e cobertura | exige reescrever contrato e precedência |
| p04l:207 / policy | conforme no cross-entry; self pendente | contradiz | contradiz |
| Fixtures atuais | nenhuma remoção | positivos novos; N31 a decidir | positivos novos; N31 a decidir |
| Consumidores v1 | fail-closed no parse | alias deixa de ser nome exposto | canônico vence; alias sombreado |
| Consumidores v3 | sem mudança | perde cobertura por alias | precisa de canonical-first |
| O1 / O2 | recusa / recusa | aceita / aceita | aceita / aceita, C vence |
| Ambiguidade | eliminada | alta | convencional, não eliminada |
| Migração de dados | não | não | não |
| Migração de contrato | não | sim, com versão/emenda | sim, com versão/emenda |
| Risco de regressão | baixo, restrito a v1 inválido | alto | alto |
| Custo de teste | médio | alto | alto |

---

## 8. Impacto em D15J, VQ e F-1d

- **D15J-02 (proveniência duplicada):** não é reaberto. R-2 é colisão de nomes
  declarados, não duplicação de payload ou de proveniência. O detector de D15J-02
  continua operando sobre `source_tensors`; aliases não são proveniência.
- **Resolvedor VQ:** usa nome canônico exato e não consulta aliases (B3.4 Q4).
  Nenhuma das alternativas altera bytes, seleção de blocos ou binding de leitor.
- **F-1d:** não é tocado. A disponibilidade de `VqMatrixView` sem `resolve_vq_layout`
  permanece um risco residual separado.
- **D15O:** R-2 é registrado como pendência documental/contratual; não altera o
  veredito `D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED`.
- **B3.6:** não é iniciado e não é liberado por esta análise.

---

## 9. Recomendação inicial e condições

**Recomendação inicial: A, com escopo cross-entry.**

Razões:

1. É o único conjunto de regras já vigente em v2 e v3 e já enunciado no núcleo
   cross-entry de p04l:207 e na política. Não inventa semântica nova.
2. Elimina a ambiguidade no parse, antes de qualquer consumidor, em vez de empurrar
   a decisão para lookups e relatórios.
3. Não exige migração de dados nem remoção de fixtures existentes no núcleo
   cross-entry; não há fixture positivo de colisão a preservar.
4. O custo de implementação futura é localizado: os dois parsers v1 (Rust e Python)
   e casos de teste; v2/v3 já estão conformes.

**Não há incompatibilidade contratual não resolvida para o núcleo cross-entry de A.**
v2, v3, o núcleo cross-entry de p04l e a política concordam. Há, porém, uma incompatibilidade não resolvida
no perímetro: **self-alias**. A literal de p04l:207 também proíbe alias igual ao
próprio `name`; v1 o aceita e dois fixtures dependem disso, v2 o descarta e v3 o
rejeita. Por isso A não pode ser declarada pronta sem D3.

Condições para que A seja implementável em etapa posterior:

1. **D1:** o proprietário escolhe A como alvo (esta análise não decide).
2. **D2:** confirma que v1 legado está no escopo. Se v1 ficar congelado, R-2
   permanece aberto e A vale apenas para v2/v3, que já a cumprem.
3. **D3:** define self-alias: (i) manter aceitação v1 e tratar R-2 como
   cross-entry-only, registrando a divergência; (ii) descartar como v2; ou
   (iii) rejeitar como v3, com mudança explícita dos dois fixtures v1.
4. **D4:** define a forma de erro. v1 e v2 usam erro textual; v3 usa
   `duplicate_alias`. A mensagem deve nomear entradas e nome disputado.
5. **D5:** autoriza casos novos no fixture compartilhado de paridade e casos v3
   cross-entry nas duas ordens; hoje a suíte v3 só cobre self-alias (N31).
6. **D6:** inventário de manifestos v1 externos que possam usar a colisão. Nenhum
   fixture do repositório usa cross-entry; o universo externo é desconhecido.
7. **D7:** autorização explícita para implementar. Esta etapa não implementa.

### 9.1 Proposta de cláusula (não vinculante)

Se D1 e D3 confirmarem A, a cláusula poderia ser:

> `name` e `alias` compartilham um único namespace por manifesto. Para quaisquer
> duas entradas, o `alias` de uma não pode ser igual ao `name` ou a um `alias` da
> outra, em nenhuma ordem de declaração. A violação é recusada no parse, com
> diagnóstico que nomeia as duas entradas e o nome disputado; não há precedência,
> sombreamento ou primeiro-vencedor. A regra de self-alias é a definida em D3 e não
> é inferida desta cláusula. A regra existente de `name` canônico único permanece
> inalterada.

Esta proposta cobre apenas o núcleo cross-entry. Ela não fixa self-alias, não
escolhe a forma de erro v1 e não autoriza implementação.

**Não recomendo B nem C.** B contradiz o contrato v3 e a cobertura de slot; C
contradiz o contrato, esconde o erro e exige precedência replicada em todos os
consumidores. Ambas são reaberturas de contrato, não correções de conformidade.

---

## 10. Decisões pendentes do proprietário

| ID | Decisão | Opções | Estado |
|---|---|---|---|
| D1 | Alternativa de contrato | A / B / C | pendente |
| D2 | v1 legado no escopo? | sim / não (R-2 residual) | pendente |
| D3 | Self-alias | manter v1 / descartar v2 / rejeitar v3 | pendente |
| D4 | Forma de erro | texto v1 / código v3 / ambos | pendente |
| D5 | Cobertura de testes | fixture compartilhado + v3 nas duas ordens | pendente |
| D6 | Inventário externo | sim / não | pendente |
| D7 | Autorização de implementação | sim / não | pendente; B3.6 continua bloqueado |

---

## 11. Não implementação e hash

Esta análise não alterou código, testes, workflows, contratos ou fixtures. Também
não criou commit, não fez push/merge/rebase/tag/release/deploy e não iniciou B3.6.

O SHA-256 deste arquivo é calculado sobre os bytes exatos depois do congelamento e
informado na resposta de entrega; um arquivo não pode conter o próprio digest final.
