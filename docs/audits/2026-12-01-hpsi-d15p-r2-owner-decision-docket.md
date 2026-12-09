# HPSI D-15P — R-2 Owner Decision Docket

**Data:** 2026-12-01 (America/Sao_Paulo)

**Repositório:** `C:/Users/lucas/HPSI`

**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`

**Baseline:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`

**Natureza:** docket de decisão do proprietário; nenhuma implementação.

**Veredito:** `READY_FOR_OWNER_DECISION`

**R-2:** permanece aberto. Este documento não fecha R-2, não aprova alternativa e não libera B3.6.

---

## 0. Como ler este docket

As afirmações usam três classificações:

- `[FACT]` — evidência já documentada em D-15O, R-2, D-15N-R ou no contrato/política vigentes;
- `[PROPOSAL]` — recomendação técnica desta etapa, ainda não aprovada;
- `[OWNER_DECISION_REQUIRED]` — escolha que pertence ao proprietário e que não pode ser
  inferida de uma recomendação.

Uma recomendação não é uma aprovação. Uma opção tecnicamente viável não é uma opção
contratualmente vigente. O docket apresenta consequências e critérios de aceitação para
que cada decisão possa ser tomada sem reconstruir a investigação.

Escopo: R-2, ou colisão entre `name` canônico e `alias` no mesmo manifesto. Fora de escopo:
D15J-05, D15J-06, F-1d, D-18, B3.6, mudanças de código, testes, fixtures, workflows ou
contratos. Nenhum build, teste ou download foi executado nesta etapa.

---

## 1. Gate inicial e evidência disponível

### 1.1 Estado do repositório antes da criação

| Item | Observação |
|---|---|
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| Índice | vazio; `git diff --cached --name-status` sem saída |
| Modificações rastreadas | 0; `git diff --name-status` sem saída |
| Caminhos não rastreados | 76 entradas em `git status --porcelain=v1` |
| `.git/index.lock` | ausente |
| Divergência inesperada | nenhuma |

As 76 entradas são as 73 históricas de D-15N-R, mais `docs/.hpsi/`, mais o relatório D-15O,
mais `docs/research/` (uma entrada de diretório que contém o R-2). Nenhum caminho histórico
foi removido, movido ou alterado neste gate.

### 1.2 Documentos conferidos

| Documento | Bytes | SHA-256 |
|---|---:|---|
| `docs/audits/2026-12-01-hpsi-d15o-evidence-consolidation.md` | 17.461 | `DF8908CE6B5996E1DE63BB0A88C2D06E7E390DFCA8AEDA671B9E6C13A12FFEBF` |
| `docs/research/hpsi-r2-alias-namespace-decision.md` | 24.918 | `BBC5BE83DB6056BC69D94547E0A8433099F6147990DD67E83AC5E61670536BA3` |
| `docs/audits/2026-12-01-hpsi-d15nr-integrity.md` | 9.578 | `12AEAB7D67CBFB8DB476F5149EFF8466E56FA593A595E6704CD907EE711938AD` |

Os três documentos existem e foram lidos. O D-15O é uma consolidação documental posterior,
não o D-15N original. O D-15N-R é um registro complementar de integridade, não uma
reauditoria independente. O R-2 é uma análise, não uma decisão.

### 1.3 Fatos que delimitam a decisão

1. `[FACT]` O v1 Rust e o v1 Python aceitam um alias igual ao `name` canônico de outra
   entrada. A ordem canônico-primeiro foi executada (`ALIAS_CANONICAL=ACCEPTED`); a ordem
   inversa foi estabelecida por inspeção de código, não por execução.
2. `[FACT]` O v2 Rust/Python e o v3 Rust/Python já recusam essa colisão nas duas ordens.
   No v3, a recusa usa o código existente `v3.schema.duplicate_alias`.
3. `[FACT]` O contrato v3 exige que cada alias seja distinto do próprio `name` e não colida
   com `name` ou alias de outra entrada (`p04l:207`). A política de orientação diz que um
   manifesto que nomeia alias de outra identidade é recusado por ambos os auditores
   (`docs/orientation-policy.md:294–296`).
4. `[FACT]` Self-alias diverge: o v1 aceita e preserva; o v2 descarta; o v3 rejeita. Dois
   fixtures positivos v1 declaram explicitamente self-alias em `aliases`.
5. `[FACT]` O v3 é um dialeto fechado na versão 3 e tem catálogo fechado de códigos
   (`p04l §10`). Um código novo ou uma semântica nova exige emenda de contrato e nova
   versão/dialeto; não pode ser introduzido como detalhe local.
6. `[FACT]` Não há inventário de manifestos v1 externos. O universo do repositório não usa
   colisão cross-entry; o universo externo é desconhecido.
7. `[FACT]` Não há evidência de execução de CI nesta linha de evidência. O D-15O não
   executou testes novos.
8. `[FACT]` D15J-01 a D15J-04 permanecem tecnicamente fechados sob
   `D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED`; a certificação documental
   do D-15N continua não emitida. B3.6 permanece bloqueado.

### 1.4 Matriz-síntese das recomendações

Esta matriz é um resumo de trabalho. As seções seguintes definem as opções e os critérios.

| ID | Recomendação `[PROPOSAL]` | Justificativa curta | Consequência principal | Risco principal | Critério de aceitação |
|---|---|---|---|---|---|
| D1 | A, escopo cross-entry, condicionada a D3 | v2/v3 e o contrato já exigem; elimina ambiguidade no parse | v1 passa a recusar manifestos hoje aceitos | quebra de manifestos v1 externos | O1/O2 recusados nas duas linguagens; sem falso positivo; D3 resolvida |
| D2 | V1-IN com quebra explícita; V1-FREEZE se a compatibilidade for prioritária | separa validação, compatibilidade e consumidores | correção completa ou residual v1 declarado | mudança silenciosa ou promessa impossível | escopo, nota de quebra, inventário D6 e testes aprovados |
| D3 | V3-TARGET: v3 restritivo; v1 inalterado até D2 | preserva a decisão preliminar e não quebra fixtures sem decisão | self-alias continua divergente no v1 | inconsistência entre dialetos | matriz por dialeto e fixtures explicitamente decididos |
| D4 | E-REUSE: código v3 existente; texto estável em v1/v2 | não inventa código fora do catálogo fechado | v2 pode precisar normalizar mensagem | paridade textual imperfeita | código/texto determinístico, duas entradas nomeadas, testes |
| D5 | T-FULL: casos novos nas duas ordens, duas linguagens e ambos os dialetos aplicáveis | cobre a lacuna real e evita regressão | custo de teste médio | falso positivo ou teste que só cobre uma ordem | matriz completa e paridade Rust/Python |
| D6 | INV-LOCAL: inventário local, somente com autorização e sem rede | reduz o desconhecido externo sem expor dados | esforço de coleta e classificação | universo externo incompleto | escopo, hashes, classificação e nenhuma mutação |
| D7 | AUTH-LATER: nenhuma implementação nesta etapa | mantém a autorização específica do proprietário | implementação fica bloqueada até decisão | pressão para começar B3.6 | D1–D6 registradas e autorização explícita |

---

## 2. Estado atual de R-2

### 2.1 Matriz de comportamento por dialeto

| Comportamento | v1 Rust | v1 Python | v2 Rust | v2 Python | v3 Rust | v3 Python | Evidência |
|---|---|---|---|---|---|---|---|
| Alias de X = `name` de C, ordem O1 (C primeiro) | aceita | aceita | recusa | recusa | recusa | recusa | v1: `[E]` `ALIAS_CANONICAL=ACCEPTED`; v2/v3: `[C]` |
| Alias de X = `name` de C, ordem O2 (X primeiro) | aceita | aceita | recusa | recusa | recusa | recusa | `[C]` para todos; v1 O2 não foi executado |
| Alias = alias de outra entrada | recusa | recusa | recusa | recusa | recusa | recusa | `[E]` alias-alias no harness; `[C]` demais |
| Self-alias (`alias == own name`) | aceita e preserva | aceita e preserva | aceita e descarta | aceita e descarta | recusa | recusa | `[C]` mais fixtures |
| Alias válido, sem colisão | aceita | aceita | aceita | aceita | aceita | aceita | `[C]`; casos válidos existentes |
| Alias cobre slot v3 | não se aplica | não se aplica | não se aplica | não se aplica | sim | sim | `[C]` `manifest_v3/mod.rs:486–515` |
| `name` canônico duplicado | recusa | recusa | recusa | recusa | recusa | recusa | `[C]`; regra preexistente |

O ponto decisivo não é a existência de uma regra no v3; é que o v1 não a implementa no
plano cross-entry. O resolvedor exato de VQ não consulta aliases, então o risco atual é de
namespace e de relatórios, não de seleção silenciosa de payload. O D15J-02 continua
fechado no plano de proveniência.

### 2.2 Limites da evidência

- A única execução de R-2 foi a ordem canônico-primeiro no harness D-15N-R; a ordem inversa
  é inspeção de código.
- Não há fixture positivo v3 para alias que cobre slot. O único caso `duplicate_alias` da
  suíte v3 é N31, de self-alias.
- Não há inventário de manifestos externos. Nenhuma conclusão sobre o universo externo é
  possível sem D6.
- O D-15N original não existe; o D-15O é a consolidação posterior. Isso limita a
  certificação documental, não a decisão de contrato R-2.

---

## 3. D1 — Política de colisão

`[OWNER_DECISION_REQUIRED]` Escolher entre A, B e C. A recomendação abaixo é condicional;
não é aprovação e não fecha R-2.

### 3.1 Opções

| Opção | Semântica | Impacto v1 | Impacto v2/v3 | Contrato | Fixtures e consumidores | Risco |
|---|---|---|---|---|---|---|
| **A** | Um namespace: alias não pode coincidir com `name` nem com alias de outra entrada, nas duas ordens. Self-alias fica em D3. | Exige correção dos dois parsers v1; manifestos v1 hoje aceitos passam a falhar no parse. | v2/v3 já conformes no cross-entry; v3 não muda. | Nenhuma revisão v3 para o cross-entry; alinhamento com p04l:207 e policy:294–296. | Nenhum fixture cross-entry positivo a remover. CLI `--architecture` falha antes do payload. | Quebra de manifestos v1 externos; cobertura externa desconhecida. |
| **B** | Aliases são metadados consultivos; colisão é permitida; resolução normativa usa somente `name`. | Aliases deixam de ser nomes expostos; impacto menor que em v3. | Exige remover a recusa e retirar alias da cobertura de slot; contrato v3 reaberto. | Emenda + nova versão/dialeto; o catálogo fechado e a semântica de slot não sustentam B como está. | Exige positivos de colisão e testes de que alias não resolve; relatórios perdem associação por alias. | Ambiguidade permanece; cobertura de slot e precedência imprevisível. |
| **C** | Colisão aceita, mas o `name` canônico vence o alias; alias sombreado. | Exige regra de precedência no parse e nos consumidores v1. | Exige remover a recusa, definir sombreamento e revisar cobertura de slot. | Emenda + nova versão; não existe precedência no contrato atual. | Consumidores precisam aplicar a mesma precedência; alias deixa de identificar X. | Ambiguidade permanece; regra onipresente e cara de testar. |

### 3.2 Recomendação

`[PROPOSAL]` **A, com escopo cross-entry**, condicionada a D3 e, para o v1, a D2.

Razões:

1. É o único núcleo já vigente no v2 e no v3 e já enunciado no contrato e na política.
2. Recusa o manifesto no parse, antes de qualquer consumidor, em vez de empurrar a
   ambiguidade para mapas alias→entrada ou relatórios.
3. Não exige migração de dados nem remoção de fixtures no núcleo cross-entry.
4. O custo de implementação futura é localizado nos dois parsers v1 e na cobertura de testes.

**Limite da recomendação:** A não está pronta enquanto D3 não definir self-alias. Se D2
congelar o v1, A vale apenas para v2/v3 — que já a cumprem — e R-2 permanece aberto no v1.

### 3.3 Consequências e riscos

- `[FACT]` O v1 hoje aceita a colisão; sob A, o manifesto falha no parse. Isso é uma quebra
  de compatibilidade para manifestos v1 externos que usem a colisão.
- `[FACT]` O v2/v3 não mudam no cross-entry; a mudança fica no v1 e na cobertura de testes.
- `[FACT]` O resolvedor exato de VQ não consulta aliases; A não altera bytes nem seleção de
  payload. O risco é de aceitação de manifesto e de relatório, não de first-wins de VQ.
- `[PROPOSAL]` A mensagem deve nomear as duas entradas e o nome disputado, para que O1 e O2
  tenham a mesma compreensão.

### 3.4 Critérios de aceitação

1. O1 e O2 recusados em cada dialeto incluído por D2, com Rust e Python equivalentes; se o v1 ficar congelado, a aceitação v1 é explicitamente residual.
2. Manifesto válido com aliases disjuntos continua aceito; nenhum falso positivo.
3. Alias-alias continua recusado; `name`-`name` continua recusado.
4. Self-alias tem o resultado definido por D3, não por inferência da cláusula cross-entry.
5. Nenhum consumidor lê payload antes da recusa; o erro é determinístico.
6. A decisão registra se o v1 está no escopo (D2) e se a quebra é aceita.

---

## 4. D2 — Escopo legado do v1

`[OWNER_DECISION_REQUIRED]` Definir se o v1 entra na correção de validação ou se terá
compatibilidade preservada. Três dimensões devem ser decididas separadamente:

| Dimensão | Pergunta | Efeito de responder sim | Efeito de responder não |
|---|---|---|---|
| Correção de validação | O parser v1 deve recusar cross-entry? | R-2 corrigido no v1; manifestos colidentes falham. | v1 permanece aceitando; R-2 residual no v1. |
| Compatibilidade | Manifestos v1 existentes que colidem continuam válidos? | Exige modo de compatibilidade ou grandfathering, que não é A pleno. | Exige nota de quebra e migração; é A fail-closed. |
| Consumidores legados | CLI, auditor e relatórios podem mudar de resultado? | Consumidores passam a ver recusa; nenhum payload é lido. | Consumidores mantêm o resultado atual e a ambiguidade. |

### 4.1 Opções

| Opção | Definição | Vantagem | Custo/risco |
|---|---|---|---|
| **V1-IN** | v1 entra na validação com recusa fail-closed; quebra documentada. | Fecha R-2 no v1 e elimina a ambiguidade. | Manifestos v1 externos colidentes quebram; exige D6 e nota de release. |
| **V1-FREEZE** | v1 permanece como está; v2/v3 já conformes. | Preserva compatibilidade de comportamento e fixtures v1. | R-2 permanece aberto no v1; a política continua não aplicada nesse dialeto. |
| **V1-TRANSITION** | v1 aceita com aviso/opt-in por prazo, depois recusa. | Migração gradual. | Não é A pleno; precisa de prazo, telemetria e remoção posterior; risco de virar estado permanente. |

### 4.2 Recomendação

`[PROPOSAL]` **V1-IN com quebra explícita**, condicionada a D6 e a uma nota de migração.
Se o proprietário não puder aceitar a quebra, **V1-FREEZE** é a alternativa honesta; nesse
caso R-2 permanece aberto no v1 e A não pode ser declarada completa. **V1-TRANSITION** só
é aceitável como transição com data e critério de remoção, nunca como solução final.

Justificativa: preservar a aceitação sem decisão explícita deixaria duas regras de namespace
em vigor e tornaria o resultado dependente do dialeto. A correção deve ser fail-closed ou
declaradamente fora de escopo; não deve ser um aviso silencioso.

### 4.3 Impacto por versão e por consumidor

| Superfície | v1 sob V1-IN | v1 sob V1-FREEZE | v2/v3 |
|---|---|---|---|
| `ArchitectureFacts::from_json` | recusa O1/O2 | aceita como hoje | já recusa |
| CLI `--architecture` (`apps/hpsi-cli/src/main.rs:304`) | erro de parse antes do payload | comportamento atual | já recusa |
| Auditor Python | precisa da mesma regra | comportamento atual | já recusa |
| Resolvedor exato de VQ | não consulta alias; sem mudança de payload | idem | idem |
| Relatórios | deixam de receber manifesto ambíguo | podem continuar ambíguos | já sem ambiguidade |
| Fixtures v1 | nenhum fixture cross-entry positivo; self depende de D3 | nenhum fixture muda | sem mudança |

### 4.4 Critérios de aceitação

1. A decisão nomeia explicitamente validação, compatibilidade e consumidores, sem misturar
   “corrigir o parser” com “prometer que nenhum manifesto quebra”.
2. Se V1-IN: nota de quebra, inventário D6, casos O1/O2 e confirmação de que o payload não
   é lido antes do erro.
3. Se V1-FREEZE: R-2 residual v1 registrado; nenhuma alegação de que A vale para todos os
   dialetos.
4. Se V1-TRANSITION: prazo, dono, telemetria e critério de remoção registrados; a opção não
   pode ser declarada definitiva.
5. Fixtures v1 existentes continuam válidos, salvo decisão expressa de D3 sobre self-alias.

---

## 5. D3 — Self-alias

`[OWNER_DECISION_REQUIRED]` Definir `alias == own name` por dialeto. A recomendação
preliminar é manter o v3 restritivo, mas não alterar o v1 sem decisão expressa de
compatibilidade.

### 5.1 Opções

| Opção | v1 | v2 | v3 | Fixtures | Contrato |
|---|---|---|---|---|---|
| **KEEP** | aceita e preserva | descarta | recusa | dois fixtures v1 positivos permanecem | status quo; self fora de R-2 |
| **V3-TARGET** | aceita até D2; alvo futuro é recusar | descarta | recusa | v1 permanece até D2; v3 N31 permanece | alvo restritivo, mas v1 grandfathered |
| **ALL-REJECT** | recusa | recusa | recusa | dois fixtures v1 precisam mudar; N31 permanece | v2 muda de descarte para recusa |
| **ALL-DISCARD** | descarta | descarta | descarta | dois fixtures v1 mudam; v3 teria de relaxar | v3 reaberto; não recomendado |

### 5.2 Recomendação

`[PROPOSAL]` **V3-TARGET**: preservar a semântica restritiva do v3; manter o v1 aceitando
até que D2 decida se o v1 entra na quebra. O v2 permanece descartando. Se D2 escolher
V1-IN, a evolução natural é ALL-REJECT, com atualização explícita dos dois fixtures v1, da
mudança do v2 de descarte para recusa e da paridade Rust/Python. Se D2 escolher V1-FREEZE, o resultado é KEEP e self-alias fica
registrado como R-2a residual.

Justificativa: o v3 já é o dialeto com a regra mais estrita e o único com N31; não há razão
para relaxá-lo. O v1 não deve ser alterado por inferência: dois fixtures positivos dependem
do comportamento atual, e a compatibilidade v1 ainda não foi decidida.

### 5.3 Consequências e riscos

- `[FACT]` ALL-REJECT quebra os dois fixtures v1 e exige mudança de expectativa;
  ALL-DISCARD reabre o v3 e não tem justificativa contratual.
- `[FACT]` O v2 descarta o self-alias silenciosamente; isso não é o mesmo que recusar. Se o
  alvo é consistência semântica, V3-TARGET não deve ser descrito como “todos os dialetos
  iguais”.
- `[PROPOSAL]` Se o self-alias for mantido no v1, a documentação deve dizer que R-2 é
  cross-entry-only nesse dialeto e que self-alias é uma divergência separada.

### 5.4 Critérios de aceitação

1. A decisão é explícita por dialeto: v1, v2 e v3, com resultado esperado em cada linguagem.
2. Nenhum self-alias é descartado silenciosamente sem que isso seja a política escolhida.
3. Se ALL-REJECT: os dois fixtures v1 são atualizados e a paridade Rust/Python é revalidada.
4. Se KEEP ou V3-TARGET: a divergência é documentada e não é contada como R-2 fechado.
5. N31 (v3) continua negativo e os positivos v1 continuam com expectativa explícita.

---

## 6. D4 — Erros

`[OWNER_DECISION_REQUIRED]` Definir a forma de erro por versão. O requisito é determinismo
e compatibilidade com o catálogo vigente, não invenção de códigos.

### 6.1 Fatos sobre os erros atuais

| Versão | Mecanismo | Código estruturado? | Situação cross-entry hoje |
|---|---|---|---|
| v1 | `OrientationError(String)` | não | aceita; alias-alias usa texto `alias ... is declared twice ... one name belongs to one parameter` |
| v2 | `OrientationError(String)` | não | recusa; a mensagem difere entre O1 e O2 por causa da ordem das checagens |
| v3 | código estável + mensagem | sim, `v3.schema.duplicate_alias` | recusa; código já cobre “alias colide com nome ou alias” (`p04l:456`) |

O v3 tem catálogo fechado: nenhum código fora de `p04l §10` pode ser emitido. O código
`v3.schema.duplicate_alias` já é o código contratual para alias que colide com nome ou alias;
não é necessário um código novo para o cross-entry.

### 6.2 Opções

| Opção | v1/v2 | v3 | Novo código? | Contrato |
|---|---|---|---|---|
| **E-REUSE** | texto determinístico, nomeando as duas entradas e o nome disputado | reutiliza `v3.schema.duplicate_alias` | não | nenhum para v3 |
| **E-NEW-V3** | texto como acima | novo código, por exemplo `v3.schema.alias_canonical_collision` | sim, novo | emenda + nova versão; não recomendado |
| **E-STRUCT** | introduz sistema de códigos onde hoje há string | mantém o código atual | novo sistema em v1/v2 | mudança de API e contrato; não recomendado |

### 6.3 Recomendação

`[PROPOSAL]` **E-REUSE**. Não criar código v3 novo: o catálogo já tem a condição e o v3 já
emite `v3.schema.duplicate_alias` para os dois lados. O v1 e o v2 não têm código estruturado;
a forma compatível é texto estável, não um código inventado. Se o proprietário quiser
distinguir cross-entry de alias-alias no v3, isso é E-NEW-V3 e exige emenda explícita; não
deve ser feito como detalhe de implementação.

Forma textual sugerida `[PROPOSAL]`, apenas se D2 incluir o v1 e D1 escolher A:

- O1: `alias "dense.weight" of "other.weight" collides with the canonical name of "dense.weight"; one name belongs to one parameter`;
- O2: `name "dense.weight" collides with an alias of "other.weight"; one name belongs to one parameter`.

As duas mensagens nomeiam as duas entradas e o nome disputado. O v2 hoje pode emitir
`alias ... is declared more than once` em O1 e `names another manifest entry` em O2; sob
E-REUSE, normalizar essas mensagens é uma decisão de diagnóstico, não de validação.

### 6.4 Critérios de aceitação

1. O mesmo dialeto/língua emite o mesmo código (v3) ou um fragmento estável da mesma família, com as duas entradas nomeadas, independentemente da ordem.
2. A mensagem nomeia as duas entradas e o nome disputado; não há “primeiro vencedor”.
3. O v3 usa somente código do catálogo fechado; nenhum código novo sem emenda.
4. Rust e Python produzem o mesmo resultado semântico e o mesmo código/fragmento.
5. Testes verificam código v3 e fragmento textual v1/v2; não dependem de ponteiro ou ordem
   interna.

---

## 7. D5 — Cobertura de testes

`[OWNER_DECISION_REQUIRED]` Autorizar a cobertura abaixo em etapa futura. Nenhum teste é
criado nesta etapa.

### 7.1 Matriz de testes

| Caso | v1 | v2 | v3 | Rust | Python | Resultado esperado | Cobertura atual |
|---|---|---|---|---|---|---|---|
| O1: C primeiro; X com alias `dense.weight` | novo negativo | regressão | novo negativo | sim | sim | recusa; duas entradas nomeadas | v1 não cobre; v3 não cobre cross-entry |
| O2: X primeiro; C com `name` `dense.weight` | novo negativo | regressão | novo negativo | sim | sim | recusa; duas entradas nomeadas | v1 não cobre; v3 não cobre cross-entry |
| Alias-alias `shared` | regressão | regressão | regressão | sim | sim | recusa | já coberto no harness v1; manter |
| Self-alias | conforme D3 | conforme D3 | N31 | sim | sim | aceita, descarta ou recusa conforme D3 | v1/v2/v3 têm expectativas; N31 só v3 |
| Manifesto válido com aliases disjuntos | positivo | positivo | positivo | sim | sim | aceita | cobertura parcial; ampliar |
| Alias cobre slot v3 | n/a | n/a | positivo | sim | sim | slot coberto; nenhum falso positivo | comportamento existe, fixture positivo ausente |
| `name` canônico duplicado | regressão | regressão | regressão | sim | sim | recusa | já coberto |
| Paridade Rust/Python nas duas ordens | sim | sim | sim | sim | sim | mesmo resultado e mesma classe de erro | v1 só O1 executado |

### 7.2 Locais propostos

- v1 compartilhado: `tests/fixtures/identity_alias_cases.json`, com o runner Rust
  `crates/hpsi-ops/tests/identity_alias_parity.rs` e o runner Python
  `tests/test_identity_alias_parity.py`.
- v3: `tests/fixtures/manifest_v3/suite/cases.json` e o runner da suíte; usar o código
  existente `v3.schema.duplicate_alias` para O1/O2.
- v2: regressão no teste de `manifest_v2`, preservando as mensagens atuais ou aplicando
  D4 de forma explícita.
- Testes unitários de parser: `orientation.rs`, `manifest_v3/schema.rs` e
  `tools/manifest_v3.py`, sem duplicar a matriz de fixtures.

### 7.3 Critérios de aceitação

1. Cada caso aplicável tem execução Rust e Python, não apenas uma linguagem.
2. O1 e O2 têm testes separados; um teste que só cobre a ordem canônico-primeiro não
   satisfaz D5.
3. O negativo verifica o código/fragmento exato e a nomeação das duas entradas.
4. O positivo verifica que aliases disjuntos continuam aceitos e que nenhum payload é
   consultado antes da validação de identidade.
5. Fixtures existentes não são removidos; self-alias só muda se D3 autorizar.
6. A matriz inclui um positivo v3 de alias cobrindo slot, hoje ausente.

---

## 8. D6 — Manifestos externos

`[OWNER_DECISION_REQUIRED]` Autorizar ou não o inventário e definir seu escopo. Nenhum
inventário externo foi executado nesta etapa; nenhum serviço externo foi acessado.

### 8.1 Plano proposto

| Etapa | Ação | Limite |
|---|---|---|
| Escopo | Coletar apenas caminhos locais fornecidos pelo proprietário e manifests do repositório; declarar o que ficou fora. | sem rede, sem upload, sem telemetria |
| Coleta | Registrar caminho lógico, origem, tamanho, SHA-256 e versão declarada; não copiar payloads sensíveis para o relatório. | leitura somente |
| Classificação | Parsear em modo somente leitura e registrar O1, O2, alias-alias, self-alias e manifests válidos; marcar cada classe com evidência. | sem modificar o arquivo |
| Resultado | Relatório local com contagens, hashes e lista de manifests não classificáveis. | não publicar nomes ou bytes sem autorização |
| Aceitação | Universo declarado, lacunas explícitas, nenhuma mutação e nenhum falso positivo nos válidos. | revisão do proprietário |

### 8.2 Riscos

- O universo externo é desconhecido; uma amostra local pode não representar produção.
- Manifestos podem conter nomes de módulos ou caminhos sensíveis; o inventário deve
  minimizar a coleta e não publicar dados.
- A versão declarada pode não refletir o parser usado pelo consumidor; registrar a origem
  e o parser aplicado.
- Sem inventário, V1-IN tem risco de quebra não quantificado; V1-FREEZE não tem esse risco,
  mas mantém R-2 residual.

### 8.3 Critérios de aceitação

1. O escopo e a origem de cada manifest são declarados.
2. Cada arquivo tem SHA-256 e classificação; não classificáveis são listados, não omitidos.
3. Nenhum arquivo é alterado, movido ou apagado; nenhum dado é publicado.
4. O resultado separa “válido”, “colisão O1”, “colisão O2”, “self-alias” e “alias-alias”.
5. O proprietário aprova o escopo antes da coleta e revisa o relatório depois.

---

## 9. D7 — Autorização de implementação

`[OWNER_DECISION_REQUIRED]` Autorizar ou negar a implementação futura. Esta etapa não
autoriza nem inicia B3.6.

Pré-condições para uma autorização específica:

1. D1 registrada com a alternativa escolhida.
2. D2 registrada com escopo v1 e política de compatibilidade.
3. D3 registrada por dialeto, incluindo self-alias.
4. D4 registrada com código/texto e catálogo.
5. D5 aprovada com a matriz Rust/Python e os casos O1/O2.
6. D6 concluído ou explicitamente dispensado, com o risco aceito.
7. Plano de implementação, migração e rollback aprovados.

Critérios de aceitação da autorização:

- a autorização nomeia arquivos e comportamentos; não é um “sim” genérico;
- a implementação não começa B3.6 nem altera D15J;
- a implementação inclui testes e documentação de quebra, se houver;
- o proprietário aceita explicitamente a quebra v1 ou escolhe V1-FREEZE;
- o resultado de R-2 é declarado parcial se self-alias ou v1 ficarem fora.

Status atual: **não autorizado**. `[FACT]` B3.6 permanece bloqueado.

---

## 10. Dependências entre D1–D7

| Decisão | Depende de | Por quê |
|---|---|---|
| D1 | D3 e D2 | A plena inclui self-alias e o escopo v1; sem eles, A é cross-entry parcial |
| D2 | D6 | O impacto externo do v1 é desconhecido sem inventário |
| D3 | D2 | Se o v1 não muda, self-alias no v1 permanece aceito; se muda, dois fixtures mudam |
| D4 | D1 e D3 | A forma de erro só faz sentido depois de saber o que é recusado e em qual dialeto |
| D5 | D1, D3 e D4 | A matriz depende da política, do self-alias e do código/texto |
| D6 | nenhuma decisão anterior | É um levantamento; informa D2 e D1 |
| D7 | D1–D6 | A autorização é o último portão, não o primeiro |

Sequência prática sugerida:

1. D6 (autorizar e executar o inventário local) e D2 (escopo v1).
2. D3 (self-alias) com o escopo v1 já definido.
3. D1 (A/B/C) com D3 e D2 registradas.
4. D4 (erros) e D5 (cobertura).
5. D7 (autorização específica).

D1 e D3 podem ser discutidas em paralelo, mas A não deve ser declarada completa antes de
D3; D2 e D6 podem ser discutidas em paralelo, mas V1-IN não deve ser autorizado antes do
inventário ou da aceitação explícita do risco.

---

## 11. Recomendação consolidada

`[PROPOSAL]` A tabela abaixo é uma recomendação técnica, não uma aprovação.

| ID | Recomendação | Estado |
|---|---|---|
| D1 | A, escopo cross-entry, condicionada a D3 | `[OWNER_DECISION_REQUIRED]` |
| D2 | V1-IN com quebra explícita; V1-FREEZE se a compatibilidade for prioritária | `[OWNER_DECISION_REQUIRED]` |
| D3 | V3-TARGET: v3 restritivo; v1 inalterado até D2 | `[OWNER_DECISION_REQUIRED]` |
| D4 | E-REUSE: `v3.schema.duplicate_alias`; texto estável em v1/v2 | `[OWNER_DECISION_REQUIRED]` |
| D5 | T-FULL: O1/O2, alias-alias, self-alias, válidos, slot e paridade | `[OWNER_DECISION_REQUIRED]` |
| D6 | INV-LOCAL: inventário local, sem rede/publicação | `[OWNER_DECISION_REQUIRED]` |
| D7 | AUTH-LATER: nenhuma implementação nesta etapa | `[OWNER_DECISION_REQUIRED]` |

---

## 12. Critérios de aceitação do docket

O docket está aceito para decisão quando o proprietário consegue responder, para cada ID:

1. qual opção escolhe;
2. qual escopo (v1, v2, v3 ou subconjunto) a escolha cobre;
3. qual consequência de compatibilidade aceita;
4. qual código/texto espera;
5. quais testes considera suficientes;
6. qual inventário externo autoriza;
7. qual autorização de implementação concede ou nega.

Enquanto D1–D7 não estiverem registradas, R-2 permanece aberto. Nenhuma resposta deste
documento deve ser lida como “R-2 fechado”, “PASS” ou liberação de B3.6.

---

## 13. Riscos residuais e limitações

- `[FACT]` O D-15N original está ausente; a certificação documental não foi emitida. O D-15O
  é consolidação posterior e não substitui o artefato perdido. O hash atribuído ao D-15N
  não corresponde a arquivo existente e não foi adotado como evidência.
- `[FACT]` R-2 é conhecido no v1 e não há inventário externo; o impacto de V1-IN é
  desconhecido.
- `[FACT]` Self-alias diverge entre v1, v2 e v3; sem D3, A não é completa.
- `[FACT]` O v3 é fechado; B, C e qualquer código novo exigem emenda e nova versão.
- `[FACT]` Não há evidência de execução de CI nesta linha de evidência; os logs são externos e mutáveis.
- `[FACT]` D15J-01 a D15J-04 permanecem preservados; D15J-05, D15J-06, F-1d, D-18 e B3.6
  não são tratados aqui.

---

## 14. Não implementação e hash

Esta etapa não alterou código, testes, workflows, fixtures, contratos ou relatórios
históricos. Não criou commit, não fez push/merge/rebase/tag/release/deploy e não iniciou
B3.6. Nenhum build, teste ou download foi executado.

O SHA-256 deste arquivo é calculado sobre os bytes exatos depois do congelamento e
informado na resposta de entrega; um arquivo não pode conter o próprio digest final.

---

## 15. Veredito

`READY_FOR_OWNER_DECISION`

A evidência disponível permite ao proprietário decidir D1–D7 sem reconstruir a investigação.
Isso não significa que R-2 esteja fechado: a decisão ainda não foi tomada, self-alias e o
escopo v1 continuam abertos, e D6 não foi executado. Se o proprietário exigir o inventário
externo antes de D2, D2 permanece condicionada a D6; o docket ainda está pronto para a
decisão de escopo e de autorização do inventário.

`D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED` permanece preservado.
B3.6 permanece bloqueado.