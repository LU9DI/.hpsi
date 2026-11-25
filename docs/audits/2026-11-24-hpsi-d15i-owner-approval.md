# HPSI v0.2 — D-15I: aprovação do proprietário e autorização delimitada

**Data:** 2026-11-24
**Fase:** D-15I (registro documental da aprovação e autorização de implementação)
**Repositório:** `C:\Users\lucas\HPSI`
**Ramo:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD de entrada:** `d3849a98bbe9f57596a86068aedea89c83be9467`
**Relatório da auditoria:** `docs/audits/2026-11-24-hpsi-d15-capability-api-decision.md`
(708 linhas, SHA-256 `80f793cfbe99ddc1ff0a848ca357da57b013180b31b9a4ba4ab175c9572c41ab`)
**Docket de decisão:** `docs/audits/2026-11-24-hpsi-d15g-owner-decision-docket.md`
(680 linhas, SHA-256 `427ca8db6ef90aa3c3761645f3cfefbb868706eafac4d4a4610649a35c63cddc`)
**Natureza:** documental. Este arquivo registra a aprovação do proprietário e o
escopo autorizado para a fase de implementação. Nenhuma linha de código é
alterada por este commit.

**Veredito do registro: `OWNER_APPROVED_FOR_IMPLEMENTATION`** — as seis decisões
D-15a a D-15f estão aprovadas, e apenas elas, nos termos de §1 e §2.

Marcas: **[F]** fato medido; **[D]** decisão; **[R]** recomendação; **[H]**
inferência declarada, não medida.

---

## 0. Gate

### 0.1 Estado verificado antes deste registro

| # | Item | Esperado | Encontrado | Estado |
|---|---|---|---|---|
| 1 | Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| 2 | HEAD | `d3849a9` (commit do D-15G) | `d3849a98bbe9f57596a86068aedea89c83be9467` | **confere** |
| 3 | Índice | vazio | 0 caminhos | **confere** |
| 4 | Árvore rastreada | limpa | 0 modificações | **confere** |
| 5 | Untracked (inventário canônico) | 73 = 72 preservados + `.tmp-phase4/phaseD15/` | **73** | **confere** |
| 6 | Relatório D-15 | íntegro, 708 linhas | 46 071 B, SHA-256 `80f793cf…c41ab` | **confere** |
| 7 | Docket D-15G | íntegro, 680 linhas | 39 271 B, SHA-256 `427ca8db…3cddc` | **confere** |
| 8 | D-15H concluído? | referência opcional | **não existe**: 0 ocorrências em `docs/`, `README.md` | **registrado** |
| 9 | Código alterado desde D-15G | nenhum | nenhum; HEAD é o commit do D-15G | **confere** |
| 10 | Aprovação do proprietário | expressa, para D-15a a D-15f | recebida com a missão D-15I | **confere** |

Nenhuma divergência inesperada. O registro prosseguiu sem correção automática.

### 0.2 O que este commit não faz

Este commit **não implementa** nenhuma das decisões e **não** altera o D-15 nem
o D-15G. Ele cria apenas este arquivo. A implementação é o objeto do commit
seguinte, com o escopo de §3 e as exclusões de §4.

---

## 1. Ato de aprovação

O proprietário aprovou, por instrução expressa da missão D-15I, as seis decisões
técnicas registradas em D-15 §7.2 e detalhadas em D-15G §2. A aprovação é
**expressa**, **nominal** e **limitada** a essas seis decisões: não aprova
qualquer outra alternativa, recomendação ou decisão mencionada nos relatórios,
e não converte recomendações não decididas em autorização.

A aprovação tem dois efeitos distintos:

1. **Efeito documental** — as seis linhas de decisão deixam de ser
   `PENDING_OWNER_DECISION` e passam a ser `OWNER_APPROVED`, com o texto
   aprovado preservado em §2.
2. **Efeito de autorização** — autoriza a implementação delimitada de §3,
   sujeita às exclusões de §4 e às evidências de §6.

A aprovação **não** significa que riscos residuais estejam corrigidos. Em
particular, F-1d permanece aberto como fronteira de kernel (§5).

---

## 2. As seis decisões aprovadas

Os textos abaixo são os do D-15 §7.2, tal como transcritos no D-15G §2. A
coluna de estado é a que este ato constitui.

| ID | Decisão aprovada | Estado |
|---|---|---|
| **D-15a** | remover `EmbeddingBinding::layout()`, substituindo-o por `LookupLayout` interno | `OWNER_APPROVED` |
| **D-15b** | `embedding_executor()` passa a devolver `LookupExecutor` | `OWNER_APPROVED` |
| **D-15c** | renomear `HpsiVqLayout` para `ProjectionLayout` (um tipo, um significado) | `OWNER_APPROVED` |
| **D-15d** | contorno de kernel **estrito**: nenhum construtor público de capacidade | `OWNER_APPROVED` |
| **D-15e** | declarar a fronteira F-1d como residual agora; hardening em D-18 separada | `OWNER_APPROVED` |
| **D-15f** | **não** vincular conteúdo à capacidade nesta decisão | `OWNER_APPROVED` |

### 2.1 D-15a — `EmbeddingBinding::layout()`

| Campo | Conteúdo |
|---|---|
| Texto original | remover / `pub(crate)` / manter → **remover**, substituindo por `LookupLayout` interno |
| Aprovado | o método público `layout()` deixa de existir; o caminho interno passa a usar o tipo de lookup |
| Não aprovado | manter `layout()` devolvendo o tipo de projeção, ou expor um acessor equivalente que devolva `ProjectionLayout` |
| Fecha | **F-1a** (o *binding* de tabela entregava um layout aceito pelo matvec) |

### 2.2 D-15b — `embedding_executor()`

| Campo | Conteúdo |
|---|---|
| Texto original | devolver `LookupExecutor` / remover / manter → **`LookupExecutor`** |
| Aprovado | o método passa a devolver o executor de lookup, que não oferece nem alcança matvec |
| Não aprovado | devolver o executor de projeção, manter o tipo antigo ou expor as duas operações no mesmo valor |
| Fecha | **F-1b** (o *binding* de tabela entregava um executor com `matvec_rows`) |

### 2.3 D-15c — `HpsiVqLayout`

| Campo | Conteúdo |
|---|---|
| Texto original | remover / renomear para `ProjectionLayout` / manter como tipo de kernel → **renomear para `ProjectionLayout`** |
| Aprovado | `HpsiVqLayout` desaparece da superfície pública; `ResolvedVqTensor.layout` passa a `ProjectionLayout` |
| Não aprovado | manter `HpsiVqLayout` como tipo público, ou criar conversão entre os dois layouts |
| Condiciona | **F-1c** (fabricação pública de layout de projeção) |

### 2.4 D-15d — contorno de kernel

| Campo | Conteúdo |
|---|---|
| Texto original | estrito (nenhum construtor público) / `from_raw_parts` público documentado → **estrito** |
| Aprovado | nenhum caminho público seguro fabrica uma capacidade de projeção; construtores de `ProjectionLayout` são internos e só existem após validação |
| Não aprovado | `from_raw_parts`, construtor público de `ProjectionLayout`, `From`/`Into` ou qualquer atalho equivalente |
| Exige | migração das construções literais e dos testes que dependiam delas (D-15G §2.4) |

### 2.5 D-15e — fronteira F-1d

| Campo | Conteúdo |
|---|---|
| Texto original | declarar residual / abrir D-18 para restringir → **declarar residual agora; D-18 separada** |
| Aprovado | registrar F-1d como risco residual aceito, com a redação de fronteira de kernel de §5 |
| Não aprovado | corrigir F-1d nesta fase, restringir `VqMatrixView::new`, iniciar D-18 ou declarar isolamento absoluto |

### 2.6 D-15f — vínculo de conteúdo

| Campo | Conteúdo |
|---|---|
| Texto original | não (B puro) / campo de digest (D-19) → **não nesta decisão** |
| Aprovado | a capacidade não vincula conteúdo; a identidade de conteúdo continua no consumidor, como hoje |
| Não aprovado | adicionar campo de digest à capacidade, abrir D-19 ou alterar o significado de "autorização" |

---

## 3. Escopo autorizado de implementação

A implementação autorizada é **delimitada** e compreende somente:

1. criar `ProjectionLayout` e `LookupLayout` como tipos distintos, com campos
   privados, sem `From`/`Into` entre si e sem construtor público de projeção;
2. criar `ProjectionExecutor` e `LookupExecutor` distintos, de modo que o
   executor de lookup não exponha, não aceite e não alcance matvec;
3. remover `EmbeddingBinding::layout()` e trocar o tipo devolvido por
   `embedding_executor()`, preservando as validações de papel, orientação e
   identidade que o *binding* já executa;
4. remover `HpsiVqLayout` e adaptar os consumidores públicos afetados
   (biblioteca, exemplos, testes, fuzz e documentação viva);
5. manter a política positiva de `resolve_vq_layout` e as mensagens que a
   implementam; apenas o tipo devolvido muda;
6. adicionar os testes de evidência de §6 e adaptar os testes existentes que
   construíam layouts à mão;
7. manter a compatibilidade interna de B2.6, com adaptações explicitamente
   testadas;
8. registrar, na documentação viva, a fronteira de kernel de F-1d e a quebra de
   API pública, sem declarar isolamento absoluto.

---

## 4. Exclusões expressas

Fica expressamente **não autorizado**, nesta fase:

| # | Exclusão |
|---|---|
| 1 | vincular conteúdo à capacidade (D-15f) ou abrir D-19 |
| 2 | corrigir F-1d, restringir `VqMatrixView::new`/`ModelReader::read_block` ou iniciar D-18 |
| 3 | implementar a ponte `ArchitectureFacts` → documento verificado |
| 4 | iniciar B3.6 |
| 5 | implementar novo matvec ou novo runtime |
| 6 | alterar Manifest v3 ou o formato físico v0.1 |
| 7 | alterar os contratos v1/v2 |
| 8 | criar checkpoint, fixture binária, dependência ou modelo novo |
| 9 | fazer push, merge, rebase, tag, release, publicação ou deploy |
| 10 | alterar o D-15 ou o D-15G |

`VqMatrixView::new` e `ModelReader::read_block` permanecem como estão; a
fronteira que eles representam é aceita, não fechada (§5).

---

## 5. F-1d como risco residual aceito

**F-1d** é a possibilidade de multiplicar um par VQ sem passar por layout
algum: `VqMatrixView::new(rows, cols, k, codebook, selectors)` é público e
`ModelReader::read_block` entrega os bytes crus. A decisão D-15e **declara**
essa fronteira e a **aceita** nesta fase; não a corrige.

Consequências registradas:

| # | Consequência |
|---|---|
| 1 | A separação de capacidades vale para o caminho **mediado por layout**; não é isolamento absoluto do kernel. |
| 2 | Um consumidor que leia blocos e monte um `VqMatrixView` pode calcular um matvec sem `ProjectionLayout`. Isso não é uma conversão de `LookupLayout`: é a primitiva pública da Feature 002, fora do contorno tipado. |
| 3 | Nenhuma documentação desta fase pode afirmar "impossível", "isolamento total" ou equivalente. A redação admitida é "fronteira de kernel declarada e fora do escopo". |
| 4 | O endurecimento de F-1d exige decisão e fase próprias (D-18), com avaliação de impacto na primitiva pública. |

---

## 6. Requisitos de segurança e evidências exigidas

A implementação só pode receber veredito `IMPLEMENTED_AND_VALIDATED` se cada
requisito abaixo tiver evidência reproduzível. A coluna de teste é a evidência
mínima; testes adicionais são permitidos.

| # | Requisito | Evidência mínima |
|---|---|---|
| 1 | `LookupLayout` não é conversível em `ProjectionLayout` | teste de compilação (`compile_fail`): nem `From`/`Into`, nem construtor que aceite um pelo outro |
| 2 | `LookupExecutor` não expõe matvec | teste de compilação: `matvec_rows` ausente no tipo; nenhum método equivalente |
| 3 | campos privados impedem construção externa não autorizada de `ProjectionLayout` | teste de compilação: struct literal fora do crate falha (`E0451`) |
| 4 | caminhos públicos antigos não continuam acessíveis | inventário de superfície: `HpsiVqLayout` e `HpsiVqExecutor` ausentes; `EmbeddingBinding::layout()` ausente |
| 5 | o contorno estrito não é contornável por APIs públicas seguras | revisão de superfície + testes: nenhum construtor público de `ProjectionLayout`, nenhuma conversão, nenhum executor misto |
| 6 | caminhos legítimos de projeção continuam funcionando | suíte de orientação/projeção e exemplos verdes, com o mesmo comportamento |
| 7 | APIs de lookup mantêm as validações de papel, orientação e identidade | suíte B2.6 (24 testes) e testes de recusa de tabela, eixo e dimensão |
| 8 | compatibilidade interna de B2.6 preservada ou adaptada com teste explícito | 24 testes de integração verdes; qualquer adaptação nomeada e justificada |

Validação global exigida, além dos testes acima: workspace, testes Python,
fixtures douradas, `cargo fmt --check` e `cargo clippy --workspace --all-targets`
com `-D warnings`.

---

## 7. Compatibilidade e quebra de API

| Dimensão | Efeito |
|---|---|
| API pública | remoção de `HpsiVqLayout`, `HpsiVqExecutor` e `EmbeddingBinding::layout()`; mudança do tipo devolvido por `embedding_executor()` |
| Semver | quebra de API em `0.x`; a versão do crate **não** é alterada nesta fase e nenhuma publicação é autorizada |
| B2.6 | o caminho de integração deve continuar verde; a adaptação do *binding* ao tipo de lookup é interna e coberta pelos 24 testes |
| Python | a paridade é por JSON e não importa tipos Rust; espera-se nenhuma mudança de código Python, mas a suíte deve ser executada |
| CLI | sem impacto previsto; executar a suíte correspondente |
| Formatos | Manifest v3, formato físico v0.1 e contratos v1/v2 intocados |

---

## 8. Governança de commits

| Commit | Conteúdo | Regra |
|---|---|---|
| 1 (este) | apenas `docs/audits/2026-11-24-hpsi-d15i-owner-approval.md` | staging explícito do caminho; inspeção de `--cached --name-only`, `--stat` e `--check` antes do commit |
| 2 | implementação e adaptações de §3 | staging explícito por caminho; nenhum `git add -A`; inspeção antes do commit |

Nenhum arquivo preservado (untracked) é modificado, movido ou removido. O
inventário de untracked é comparado antes e depois.

---

## 9. Critério de conclusão

A fase D-15I termina com veredito `IMPLEMENTED_AND_VALIDATED` somente se:

1. as seis decisões estiverem implementadas como em §3;
2. os oito requisitos de §6 tiverem evidência;
3. a validação global de §6 estiver verde;
4. as exclusões de §4 não tiverem sido violadas;
5. F-1d estiver documentado como residual, sem alegação absoluta;
6. o relatório final trouxer SHAs inicial e final, commits, arquivos, testes e
   resultados, APIs removidas e quebras, compatibilidade B2.6, riscos
   residuais e inventário de untracked antes/depois.

Caso contrário, o veredito é `NOT_READY`, com a lista do que faltou e sem
declarar a separação concluída.

---

## 10. Rastreabilidade

| Fonte | Uso neste ato |
|---|---|
| D-15 §7.2 | texto das seis decisões, transcrito em §2 |
| D-15 §1.5 (F-1a…F-1d) | defeitos que as decisões endereçam; F-1d em §5 |
| D-15 §3.1–§3.5 | desenho dos tipos, executores e contorno estrito |
| D-15 §5 | matriz de testes e critérios de evidência |
| D-15 §6 | compatibilidade, F-3 e F-4 |
| D-15G §2 | alternativas, consequências e dependências de cada decisão |
| D-15G §3 | confronto das recomendações com a evidência medida |
| D-12 / B3.5I | contrato de lookup e projeção (documento de referência, não implementado aqui) |
| B2.6 | suíte de integração que deve permanecer verde |

**Fim do registro.**
