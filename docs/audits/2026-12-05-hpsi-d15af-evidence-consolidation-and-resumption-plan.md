# D-15AF — Consolidação de evidências D-15AD/D-15AE e plano de retomada

- **Data:** 2026-12-05 (America/Sao_Paulo)
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Natureza:** consolidação documental read-only. Nenhum código, teste, fixture,
  workflow ou relatório predecessor foi alterado.
- **Implementação de produção:** `NOT_AUTHORIZED`
- **G2–G9:** `NOT_EXECUTED`

```
G0_STATUS: BLOCKED_EXTERNAL_FIXTURE
G1_STATUS: COMPLETE_WITH_RECORDED_DIVERGENCES
D15AD_STATUS: PARTIAL
D15AE_STATUS: FIXTURE_NOT_FOUND
G2_G9: NOT_EXECUTED
R2: OPEN
R2A: OPEN
R2B: OPEN
R2C: OPEN
B3_6: BLOCKED
PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED
COMMIT_CREATED: NO
REMOTE_OPERATION: NONE
```

**Veredito:** a matriz abaixo é sustentada pelos seis documentos-fonte e pela
remedição dos artefatos G1. A consolidação está concluída; **G0 permanece bloqueado**
pela ausência do fixture externo e **G1 está completo com seis divergências
registradas**. Nenhum estado de autorização foi alterado.

---

## 1. Baseline e estado Git

### 1.1 Estado inicial, antes de qualquer escrita

| Item | Valor |
| --- | --- |
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 105 |
| Stash | 0 |

Branch e HEAD coincidem exatamente com o baseline exigido; não houve divergência e a
execução prosseguiu. As 105 entradas são as 104 registradas no fechamento do D-15AD
mais o relatório D-15AE, único artefato novo daquela etapa.

### 1.2 Estado final, após este relatório

| Item | Valor |
| --- | --- |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 106 (105 + este relatório) |
| Stash | 0 |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

O único caminho novo é este relatório. Nenhum predecessor foi editado.

---

## 2. Inventário dos documentos-fonte

Os seis documentos existem. Tamanho e SHA-256 foram medidos nesta etapa, em leitura.

| # | Documento | Bytes | SHA-256 |
| ---: | --- | ---: | --- |
| 1 | `docs/audits/2026-12-04-hpsi-d15ad-g0-g1-characterization.md` | 21 099 | `2c5f29a7a3932e5a5c7a89065a80ffb745fccbb16dfc6ea31d0771091d697ded` |
| 2 | `docs/audits/2026-12-04-hpsi-d15ae-g0-fixture-reconciliation.md` | 12 582 | `f8954f2d45208a5e1b51d0f8b0b1b0d6139fc5fe1326b1e8f119d92ebe26fa27` |
| 3 | `docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md` | 70 582 | `c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110` |
| 4 | `docs/audits/2026-12-04-hpsi-d15ab-d6b-local-manifest-reconciliation.md` | 31 772 | `3a71c78ed77247c12a4b170b58f69c91b57331c35c2089d274a394e96c9167b2` |
| 5 | `docs/audits/2026-12-04-hpsi-d15aa-owner-decisions-record.md` | 19 082 | `99ec9f605f0a8fb1b26073b182460c9ad39249dd33c115e85125994785ba4ce1` |
| 6 | `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md` | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` |

**Verificação cruzada de integridade:** os hashes de D-15AC, D-15AB e D-15AA coincidem
com os registrados no próprio D-15AD §2.3 (respectivamente `C3488420…`, `3A71C78E…`,
`99EC9F60…`), o que confirma que os precursores não foram alterados entre as etapas.
D-15AD e D-15AE foram medidos agora e são a referência desta consolidação; D-15Z
revisão 01 é um arquivo novo cujo hash integral não é auto-referenciável.

Nenhum documento está ausente; não houve lacuna a registrar nem conteúdo reconstruído
por suposição.

### 2.1 Artefatos G1 remedidos

Além dos seis documentos, os sete artefatos criados em G1 foram remedidos em leitura e
conferem integralmente com o D-15AD §6.1:

| Artefato | Bytes | SHA-256 | Confere |
| --- | ---: | --- | --- |
| `tests/fixtures/identity_uniqueness_cases.json` | 207 302 | `7867e93e1bcabb939407044ef8189d3dc944071248f122f6ace6ad651d09cd88` | sim |
| `tests/fixtures/identity_message_encoding_cases.json` | 3 065 | `1a7474fcbd4cf388c5e4cc53ce516748b52a47c0d3d311e1d78612e9e180f180` | sim |
| `tests/fixtures/identity_corpus_baseline.json` | 13 273 | `f32a67faf733adf64c223f0a8628062e295be50c59f52a432475580bf825011e` | sim |
| `crates/hpsi-ops/tests/identity_uniqueness.rs` | 9 575 | `3dc11100d517b33d42f8748952e8f303a511d89c6991f2fbf467166a7377c8d5` | sim |
| `crates/hpsi-ops/tests/identity_corpus_baseline.rs` | 3 978 | `2a71b7010f46526059827612357290ca5856a28d528757f738afff872f321133` | sim |
| `tests/test_identity_uniqueness.py` | 7 290 | `faaf44a82b180b313275985e56a59ec63f28245a5c27690e157a3ab58a5c56e4` | sim |
| `tests/test_identity_corpus_baseline.py` | 2 933 | `e73782540a329290e43ac41cee9cf6aaad9747679e247f4d4596f9b12b7fcc05` | sim |
| `tests/fixtures/identity_alias_cases.json` (histórica, não alterada) | 15 571 | `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` | sim |

---

## 3. Matriz consolidada G0

Legenda: `PASS_EVIDENCE` · `PARTIAL_EVIDENCE` · `BLOCKED_EXTERNAL_DEPENDENCY` ·
`NOT_EXECUTED` · `NOT_AUTHORIZED`.

| ID | Critério | Resultado registrado | Classificação |
| --- | --- | --- | --- |
| G0-01 | Rust, caracterização base (G0-R1: `identity_alias_parity` + `manifest_fuzz_regressions`) | 5 passed + 22 passed; 0 failed | `PASS_EVIDENCE` |
| G0-02 | Python, paridade de alias (G0-P1) | 8 testes; OK | `PASS_EVIDENCE` |
| G0-03 | Python, corpus de manifests (G0-P2) | 18 passed em 8,37 s | `PASS_EVIDENCE` |
| G0-04 | Rust, suíte v2 (G0-R2) | 11/11 passed | `PASS_EVIDENCE` |
| G0-05 | Rust, suíte v3 (G0-R2) | 12 passed, **1 failed** (`every_case_matches_the_frozen_report`) | `PARTIAL_EVIDENCE` |
| G0-06 | Python, suítes v3 (G0-P3) | 95 passed, **4 failed**, **2 skipped** | `PARTIAL_EVIDENCE` |
| G0-07 | Falhas causadas exclusivamente pelo fixture ausente | Rust 1 + Python 4, todas apontando `.../hpsi-p04j-pythia70m/model.safetensors` | `BLOCKED_EXTERNAL_DEPENDENCY` |
| G0-08 | Testes ignorados/pulados por fixture | 2 skipped (modelo Pythia pinado ausente) | `BLOCKED_EXTERNAL_DEPENDENCY` |
| G0-09 | Testes não executados nesta linha de base | T10, T15/T15-C1, T17, T18 e exit codes de CLI (G7) | `NOT_EXECUTED` |
| G0-10 | Evidência histórica de existência do checkpoint | logs de 16/11 e uso documentado em 17–18/11 | `PASS_EVIDENCE` (somente histórica) |
| G0-11 | Disponibilidade **atual** do checkpoint | caminho e diretório pai ausentes (04/12 e 05/12) | `BLOCKED_EXTERNAL_DEPENDENCY` |
| G0-12 | Identidade criptográfica **atual** | não há arquivo para medir | `BLOCKED_EXTERNAL_DEPENDENCY` |
| G0-13 | Identidade criptográfica **histórica** | `3da38833…` medido antes e depois da fase de 16/11 | `PASS_EVIDENCE` |

**Distinção obrigatória:** G0-10 e G0-13 provam que o arquivo existiu com a identidade
esperada em 16/11; **não** provam disponibilidade atual. G0-11 e G0-12 permanecem
bloqueados. A aceitação G0 do D-15AC §9.1 exige que "o golden v3 fecha", o que não
ocorre; portanto G0 é **parcial**, não aceito.

---

## 4. Matriz consolidada G1

| ID | Critério | Resultado registrado | Classificação |
| --- | --- | --- | --- |
| G1-01 | Três fixtures criados | `identity_uniqueness_cases.json` (6 360 linhas), `identity_message_encoding_cases.json` (81), `identity_corpus_baseline.json` (333) | `PASS_EVIDENCE` |
| G1-02 | Quatro runners criados | 2 Rust + 2 Python; bytes e hashes remedidos | `PASS_EVIDENCE` |
| G1-03 | Resultados Rust de G1 | 2 passed (corpus) + 6 passed (unicidade); 0 failed; 0 ignored | `PASS_EVIDENCE` |
| G1-04 | Resultados Python de G1 | 16 testes; OK (8 históricos + 2 corpus + 6 unicidade) | `PASS_EVIDENCE` |
| G1-05 | Cobertura dos casos AC1 | 7/7 casos obrigatórios com linha (G01–G17); nenhum skipped em G1 | `PASS_EVIDENCE` |
| G1-06 | SHA-256 dos artefatos | 7/7 conferem com D-15AD §6.1, remedidos em 05/12 | `PASS_EVIDENCE` |
| G1-07 | Regressão dos 21 manifests D6-B | 8 aceitos / 13 rejeitados em Rust e Python; 21/21 concordância | `PASS_EVIDENCE` |
| G1-08 | Seis divergências Rust/Python | registradas e reproduzidas na §5 | `PASS_EVIDENCE` (documentação) |
| G1-09 | Paridade integral Rust/Python | não existe: 6 divergências + diferença de aspas | `PARTIAL_EVIDENCE` |
| G1-10 | Vetores de encoding G15 | target-only; implementação D4 não autorizada | `NOT_EXECUTED` |
| G1-11 | Conversão `T15-C1` | nenhum conversor de produção; não executado | `NOT_EXECUTED` |
| G1-12 | Exit codes de CLI | pertencem a G7 | `NOT_EXECUTED` |
| G1-13 | Implementação D1–D7 / R-2 | nenhuma alteração de produção | `NOT_AUTHORIZED` |
| G1-14 | G2–G9 | nenhum gate iniciado | `NOT_EXECUTED` |

### 4.1 Matriz observada G01–G17

`A` = aceita; `R` = rejeita; R/P = Rust/Python. A coluna Alvo registra target
existente, **não executado**.

| Caso | Categoria | v1 R/P | v2 R/P | v3 R/P | Alvo |
| --- | --- | --- | --- | --- | --- |
| G01 | cross literal puro, canônico primeiro | A/A | R/R | R/R | v1/v2 R |
| G02 | cross literal puro, alias primeiro | A/A | R/R | R/R | v1/v2 R |
| G03 | alias-alias declarado | R/R | R/R | R/R | — |
| G04 | intra aliases | A/A | A/A | R/R | — |
| G05 | intra role_evidence relevante | R/R | R/R | A/A | — |
| G05b | intra role_evidence descartada | R/R | A/R | A/A | — |
| G06 | self-alias explícito | A/A | A/A | R/R | — |
| G07 | self-alias derivado | A/A | A/A | A/A | — |
| G08 | cross derivado, canônico primeiro | A/A | A/A | A/A | v1 R |
| G09 | cross derivado, alias primeiro | A/A | A/A | A/A | v1 R |
| G10 | shared alias + cross + self | R/R | R/R | R/R | — |
| G11 | nome canônico duplicado | R/R | R/R | R/R | — |
| G12 | alias-alias efetivo derivado | R/R | A/A | A/A | — |
| G13 | self explícito + cross | A/A | R/R | R/R | v1/v2 R |
| G14 | inversão de ordem | A/A | R/R | R/R | v1/v2 R |
| G16 | positivo de controle | A/A | A/A | A/A | — |
| G17 | evidência não efetiva | R/R | A/A | A/A | — |

G15 não aparece porque é dado de encoding target-only, não comportamento atual. G18 é
invariante de não mutação executada pelos runners, não linha de fixture.

### 4.2 Cobertura AC1

| Caso AC1 | Cobertura |
| --- | --- |
| Cross literal puro | G01, G02 |
| Alias-alias explícito-explícito | G03 |
| INTRA em aliases | G04 |
| INTRA em role_evidence | G05, G05b |
| Self-alias explícito e derivado | G06, G07 |
| Colisões de identidade | G10, G11, G12, G13 |
| Colisões dependentes de ordem | G02, G09, G14 |

Não executados nesta linha de base: T10, T15/T15-C1, T17, T18 e exit codes de CLI.
T16 fechou em 19 embutidos (6 aceitos / 13 rejeitados); T19 em 21 (8/13). T17
(15 seeds v2, 6/9) não foi rederivado; T18 continua documentalmente divergente (74
casos, 71 com `expect_codes` não vazio) e pertence a G7.

---

## 5. As seis divergências Rust/Python

Reproduzidas exatamente como registradas no D-15AD §7.1, sem correção nem
reinterpretação:

| Caso | Versão | Tipo | Observação |
| --- | --- | --- | --- |
| G05b | v2 | veredito | Rust aceita; Python rejeita. Rust descarta a entrada sem orientação/roles antes do bridge v1; Python valida a evidência duplicada. R-2b conhecido. |
| G02 | v2 | mensagem | Rust: names another manifest entry; Python: is declared more than once. Mesmo veredito R. |
| G04 | v3 | mensagem | Rust: collides with the name or another alias of this entry; Python: already belongs to. O parser Python declara o conjunto local, mas não o alimenta, e cai no dono global. Mesmo código e veredito. |
| G05b | v1 | mensagem | Rust: appears twice in role_evidence; Python: states neither weight_orientation nor tensor_role. Mesmo veredito R. |
| G13 | v2 | mensagem | Rust: names another manifest entry; Python: is declared more than once. Mesmo veredito R. |
| G11 | v1 | mensagem | Rust: declares the same tensor twice; Python: declares it twice. Mesmo veredito R. |

Além dessas, todas as mensagens v1/v2 rejeitadas diferem na apresentação de aspas —
Rust usa aspas duplas de `Debug`, Python usa aspas simples de `repr`. A diferença está
registrada em `message_dialect_note` e **não foi colapsada**. O alvo D4 usa JSON
canônico com aspas duplas.

Assimetrias estruturais preservadas: v3 ignora `role_evidence` para identidade; v1
deriva aliases de `role_evidence` quando `aliases` está vazio e v2/v3 não derivam; v2
usa bridge v1 para algumas entradas e descarta entradas sem orientação/roles; v3
rejeita self e intra com `v3.schema.duplicate_alias`; v1/v2 aceitam self e deduplicam
intra; v3 rejeita nome duplicado com `v3.schema.duplicate_name`.

---

## 6. Cadeia de proveniência do checkpoint

| Marco | Data | Evidência | O que prova |
| --- | --- | --- | --- |
| Download original | 2026-11-16 | P0-4J §2: `curl` direto de `EleutherAI/pythia-70m-deduped` @ `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` para `%TEMP%\hpsi-p04j-pythia70m`; 166 029 852 B; SHA-256 `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`; sem cliente Hugging Face; `~/.cache/huggingface` inexistente | existência e identidade na origem |
| Hash antes/depois | 2026-11-16 17:37 / 17:56 UTC | `.tmp-phase4/phaseV3N/40-hashes-before.txt` e `48-hashes-final.txt`, ambos com o caminho absoluto e o SHA-256 esperado; 5/5 artefatos idênticos | identidade criptográfica estável na fase |
| Uso documentado | 2026-11-16 → 2026-11-18 | P0-4K (presente, hash reconferido), P0-4R (167 MB), P0-4S §2.1 (aberto em leitura no caminho canônico) | disponibilidade até 18/11 |
| Ausência registrada | 2026-12-04 | D-15AD: golden v3 falha; Rust e Python apontam o caminho ausente | indisponibilidade material |
| Ausência verificada | 2026-12-05 | D-15AE: arquivo **e** diretório pai ausentes; busca limitada sem cópia autenticada | indisponibilidade atual nesta máquina |

**O que não se afirma:** causa, data ou agente responsável pela perda do arquivo. Os
registros locais não documentam movimentação nem remoção. A Lixeira do usuário não
contém item correspondente; a Lixeira de sistema não é acessível; a configuração de
Storage Sense é apenas indício circunstancial. Nenhuma dessas observações identifica
autoria ou momento da perda.

**Condição de retomada da proveniência:** disponibilização do arquivo original e
validação do SHA-256 esperado. Nome e tamanho isolados **não** são suficientes.

---

## 7. Matriz das decisões do proprietário

Preservadas de D-15AA e D-15Z revisão 01, sem reabertura:

| Seq. | ID original | Decisão | `OWNER_DECISION` | `EXECUTION_AUTHORIZATION` | `IMPLEMENTATION_AUTHORIZATION` | Residual |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | `D1-A` | garantia limitada à admissão documental | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | R-2c `OPEN` |
| D2 | `DEC-INTRA` / `INTRA-3` | assimetria intra-entrada documentada, sem mudança de runtime | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | R-2b `OPEN` |
| D3 | `D4` — template | mensagem sem `{alias_entry}: `; código `v3.schema.duplicate_alias` | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | texto não executado |
| D4 | `CONV-EQUIV` | equivalência somente em `T15-C1`; sem conversor de produção | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | `T15-C1` não executado |
| D5 | `R-2a` — alternativa A | preservar self-alias em v1 | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | R-2a `OPEN` |
| D6 | `D6-B` | segunda reconciliação local, somente leitura | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` na D-15AA; **executada em leitura na D-15AB sob autorização própria** | `NOT_AUTHORIZED` | 21 manifests locais; sem cobertura externa |

Template D4 confirmado, literal:

```text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
```

Estado residual: `R-2 OPEN`, `R-2a OPEN` (alternativa A, risco preservado), `R-2b OPEN`
(`INTRA-3` documenta, não resolve), `R-2c OPEN` (API pública fora de `D1-A`),
`B3.6 BLOCKED`. Nenhuma decisão é lida como autorização de implementação.

---

## 8. Critérios verificáveis de retomada

### 8.1 Retomar G0

Todos os itens abaixo são necessários e verificáveis:

1. o arquivo `model.safetensors` está presente e legível no caminho declarado, e o
   diretório pai existe;
2. `Get-FileHash -Algorithm SHA256` produz exatamente
   `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`;
3. o tamanho é exatamente `166 029 852` bytes;
4. a proveniência e a revisão `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` estão
   documentadas e conferem com o registro de 16/11;
5. os testes afetados (`manifest_v3` Rust; `test_manifest_v3.py`,
   `test_manifest_v3_fixtures.py` Python) são executados com o artefato real, **sem**
   substituir o fixture por dados sintéticos ou adaptar expectativas;
6. existe autorização específica para essa reexecução; sem ela, o resultado continua
   `BLOCKED_EXTERNAL_FIXTURE`.

Critério de aceitação: o golden v3 fecha e T16/T17/T19 e Rust 5+22 / Python 8+18
fecham com os mesmos números, sem edição de fixture histórica.

### 8.2 Retomar G2

G0 aceito **não** libera G2 automaticamente. Exige-se:

1. revisão do resultado completo G0/G1, com esta matriz atualizada após G0 fechar;
2. reconciliação documentada das seis divergências (ou decisão explícita de preservá-las
   como residual, como em R-2b);
3. verificação dos critérios e dependências de G2 no D-15AC §9.3 e §11.2 — em especial
   `G1 aceito`, `OD-01` resolvida (envelope do template) e os arquivos nomeados;
4. autorização explícita do proprietário para a nova etapa, nomeando o gate e o escopo;
5. ausência de alteração pendente em código/fixture que contamine o baseline.

### 8.3 B3.6

Permanece `BLOCKED` até o fechamento formal dos gates pertinentes e autorização
específica. O D-15AC recomenda explicitamente **não** liberar B3.6 (OD-10 contraditória
não foi tomada). Nenhuma consolidação altera esse estado.

---

## 9. Limitações

1. Esta etapa é documental. Nenhum teste, build, CLI ou fuzz foi executado; os
   resultados são transcritos de D-15AD e D-15AB, e os artefatos foram apenas lidos e
   hasheados.
2. G0 permanece bloqueado por dependência externa; a matriz não pode ser promovida a
   `PASS` sem o arquivo real.
3. T17 não foi rederivado e T18 continua pendente de G7; o D-15AD os registra como
   limitação, não como resultado.
4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é
   afirmada.
5. A busca do D-15AE foi limitada ao escopo autorizado; não varreu o disco inteiro, não
   acessou a Lixeira de sistema e não consultou journal forense. A ausência é local e
   delimitada, não universal.
6. A proveniência cobre o que os registros locais mostram; causa, data e agente da
   perda permanecem desconhecidos.
7. Um arquivo não pode conter o hash integral de si mesmo; a ficha de integridade
   abaixo registra o hash do corpo e o hash integral é informado no encerramento.

---

## 10. Veredito

### 10.1 O que foi demonstrado

- G1 está completo no escopo autorizado: 3 fixtures, 4 runners, 8 testes Rust, 16
  testes Python, 21/21 manifests D6-B concordantes e hashes íntegros.
- O checkpoint existiu com a identidade esperada em 16/11 e foi usado até 18/11.
- Os seis documentos-fonte estão presentes, íntegros e coerentes entre si.
- As seis divergências Rust/Python estão documentadas e reproduzidas.

### 10.2 O que foi apenas observado

- A ausência do arquivo e do diretório pai em 04–05/12.
- A ausência de item correspondente na Lixeira do usuário e de cópia autenticada nos
  locais plausíveis.
- Indícios circunstanciais de limpeza de temporários (Storage Sense e idade dos
  diretórios), sem prova de causa.

### 10.3 O que permanece inconclusivo

- Causa, data e agente da indisponibilidade do fixture.
- Paridade Rust/Python integral (seis divergências e diferença de aspas).
- T17 e T18.

### 10.4 O que está bloqueado por dependência externa

- G0 e o golden v3.
- Qualquer reexecução que dependa do checkpoint.

### 10.5 O que depende de autorização futura

- G2–G9, D6-B rerun, conversor `T15-C1`, implementação D1–D7, auditoria independente e
  eventual liberação de B3.6.
- Fechamento de R-2, R-2a, R-2b ou R-2c.

**D-15AF está concluída como consolidação documental.** Isso não altera o estado de
autorização do projeto: G0 segue bloqueado, G1 segue completo com divergências
registradas, R-2 e seus residuais seguem abertos e B3.6 segue bloqueado.

---

## Anexo A — Ficha de integridade documental

| Campo | Valor |
| --- | --- |
| Bytes do corpo (todo o texto acima deste anexo) | 20 364 |
| Linhas do corpo | 297 |
| SHA-256 do corpo | `b990d28302f90dbed665e75eaa0bf48fca2d07b19f868b88fe2b80de794beca6` |
| Artefatos novos além deste relatório | nenhum |
| SHA-256 integral do arquivo final | medido após o fechamento; informado no encerramento |

**Verificação:** o corpo é este arquivo sem o Anexo A; para reproduzir o hash, remova
deste ponto até o fim e meça os bytes restantes. Nota de auto-referência: um arquivo não
pode conter o hash integral de si mesmo sem alterar o próprio hash, por isso o valor
integral é informado no encerramento, como nos relatórios predecessores.

**Fontes efetivamente consultadas:** os seis documentos do §2 — D-15AD §5–§7 e §10,
D-15AB §1, §3–§9, D-15AC §9.1, §9.3, §11.2, §12.3 e §13, D-15AA §1–§6 e Anexo A,
D-15Z revisão 01 §2–§6 e D-15AE integral —, além dos hashes remedidos dos sete
artefatos G1 e da fixture histórica `identity_alias_cases.json`.
