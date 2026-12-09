# D-15AH — Errata documental da consolidação D-15AF

- **Data:** 2026-12-05 (America/Sao_Paulo)
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Objeto da errata:** `docs/audits/2026-12-05-hpsi-d15af-evidence-consolidation-and-resumption-plan.md`
- **Origem dos achados:** `docs/audits/2026-12-05-hpsi-d15ag-independent-d15af-audit.md`
- **Natureza:** errata documental. Nenhum predecessor foi alterado. Nenhum teste, build, CLI,
  fuzz, download, fixture ou operação remota foi executado.
- **Status:** `DOCUMENTARY_ERRATA_RECORDED`
- **D-15AF:** `UNCHANGED`
- **D-15AG:** `UNCHANGED`
- **Implementação de produção:** `NOT_AUTHORIZED`
- **G2–G9:** `NOT_EXECUTED`

```
G0_STATUS: BLOCKED_EXTERNAL_FIXTURE
G1_STATUS: COMPLETE_WITH_RECORDED_DIVERGENCES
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

**Veredito:** os nove achados F-01 a F-09 do D-15AG estão endereçados nesta errata. O
D-15AF permanece **byte a byte inalterado**; esta é uma camada documental separada, com
correções de redação, precisão, offsets e rastreabilidade. Nenhum gate é promovido,
nenhum risco é fechado, nenhuma decisão pendente é declarada tomada e nenhuma
autorização é ampliada.

---

## 0. Sumário executivo

| Achado | Severidade no D-15AG | Correção nesta errata | Estado |
| --- | --- | --- | --- |
| F-01 | Moderada | separa template literal aprovado, comportamento observado e envelope `OD-01` pendente | `RESOLVIDO_DOCUMENTALMENTE` |
| F-02 | Baixa | remove "OD-10 contraditória"; registra decisão pendente e recomendação | `RESOLVIDO_DOCUMENTALMENTE` |
| F-03 | Moderada | recalcula bytes, offsets, delimitador e hashes do corpo e do Anexo A | `RESOLVIDO_DOCUMENTALMENTE` |
| F-04 | Baixa | completa fontes por categoria, sem atribuição cruzada | `RESOLVIDO_DOCUMENTALMENTE` |
| F-05 | Baixa | substitui "reproduzidas" por classificação precisa | `RESOLVIDO_DOCUMENTALMENTE` |
| F-06 | Baixa | substitui "167 MB" por bytes exatos e unidades explícitas | `RESOLVIDO_DOCUMENTALMENTE` |
| F-07 | Baixa | separa exit codes G0, caso v3 e matriz dedicada G7 | `RESOLVIDO_DOCUMENTALMENTE` |
| F-08 | Baixa | separa evento, relatório, primeira evidência e ausência atual; declara limite de âncora | `RESOLVIDO_DOCUMENTALMENTE` |
| F-09 | Baixa | atribui 21/21 ao D-15AB e qualifica a reexecução G1 | `RESOLVIDO_DOCUMENTALMENTE` |

"Resolvido documentalmente" significa que a leitura correta está registrada nesta
errata. **Não** significa que o D-15AF foi editado, que os testes foram executados ou
que o estado dos gates mudou.

---

## 1. Baseline e integridade

### 1.1 Estado Git

| Item | Início desta errata | Fim desta errata |
| --- | --- | --- |
| Repositório | `C:/Users/lucas/HPSI` | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `feat/hpsi-v0.2-p0-4-smollm2-t0` (inalterada) |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 | 0 |
| Rastreados modificados | 0 | 0 |
| Não rastreados | 107 | 108 (107 + esta errata) |
| Stash | 0 | 0 |
| Commit criado | NÃO | NÃO |
| Operação remota | NENHUMA | NENHUMA |

As 107 entradas iniciais são as 106 registradas no fechamento do D-15AG mais o próprio
D-15AG. O único caminho novo desta etapa é esta errata.

### 1.2 Objeto e origem

Os dois arquivos foram medidos antes da redação e reconferidos após a escrita.

| Arquivo | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AF (objeto) | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | inalterado |
| D-15AG (origem) | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | inalterado |

Os dois valores coincidem com os registrados no encerramento do D-15AF e do D-15AG. Não
houve edição retroativa nesta etapa.

### 1.3 Fontes medidas

| # | Documento | Bytes | SHA-256 |
| ---: | --- | ---: | --- |
| 1 | `docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md` | 70 582 | `c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110` |
| 2 | `docs/audits/2026-12-04-hpsi-d15ad-g0-g1-characterization.md` | 21 099 | `2c5f29a7a3932e5a5c7a89065a80ffb745fccbb16dfc6ea31d0771091d697ded` |
| 3 | `docs/audits/2026-12-04-hpsi-d15ae-g0-fixture-reconciliation.md` | 12 582 | `f8954f2d45208a5e1b51d0f8b0b1b0d6139fc5fe1326b1e8f119d92ebe26fa27` |
| 4 | `docs/audits/2026-12-04-hpsi-d15ab-d6b-local-manifest-reconciliation.md` | 31 772 | `3a71c78ed77247c12a4b170b58f69c91b57331c35c2089d274a394e96c9167b2` |
| 5 | `docs/audits/2026-12-04-hpsi-d15aa-owner-decisions-record.md` | 19 082 | `99ec9f605f0a8fb1b26073b182460c9ad39249dd33c115e85125994785ba4ce1` |
| 6 | `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md` | 8 561 | `d14323a14286652fb894b1f9b6c6c31301aabe8b144eceaa5a842b8719bd6958` |
| 7 | `docs/audits/2026-12-05-hpsi-d15af-evidence-consolidation-and-resumption-plan.md` | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` |
| 8 | `docs/audits/2026-12-05-hpsi-d15ag-independent-d15af-audit.md` | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` |

Todos os oito arquivos foram lidos e medidos. Os seis primeiros mantêm os hashes já
registrados no D-15AF §2; os dois últimos são objeto e origem desta errata.

---

## 2. Regras desta errata

1. **O D-15AF não é editado.** O texto original é citado literalmente no local de cada
   achado; a correção é registrada apenas nesta errata. Não há substituição, remoção ou
   reescrita no arquivo auditado.
2. **Nenhum valor de gate é alterado.** G0 continua `BLOCKED_EXTERNAL_FIXTURE`, G1
   continua `COMPLETE_WITH_RECORDED_DIVERGENCES`, G2–G9 continuam `NOT_EXECUTED`, R-2 e
   residuais continuam `OPEN` e B3.6 continua `BLOCKED`.
3. **Nenhuma decisão pendente é declarada tomada.** Em especial, `OD-01` e `OD-10`
   continuam pendentes; a errata apenas descreve corretamente esse estado.
4. **Nenhuma execução é alegada.** Esta etapa não executou `cargo test`, `pytest`, CLI,
   build, fuzz ou benchmark; não baixou modelo; não criou fixture sintética; não fez
   `git add`, commit, push, merge, rebase, tag, release ou deploy.
5. **Precedência documental.** Onde o D-15AF divergir desta errata, prevalece a leitura
   corrigida registrada aqui, sem que isso altere o arquivo original. O D-15AG permanece
   a auditoria de origem e não é reescrito.

---

## 3. Correções por achado

### F-01 — Envelope do template D4 versus `OD-01` (moderada)

**Local no D-15AF:** §7, tabela de decisões, linha D3, coluna "Decisão".

**Texto original, literal:**

```text
| D3 | `D4` — template | mensagem sem `{alias_entry}: `; código `v3.schema.duplicate_alias` | `APPROVED_2026-12-04` | `NOT_AUTHORIZED` | `NOT_AUTHORIZED` | texto não executado |
```

**Defeito.** A linha apresenta "mensagem sem `{alias_entry}: `" como se o envelope
fizesse parte da decisão aprovada. Não faz. O D-15AA §4.3 aprova apenas o **template
literal**, que começa em `alias "…"`. O D-15AC §4.4 registra que o plano **interpreta**
"exato" como mensagem inteira sem prefixo e que, se o proprietário pretendia o envelope
`{alias_entry}: `, isso é a decisão pendente `OD-01`. O D-15AC §11.3 lista `OD-01` como
pendente e encerra: "Nenhuma dessas decisões é tomada por este documento." O próprio
D-15AF §8.2 exige `OD-01` resolvida antes de G2. A redação de §7, portanto, antecipa uma
decisão que o conjunto documental mantém aberta.

**Camadas que devem permanecer separadas:**

| Camada | Conteúdo | Estado |
| --- | --- | --- |
| Decisão normativa | template literal aprovado em D-15AA §4.3, com código `v3.schema.duplicate_alias` | `APPROVED_2026-12-04` |
| Decisão normativa pendente | envelope: mensagem inteira sem prefixo **ou** prefixo `{alias_entry}: ` — `OD-01` | `PENDING`; nenhuma das duas formas aprovada |
| Comportamento observado | diagnósticos v1/v2 existentes usam prefixo de entrada em parte dos casos; o template literal aprovado não contém prefixo | observação documental, não decisão |
| Preferência técnica | o plano D-15AC §4.4 recomenda mensagem inteira, sem prefixo | recomendação, não aprovação |

**Correção.** A linha D3 deve ser lida como:

```text
template literal aprovado (D-15AA §4.3); código `v3.schema.duplicate_alias`; o envelope — mensagem inteira sem prefixo versus prefixo `{alias_entry}: ` — é a decisão pendente `OD-01` (D-15AC §4.4 e §11.3), não aprovada e exigida antes de G2.
```

**Escopo.** Não se reabre D3 e não se altera o template literal. A correção apenas
impede que a preferência do plano ou uma leitura de implementação seja convertida em
decisão do proprietário. `OD-01` continua bloqueando G2 conforme D-15AF §8.2.

**Rastreabilidade:** D-15AG F-01; D-15AA §4.3; D-15AC §4.4 e §11.3; D-15AF §7 e §8.2.

---

### F-02 — "OD-10 contraditória" (baixa)

**Local no D-15AF:** §8.3.

**Texto original, literal:**

> O D-15AC recomenda explicitamente **não** liberar B3.6 (OD-10 contraditória não foi tomada). Nenhuma consolidação altera esse estado.

**Defeito.** O D-15AC não qualifica `OD-10` como contraditória. A tabela do §11.3 diz,
literalmente:

```text
| OD-10 | Liberar B3.6? | Não; B3.6 continua `BLOCKED` e exige etapa própria. | G9 |
```

e, logo abaixo:

> **Nenhuma dessas decisões é tomada por este documento.**

A palavra "contraditória" não tem apoio documental e desloca a razão do bloqueio: B3.6
está bloqueado porque a liberação não foi decidida e exige etapa própria, não porque
haja contradição.

**Correção.** Substituir a frase por:

> O D-15AC registra `OD-10` como decisão pendente do proprietário, com recomendação "Não; B3.6 continua `BLOCKED` e exige etapa própria". Nenhuma decisão pendente foi tomada por esse documento, e nenhuma consolidação altera esse estado.

**Escopo.** B3.6 permanece `BLOCKED`; a errata não interpreta a recomendação como
decisão e não abre caminho para liberação.

**Rastreabilidade:** D-15AG F-02; D-15AC §11.3; D-15AF §8.3.

---

### F-03 — Ficha de integridade do corpo incorreta (moderada)

**Local no D-15AF:** Anexo A, campos "Bytes do corpo (todo o texto acima deste anexo)",
"Linhas do corpo" e "SHA-256 do corpo", além do parágrafo "Verificação".

**Texto original, literal (campos):**

```text
| Bytes do corpo (todo o texto acima deste anexo) | 20 364 |
| Linhas do corpo | 297 |
| SHA-256 do corpo | `b990d28302f90dbed665e75eaa0bf48fca2d07b19f868b88fe2b80de794beca6` |
```

**Texto original, literal (verificação):**

> **Verificação:** o corpo é este arquivo sem o Anexo A; para reproduzir o hash, remova deste ponto até o fim e meça os bytes restantes.

**Defeito.** Os três valores misturam unidades e objetos diferentes:

- `20 364` é o **índice de caractere** do delimitador `\n---\n\n## Anexo A` no texto
  decodificado em UTF-8, não o tamanho do corpo em bytes;
- `b990d283…` é o SHA-256 dos **primeiros 20 364 bytes** do arquivo, um corte que
  termina 427 bytes antes do fim do corpo — não é o hash do corpo;
- `297` é a contagem de **linhas não vazias** do corpo, não a contagem de linhas físicas
  ou de conteúdo.

O corpo real tem 20 791 bytes sem o newline que abre o delimitador, ou 20 792 bytes
incluindo esse newline. A medição completa, com delimitador, offsets, inclusão/exclusão
e método, está na §4. O hash integral do D-15AF (`34e6b406…`) está correto e não é
afetado.

**Correção.** A ficha do Anexo A deve ser lida como:

```text
| Bytes do corpo (bytes [0, 20 791), sem o LF que abre o delimitador) | 20 791 |
| Bytes do corpo incluindo o LF que abre o delimitador (bytes [0, 20 792)) | 20 792 |
| Linhas de conteúdo do corpo | 377 |
| Linhas não vazias do corpo | 297 |
| SHA-256 do corpo (20 791 B, sem o LF) | `b484dae73300b16641febd897faae28ed3d3145e2d9d277b6c007dbaf0e8c169` |
| SHA-256 do corpo + LF (20 792 B) | `b9b15e6bed814346e689416cfca3ec2e1d7867012b34641740160c984a9c6cf7` |
```

E a instrução de reprodução deve ser:

> Meça os bytes anteriores ao LF que abre o delimitador `\n---\n\n## Anexo A`, no offset
> zero-based 20 791, sem incluir esse LF. Para a variante com newline, inclua o byte
> 20 791 e pare em 20 792.

**Escopo.** A conclusão da consolidação não depende da ficha; o hash integral permanece
válido. A correção restaura a reprodutibilidade e não altera o arquivo.

**Rastreabilidade:** D-15AG F-03 e §1.2; medição byte a byte registrada na §4 desta
errata.

---

### F-04 — Lista de fontes efetivamente consultadas incompleta (baixa)

**Local no D-15AF:** Anexo A, parágrafo "Fontes efetivamente consultadas".

**Texto original, literal:**

> **Fontes efetivamente consultadas:** os seis documentos do §2 — D-15AD §5–§7 e §10, D-15AB §1, §3–§9, D-15AC §9.1, §9.3, §11.2, §12.3 e §13, D-15AA §1–§6 e Anexo A, D-15Z revisão 01 §2–§6 e D-15AE integral —, além dos hashes remedidos dos sete artefatos G1 e da fixture histórica `identity_alias_cases.json`.

**Defeito.** A lista omite seções efetivamente usadas pelo D-15AF: D-15AD §2.3
(verificação cruzada de hashes) e §4.1 (contagens de linhas das fixtures); D-15AC
§4.4/§11.3 (origem de `OD-01`/`OD-10`, usadas em §7 e §8) e §1.3 (contagem T18/74). A
trilha de auditoria fica incompleta e algumas afirmações não têm seção-fonte explícita.
A correção não deve atribuir a uma fonte o que ela não contém.

**Correção.** Substituir a lista pelo registro por categoria da §5 desta errata. Em
resumo, a ficha corrigida deve citar:

| Categoria | Itens |
| --- | --- |
| Fontes primárias | D-15AD §1–§10, com §2.3, §4.1, §5.1, §5.4, §6.1, §7.1, §7.2, §7.3 e §10; D-15AE §1–§10, com §3, §5, §6.1 e §6.2; D-15AC §1.2, §1.3, §4.4, §6.1–§6.3, §9.1, §9.3, §11.2, §11.3, §12.3 e §13; D-15AB §1–§9, com §2.2, §5.2, §5.3, §5.4 e §7; D-15AA §1–§6, §4.3 e Anexo A; D-15Z revisão 01 §1–§6, com §1.1 |
| Predecessoras referenciadas | D-15Q, D-15R, D-15S, D-15T, D-15U, D-15V, D-15W, D-15X, D-15Y, D-15Z original e P0-4J/P0-4K/P0-4R/P0-4S — **somente como citadas** por D-15AD/D-15AE; não relidas nesta errata |
| Artefatos de teste | os sete artefatos G1 do D-15AD §6.1 e a fixture histórica `identity_alias_cases.json`, com bytes e SHA-256 |
| Evidência histórica | `.tmp-phase4/phaseV3N/40-hashes-before.txt`, `.tmp-phase4/phaseV3N/48-hashes-final.txt` e os relatórios de 16–18/11, conforme a linha do tempo do D-15AE §6.1 |

**Escopo.** A correção é de rastreabilidade. Não se afirma que esta errata releu as
predecessoras listadas apenas como referência; a §5 distingue o que foi consultado
diretamente do que é citação herdada.

**Rastreabilidade:** D-15AG F-04; D-15AD §2.3 e §4.1; D-15AC §1.3, §4.4 e §11.3;
D-15AF Anexo A.

---

### F-05 — "Reproduzidas" pode sugerir execução (baixa)

**Locais no D-15AF:** §5 (título e primeira frase), G1-08 e §10.1.

**Texto original, literal:**

> ## 5. As seis divergências Rust/Python
>
> Reproduzidas exatamente como registradas no D-15AD §7.1, sem correção nem reinterpretação:

```text
| G1-08 | Seis divergências Rust/Python | registradas e reproduzidas na §5 | `PASS_EVIDENCE` (documentação) |
```

> As seis divergências Rust/Python estão documentadas e reproduzidas.

**Defeito.** O D-15AF §9.1 declara que nenhum teste foi executado. As seis divergências
foram **transcritas** do D-15AD §7.1 e **conferidas** contra o array `divergences` da
fixture. Não houve reexecução de Rust ou Python. "Reproduzidas", sem qualificador, pode
ser lido como reprodução experimental.

**Correção.** Usar a seguinte classificação, sem ampliar o que foi feito:

| Classificação | Aplicação nesta linhagem documental |
| --- | --- |
| Executada nesta etapa | nenhuma execução de teste; nem o D-15AF nem esta errata executaram G0/G1 |
| Verificada documentalmente | hashes e tamanhos das oito fontes; literais das seis divergências contra D-15AD §7.1 e contra `divergences` da fixture; contagens de linhas e offsets |
| Transcrita | resultados G0/G1 do D-15AD §5.1/§5.2 e a tabela 21 manifests do D-15AB §5.2/§5.3 |
| Não reproduzida | as seis divergências não foram reexecutadas; T17 e T18 não foram rederivados; a matriz dedicada de exit codes G7 não foi executada |

**Escopo.** As frases corrigidas passam a ser: "transcritas do D-15AD §7.1 e conferidas
documentalmente contra a fixture" (§5), "registradas e verificadas documentalmente"
(G1-08) e "documentadas e conferidas documentalmente" (§10.1). A classificação
`PASS_EVIDENCE` de G1-08 permanece, porque se refere à documentação, não a execução.

**Rastreabilidade:** D-15AG F-05; D-15AF §5, G1-08, §9.1 e §10.1; D-15AD §7.1.

---

### F-06 — "P0-4R (167 MB)" (baixa)

**Local no D-15AF:** §6, linha "Uso documentado".

**Texto original, literal:**

```text
| Uso documentado | 2026-11-16 → 2026-11-18 | P0-4K (presente, hash reconferido), P0-4R (167 MB), P0-4S §2.1 (aberto em leitura no caminho canônico) | disponibilidade até 18/11 |
```

**Defeito.** O valor exato documentado no D-15AE §6.1 é `166 029 852` bytes. "167 MB"
não corresponde a nenhuma das duas convenções usuais:

| Representação | Valor |
| --- | ---: |
| Bytes exatos | 166 029 852 B |
| MB decimal (10⁶ B) | 166,029852 MB |
| MiB binário (2²⁰ B) | 158,33840560913086 MiB |
| Arredondamento decimal para inteiro | 166 MB, não 167 MB |

A linha perde precisão em uma cadeia de proveniência que, fora isso, é exata, e mistura
a unidade "MB" com um valor que não é 167 em nenhuma convenção.

**Correção.** Substituir "P0-4R (167 MB)" por:

> P0-4R (166 029 852 bytes; ≈166,03 MB decimal; ≈158,34 MiB)

**Escopo.** Não se altera o tamanho do checkpoint nem o critério de retomada do D-15AF
§8.1, que já usa `166 029 852` bytes. A correção apenas elimina a ambiguidade de unidade.

**Rastreabilidade:** D-15AG F-06; D-15AE §6.1; D-15AF §6 e §8.1.

---

### F-07 — Exit codes entre G0-06/G0-07 e G0-09 (baixa)

**Locais no D-15AF:** §3, G0-09, e §4.2.

**Texto original, literal:**

```text
| G0-09 | Testes não executados nesta linha de base | T10, T15/T15-C1, T17, T18 e exit codes de CLI (G7) | `NOT_EXECUTED` |
```

> Não executados nesta linha de base: T10, T15/T15-C1, T17, T18 e exit codes de CLI.

**Defeito.** O D-15AD §5.1 registra que o G0-P3 teve 4 falhas, e uma delas é
explicitamente "CLI exit codes" — portanto um caso de exit code **executou** dentro da
suíte v3 e falhou por dependência do fixture. Ao mesmo tempo, o D-15AD §5.4 diz "exit
codes de CLI: G7" entre os não executados. O D-15AF reproduz as duas informações sem
separar três objetos distintos: (a) os exit codes dos comandos G0; (b) o caso de exit
code dentro da suíte v3; (c) a matriz dedicada de contrato de exit codes do G7.

**Correção.** Separar explicitamente:

| Categoria | Objeto | Estado |
| --- | --- | --- |
| Exit codes dos comandos G0 (harness) | G0-R1 `0`, G0-P1 `0`, G0-P2 `0`, G0-R2 `1`, G0-P3 `1` | documentados no D-15AD §5.1; **não reexecutados** nesta errata |
| Caso de exit code dentro da suíte v3 | uma das 4 falhas do G0-P3, rotulada "CLI exit codes"; executou como caso v3 e falhou pelo fixture ausente | coberto por G0-06/G0-07; **transcrito**, não reexecutado |
| Matriz dedicada de exit codes de CLI (contrato 0/1 e 0/2) | pertence a G7; nenhum teste dedicado foi criado (D-15AD §4.2) | `NOT_EXECUTED` |

A frase corrigida de G0-09 deve dizer "matriz dedicada de exit codes de CLI (G7)",
deixando claro que o caso v3 já executado pertence a G0-06/G0-07.

**Escopo.** Nenhum exit code é reclassificado como aprovado. O caso v3 que rodou
continua falho por fixture; a matriz G7 continua não executada.

**Rastreabilidade:** D-15AG F-07; D-15AD §5.1, §5.4 e §4.2; D-15AF G0-06, G0-07, G0-09
e §4.2.

---

### F-08 — Não-alteração de D-15AD/D-15AE sem âncora anterior (baixa)

**Locais no D-15AF:** §1.2 e §2.

**Texto original, literal:**

> O único caminho novo é este relatório. Nenhum predecessor foi editado.

> **Verificação cruzada de integridade:** os hashes de D-15AC, D-15AB e D-15AA coincidem com os registrados no próprio D-15AD §2.3 (respectivamente `C3488420…`, `3A71C78E…`, `99EC9F60…`), o que confirma que os precursores não foram alterados entre as etapas. D-15AD e D-15AE foram medidos agora e são a referência desta consolidação; D-15Z revisão 01 é um arquivo novo cujo hash integral não é auto-referenciável.

**Defeito.** A cadeia de hashes só é independente para D-15AC, D-15AB, D-15AA e D-15Z
revisão 01. D-15AD e D-15AE são arquivos não rastreados; a primeira medição de seus
hashes é a do próprio D-15AF. Git não detecta alteração em arquivo não rastreado, e a
cadeia de contagens 96 → 104 → 105 → 106 é coerente, mas não é prova criptográfica de
não-alteração. A afirmação "nenhum predecessor foi editado" é mais forte do que a
evidência disponível para esses dois arquivos.

**Correção.** Declarar:

> Nenhuma alteração foi detectada. Para D-15AC, D-15AB, D-15AA e D-15Z revisão 01, a não-alteração é confirmada por âncora de hash anterior. Para D-15AD e D-15AE, não existe âncora anterior; a não-alteração é **inferida por consistência interna e pela cadeia de contagens**, não provada por hash retroativo.

**Tabela de âncoras:**

| Documento | Âncora anterior | Situação |
| --- | --- | --- |
| D-15AC | D-15AD §2.3 registra `C3488420…` | hash atual `c3488420…` confere |
| D-15AB | D-15AD §2.3 e D-15AC §1.2 registram `3A71C78E…` | hash atual `3a71c78e…` confere |
| D-15AA | D-15AD §2.3, D-15AB §2.2, D-15AC §1.2 e D-15Z §1.1 registram `99EC9F60…` | hash atual `99ec9f60…` confere |
| D-15Z rev. 01 | D-15AB §2.2 e D-15AC §1.2 registram `D14323A1…` | hash atual `d14323a1…` confere |
| D-15AD | nenhuma âncora anterior localizada | primeira medição é a do D-15AF (`2c5f29a7…`); não há prova retroativa |
| D-15AE | nenhuma âncora anterior localizada | primeira medição é a do D-15AF (`f8954f2d…`); não há prova retroativa |

**Distinção de datas e evidências (sem inventar logs ou timestamps):**

| Marco | Data | Fonte | O que prova |
| --- | --- | --- | --- |
| Evento de download | 2026-11-16 | P0-4J §2, conforme D-15AE §6.1 | existência e identidade na origem |
| Primeira evidência de hash | 2026-11-16 17:37:03 UTC | `.tmp-phase4/phaseV3N/40-hashes-before.txt` | hash antes da fase |
| Segunda evidência de hash | 2026-11-16 17:56:26 UTC | `.tmp-phase4/phaseV3N/48-hashes-final.txt` | hash depois da fase |
| Uso documentado | 2026-11-17 | P0-4R | uso do arquivo de 166 029 852 B |
| Uso documentado | 2026-11-18 | P0-4S §2.1 | aberto em leitura no caminho canônico |
| Data do relatório D-15AD | 2026-12-04 | D-15AD | registra ausência e falhas do golden v3 |
| Data do relatório D-15AE | 2026-12-04 (execução em 2026-12-05) | D-15AE | reconhece a ausência atual |
| Primeira medição D-15AD/D-15AE | 2026-12-05 | D-15AF §2 | `2c5f29a7…` e `f8954f2d…` |
| Ausência atual | 2026-12-05 | D-15AE | arquivo e diretório pai ausentes |

A data do **evento** (16/11) não é a data do **relatório** (04/12) nem a data da
**primeira medição de hash do próprio relatório** (05/12). Nenhum timestamp é inferido
além dos que constam nos arquivos-fonte.

**Escopo.** A correção não enfraquece a conclusão operacional: o D-15AF continua aceito
como evidência documental, e a ausência de âncora é uma limitação de prova, não um
indício de edição.

**Rastreabilidade:** D-15AG F-08 e §2.2; D-15AD §2.3; D-15AE §6.1; D-15AF §1.2 e §2.

---

### F-09 — Proveniência do 21/21 D6-B (baixa)

**Local no D-15AF:** §4, linha G1-07.

**Texto original, literal:**

```text
| G1-07 | Regressão dos 21 manifests D6-B | 8 aceitos / 13 rejeitados em Rust e Python; 21/21 concordância | `PASS_EVIDENCE` |
```

**Defeito.** O resultado "8 aceitos / 13 rejeitados; 21/21" é a tabela do D-15AB §5.2 e
§5.3:

```text
| 21 manifests | 8 A / 13 R | 8 A / 13 R | 21/21 |
```

O G1 apenas reexecuta os 21 casos embutidos no `identity_corpus_baseline.json`; os
runners G1-R/G1-P registram 2 testes Rust de corpus + 6 de unicidade e 16 testes Python
agregados, sem publicar uma tabela 21/21 própria. A classificação `PASS_EVIDENCE` é
sustentável, mas a origem do número precisa ser atribuída ao D-15AB.

**Correção.** A linha deve ser lida como:

```text
| G1-07 | Regressão dos 21 manifests D6-B | 8 aceitos / 13 rejeitados, 21/21 conforme D-15AB §5.2/§5.3, reexecutados pelos runners G1 sobre o corpus congelado; G1 não publica tabela 21/21 independente | `PASS_EVIDENCE` |
```

**Escopo.** Não se retira o crédito de G1: os runners reexecutam o corpus. A correção
elimina a sugestão de que G1 produziu uma reconciliação independente dos 21 manifests.

**Rastreabilidade:** D-15AG F-09; D-15AB §5.2 e §5.3; D-15AD §5.2; D-15AF G1-07.

---

## 4. Ficha de integridade recalculada do D-15AF (F-03)

### 4.1 Método

1. O arquivo foi lido em modo binário, sem normalização de encoding ou de fim de linha.
2. O delimitador procurado foi a sequência de bytes `\n---\n\n## Anexo A`
   (`0A 2D 2D 2D 0A 0A 23 23 20 41 6E 65 78 6F 20 41`).
3. A sequência ocorre exatamente uma vez e foi localizada no offset zero-based **20 791**:
   o byte 20 791 é o LF (`0A`); `---` ocupa 20 792–20 794; o LF seguinte ocupa 20 795; a
   linha em branco ocupa 20 796; `## Anexo A` começa em 20 797.
4. Foram calculados os SHA-256 de cada recorte com `hashlib.sha256` sobre os bytes
   brutos.
5. As contagens de linhas usam duas convenções explícitas: **linhas de conteúdo** =
   quantidade de terminadores LF; **tokens de `split("\n")`** = linhas de conteúdo + 1
   quando o recorte termina em LF; **linhas não vazias** = tokens com conteúdo após
   `strip()`.
6. O índice de caractere foi obtido por `text.find(delimitador)` sobre a decodificação
   UTF-8, para distinguir índice de caractere de offset de byte.

### 4.2 Delimitador e offsets

| Elemento | Offset zero-based | Bytes |
| --- | ---: | ---: |
| Início do arquivo | 0 | — |
| LF que abre o delimitador | 20 791 | 1 |
| `---` | 20 792–20 794 | 3 |
| LF após `---` | 20 795 | 1 |
| Linha em branco | 20 796 | 1 |
| `## Anexo A` | 20 797–20 806 | 10 |
| Fim do arquivo | 21 884 | — |

O delimitador tem 16 bytes e começa no offset 20 791. O Anexo A, a partir do título,
ocupa `[20 797, 21 884)`.

### 4.3 Recortes, bytes e hashes

| Recorte | Intervalo de bytes | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Arquivo integral | `[0, 21 884)` | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` |
| Corpo sem o LF do delimitador | `[0, 20 791)` | 20 791 | `b484dae73300b16641febd897faae28ed3d3145e2d9d277b6c007dbaf0e8c169` |
| Corpo incluindo o LF do delimitador | `[0, 20 792)` | 20 792 | `b9b15e6bed814346e689416cfca3ec2e1d7867012b34641740160c984a9c6cf7` |
| Anexo A a partir do título | `[20 797, 21 884)` | 1 087 | `cddd3f9eb3667899ea509d7604bebf2a608fcc68952b76cee65ab110cd72b3d6` |
| Anexo A incluindo a linha em branco anterior | `[20 796, 21 884)` | 1 088 | `e537c277a85c795cd6aa1ce9c5c1f56ffc2a4ddc900db2273cd08d9aa4538db7` |
| Primeiros 20 364 bytes (corte incorreto) | `[0, 20 364)` | 20 364 | `b990d28302f90dbed665e75eaa0bf48fca2d07b19f868b88fe2b80de794beca6` |

### 4.4 Contagens de linhas

| Recorte | Linhas de conteúdo | Tokens de `split("\n")` | Linhas não vazias |
| --- | ---: | ---: | ---: |
| Corpo `[0, 20 791)` | 377 | 378 | 297 |
| Anexo A `[20 797, 21 884)` | 19 | 20 | 16 |
| Arquivo integral | 399 | 400 | 314 |

A ficha original rotulava "Linhas do corpo: 297" sem dizer que era linhas **não
vazias**. O valor 377 é a contagem de linhas de conteúdo; 378 é o número de tokens de
`split`, porque o corpo termina em LF.

### 4.5 O que 20 364 e `b990d283…` realmente são

- `20 364` é o índice de caractere do delimitador no texto decodificado em UTF-8: há
  20 364 caracteres antes dele. O offset de byte correspondente é 20 791, porque 20 364
  caracteres ocupam 20 791 bytes nesse trecho.
- Os primeiros 20 364 **bytes** decodificam para 19 955 caracteres; ou seja, o corte de
  20 364 bytes termina no meio de um caractere multibyte e não coincide com o fim do
  corpo.
- `b990d283…` é o SHA-256 exato desse corte de 20 364 bytes. Ele termina 427 bytes antes
  do fim do corpo (`20 791 − 20 364 = 427`) e, por isso, não pode ser o hash do corpo.
- O corpo real é `b484dae7…` (20 791 B) ou `b9b15e6b…` (20 792 B, com o LF).

### 4.6 Ficha corrigida

| Campo | Valor |
| --- | --- |
| Bytes do corpo (sem o LF do delimitador) | 20 791 |
| Bytes do corpo (com o LF do delimitador) | 20 792 |
| Linhas de conteúdo do corpo | 377 |
| Linhas não vazias do corpo | 297 |
| SHA-256 do corpo (20 791 B) | `b484dae73300b16641febd897faae28ed3d3145e2d9d277b6c007dbaf0e8c169` |
| SHA-256 do corpo + LF (20 792 B) | `b9b15e6bed814346e689416cfca3ec2e1d7867012b34641740160c984a9c6cf7` |
| Bytes do Anexo A (a partir do título) | 1 087 |
| SHA-256 do Anexo A | `cddd3f9eb3667899ea509d7604bebf2a608fcc68952b76cee65ab110cd72b3d6` |
| Bytes do arquivo integral | 21 884 |
| SHA-256 integral | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` |

**Regra de reprodução:** para o corpo sem newline, leia `[0, 20 791)`; para o corpo com
newline, leia `[0, 20 792)`. Não use índice de caractere como tamanho em bytes.

---

## 5. Fontes efetivamente consultadas (correção F-04)

Esta seção registra o que esta errata consultou diretamente e o que é citação herdada.
Não há atribuição cruzada: um documento não é listado como fonte de um fato que ele não
contém.

### 5.1 Fontes primárias consultadas diretamente

| Documento | Seções usadas | Uso |
| --- | --- | --- |
| D-15AD | §1–§10, com §2.3, §4.1, §5.1, §5.2, §5.4, §6.1, §7.1, §7.2, §7.3 e §10 | resultados G0/G1, hashes dos precursores, contagens de fixtures, exit codes e divergências |
| D-15AE | §1–§10, com §3, §5, §6.1 e §6.2 | proveniência, tamanho exato, hash histórico e ausência atual |
| D-15AC | §1.2, §1.3, §4.4, §6.1–§6.3, §9.1, §9.3, §11.2, §11.3, §12.3 e §13 | `OD-01`, `OD-10`, template D4, critérios de G0/G2 e T18 |
| D-15AB | §1–§9, com §2.2, §5.2, §5.3, §5.4 e §7 | 21 manifests, 8 A / 13 R, 21/21 e divergências cosméticas |
| D-15AA | §1–§6, §4.3 e Anexo A | decisão D3 e template literal |
| D-15Z revisão 01 | §1–§6, com §1.1 | matriz de decisões e hash de D-15AA |

### 5.2 Predecessoras referenciadas, não relidas nesta errata

D-15Q, D-15R, D-15S, D-15T, D-15U, D-15V, D-15W, D-15X, D-15Y, D-15Z original e os
relatórios P0-4J/P0-4K/P0-4R/P0-4S aparecem nesta errata **somente** como citação
herdada de D-15AD/D-15AE. Esta errata não as reabriu nem mediu seus hashes; portanto não
atribui a elas nenhuma afirmação que não esteja no texto que as cita.

### 5.3 Artefatos de teste

Os sete artefatos G1 e a fixture histórica foram remedidos no D-15AF e reconferidos no
D-15AG; esta errata usa os valores já conferidos, sem reexecutar os runners:

| Artefato | Bytes | SHA-256 |
| --- | ---: | --- |
| `tests/fixtures/identity_uniqueness_cases.json` | 207 302 | `7867e93e1bcabb939407044ef8189d3dc944071248f122f6ace6ad651d09cd88` |
| `tests/fixtures/identity_message_encoding_cases.json` | 3 065 | `1a7474fcbd4cf388c5e4cc53ce516748b52a47c0d3d311e1d78612e9e180f180` |
| `tests/fixtures/identity_corpus_baseline.json` | 13 273 | `f32a67faf733adf64c223f0a8628062e295be50c59f52a432475580bf825011e` |
| `crates/hpsi-ops/tests/identity_uniqueness.rs` | 9 575 | `3dc11100d517b33d42f8748952e8f303a511d89c6991f2fbf467166a7377c8d5` |
| `crates/hpsi-ops/tests/identity_corpus_baseline.rs` | 3 978 | `2a71b7010f46526059827612357290ca5856a28d528757f738afff872f321133` |
| `tests/test_identity_uniqueness.py` | 7 290 | `faaf44a82b180b313275985e56a59ec63f28245a5c27690e157a3ab58a5c56e4` |
| `tests/test_identity_corpus_baseline.py` | 2 933 | `e73782540a329290e43ac41cee9cf6aaad9747679e247f4d4596f9b12b7fcc05` |
| `tests/fixtures/identity_alias_cases.json` (histórica) | 15 571 | `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` |

### 5.4 Evidência histórica

| Evidência | Data | Uso |
| --- | --- | --- |
| `.tmp-phase4/phaseV3N/40-hashes-before.txt` | 2026-11-16 17:37:03 UTC | hash do checkpoint antes da fase |
| `.tmp-phase4/phaseV3N/48-hashes-final.txt` | 2026-11-16 17:56:26 UTC | hash do checkpoint depois da fase |
| Relatórios de 16–18/11 citados no D-15AE §6.1 | 2026-11-16 a 2026-11-18 | existência e uso documentados |

Essas evidências provam existência e identidade **históricas**; não provam
disponibilidade atual e não identificam causa, data ou agente da perda.

---

## 6. Classificação consolidada de execução e proveniência

| Item | Executado nesta errata | Verificado documentalmente | Transcrito | Não reproduzido |
| --- | :---: | :---: | :---: | :---: |
| G0/G1 | não | sim | sim (D-15AD/D-15AB) | não reexecutado |
| Seis divergências | não | sim (D-15AD §7.1 + fixture) | sim | não reexecutadas |
| 21/21 D6-B | não | sim (D-15AB §5.2/§5.3) | sim | não reexecutado |
| Hashes das oito fontes | não se aplica | sim (medição local) | — | — |
| Ficha do corpo D-15AF | não se aplica | sim (medição byte a byte) | — | — |
| T17/T18 | não | sim (limitação registrada) | sim | não rederivados |
| Exit codes G7 | não | sim (estado `NOT_EXECUTED`) | — | não executados |

Nenhuma linha desta tabela autoriza execução futura. Qualquer reexecução exige
autorização específica e continua fora do escopo desta errata.

---

## 7. Declaração de não alteração

| Arquivo | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AF (objeto) | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | inalterado |
| D-15AG (origem) | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | inalterado |
| D-15AC | 70 582 | `c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110` | inalterado |
| D-15AD | 21 099 | `2c5f29a7a3932e5a5c7a89065a80ffb745fccbb16dfc6ea31d0771091d697ded` | inalterado |
| D-15AE | 12 582 | `f8954f2d45208a5e1b51d0f8b0b1b0d6139fc5fe1326b1e8f119d92ebe26fa27` | inalterado |
| D-15AB | 31 772 | `3a71c78ed77247c12a4b170b58f69c91b57331c35c2089d274a394e96c9167b2` | inalterado |
| D-15AA | 19 082 | `99ec9f605f0a8fb1b26073b182460c9ad39249dd33c115e85125994785ba4ce1` | inalterado |
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6c31301aabe8b144eceaa5a842b8719bd6958` | inalterado |

Os hashes foram medidos antes da redação e reconferidos após a escrita. Nenhum
predecessor foi editado, renomeado ou removido. O único arquivo novo é esta errata.

**Limite de prova (F-08):** para D-15AD e D-15AE não existe âncora de hash anterior; a
não-alteração é inferida por consistência, não provada criptograficamente. Para os
demais, a âncora anterior fecha.

---

## 8. Estado final e operações

### 8.1 Estado Git

| Item | Valor |
| --- | --- |
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 108 (107 + esta errata) |
| Stash | 0 |
| Relatório novo | `docs/audits/2026-12-05-hpsi-d15ah-d15af-documentary-errata.md` |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

### 8.2 Operações executadas

Leitura de arquivos, `git rev-parse`, `git status --porcelain=v1`, `git branch
--show-current`, `git stash list`, `Get-FileHash`/`hashlib.sha256`, contagem de linhas,
busca binária do delimitador e criação deste relatório. Nenhum `cargo test`, `pytest`,
CLI, build, fuzz, benchmark, download, fixture sintética, `git add`, commit, push, merge,
rebase, tag, release, deploy ou comando destrutivo.

### 8.3 Ficha desta errata

| Campo | Valor |
| --- | --- |
| Bytes do arquivo | medido após a última edição; informado no encerramento |
| SHA-256 integral | medido após a última edição; informado no encerramento |
| Auto-referência | um arquivo não pode conter o hash integral de si mesmo sem alterar o próprio hash; o valor é informado no encerramento |

---

## 9. Veredito

Os nove achados F-01 a F-09 do D-15AG estão registrados com correção documental
explícita. As correções não alteram o D-15AF, não reexecutam G0/G1, não promovem gates,
não fecham R-2, não liberam B3.6 e não autorizam implementação. A rastreabilidade para o
D-15AG é mantida achado a achado, e os valores criptográficos completos são fornecidos
para o objeto, a origem, as fontes e a ficha recalculada do corpo.

**D-15AF permanece inalterado. D-15AG permanece inalterado. Nenhuma decisão pendente foi
tomada.**

```
G0_STATUS: BLOCKED_EXTERNAL_FIXTURE
G1_STATUS: COMPLETE_WITH_RECORDED_DIVERGENCES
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
