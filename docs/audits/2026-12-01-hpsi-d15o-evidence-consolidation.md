# HPSI D-15O — Consolidação documental da lacuna D-15N

**Data:** 2026-12-01 (America/Sao_Paulo)

**Repositório:** `C:\Users\lucas\HPSI`

**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`

**Baseline:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`

**Natureza:** consolidação documental posterior.

**Veredito preservado:** `D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED`

## 0. Declaração de identidade documental

Este documento **não é o relatório D-15N original**. Ele não o substitui, não o
reconstrói e não reivindica a mesma posição documental. É uma consolidação posterior
da lacuna D-15N, produzida para registrar de forma verificável o que existe, o que não
existe e o que pode ser sustentado sem inventar evidência.

Este documento também **não realiza auditoria independente adicional**. Nenhuma suíte
de testes, harness, build, job de CI ou benchmark foi executado para D-15O. As únicas
operações realizadas foram inspeção Git, leitura de arquivos e cálculo de SHA-256 sobre
os bytes de arquivos. Toda evidência de execução citada abaixo foi produzida antes
deste documento, em D-15N ou D-15N-R, e é identificada pelo log e pelo hash.

Em particular:

- não há nova execução de `cargo test`, `cargo clippy`, `unittest` ou `pytest`;
- não há nova observação de CI;
- não há novo harness de capability, de proveniência ou de alias;
- os hashes de log foram recalculados agora, mas os logs são artefatos temporários
  externos ao repositório e podem desaparecer;
- o hash do D-15N original não pode ser calculado, porque o arquivo não existe.

---

## 1. Decisão executiva

1. O relatório D-15N original está ausente do working tree, do índice, do baseline
   `7fefc84` e de todo o histórico alcançável por `--all`. Os dois caminhos nomeados
   nas instruções D-15N foram verificados e nenhum existe.
2. A entrega D-15N declarou um hash que não corresponde a arquivo algum. Esse valor
   não é adotado como evidência e não é usado como hash deste documento.
3. Os logs confirmados de D-15N existem e foram rehasheados. Eles sustentam os
   números 589/1/40 do Rust, 9 doctests, 112 testes Python `unittest`, 759 testes
   `pytest` e o harness que rejeita as substituições de leitor e as proveniências
   duplicadas antes da leitura de payload.
4. A inspeção do repositório em `7fefc84` confirma as quatro remediações D-15K. Não foi
   reproduzida nenhuma falha nova em D15J-01 a D15J-04 porque D-15O não executou
   nenhum teste.
5. O veredito `D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED` é
   preservado. Ele não é promovido a `D15J_CLOSED_DOCUMENTED`, não é um PASS e não
   libera B3.6.
6. R-2 permanece aberto e é analisado separadamente em
   `docs/research/hpsi-r2-alias-namespace-decision.md`.

---

## 2. Baseline e estado da árvore

Observações feitas antes da criação deste documento e do documento R-2:

| Item | Observação |
|---|---|
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| Índice | vazio (`git diff --cached --name-status` sem saída) |
| Modificações rastreadas | 0 |
| Caminhos não rastreados | 74 entradas `??` em `git status --porcelain=v1` |
| Caminhos históricos de D-15N-R | 73, todos preservados |
| Delta do gate D-15O | `docs/.hpsi/` (diretório de sessão), além dos 73 |

Os 73 caminhos registrados por D-15N-R são as 71 entradas do baseline D-15L mais
`docs/audits/2026-12-01-hpsi-d15m-baseline-reconciliation.md` e
`docs/audits/2026-12-01-hpsi-d15nr-integrity.md`. A comparação com o arquivo
`C:\Users\lucas\AppData\Local\Temp\hpsi-d15l-initial-untracked.txt` (71 linhas,
SHA-256 `962AFED18FA1F0A8FCDB924952B51413176912373779AE4C72A5961E17E6D43E`)
mostra exatamente três adições: os dois relatórios acima e `docs/.hpsi/`. O diretório
`docs/.hpsi/` é estado de sessão do ambiente e não faz parte do conjunto histórico de
73; ele foi preservado como caminho não rastreado, não foi limpo nem movido.

A contagem é por entrada de `git status --porcelain=v1` (diretórios colapsados), não
por arquivo individual. Com `--untracked-files=all`, a árvore expande para 8.984
arquivos; esse modo não é usado para o inventário porque altera a unidade de contagem.

Um lock transitório de índice, de 0 byte, foi deixado por uma varredura `git status`
interrompida no início desta sessão. Ele foi removido depois de confirmado que não
havia processo Git do HPSI em execução. O lock não era conteúdo rastreado nem um dos
caminhos não rastreados preservados.

O estado final, verificado depois da criação deste relatório e do relatório R-2, é:
76 entradas `??`, 0 modificações rastreadas, índice vazio, HEAD e branch inalterados.
Em relação ao gate inicial, há exatamente duas entradas novas:
`docs/audits/2026-12-01-hpsi-d15o-evidence-consolidation.md` e `docs/research/`
(que contém `hpsi-r2-alias-namespace-decision.md`). Nenhum dos 73 caminhos históricos
foi removido ou alterado.

---

## 3. Verificação da ausência do D-15N original

### 3.1 Caminhos verificados

| Caminho | Working tree | Blob no baseline `7fefc84` | Histórico `--all` | `git ls-files` |
|---|---|---|---|---|
| `docs/audits/2026-12-01-hpsi-d15n-audit.md` | ausente | ausente (`cat-file -e` = 128) | 0 commits | 0 linhas |
| `docs/audits/2026-12-01-hpsi-d15n-independent-closure-audit.md` | ausente | ausente (`cat-file -e` = 128) | 0 commits | 0 linhas |

O único arquivo de auditoria de 2026-12-01 com `d15n` no nome é
`docs/audits/2026-12-01-hpsi-d15nr-integrity.md`, que é o relatório complementar
D-15N-R, não o D-15N original.

### 3.2 Hash declarado na entrega D-15N

A entrega D-15N registrou o valor:

`c7a9e2b0d8e5f4a3c9d6b2a1f8e7c9d0b1a2c3d4e5f6a7b8c9d0e1f2a3b4c5d6`

Esse valor é registrado aqui apenas como **alegação sem arquivo**. Não existe arquivo
para o qual calculá-lo, compará-lo ou refutá-lo. Ele **não** é o hash deste documento,
**não** é prova de integridade e **não** é adotado em nenhuma conclusão.

### 3.3 Efeito

A ausência do relatório é uma divergência documental. Ela não demonstra regressão
técnica em D15J-01 a D15J-04 e não autoriza reconstruir o relatório como se tivesse
sido executado. A recuperação formal do artefato original continua impossível com os
dados disponíveis; este documento é a alternativa de consolidação, não a recuperação.

---

## 4. Cadeia documental de referência

| Documento | Bytes | SHA-256 | Papel | Limite |
|---|---:|---|---|---|
| `docs/audits/2026-11-26-hpsi-d15k-remediation.md` | 18.722 | `FAD482C435DEBBF7E2DAF6B5CBFB305455B61D29898DFC18E18F76D4C078CF37` | evidência de remediação de D15J-01..04 | não é reauditoria independente |
| `docs/audits/2026-12-01-hpsi-d15m-baseline-reconciliation.md` | 24.129 | `CFCDCC59AE67ECCA28090D091895D9E96C70213BCB44088815C0C60F1F3B1D88` | reconciliação de baseline D-15K/D-15L | veredito `BLOCKED_EVIDENCE` sobre D-15L; não valida D-15N |
| `docs/audits/2026-12-01-hpsi-d15nr-integrity.md` | 9.578 | `12AEAB7D67CBFB8DB476F5149EFF8466E56FA593A595E6704CD907EE711938AD` | verificação de integridade D-15N e registro de R-2 | relatório complementar, não o D-15N e não uma auditoria independente |
| `docs/audits/2026-11-26-hpsi-d15j-independent-capability-audit.md` | 45.924 | `14980F88A60597C87FD895722CF85AE1B8D21F5B284F82D092A5997724ACDC77` | auditoria independente original | histórico; não editado por D-15O |

D-15M e D-15N-R não se substituem. D-15M trata da ausência do D-15L e da
reconciliação do código D-15K; D-15N-R trata da ausência do D-15N, dos hashes dos logs
e da observação R-2. D-15O usa os dois como fontes e não reivindica nenhum dos dois
papéis.

---

## 5. Evidência executada confirmada

Todos os arquivos abaixo estão em
`C:\Users\lucas\AppData\Local\Temp\hpsi-d15n\` e foram rehasheados diretamente
com SHA-256. Tamanhos e hashes são os observados nesta consolidação.

| Log | Bytes | SHA-256 | O que sustenta |
|---|---:|---|---|
| `full-test-rerun.log` | 106.432 | `7A099AEA3E27556F60EF288BA85F1CC33E390952E0F26871781295C6BA3FFD59` | 40 suítes; soma de 589 passed, 1 ignored, 0 failed; exit marker 0 |
| `doctest.log` | 3.044 | `F301CD03B079457BBA4883BB22AA2FE604E895F755F36C7D9D78F0A8E0305FF7` | 9 doctests passed; exit marker 0 |
| `clippy.log` | 864 | `FC99ECB0620832C76A8C726FE01F8948E8BEF68638E1B2CE52568C41E8D9B961` | término do clippy sem diagnóstico de warning no log; exit marker 0 |
| `unittest.log` | 1.156 | `40687CA380B109885471DA7A9513D22A1AFC09CC8C1AC9888141E7642F712353` | `Ran 112 tests`; `OK`; exit marker 0 |
| `pytest-first.log` | 1.850 | `EA8E72207D1549BB991CF1010D64297F332349B435A308C42C7FBE31202491EB` | `759 passed` em 256,22 s; exit marker 0 |
| `harness-run.log` | 5.602 | `AB8677453A11D3A4A9683709970F9F07D0B276E3F2298F2163CE6EDC83D23BB5` | build do harness e resultados D15J-01/02 + observação R-2 |
| `d15nr-harness.log` | 3.518 | `92E25EF8A8A8F39066CDC1C8D50F1A53303C97AC2CC3293DF5562FBF31EBA190` | execução limpa dos mesmos resultados; exit marker 0 |
| `full-test.log` | 65.586 | `A8BDBE5C3099FCD2703E57B2887D6388172982D568F91E1B4A9782460281F279` | primeira execução interrompida; **não** é prova de suíte concluída |
| `harness-build-run.log` | 1.494 | `26C9EB5BE4714BE9EA6ED13747B53495B23732D7D63B7CFB9332080EC68CDA1A` | log de build/execução do harness |

Os marcadores `.exit` de 3 bytes para `clippy`, `doctest`, `full-test-rerun`,
`pytest-first`, `unittest` e `d15nr-harness` têm o mesmo SHA-256
`13BF7B3039C63BF5A50491FA3CFD8EB4E699D1BA1436315AEF9CBE5711530354`, consistente
com exit 0. O `full-test.log` interrompido não possui marcador de sucesso.

### 5.1 Números verificados

- Rust: 40 linhas `test result`, somando 589 passed, 0 failed e 1 ignored.
- Doctests: 9 passed, distribuídos em 1 + 8 entre os pacotes.
- Python `unittest`: 112 testes, `OK`.
- Python `pytest`: 759 passed.
- Clippy: log sem warnings; exit marker 0. O log contém ruído do wrapper
  PowerShell (`NativeCommandError`) em torno da linha de conclusão, não um
  diagnóstico do clippy.

O `full-test.log` de 65.586 bytes termina no início de `tests\kernel_admission.rs`,
depois de 11 testes aprovados em `integration_g9.rs`. Ele é preservado como incidente de
execução interrompida e não é contado como suíte completa.

---

## 6. Executado, inspecionado e inferido

Classes usadas nesta consolidação:

- **[E] executado**: resultado presente em log confirmado por hash, produzido antes
  de D-15O.
- **[C] inspecionado**: leitura direta de código, documento ou estado Git no baseline.
- **[I] inferência**: conclusão derivada de [E] e/ou [C], sem nova execução.

| Afirmação | Evidência | Classe |
|---|---|---|
| Suíte Rust 589/1/40 e 9 doctests | logs `full-test-rerun.log` e `doctest.log` | [E] |
| Binding de leitor rejeita layout de outra instância | `harness-run.log` / `d15nr-harness.log`: `B_*`, `REOPEN_*`, `SAME_SOURCE_*` com payload 0 | [E] |
| Proveniência duplicada é rejeitada antes da seleção | `DUP_*` com `ERR` e payload 0; `DUP_IDENTICAL_AUDIT_INVALID=1` | [E] |
| Código de D15J-01/02 em `7fefc84` | `vq.rs:1966–1975`; `orientation.rs:2608–2646` | [C] |
| D15J-03 documentado (binding, reopen, F-1d) | `README.md` e `docs/orientation-policy.md` | [C] |
| D15J-04 no CI | `.github/workflows/ci.yml` linha 68 | [C] |
| D15J-04 executado como doctest | `doctest.log` | [E] |
| Relatório D-15N ausente | `Test-Path`, `git cat-file -e`, `git log --all`, `git ls-files` | [C] |
| Alias de uma entrada igual ao `name` de outra, aceito na ordem canônico-primeiro | `ALIAS_CANONICAL=ACCEPTED` no harness D-15N-R | [E] |
| Alias de uma entrada igual ao `name` de outra, aceito na ordem inversa | ausência de checagem cruzada em `orientation.rs` | [C]/[I] |
| Fechamento técnico preservado | combinação de [E] e [C] | [I] |

A ordem inversa de R-2 **não foi executada** pelo harness conhecido. Ela é uma
inferência de código: o parser compara `name` apenas com `name` anteriores e `alias`
apenas com `alias` anteriores, sem interseção. A análise R-2 registra essa distinção.

---

## 7. Preservação de D15J-01 a D15J-04

### D15J-01 — capability transferível entre leitores

A evidência executada mostra `A_A=true` e `A_PAYLOAD=1056`, com `CLONE_ACCEPT=true`
para o clone do mesmo leitor. As tentativas `B`, `REOPEN` e `SAME_SOURCE` falham com
`projection layout was minted from a different reader instance` e payload 0 antes/depois.
Inspeção de `vq.rs:1966–1975` confirma que o layout é ligado à instância que o emitiu. Nenhuma
falha nova foi reproduzida em D-15O porque nenhum teste foi executado.

### D15J-02 — proveniência duplicada first-wins

O harness rejeita `DUP_IDENTICAL`, `DUP_PROJECTION_FIRST`, `DUP_TABLE_FIRST` e
`DUP_UNRELATED` com a mesma mensagem antes de qualquer payload; a auditoria registra
`DUP_IDENTICAL_AUDIT_INVALID=1`. A inspeção de `orientation.rs:2608–2646` confirma a checagem antes da seleção.
Nenhuma falha nova foi reproduzida.

### D15J-03 — documentação viva acima do isolamento real

`README.md` registra o binding à instância e a necessidade de resolver novamente após
reabrir; `docs/orientation-policy.md` registra o limite de reopen e F-1d como risco
residual. A inspeção é documental; não houve nova execução.

### D15J-04 — CI sem compile-fail doctests

O `doctest.log` confirma 9 doctests aprovados. O `ci.yml` contém
`cargo test --workspace --doc` na linha 68. Não há, nos logs D-15N, evidência de uma
execução real do job de CI; o que está confirmado é a execução local dos doctests e a
presença do passo no workflow.

**Conclusão preservada:** não há falha concreta nova em D15J-01 a D15J-04. O veredito
histórico de D-15J (`CHANGES_REQUIRED`) não é reescrito; D-15K permanece remediação
documentada, não uma reauditoria independente; o fechamento técnico condicionado de D-15N é
mantido, sem certificação documental.

---

## 8. Divergências e limitações documentais

1. **Relatório original ausente.** Não há arquivo, blob, commit ou caminho rastreado
   para `2026-12-01-hpsi-d15n-audit.md` ou para o caminho alternativo
   `2026-12-01-hpsi-d15n-independent-closure-audit.md`.
2. **Hash sem arquivo.** O valor `c7a9e2...c5d6` declarado na entrega D-15N não é
   verificável e não é usado. Ele não deve ser confundido com o hash do D-15N-R
   (`12AEAB...38AD`) nem com o hash deste documento.
3. **D-15N-R não é o D-15N.** É um relatório complementar de integridade, escrito
   depois, que verifica a ausência e rehash dos logs. Ele não substitui a auditoria
   independente ausente.
4. **D-15L também ausente.** D-15M registra `BLOCKED_EVIDENCE` porque o relatório
   D-15L não existe. Esse problema é distinto do D-15N e não é resolvido por D-15O.
5. **Sem execução nova.** D-15O não rodou testes, harness, build ou CI. Os números
   citados são dos logs D-15N/D-15N-R; a inspeção de código é do baseline.
6. **Logs externos e mutáveis.** Os arquivos estão em `%TEMP%\hpsi-d15n\`; os hashes
   valem para os bytes observados nesta data. Eles não são artefatos versionados.
7. **Cobertura de CI não observada.** O workflow foi inspecionado; não há log de job
   de CI nesta evidência.
8. **R-2 permanece aberto.** O parser v1 aceita alias igual a nome canônico de outra
   entrada. A análise separada recomenda A de forma condicional, mas não decide nem
   implementa.
9. **Self-alias diverge entre dialetos.** v1 aceita alias igual ao próprio `name`,
   v2 descarta esse alias e v3 o rejeita. Isso não é resolvido por D-15O e é uma
   decisão de contrato pendente.
10. **Fora de escopo.** D15J-05, D15J-06, F-1d, D-18, B3.6 e qualquer mudança de
    código, teste, workflow ou contrato não foram alterados.
11. **Caminho extra no gate.** `docs/.hpsi/` elevou o inventário de 73 para 74 antes
    das duas criações desta etapa; ele foi preservado e não é um caminho histórico de
    D-15N-R.

---

## 9. Veredito

`D15J_TECHNICALLY_CLOSED_DOCUMENTATION_CORRECTION_REQUIRED`

O fechamento técnico de D15J-01 a D15J-04 é preservado. A certificação documental
continua não emitida: o relatório D-15N original não existe e este documento é uma
consolidação posterior, não o artefato perdido. O estado não é
`D15J_CLOSED_DOCUMENTED`, não é PASS e não libera B3.6.

---

## 10. Hash deste documento

O SHA-256 deste arquivo é calculado sobre os bytes exatos depois que o conteúdo é
congelado e é informado na resposta de entrega. Um arquivo não pode conter o próprio
digest final sem alterar esse digest.

---

## Anexo A — Comandos de verificação

```text
git rev-parse HEAD
git rev-parse --abbrev-ref HEAD
git cat-file -e 7fefc8408efa9a7a2521c25b37b267f4a35f9936:docs/audits/2026-12-01-hpsi-d15n-audit.md
git cat-file -e 7fefc8408efa9a7a2521c25b37b267f4a35f9936:docs/audits/2026-12-01-hpsi-d15n-independent-closure-audit.md
git log --all --oneline -- docs/audits/2026-12-01-hpsi-d15n-audit.md
git log --all --oneline -- docs/audits/2026-12-01-hpsi-d15n-independent-closure-audit.md
git ls-files -- 'docs/audits/*d15n*'
Get-FileHash -Algorithm SHA256 <cada log>
Get-Content <log> -Tail ...
```

Contagens Rust: soma das 40 linhas `^test result:` de `full-test-rerun.log`.
Contagens doctest/Python: linhas `test result`, `Ran 112 tests`/`OK` e `759 passed`.
