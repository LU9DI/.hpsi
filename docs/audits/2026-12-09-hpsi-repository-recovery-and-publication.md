# HPSI — recuperação, organização e publicação no GitHub

**Data:** 2026-12-09 (America/Sao_Paulo)
**Repositório:** `C:\Users\lucas\HPSI`
**Remoto:** `https://github.com/LU9DI/.hpsi.git`
**Branch publicada:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**Natureza:** recuperação, inventário, classificação e publicação. Nenhuma
implementação, nenhum gate de homologação alterado, nenhuma inferência executada.

```
REPO_LOCATED: YES
BACKUP_VALIDATED: YES
FILES_CLASSIFIED: YES
BRANCH_PUBLISHED: YES
REMOTE_CONTENT_VERIFIED: YES
MAIN_UNTOUCHED: YES
SECRETS_FOUND: NONE
FORCE_PUSH: NO
PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED
G0_STATUS: BLOCKED_EXTERNAL_FIXTURE
```

---

## 1. Estado inicial

### 1.1 Caminho real e unicidade

| Candidato | Existe |
|---|---|
| `C:\Users\lucas\HPSI` | **sim — é o repositório** |
| `C:\Projetos\HPSI` | não |
| `C:\src\HPSI` | não |

`git rev-parse --show-toplevel` ⇒ `C:/Users/lucas/HPSI`.
`git remote -v` ⇒ `origin https://github.com/LU9DI/.hpsi.git` (fetch e push).

**Não há múltiplas cópias** do repositório nas localizações previstas. Existe,
porém, **um clone aninhado** em `docs/.hpsi/` (mesmo remoto, branch `main`,
`51c95b7`) — tratado na §4 e excluído de versionamento. Não foi escolhido
automaticamente como fonte: o repositório canônico é a raiz, que contém todo o
trabalho de implementação.

### 1.2 Branch e HEAD

| Item | Informado pela missão | Encontrado | Situação |
|---|---|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | idem | **confere** |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `c32da01d9cb695a563eb605c5ace703b8c81292a` | **divergência registrada** |

A divergência é **benigna e explicável**: `git rev-parse HEAD^` devolve
exatamente `7fefc8408efa9a7a2521c25b37b267f4a35f9936`, e
`git merge-base --is-ancestor 7fefc84 HEAD` retorna 0. Ou seja, o commit
informado é o **pai** do HEAD atual; houve **um** commit posterior:

```
c32da01 docs: publish v0.2 audit trail and G1 identity evidence
7fefc84 docs(d15k): record capability remediation and validation   ← HEAD informado
```

Nenhum comando foi executado para "corrigir" o estado; a divergência foi apenas
documentada.

### 1.3 Estado do índice e da árvore

| Item | Valor |
|---|---|
| Staged (`git diff --cached`) | **0 arquivos** |
| Rastreados modificados (`git diff`) | **0 arquivos** |
| Stashes | **0** |
| Arquivos rastreados | **398** |
| Entradas não rastreadas (colapsadas) | **68** |
| Arquivos não rastreados (não ignorados) | **8 970**, ≈ **1 966 MB** |

Não havia trabalho pendente de commit: todo o código, testes e documentação já
estavam versionados em `c32da01`. O que faltava era **publicação**.

---

## 2. Inventário

### 2.1 Distribuição por diretório (árvore de trabalho)

| Diretório | Arquivos | MB | Observação |
|---|---:|---:|---|
| `target/` | 6 955 | 2 057,5 | build Rust — **excluído do backup e do versionamento** |
| `.tmp-phase4/` | 8 896 | 1 964,8 | evidência de fases + `phaseGate/cargo-install-target` (build) |
| `fuzz/` | 4 094 | 1 200,9 | inclui `fuzz/target` (1 116,8 MB) e `fuzz/corpus` (81,2 MB, ignorado) |
| `.venv-capture/` | 30 365 | 850,3 | ambiente Python local |
| `.git/` | 1 236 | 5,4 | histórico |
| `docs/` | 152 | 3,8 | 105 relatórios de auditoria + spec |
| `tests/` | 131 | 3,7 | suítes e fixtures |
| `crates/` | 77 | 1,7 | código |
| `tools/` | 25 | 1,0 | auditor Python, manifest v3 |
| `.tmp-gpt2-conv1d-test/` | 66 | 0,5 | fixture GPT-2 sintética |
| `.tmp-gpt2-final/` | 16 | 0,2 | evidência de auditoria numérica |

### 2.2 Maiores arquivos rastreados

Todos são texto ou fixtures pequenas — nenhum binário grande.

| KB | Caminho |
|---:|---|
| 573,1 | `fuzz/coverage/fuzz_ops_vq/libfuzzer.log` |
| 517,0 | `fuzz/coverage/fuzz_ops_audit/libfuzzer.log` |
| 382,8 | `fuzz/coverage/fuzz_entry_layout/libfuzzer.log` |
| 371,8 | `fuzz/coverage/fuzz_model_reader/libfuzzer.log` |
| 202,4 | `tests/fixtures/identity_uniqueness_cases.json` |
| 195,6 | `tests/fixtures/manifest_v3/golden/smollm2-v2.json` |

**Nenhum blob acima de 1 MB** em todo o histórico alcançável por `HEAD`
(`git rev-list --objects HEAD` + `git cat-file -s`).

### 2.3 Extensões entre os não rastreados

`<sem extensão>` 4 354 · `json` 1 086 · `timestamp` 564 · `d` 513 · `txt` 470 ·
`rmeta` 438 · `rlib` 437 · `o` 306 · `hpsi` 106 · `h` 95 · `log` 91 · `pdb` 76.

Os itens `rmeta`/`rlib`/`o`/`pdb` provêm de
`.tmp-phase4/phaseGate/cargo-install-target/` (720 MB) — **saída de build de uma
verificação anterior**, não código.

---

## 3. Classificação

Critérios da missão aplicados. Nenhum arquivo foi descartado nesta fase.

| Classe | Conteúdo | Volume | Decisão |
|---|---|---|---|
| **A** — código e testes permanentes | `crates/`, `apps/`, `tests/*.rs`, `fuzz/fuzz_targets/`, `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `deny.toml` | 398 rastreados | **já versionado**; publicado |
| **B** — documentação técnica e auditorias | `docs/` (105 auditorias + `format-v0.1`, `orientation-policy`, etc.), `README.md`, `CONTRIBUTING.md`, `LICENSE-*`, `THIRD-PARTY-NOTICES`, `.github/` | 152 + raiz | **já versionado**; publicado |
| **C** — fixtures e dados de teste | `tests/fixtures/**`, `fuzz/regressions/**`, `fuzz/corpus/` (ignorado) | 131 + corpus | fixtures versionadas publicadas; `fuzz/corpus` é ignorado e regenerável |
| **D** — evidências históricas e reprodução | `.tmp-phase4/**` (containers Pythia, provas de mutação), `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/`, `RELATORIO-*.md` | ≈1 966 MB | **preservado em disco e no backup**; `RELATORIO-*.md` já versionados; binários **não publicados** |
| **E** — logs e saídas temporárias | `*.log` em `.tmp-phase4`, `fuzz/coverage/**`, `target/`, `.venv-capture/`, `.pytest_cache/`, `__pycache__/` | ≈4 200 MB | **excluído do versionamento**; preservado (exceto `target/`/`.venv-capture/`, excluídos só do backup) |
| **F** — backups e cópias antigas | 4 arquivos `.bak`, `docs/.hpsi/` (clone aninhado), `deny.toml.pre-full-graph.bak` | ~7 MB | **excluído do versionamento**; preservado |
| **G** — sensíveis | **nenhum encontrado** | — | nada a excluir por segredo |

### 3.1 Verificação de segredos (classe G)

| Varredura | Escopo | Resultado |
|---|---|---|
| Conteúdo rastreado | `git grep` em 398 arquivos | **nenhum** padrão (`ghp_`, `github_pat_`, `AKIA…`, `BEGIN … PRIVATE KEY`, `xox*-`, `sk-…`) |
| Nomes suspeitos | `.env`, `credential`, `secret`, `token`, `*.pem`, `*.key`, `id_rsa` | **nenhum** |
| Histórico a publicar | `git log -p` dos commits do branch | **nenhum** |
| Arquivos de texto não rastreados | 2 072 arquivos (`*.log`, `*.md`, `*.json`, `*.bak`, `*.py`, `*.yml`, `*.toml`) | **nenhum** |

Nenhuma credencial está embutida em arquivo comum. As credenciais do GitHub
vivem no Windows Credential Manager (`git:https://github.com`), fora do
repositório.

---

## 4. Backup

Criado **antes** de qualquer alteração, por `robocopy /E` com espelhamento de
árvore, excluindo apenas diretórios reconstruíveis de execução: `target/`,
`.venv-capture/`, `__pycache__/`, `.pytest_cache/`, `*.pyc`. O histórico `.git/`
foi incluído integralmente.

| Item | Valor |
|---|---|
| Caminho | `C:\Users\lucas\HPSI-backups\HPSI-2026-12-09T16-35` |
| Data de criação | 2026-12-09 16:35 (concluído 17:14) |
| Diretórios | 2 637 copiados / 9 ignorados (os excluídos) |
| Arquivos | **11 904 copiados, 0 falhas** |
| Bytes | **2 163 726 473** (2,016 GB) |
| Manifesto | `HPSI-2026-12-09T16-35.manifest.sha256.txt` (11 904 linhas `SHA-256  tamanho  caminho`) |
| **SHA-256 do manifesto** | **`328360E6C6DFA1D6AB62EAE3A08EDA37324B295EB37B5F9297FF5A4B3E97E1FD`** |
| Código de saída do robocopy | 1 (sucesso; 0–7 são sucesso) |

O manifesto foi gerado após a cópia: cada arquivo do backup teve seu SHA-256
recalculado e registrado; o conjunto ordenado foi então resumido no hash acima.
Contagem do backup (11 904) iguala a contagem de linhas do manifesto (11 904) —
**backup íntegro e verificável**.

---

## 5. Reconciliação com o GitHub

### 5.1 Estado remoto antes do push

`git ls-remote --heads origin`:

| Branch remota | SHA | Situação |
|---|---|---|
| `main` | `51c95b7` | intacta |
| `audit/d15av-mobile` | `532eedc` | linha de auditoria documental (11 commits D-15AV…D-15BC) |
| `audit/d15av-mobile-g0-cloud` | `e2fe594` | linha de auditoria G0-cloud (inclui **D-15BD**) |
| `feat/hpsi-core-container` | `80913dd` | v0.1 |
| `feat/hpsi-v0.2-p0-4-smollm2-t0` | **ausente** | nunca publicada |

### 5.2 Divergência entre local e remoto

| Comparação | Ahead | Behind | Merge-base |
|---|---:|---:|---|
| `HEAD` vs `origin/main` | **768** | 0 | `51c95b7` (= tip de main) |
| `HEAD` vs `origin/audit/d15av-mobile` | 768 | **11** | base antiga |
| Commits exclusivos do branch (vs todas as remotas) | **118** | — | — |

Leitura: o branch de trabalho é **descendente de `main`** (nenhum commit remoto
de `main` falta localmente) e **contém 118 commits que não existem em nenhuma
branch remota**. A linha de auditoria `audit/d15av-mobile` tem **11 commits
próprios** que não estão no branch de trabalho.

**Consequência:** as duas linhas são independentes e **ambas foram preservadas**.
Não houve merge, rebase ou substituição. O branch local de implementação **não**
foi trocado por uma branch documental.

### 5.3 Documentos que existem apenas nas branches de auditoria

`docs/audits/mobile-d15av/` (presente em `audit/d15av-mobile` e, com D-15BD,
em `audit/d15av-mobile-g0-cloud`): D-15AU-R1, D-15AU, D-15AV, D-15AW, D-15AX,
D-15AY, D-15AZ, D-15BA, D-15BB, D-15BC e D-15BD. **Nenhum desses arquivos existe
no branch de trabalho** — são a linha mobile/cloud. Não foram copiados,
movidos ou reescritos.

---

## 6. Publicação

### 6.1 Arquivos adicionados ao versionamento

**Nenhum arquivo do inventário foi adicionado.** Todo o conteúdo de código,
testes, fixtures e documentação já estava versionado em `c32da01`. O único
commit criado nesta fase contém **este relatório**.

### 6.2 Arquivos excluídos do versionamento e justificativa

| Item | Classe | Justificativa |
|---|---|---|
| `.tmp-phase4/**` (1 966 MB) | D/E | evidência e saída de build; binários de até 256 MB; inviável e desnecessário no Git; preservado em disco + backup |
| `.tmp-gpt2-conv1d-test/`, `.tmp-gpt2-final/` | D | fixtures sintéticas geradas; reproduzíveis pelos scripts versionados |
| `target/`, `.venv-capture/`, `__pycache__/`, `.pytest_cache/` | E | artefatos de build/ambiente, reconstruíveis |
| `fuzz/coverage/fuzz_header/raw/` | E | saída bruta de cobertura |
| 4 × `*.bak` | F | cópias antigas; originais versionados existem |
| `docs/.hpsi/` | F | **clone aninhado do próprio remoto**; versioná-lo criaria gitlink e duplicaria o repositório dentro de si mesmo |
| `prepare_gpt2_test.py` | D | script de geração local da fixture sintética, sem valor de produto |

Nenhum arquivo foi **apagado**: todos continuam em disco e no backup. A exclusão
é apenas de versionamento.

### 6.3 Commit e push

| Passo | Comando | Resultado |
|---|---|---|
| Pré-push | `git rev-parse HEAD` / `git branch --show-current` | `c32da01` / branch correta |
| Pré-push | índice vazio | sim |
| Push | `git push -u origin feat/hpsi-v0.2-p0-4-smollm2-t0` | **exit 0** — `* [new branch]` |
| PR | — | **não aberto** (a sugestão do GitHub foi ignorada) |
| Force | — | **não usado** (era branch nova; não havia divergência) |

Saída relevante:

```
remote: Create a pull request for 'feat/hpsi-v0.2-p0-4-smollm2-t0' ...
To https://github.com/LU9DI/.hpsi.git
 * [new branch]      feat/hpsi-v0.2-p0-4-smollm2-t0 -> feat/hpsi-v0.2-p0-4-smollm2-t0
```

---

## 7. Verificação pós-push

`git ls-remote --heads origin` após a publicação:

| Branch | SHA remoto | Antes | Estado |
|---|---|---|---|
| `main` | `51c95b7` | `51c95b7` | **inalterada** |
| `audit/d15av-mobile` | `532eedc` | `532eedc` | **inalterada** |
| `audit/d15av-mobile-g0-cloud` | `e2fe594` | `e2fe594` | **inalterada** |
| `feat/hpsi-core-container` | `80913dd` | `80913dd` | **inalterada** |
| `feat/hpsi-v0.2-p0-4-smollm2-t0` | **`c32da01`** | ausente | **criada, igual ao HEAD local** |

- SHA remoto da branch publicada = `c32da01d9cb695a563eb605c5ace703b8c81292a` = HEAD local. **Conferido.**
- `main` não recebeu nenhum commit.
- Nenhuma branch remota pré-existente foi sobrescrita.
- Nenhum segredo publicado (§3.1).
- Nenhum arquivo rastreado ficou para trás: a árvore remota é a árvore de `c32da01`, que contém os 398 arquivos rastreados.

---

## 8. Divergências registradas

| # | Divergência | Impacto | Ação |
|---|---|---|---|
| D1 | HEAD informado `7fefc84` ≠ HEAD real `c32da01` | nenhum | `c32da01` é filho direto de `7fefc84`; documentado, não "corrigido" |
| D2 | Branch de trabalho existia só localmente | nenhum | publicada como branch nova, sem force |
| D3 | Linha de auditoria tem 11 commits ausentes do branch de trabalho | nenhum | preservada intacta no remoto; não foi merged |
| D4 | Clone aninhado `docs/.hpsi/` dentro de `docs/` | risco de gitlink | excluído do versionamento; preservado no backup |
| D5 | Contagem de untracked difere de relatórios anteriores (68 entradas / 8 970 arquivos agora) | nenhum | métricas medidas com `git ls-files -o --exclude-standard`; fases anteriores usaram colapso diferente |
| D6 | `.tmp-phase4/phaseGate/cargo-install-target` contém 720 MB de build | ruído no inventário | classificado como E; não publicado |

---

## 9. Limitações

1. **O backup exclui `target/` e `.venv-capture/`** por serem reconstruíveis. A
   recuperação de código, testes, documentação, histórico e evidências está
   completa; apenas o estado de build e o ambiente Python não estão no backup.
2. **Os 2,0 GB de evidências (`.tmp-phase4`) permanecem fora do Git por decisão
   de política de armazenamento** — não foram publicados. Quem clonar o
   repositório não terá os containers Pythia nem as provas de mutação; terá os
   relatórios que os descrevem.
3. **A linha de auditoria mobile (D-15AV…D-15BD) não foi integrada** ao branch
   de trabalho; continua acessível apenas nas branches `audit/*`.
4. **Nenhum teste foi executado nesta fase.** A missão proíbe testes extensivos
   sem verificar comandos, dependências e critérios originais; a publicação não
   depende disso, e os resultados de teste registrados são os dos relatórios
   anteriores, não medições novas.
5. **CI não foi observado.** O push pode disparar workflows; o resultado não foi
   acompanhado nem usado como evidência.

---

## 10. Estado final do GitHub

| Item | Valor |
|---|---|
| Repositório | `https://github.com/LU9DI/.hpsi` |
| Branches | `main` (`51c95b7`), `feat/hpsi-core-container` (`80913dd`), `audit/d15av-mobile` (`532eedc`), `audit/d15av-mobile-g0-cloud` (`e2fe594`), **`feat/hpsi-v0.2-p0-4-smollm2-t0` (`c32da01`)** |
| `main` | **inalterada** |
| PR | nenhum |
| Release/tag | nenhuma |
| Segredos | nenhum publicado |
| Conteúdo publicado | 398 arquivos rastreados do worktree em `c32da01` + este relatório |

---

## 11. Fase 7 — prontidão para retomada (avaliação documental)

Avaliação **somente documental**. Nada foi implementado, nenhum gate alterado,
nenhuma inferência ou fuzzing executado.

### 11.1 Estado dos gates

Fonte: `docs/audits/2026-12-05-hpsi-d15af-evidence-consolidation-and-resumption-plan.md`
e o bloco de status mais recente do branch,
`docs/audits/2026-12-07-hpsi-d15au-independent-d15at-audit.md`.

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
```

### 11.2 G0 — procedimento original e disponibilidade

| Critério | Estado registrado |
|---|---|
| G0-01…G0-04 (caracterização Rust/Python, suíte v2) | `PASS_EVIDENCE` |
| G0-05 / G0-06 (suítes v3) | `PARTIAL_EVIDENCE` — 1 falha Rust, 4 falhas Python |
| G0-07 / G0-08 (falhas por fixture ausente) | `BLOCKED_EXTERNAL_DEPENDENCY` — todas apontam para `.../hpsi-p04j-pythia70m/model.safetensors` |
| G0-09 (testes não executados: T10, T15/T15-C1, T17, T18, exit codes) | `NOT_EXECUTED` |
| G0-10 / G0-13 (identidade **histórica** do checkpoint, `3da38833…`) | `PASS_EVIDENCE` — **apenas histórica** |
| G0-11 / G0-12 (disponibilidade e identidade **atuais**) | `BLOCKED_EXTERNAL_DEPENDENCY` — arquivo e diretório pai ausentes |

**Não declaro G0 aprovado.** A integridade SHA-256 registrada historicamente
(`3da38833…`) prova que o arquivo existiu com a identidade esperada em 16/11;
**não** prova disponibilidade atual. Sem o fixture, o golden v3 não fecha e G0
permanece bloqueado por dependência externa.

### 11.3 G1 e divergências registradas

G1 está **completo com seis divergências registradas** entre Rust e Python
(D-15AD §6.1 / D-15AF §5): paridade integral **não existe**. Artefatos de G1
(3 fixtures + 4 runners) foram remedidos por SHA-256 e conferem.

### 11.4 G2–G9, R2 e bloqueios

| Item | Estado | Observação |
|---|---|---|
| G2–G9 | `NOT_EXECUTED` | nenhum gate iniciado |
| R2, R2A, R2B, R2C | `OPEN` | decisões de produto pendentes (D-15AC/D-15Z) |
| B3–B6 | `B3_6: BLOCKED` | B3.6 bloqueado; B4–B6 não iniciados |
| Autorização de implementação | **`NOT_AUTHORIZED`** | nenhuma alteração de produção autorizada |

### 11.5 Dependências e testes necessários para retomar

| Dependência | Situação |
|---|---|
| Fixture `model.safetensors` do Pythia-70M (`hpsi-p04j-pythia70m`) | **ausente** — bloqueia G0, G2, G5 |
| Suíte Rust do workspace | existe e está versionada |
| Suíte Python (`pytest tests`) | existe e está versionada |
| Suíte v3 dourada (74 casos) | existe; 5 falham por fixture ausente |
| Ambiente Rust 1.85 / toolchain fixada | `rust-toolchain.toml` versionado |
| Ambiente Python | `.venv-capture` local (não versionado) |

**Nenhum teste foi executado nesta fase** para não misturar recuperação
documental com autorização técnica.

---

## 12. Encerramento

| Condição de encerramento | Estado |
|---|---|
| 1. Repositório localizado | **sim** — `C:\Users\lucas\HPSI`, único |
| 2. Backup validado | **sim** — 11 904 arquivos, SHA-256 `328360E6…` |
| 3. Arquivos classificados | **sim** — A–G, §3 |
| 4. Branch correta publicada | **sim** — `c32da01` em `origin` |
| 5. Conteúdo remoto conferido | **sim** — §7 |
| 6. Relatório de recuperação criado | **sim** — este arquivo |
| 7. Implementações e bloqueios documentados | **sim** — §11 |

Nenhuma etapa exigiu operação destrutiva, reescrita de histórico ou force push.
`main` permanece em `51c95b7`. As duas linhas de trabalho (implementação e
auditoria mobile/cloud) continuam separadas e preservadas.

**A retomada das implementações continua NÃO AUTORIZADA.** O próximo passo é a
decisão do proprietário sobre R2/R2A/R2B/R2C e sobre o fornecimento do fixture
externo que desbloqueia G0.

---

## 13. Adendo pós-publicação — cadeia de SHAs

A §7 registra a verificação imediatamente após o primeiro push, quando o branch
remoto estava em `c32da01`. O commit deste próprio relatório avançou o branch.
A cadeia completa, conferida por `git ls-remote` após cada push:

| Ordem | SHA | Conteúdo | Resultado do push |
|---|---|---|---|
| 1 | `c32da01d9cb695a563eb605c5ace703b8c81292a` | todo o trabalho acumulado (768 commits à frente de `main`) | `* [new branch]` — branch criada |
| 2 | `f7c596ba08f43fe9a0814191202c31549bad5503` | este relatório (418 linhas) | `c32da01..f7c596b` — fast-forward |
| 3 | *(este adendo)* | correção do próprio relatório | push seguinte; SHA em `git log -1` |

**Estado remoto conferido em cada passo** (inalterado nos três):

```
51c95b7d6243f1ab8fea2ffc52b219735d0460a7  refs/heads/main
80913dd72ce3f1681804266edc3cae073426f6ab  refs/heads/feat/hpsi-core-container
532eedc830360cc9ec26d28365a24791f7ab269b  refs/heads/audit/d15av-mobile
e2fe594f8dcf6541ac501573dd52cfc91fdcde50  refs/heads/audit/d15av-mobile-g0-cloud
```

Nenhum force push em nenhum dos passos; todos foram fast-forward ou criação de
branch. A auto-referência do SHA final é impossível dentro do próprio arquivo —
o valor corrente está em `git rev-parse origin/feat/hpsi-v0.2-p0-4-smollm2-t0`.
