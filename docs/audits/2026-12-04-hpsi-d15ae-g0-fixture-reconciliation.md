# D-15AE — Reconciliação read-only do fixture externo G0

**Data canônica:** 2026-12-04 (nome fixado pela missão)
**Execução:** 2026-12-05
**Repositório:** `C:\Users\lucas\HPSI`
**Natureza:** investigação read-only. Nenhum código, teste, fixture, golden ou documento
pré-existente foi alterado.

---

## 0. Veredito

**Classificação: `FIXTURE_NOT_FOUND`**

`G0_STATUS: BLOCKED_EXTERNAL_FIXTURE`

O caminho canônico

```
C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors
```

não existe; o próprio diretório pai não existe. Nenhuma cópia local com a identidade
esperada foi encontrada dentro do escopo autorizado. Não há registro local de
movimentação ou remoção do fixture. A ausência **não** é tratada como aprovação: G0
permanece bloqueado por dependência externa e nenhum critério é declarado cumprido por
omissão.

```
PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED
G2_G9: NOT_EXECUTED
R2: OPEN
B3_6: BLOCKED
COMMIT_CREATED: NO
REMOTE_OPERATION: NONE
```

---

## 1. Baseline Git

Coletado antes de qualquer leitura de dados.

| Item | Esperado pela missão | Encontrado | Situação |
| --- | --- | --- | --- |
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `feat/hpsi-v0.2-p0-4-smollm2-t0` | confere |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | confere |
| Staged | — | 0 | registrado |
| Rastreados modificados | — | 0 | registrado |
| Não rastreados | — | 104 entradas | registrado |
| Stash | — | 0 entradas | registrado |

```
git rev-parse --abbrev-ref HEAD   -> feat/hpsi-v0.2-p0-4-smollm2-t0
git rev-parse HEAD                -> 7fefc8408efa9a7a2521c25b37b267f4a35f9936
git diff --cached --name-only     -> (vazio)
git status --porcelain -uno       -> (vazio)
git stash list                    -> (vazio)
```

Não houve divergência inesperada de ramo ou HEAD; a execução prosseguiu. O conjunto de
104 entradas não rastreadas inclui 64 entradas de `.tmp-phase4`, 26 documentos de
auditoria e fixtures das fases D-15; nada disso foi tocado.

---

## 2. Escopo e método

A busca foi limitada a locais plausíveis e com relação demonstrável ao projeto:

- o caminho canônico e seu diretório pai;
- diretórios temporários do usuário relacionados a `hpsi`/`pythia`/`p04j`;
- diretórios de fixtures e artefatos do repositório;
- caches de modelos (Hugging Face) e pastas de download do usuário;
- Lixeira do usuário (evidência de remoção);
- busca rasa por nome na raiz dos volumes fixos.

Não houve varredura indiscriminada do disco, nem acesso a diretórios de outros
projetos. Nenhum arquivo foi aberto para escrita, copiado, movido, renomeado ou
sobrescrito. Nenhum download ou instalação foi realizado.

---

## 3. AE1 — Caminho esperado

Comando (leitura de metadados apenas):

```powershell
$p='C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors'
if (Test-Path -LiteralPath $p) { Get-Item -LiteralPath $p -Force } else { 'ABSENT' }
Test-Path -LiteralPath 'C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m'
```

Resultado:

| Verificação | Resultado |
| --- | --- |
| Arquivo `model.safetensors` | **ausente** |
| Diretório `hpsi-p04j-pythia70m` | **ausente** |
| Tamanho / datas / permissões / SHA-256 | não aplicáveis (arquivo inexistente) |

`%TEMP%` resolve para `C:\Users\lucas\AppData\Local\Temp`, o mesmo diretório usado na
P0-4J, portanto não se trata de um `TEMP` diferente.

---

## 4. AE2 — Busca local limitada

| # | Local | Justificativa | Comando (resumo) | Resultado |
| --- | --- | --- | --- | --- |
| 1 | `%TEMP%\hpsi-p04j-pythia70m` | caminho canônico do fixture | `Test-Path` no arquivo e no pai | arquivo e pai ausentes |
| 2 | Nível superior de `%TEMP%` | nome relacionado | `Get-ChildItem -File -Filter '*.safetensors'`; filtro `hpsi|pythia|safetensors|p04` | 0 arquivos; nenhum diretório com esse nome |
| 3 | 11 diretórios `%TEMP%\hpsi-*`, `*pythia*`, `*p04j*` | diretórios temporários do projeto | varredura recursiva por nome `safetensors|pythia` e por tamanho `166029852` | nenhum candidato |
| 4 | `.tmp-phase4`, `tests`, `fuzz`, `docs`, `.tmp-gpt2-*`, `tools` | fixtures e artefatos do HPSI | `*.safetensors` recursivo; arquivos de exatamente `166029852` bytes | nenhum com o tamanho esperado; apenas fixtures pequenas e artefatos derivados (§5) |
| 5 | `%TEMP%` (arquivos com exatamente `166029852` bytes) | filtro independente de nome | varredura por tamanho | nenhum resultado antes do cancelamento; coberto pelos itens 2–4 no escopo |
| 6 | `C:\Users\lucas\.cache\huggingface` | cache do ecossistema HF | `Test-Path` | **ausente** (consistente com a P0-4J, que registrou que nunca existiu) |
| 7 | `Downloads`, `Desktop`, `Documents` (profundidade 1) | destino manual plausível | filtro `hpsi|pythia|safetensors` | nenhum candidato |
| 8 | Raízes `C:\`, `D:\`, `E:\` (profundidade 2) | nome do fixture em outro volume | varredura por nome `hpsi-p04j|pythia` | nenhum resultado |
| 9 | Lixeira do usuário `S-1-5-21-…-1001` | evidência de remoção | 10 itens listados; filtro por tamanho/nome | nenhum candidato |
| 10 | Lixeira de sistema `S-1-5-18` | evidência de remoção | tentativa de enumeração | **acesso negado** (limitação §7) |
| 11 | `C:\Users\lucas\HPSI\.hpsi`, `C:\Users\lucas\.hpsi`, `C:\Users\lucas\.venv-hpsi` | estado local do projeto | filtro por nome/tamanho | nenhum candidato |
| 12 | `C:\Users\lucas\Modelos` | diretório nomeado "modelos" | inspeção de metadados | reparse point oculto/sistema, sem conteúdo acessível e **sem vínculo comprovado** com o HPSI; não foi buscado |

A varredura recursiva de todo o `%TEMP%` chegou a ser iniciada, mas foi interrompida
pelo reinício do runner. Ela foi substituída pelos itens 2–4, que cobrem os diretórios
temporários relacionados e os filtros de nome e tamanho. A varredura completa de todo o
disco permanece fora de escopo por proibição explícita.

---

## 5. AE3 — Identidade e proveniência

Identidade esperada:

| Campo | Valor |
| --- | --- |
| Nome | `model.safetensors` |
| Tamanho | `166 029 852` bytes |
| SHA-256 | `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` |
| Repositório | `EleutherAI/pythia-70m-deduped` |
| Revisão | `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` |

Candidatos encontrados e comparação:

| Candidato | Tamanho | SHA-256 | Comparação | Veredito |
| --- | ---: | --- | --- | --- |
| `.tmp-phase4/phaseV3P/e5-pythia-no-scalars.safetensors` | 166 029 168 | `16b06aaa5cf5fd501a199e379ffeacf0a7210fd23d064ca5a365f235e96a233a` | 684 bytes menor; header safetensors de 9 992 bytes (`08 27 00 00`), não os 10 664 do original; nome e fase indicam artefato E5 "sem escalares" | **rejeitado por tamanho e por origem** |
| `.tmp-phase4/phaseGen/copy/same/model.safetensors` | 269 060 552 | não calculado (tamanho já exclui) | 103 030 700 bytes maior; artefato da fase Gen (SmolLM2), não Pythia | **rejeitado por tamanho** |
| `.tmp-phase4/phaseGen/copy/renamed/model-copy.safetensors` | 269 060 552 | não calculado (tamanho já exclui) | idem | **rejeitado por tamanho** |
| `.tmp-phase4/phaseV3R/pythia94.hpsi` | 29 844 284 | `b55d0b6edff56f125550726ef4eb8b33e0ce1b7bf68e505698f0b2c204559479` | container HPSI derivado; hash confere com a P0-4S, mas o tamanho e o formato não são os do safetensors original | **rejeitado** |
| `.tmp-phase4/phaseV3P/{e2,e3,e4}-*.safetensors` | 4 194 416 / 25 166 296 / 74 | não calculados (tamanho já exclui) | variantes pequenas de máscaras/escalar | **rejeitados por tamanho** |
| `tests/fixtures/manifest_v3/corpus/tiny-*.safetensors` (3) | ≈ 38–40 KB | já fixados no `inventory.json` | fixtures sintéticas pequenas | **rejeitados por tamanho** |

Nenhum candidato tem `166 029 852` bytes, logo nenhum pode ter o SHA-256 esperado. Não
foi aceita igualdade de nome: dois candidatos se chamam `model.safetensors` e ambos
foram descartados pelo tamanho.

---

## 6. AE4 — Histórico e evidências locais

### 6.1 Linha do tempo documentada

| Data | Fonte | Evidência |
| --- | --- | --- |
| 2026-11-16 | `docs/audits/2026-11-16-hpsi-p04j-gpt-neox-t0.md` §2 | download por `curl` direto para `%TEMP%\hpsi-p04j-pythia70m`; `model.safetensors` = 166 029 852 B, SHA-256 `3da38833…`; `~/.cache/huggingface` inexistente |
| 2026-11-16 | `.tmp-phase4/phaseV3N/40-hashes-before.txt` (mtime 17:37:03 UTC) | `sha256sum` do caminho exato retorna `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` |
| 2026-11-16 | `.tmp-phase4/phaseV3N/48-hashes-final.txt` (mtime 17:56:26 UTC) | o mesmo caminho, o mesmo SHA-256, ao fim da fase — 5/5 artefatos de origem idênticos antes e depois |
| 2026-11-16 | `docs/audits/2026-11-16-hpsi-p04k-gpt-neox-design.md` §2 | artefato P0-4J presente; SHA-256 reconferido |
| 2026-11-17 | `docs/audits/2026-11-17-hpsi-p04r-b1-binding-implementation.md` | uso do arquivo de 166 029 852 B |
| 2026-11-18 | `docs/audits/2026-11-18-hpsi-p04s-b2-architecture-feasibility.md` §2.1 | checkpoint aberto em modo leitura no caminho canônico |
| 2026-12-04 | `docs/audits/2026-12-04-hpsi-d15ad-g0-g1-characterization.md` | registra o caminho **ausente** e as falhas de golden v3 dele dependentes |
| 2026-12-05 | esta auditoria | caminho e diretório pai ausentes |

Os dois arquivos `40-hashes-before.txt` e `48-hashes-final.txt` são a prova local mais
forte já existente: registram, com o caminho absoluto e o hash completo, que o arquivo
existiu com a identidade esperada em 2026-11-16. Eles são artefatos de scratch do
projeto, não foram produzidos nesta etapa e não foram alterados.

### 6.2 O que não foi encontrado

- Nenhum registro local de **movimentação**, **renomeação** ou **remoção** do fixture.
- Nenhum item correspondente na Lixeira do usuário (10 itens, nenhum com o tamanho ou
  nome relacionados). A Lixeira de sistema não é acessível ao usuário atual.
- Nenhum diretório `%TEMP%\hpsi-p04j-pythia70m` e nenhum `model.safetensors` no nível
  superior de `%TEMP%`.
- O diretório temporário relacionado mais antigo ainda presente em `%TEMP%` é
  `hpsi-d15j` (2026-11-26 20:11), posterior ao último uso documentado do checkpoint;
  isso é compatível com limpeza da área temporária, mas **não prova** a remoção.
- A configuração de Storage Sense do usuário contém políticas ativas e um valor de
  retenção de 30 (dias) para arquivos temporários. É evidência **circunstancial**: não
  identifica este arquivo nem registra sua exclusão.

Nenhuma proveniência foi inferida além do que os registros mostram.

---

## 7. Limitações

1. A varredura recursiva de todo o `%TEMP%` foi interrompida por reinício do runner e
   substituída por buscas direcionadas; arquivos temporários sem relação nominal com o
   projeto não foram varridos, por desenho e por proibição de varredura indiscriminada.
2. A Lixeira de sistema (`S-1-5-18`) não é legível pelo usuário atual.
3. Não há journal/USN nem log de eventos consultado; a investigação se limitou a
   registros já existentes e acessíveis, sem ferramentas forenses invasivas.
4. `C:\Users\lucas\Modelos` é um reparse point oculto/sistema sem conteúdo acessível e
   sem vínculo comprovado com o HPSI; não foi tratado como local de busca.
5. A conclusão vale para este host e para o escopo autorizado. Não é uma prova de que o
   arquivo nunca existiu fora dele, nem de que não exista em outra máquina ou backup
   externo não montado.

---

## 8. Estado final do Git

| Item | Valor |
| --- | --- |
| Ramo | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 104 + este relatório = 105 |
| Stash | 0 |
| Commits criados | nenhum |
| Operações remotas | nenhuma |

Nenhum arquivo existente foi criado, alterado, copiado, movido ou removido além deste
relatório. Nenhum download, instalação, `push`, `merge`, `rebase`, `tag`, `release` ou
`deploy` foi executado durante a investigação.

---

## 9. Conclusão

O fixture externo não está presente e não foi possível autenticar nenhuma cópia local.
A dependência do golden v3 permanece externa. G0 **não** é declarado concluído e a
ausência não constitui aprovação de G2–G9, de B3.6 ou de R-2.

```
CLASSIFICATION: FIXTURE_NOT_FOUND
G0_STATUS: BLOCKED_EXTERNAL_FIXTURE

PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED
G2_G9: NOT_EXECUTED
R2: OPEN
B3_6: BLOCKED
COMMIT_CREATED: NO
REMOTE_OPERATION: NONE
```
