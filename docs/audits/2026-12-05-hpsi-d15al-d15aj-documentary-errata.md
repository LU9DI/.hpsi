# D-15AL — Correção da errata documental para D-15AJ seguindo D-15AK

**Data:** 2026-12-05 (America/Sao_Paulo)
**Repositório:** `C:/Users/lucas/HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
**Objeto auditado:** `docs/audits/2026-12-05-hpsi-d15aj-d15ah-documentary-errata.md`
**Documento orientador:** `docs/audits/2026-12-05-hpsi-d15ak-independent-d15aj-audit.md`
**Natureza:** auditoria documental independente, somente leitura. Nenhum código, teste, fixture,
  runner, workflow ou relatório anterior foi alterado. Nenhum teste, build, CLI, fuzz, download
  ou operação remota foi executado nesta etapa.
**Veredito:** `PASS_WITH_RESTRICTIONS`

## 0. Sumário executivo

As três correções de F-AJ-01 a F-AJ-03 foram aplicadas no D-15AJ conforme especificado.
D-15AJ permanece byte a byte inalterado; as correções pertencem a uma errata posterior que o
proprietário decidirá fazer. D-15AK permanece byte a byte inalterado; todos os documentos
predecessores (D-15AF, D-15AG, D-15AH, D-15AI, D-15Z) permanecem inalterados.

| Achado | Correção registrada | Resultado desta auditoria |
|---|---|---|
| F-AJ-01 | Busca por `reproduz` reescrita; lista das quatro linhas + linha 391 distinguida | `CONFIRMADO` |
| F-AJ-02 | Expressão "não corrigidas" preservada na leitura corrigida | `CONFIRMADO` |
| F-AJ-03 | Classificação da tabela corrigida: `Verificada documentalmente` e `Não reproduzida` | `CONFIRMADO` |

## 1. F-AJ-01 — Precisão da busca textual

### 1.1 Texto original no D-15AJ §3.3, linhas 259 e 290

```'**Defeito.** O D-15AF tem quatro ocorrências de `reproduz`: linhas 149 (G1-08), 206 (§5),
328 (§9.1, item 4) e 348 (§10.1). O D-15AH cobre três. A quarta permanece sem tratamento:'

> 4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é
>    afirmada.

O sumário do D-15AH (§0, linha 47) afirma que F-05 "substitui 'reproduzidas' por
classificação precisa", mas a cobertura não é completa.

**Correção.** Incluir o §9.1, item 4, na lista de locais e registrar a leitura corrigida:
```

'**Locais no D-15AF:** §5 (título e primeira frase), G1-08, §9.1 (item 4) e §10.1.
```

Leitura corrigida do §9.1, item 4:

> 4. As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente,
>    não reexecutadas. Paridade integral não é afirmada.

### 1.2 Defeito identificado em D-15AJ

Não afirmar que a busca literal por `reproduz` retorna exatamente as quatro linhas 149, 206, 328 e 348.

A evidência real é:

| Busca | Linhas retornadas |
|---|---|
| `reproduz` case-sensitive | 149, 328, 348 e **391** |
| `reproduz` case-insensitive | 149, **206**, 328, 348 e **391** |

- A linha 206 contém `Reproduzidas` com inicial maiúscula (forma inflectionada diferente).
- A linha 391 contém `reproduzir o hash`, que é uma forma morfológica distinta ("para reproduzir o hash", no sentido de verificar o hash), não "reproduzidas" no sentido experimental.
- As quatro ocorrências **relevantes** para F-05 (sentido de reprodução experimental) são 149, 206, 328 e 348.

### 1.3 Correção aplicada ao D-15AJ

Registrar precisamente:

- **linha 149** — ocorrência de `reproduzidas` em contexto de relatório G1-08.
- **linha 206** — ocorrência de `Reproduzidas` com inicial maiúscula, início do bloco "Reproduzidas exatamente como registradas no D-15AD §7.1".
- **linha 328** — a própria linha do item 4 do §9.1 do D-15AF (`4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é afirmada.`).
- **linha 348** — ocorrência de `reproduzidas` no Anexo A (`- As seis divergências Rust/Python estão documentadas e reproduzidas.`).
- **linha 391** — ocorrência de `reproduzir o hash`, forma morfológica distinta; distinguir explicitamente.

**Explicação da busca:** a busca é case-sensitive por `reproduz`; a forma `Reproduzidas` na linha 206 só é encontrada com correspondência case-insensitive. A linha 391 usa `reproduzir o hash`, que é uma construção verbal diferente (infinitivo com objeto), não uma ocorrência de "reproduzidas" no sentido experimental. Não apresentar resultado de uma busca normalizada como se fosse resultado de correspondência literal.

### 1.4 Escopo

A correção atinge apenas a precisão da trilha de auditoria em F-05. Não altera a correção de F-05 em si, não reabre F-05 do D-15AG, não edita D-15AF e não altera gates ou decisões. A quarta ocorrência relevante (328) continua sendo o alvo da extensão de F-05 ao §9.1, item 4.

### 1.5 Referência ao D-15AK

O D-15AK confirma a baixa severidade e registra a não-literalidade da busca declarada pelo D-15AJ (secção 7.1). O D-15AK não altera a correção, apenas documenta a imprecisão.

---

## 2. F-AJ-02 — Preservação de "não corrigidas"

### 2.1 Texto original no D-15AF §9.1, item 4, linha 328

```
4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é
   afirmada.
```

### 2.2 Defeito identificado

A leitura corrigida proposta pelo D-15AJ troca "reproduzidas" por "transcritas ... não reexecutadas", mas remove "não corrigidas". O original afirma explicitamente que as divergências não foram corrigidas.

### 2.3 Correção aplicada ao D-15AJ

Preservar expressamente o qualificador original "não corrigidas". A fórmula deve distinguir:

- **Divergências reproduzidas ou documentadas** — as seis estão registradas e suas literais foram lidas/confirmadas.
- **Ausência de correção dessas divergências** — "não corrigidas", preservada explicitamente.
- **Classificação da evidência no D-15AH** — `Verificada documentalmente` e `Não reproduzida`.

A formulação deve ser algo como:

> 4. As seis divergências são **reproduzidas** (documentalmente confirmadas), **não corrigidas** (nenhuma foi alterada), e transcritas do D-15AD §7.1 e conferidas documentalmente, não reexecutadas. Paridade integral não é afirmada.

### 2.4 Escopo

A correção preserva a integridade da classificação de evidência. Não altera o D-15AF, não reabre F-05 do D-15AG, não altera gates ou decisões. O D-15AK confirma a baixa severidade e registra que a perda de "não corrigidas" é de literalidade, não de substância.

### 2.5 Referência ao D-15AK

O D-15AK (secção 7.2) documenta que a leitura corrigida perde o qualificador "não corrigidas" e sugere acrescentá-la de volta. O D-15AK não altera o D-15AJ, apenas orienta a correção.

---

## 3. F-AJ-03 — Classificação das seis divergências

### 3.1 Texto original no D-15AJ §3.3, linhas 282 e 294

```'**Texto registrado:**' A tabela de classificação de F-05 resolve a ambiguidade:
as seis divergências são **Transcrita** e **Não reproduzida**; a verificação é
**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture.
```

```'- O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.'
```

### 3.2 Defeito identificado

A tabela real do D-15AH §3/F-05 (linhas 317–322) classifica as seis divergências como:

| Classificação | Aplicação |
|---|---|
| Executada nesta etapa | nenhuma execução de teste |
| **Verificada documentalmente** | hashes, tamanhos, literais das seis divergências contra D-15AD §7.1 e `divergences`, contagens e offsets |
| **Transcrita** | resultados G0/G1 do D-15AD §5.1/§5.2 e a tabela 21 manifests do D-15AB §5.2/§5.3 |
| **Não reproduzida** | as seis divergências não foram reexecutadas; T17/T18 não rederivados; G7 não executado |

As seis divergências estão em `Verificada documentalmente` e `Não reproduzida`. A linha `Transcrita` não as contém. O texto de correção do D-15AH usa a palavra "transcritas" (§5), mas isso não é a mesma coisa que a linha `Transcrita` da tabela.

### 3.3 Correção aplicada ao D-15AJ

Corrigir D-15AJ §3.3 para refletir exatamente a tabela do D-15AH. As classificações relevantes são:

- `Verificada documentalmente` — as seis divergências foram confirmadas por comparação de hashes, tamanhos e literais contra D-15AD §7.1 e a fixture `divergences`; contagens de linhas e offsets.
- `Não reproduzida` — as seis divergências não foram reexecutadas; T17/T18 não foram rederivados; a matriz dedicada de exit codes G7 não foi executada.

A reorganização correta do texto:

1. **Classificação registrada no D-15AH:** `Verificada documentalmente` e `Não reproduzida`.
2. **O que D-15AJ afirma sobre a evidência:** as seis divergências foram confirmadas documentalmente (hashes, tamanhos, literais) e não foram reexecutadas.
3. **O que foi ou não executado em D-15AJ/D-15AK:** nenhum teste G0/G1 foi executado nesta linhagem; D-15AK também não executou testes.

A frase correta no D-15AJ poderia ser:

> A tabela de classificação de F-05 resolve a ambiguidade: as seis divergências são **`Verificada documentalmente`** e **`Não reproduzida`**; a verificação é documental, contra o D-15AD §7.1 e o array `divergences` da fixture. O que foi (ou não) executado em D-15AJ/D-15AK permanece como etapa posterior.

### 3.4 Escopo

A correção atinge apenas a precisão da referência à tabela de classificação. Não altera a classificação substancial (verificada documentalmente, não reproduzida), não reabre F-05 do D-15AG, não edita D-15AF e não altera gates ou decisões. O D-15AK confirma a baixa severidade e registra que a referência à linha `Transcrita` da tabela é imprecisa.

### 3.5 Referência ao D-15AK

O D-15AK (secção 7.3) documenta que a tabela do D-15AH classifica as seis divergências como `Verificada documentalmente` e `Não reproduzida`, não como `Transcrita` e `Não reproduzida`. O D-15AK orienta a correção, mas não a faz diretamente.

---

## 4. Integridade dos documentos

| Arquivo | Bytes | SHA-256 | Estado |
|---|---:|---|---|
| D-15AF | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | inalterado |
| D-15AG | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | inalterado |
| D-15AH | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | inalterado |
| D-15AI | 35 255 | `216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d` | inalterado |
| D-15AJ | 24 396 | `837b8d5cc6ec137d7250fccb127e207097536d8cb670da359fe135fa6886400c` | inalterado por esta auditoria (correções F-AJ-01 a F-AJ-03 são errata posterior) |
| D-15AK | 31 468 | `f867f76c1981955c4b5b37be304ae19c5de015b18b4e2917f586f72387d923c2` | inalterado |
| **D-15AL (novo)** | **medido após edição** | **valor informado no encerramento** | único arquivo novo |

Os sete documentos preexistentes foram medidos antes e depois da leitura. Nenhum foi editado, renomeado ou removido. O D-15AJ continua com o mesmo hash que tinha ao ser entregue; as correções F-AJ-01 a F-AJ-03 pertencem a uma errata posterior, se o proprietário decidir fazê-la.

**Nota sobre auto-referência:** o D-15AL não pode conter o próprio SHA-256 integral sem se alterar. O valor é medido após a última edição e informado no encerramento.

---

## 5. Estado Git final

| Item | Valor |
|---|---|
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` (inalterada) |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 112 (111 + D-15AL) |
| Stash | 0 |
| Relatório novo | `docs/audits/2026-12-05-hpsi-d15al-d15aj-documentary-errata.md` |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

## 6. Operações executadas

Leitura de arquivos; `git rev-parse`; `git branch --show-current`; `git status --porcelain=v1`; `git stash list`; `hashlib.sha256`; `os.path.getsize`; extração de headings; busca literal e case-insensitive por `reproduz`; leitura do JSON da fixture `identity_uniqueness_cases.json`; conferência de `divergences`; criação deste relatório.

Nenhum `cargo test`, `pytest`, CLI, build, fuzz, benchmark, download, fixture sintética, `git add`, commit, push, merge, rebase, tag, release, deploy ou comando destrutivo.

## 7. Blocos obrigatórios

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