# D-15AI — Auditoria independente da errata documental D-15AH

- **Data:** 2026-12-05 (America/Sao_Paulo)
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Objeto auditado:** `docs/audits/2026-12-05-hpsi-d15ah-d15af-documentary-errata.md`
- **Objeto da errata:** `docs/audits/2026-12-05-hpsi-d15af-evidence-consolidation-and-resumption-plan.md`
- **Origem dos achados F-01–F-09:** `docs/audits/2026-12-05-hpsi-d15ag-independent-d15af-audit.md`
- **Natureza:** auditoria documental independente, somente leitura. Nenhum código, teste, fixture,
  runner, workflow ou relatório anterior foi alterado. Nenhum teste, build, CLI, fuzz, download
  ou operação remota foi executado nesta etapa.
- **Veredito:** `PASS_WITH_RESTRICTIONS`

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

**Síntese:** os nove achados F-01 a F-09 do D-15AG estão substancialmente corrigidos no
D-15AH, e os valores criptográficos da ficha recalculada do D-15AF reproduzem-se
integralmente. A errata, porém, introduz quatro defeitos próprios: um **SHA-256 incorreto**
para o D-15Z revisão 01 (moderado, em dois locais), uma explicação técnica falsa sobre o
corte de 20 364 bytes (baixo), uma ocorrência residual de "reproduzidas" no D-15AF §9.1
(baixo) e uma faixa de seções inexistente na lista de fontes (baixo). Nenhum deles altera
gate, decisão, estado de R-2 ou autorização; nenhum altera o D-15AF ou o D-15AG. A errata é
aceitável como camada documental, com errata corretiva exigida antes de ser citada como
âncora de integridade.

---

## 0. Sumário executivo

### 0.1 Auditoria dos nove achados

| Achado | Severidade no D-15AG | Tratamento no D-15AH | Resultado desta auditoria |
| --- | --- | --- | --- |
| F-01 | Moderada | separa template aprovado, comportamento observado, preferência e envelope `OD-01` pendente | `CONFIRMADO` |
| F-02 | Baixa | remove "OD-10 contraditória" e registra pendência + recomendação | `CONFIRMADO` |
| F-03 | Moderada | recalcula bytes, offsets, hashes e contagens do corpo e do Anexo A | `CONFIRMADO` (valores); ressalva F-AH-02 |
| F-04 | Baixa | completa fontes por categoria, sem atribuição cruzada | `CONFIRMADO_COM_RESSALVA` (F-AH-04) |
| F-05 | Baixa | classifica execução, verificação, transcrição e não reprodução | `CONFIRMADO_COM_RESSALVA` (F-AH-03) |
| F-06 | Baixa | substitui "167 MB" por 166 029 852 B e unidades explícitas | `CONFIRMADO` |
| F-07 | Baixa | separa exit codes G0, caso v3 e matriz dedicada G7 | `CONFIRMADO` |
| F-08 | Baixa | declara limite de âncora e distingue evento, relatório, medição e ausência | `CONFIRMADO` |
| F-09 | Baixa | atribui 21/21 ao D-15AB e qualifica a reexecução G1 | `CONFIRMADO` |

### 0.2 Achados desta auditoria contra o D-15AH

| ID | Severidade | Local | Defeito | Correção exigida |
| --- | --- | --- | --- | --- |
| F-AH-01 | **Moderada** | D-15AH §1.3 (linha 99) e §7 (linha 668) | SHA-256 do D-15Z revisão 01 registrado como `…b6c6c313…`; o valor real é `…b6c6e313…` | corrigir as duas ocorrências |
| F-AH-02 | Baixa | D-15AH §4.5, segundo bullet | afirma que o corte de 20 364 bytes termina "no meio de um caractere multibyte"; o corte é limpo | corrigir a explicação, sem mudar os valores |
| F-AH-03 | Baixa | D-15AH F-05, "Locais" | não cobre o D-15AF §9.1 item 4, que ainda diz "são reproduzidas, não corrigidas" | estender F-05 ao §9.1 |
| F-AH-04 | Baixa | D-15AH §5.1, linha do D-15AE | cita "§1–§10", mas o D-15AE termina no §9 | corrigir a faixa; qualificar a citação de §1.3 |

Nenhum achado desta lista afeta os gates, as decisões pendentes, o estado de R-2 ou a
autorização de implementação. F-AH-01 é o único que exige correção antes de o D-15AH ser
usado como referência de hash.

---

## 1. Baseline e integridade do objeto

### 1.1 Estado Git no início da auditoria

| Item | Valor esperado | Valor medido | Situação |
| --- | --- | --- | --- |
| Repositório | `C:/Users/lucas/HPSI` | `C:/Users/lucas/HPSI` | confere |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `feat/hpsi-v0.2-p0-4-smollm2-t0` | confere |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | confere |
| Staged | 0 | 0 | confere |
| Rastreados modificados | 0 | 0 | confere |
| Não rastreados | 108 | 108 | confere |
| Stash | 0 | 0 | confere |

Não houve divergência inesperada; a auditoria prosseguiu sem interrupção. As 108 entradas
são as 107 do fechamento do D-15AH mais o próprio D-15AH. D-15AD, D-15AE e D-15AH constam
como `??` (não rastreados), o que sustenta a premissa do F-08 sobre ausência de âncora via
Git.

### 1.2 Hashes dos três documentos centrais

| Documento | Bytes | SHA-256 medido | SHA-256 do enunciado | Situação |
| --- | ---: | --- | --- | --- |
| D-15AF (objeto da errata) | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | idêntico | confere |
| D-15AG (origem dos achados) | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | idêntico | confere |
| D-15AH (objeto auditado) | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | idêntico | confere |

O D-15AH também tem 737 terminadores LF (738 tokens de `split`), 546 linhas não vazias,
sem BOM e sem CRLF. As referências de linha neste relatório correspondem a essa versão
(37 567 bytes / `5b1e2595…`). O D-15AH não foi editado por esta auditoria.

### 1.3 Fontes consultadas nesta auditoria

| Documento | Uso nesta auditoria |
| --- | --- |
| D-15AH | objeto auditado, lido integralmente |
| D-15AG | achados F-01–F-09 e baseline |
| D-15AF | texto citado, ficha do Anexo A e §9.1 |
| D-15AC | §1.2, §1.3, §4.4, §9.1, §10.5, §11.3 |
| D-15AD | §2.3, §4.1, §4.2, §5.1, §5.2, §5.3, §5.4, §7.1, §7.3, §7.4 |
| D-15AE | cabeçalho, §5 e §6.1 |
| D-15AB | §5.2 e §5.3 |
| D-15AA | §4.3 |
| D-15Z rev. 01 | hash integral e seções |

Todas foram lidas em modo texto; os hashes e as medições de bytes foram feitos em modo
binário. Nenhum documento-fonte foi reescrito.

---

## 2. Método

1. Leitura integral do D-15AH e do D-15AG, e leitura dirigida das seções-fonte citadas.
2. Para cada achado, comparação em três camadas: (a) o que o D-15AG observou; (b) o que o
   D-15AH registrou; (c) o que a fonte primária diz literalmente.
3. Recomputação independente da estrutura do D-15AF em modo binário: busca da sequência
   `\n---\n\n## Anexo A`, offsets, recortes `[0, n)`, SHA-256 com `hashlib.sha256`, índice
   de caractere com `str.find` sobre a decodificação UTF-8 e contagens de linhas por três
   convenções explícitas (terminadores LF, tokens de `split("\n")`, tokens não vazios).
4. Verificação de que os hashes atribuídos à errata coincidem com os arquivos reais, não
   apenas com o texto de outros relatórios.
5. Nenhuma escrita além deste relatório; nenhuma execução de teste, build, CLI ou download.

Ferramentas: leitura de arquivos, `git rev-parse`, `git branch --show-current`,
`git status --porcelain=v1`, `git stash list`, Python 3.14.6 (`hashlib`, `os`, `re`) e
`Get-FileHash`/`Get-Item` para conferência cruzada. Nenhum comando destrutivo.

---

## 3. Auditoria dos achados F-01 a F-09

### F-01 — Envelope do template D4 versus `OD-01` (moderada)

**Observação do D-15AG.** O D-15AF §7, linha D3, descreve a decisão como "mensagem sem
`{alias_entry}: `", o que pode ser lido como envelope já decidido, embora `OD-01` esteja
pendente no D-15AC.

**Tratamento no D-15AH.** §3/F-01 (linhas 129–167). Cita literalmente a linha D3 (linha
136), separa quatro camadas (decisão normativa, decisão pendente, comportamento observado,
preferência técnica) e substitui a leitura por "template literal aprovado (D-15AA §4.3);
código `v3.schema.duplicate_alias`; o envelope … é a decisão pendente `OD-01` … não
aprovada e exigida antes de G2" (linha 160).

**Conferência na fonte primária.**

- D-15AA §4.3 (linhas 176–198): aprova o template literal que começa em
  `alias "<alias>" of "<alias_entry>" …`, confirma a reutilização de
  `v3.schema.duplicate_alias` e não menciona envelope.
- D-15AC §4.4 (linhas 265–280): o template normativo é "mensagem inteira, sem prefixo
  `{entrada}: `"; o plano **interpreta** "exato" e registra que, se o proprietário
  pretendia `{alias_entry}: `, "isso é a decisão pendente OD-01 e precisa ser resolvida
  antes do gate G2".
- D-15AC §11.3 (linhas 874–889): `OD-01` está na tabela "Decisões pendentes do
  proprietário", com recomendação "Mensagem inteira, sem prefixo", e a frase "Nenhuma
  dessas decisões é tomada por este documento".
- D-15AF §8.2 (linha 307): exige "`OD-01` resolvida (envelope do template)" antes de G2.

**Verificação de não aprovação implícita.** O D-15AH afirma "nenhuma das duas formas
aprovada" (linha 153) e mantém `OD-01` bloqueando G2. Nenhuma passagem do D-15AH trata o
envelope como decidido. A preferência do plano é rotulada como recomendação, e o
comportamento v1/v2 como observação. Correto.

**Resultado:** `CONFIRMADO`. A correção resolve o defeito sem reabrir D3, sem alterar o
template e sem ampliar autorização. Severidade moderada preservada.

**Nota menor (não eleva o veredito):** a frase "o D-15AA §4.3 aprova apenas o template
literal" é ligeiramente restritiva, porque D3 também confirma a reutilização do código e
quatro regras de não alteração. A frase corrigida do próprio D-15AH inclui o código, de
modo que não há efeito prático.

---

### F-02 — "OD-10 contraditória" (baixa)

**Observação do D-15AG.** O D-15AF §8.3 chama `OD-10` de "contraditória não foi tomada",
caracterização sem apoio no D-15AC.

**Tratamento no D-15AH.** §3/F-02 (linhas 171–201). Cita o texto original (linha 177),
reproduz a linha `OD-10` do D-15AC §11.3 e substitui a frase por "decisão pendente do
proprietário, com recomendação 'Não; B3.6 continua `BLOCKED` e exige etapa própria'"
(linha 196).

**Conferência na fonte primária.** D-15AC §11.3, linha 887: "| OD-10 | Liberar B3.6? |
Não; B3.6 continua `BLOCKED` e exige etapa própria. | G9 |". Linha 889: "**Nenhuma dessas
decisões é tomada por este documento.**" Busca por "contradit" nos seis documentos-fonte
(D-15AA, D-15AB, D-15AC, D-15AD, D-15AE, D-15Z rev. 01): nenhuma ocorrência. A palavra não
tem apoio documental.

**Verificação de estado.** O D-15AH não declara a recomendação como decisão, não altera
B3.6 e não abre caminho para liberação (`BLOCKED` mantido nas linhas 26 e 733).

**Resultado:** `CONFIRMADO`. Severidade baixa preservada.

---

### F-03 — Ficha de integridade do corpo (moderada)

**Observação do D-15AG.** O Anexo A do D-15AF registra 20 364 bytes, 297 linhas e hash
`b990d283…` para o corpo; o corpo real tem 20 791 bytes (20 792 com o LF) e hash
`b484dae7…` (`b9b15e6b…` com LF).

**Tratamento no D-15AH.** §3/F-03 (linhas 205–257), com ficha completa na §4 (linhas
498–583). Define o delimitador, os offsets, os recortes com e sem LF, a inclusão ou
exclusão da linha em branco, o método e as três convenções de contagem.

**Recomputação independente.** Ver §4.3 e §4.4 deste relatório. Todos os valores publicados
pelo D-15AH reproduzem-se exatamente: arquivo 21 884 B / `34e6b406…`; corpo 20 791 B /
`b484dae7…`; corpo + LF 20 792 B / `b9b15e6b…`; Anexo A 1 087 B / `cddd3f9e…`; Anexo A com
a linha em branco 1 088 B / `e537c277…`; corte de 20 364 B / `b990d283…`; índice de
caractere 20 364; delimitador de 16 bytes no offset 20 791, com ocorrência única; contagens
377/378/297, 19/20/16 e 399/400/314.

**Resultado:** `CONFIRMADO` quanto aos valores e à reprodutibilidade. Há um erro apenas na
explicação do bullet sobre truncamento multibyte (F-AH-02), que não afeta nenhum número.

---

### F-04 — Lista de fontes efetivamente consultadas (baixa)

**Observação do D-15AG.** A lista do Anexo A omite seções usadas pelo D-15AF: D-15AD §2.3 e
§4.1, D-15AC §4.4/§11.3 e §1.3.

**Tratamento no D-15AH.** §3/F-04 (linhas 261–290) e §5 (linhas 587–636), com quatro
categorias: fontes primárias, predecessoras referenciadas, artefatos de teste e evidência
histórica. A §5.2 declara explicitamente que as predecessoras são citação herdada e não
foram relidas.

**Conferência.**

- D-15AD §2.3 existe (linhas 84–94) e é citado pelo D-15AF §2 (linha 84); a lista do
  Anexo A realmente não o inclui. Correto.
- D-15AD §4.1 existe (linhas 122–141) e fornece as contagens 6 360/81/333 usadas no D-15AF
  §4 (linha 142). Correto.
- D-15AC §4.4 e §11.3 sustentam `OD-01` e `OD-10` usados no D-15AF §7 e §8. Correto.
- D-15AC §1.3 descreve o corpus v3 de 74 casos; a contagem T18/74, porém, também está em
  D-15AD §7.3 (linha 349), já coberto pela faixa "D-15AD §5–§7" da lista original. A
  inclusão de §1.3 é legítima, mas o argumento de que a afirmação ficaria sem fonte é
  exagerado para esse item.
- A tabela §5.1 cita "D-15AE §1–§10"; o D-15AE termina no §9 (F-AH-04).

**Resultado:** `CONFIRMADO_COM_RESSALVA`. A omissão é real e a correção é adequada; as
faixas de seção contêm uma imprecisão (F-AH-04). Severidade baixa preservada.

---

### F-05 — "Reproduzidas" pode sugerir execução (baixa)

**Observação do D-15AG.** O D-15AF usa "reproduzidas" em §5, G1-08 e §10.1, embora nenhum
teste tenha sido executado.

**Tratamento no D-15AH.** §3/F-05 (linhas 294–329). Define quatro classificações
(executada nesta etapa, verificada documentalmente, transcrita, não reproduzida) e propõe
"transcritas do D-15AD §7.1 e conferidas documentalmente" (§5), "registradas e verificadas
documentalmente" (G1-08) e "documentadas e conferidas documentalmente" (§10.1).

**Conferência.**

- D-15AF §5 (linhas 204–216) transcreve literalmente as seis divergências do D-15AD §7.1
  (linhas 322–331). Comparação linha a linha: idênticas.
- D-15AF §9.1 (linhas 321–323) declara que nenhum teste foi executado. Correto.
- D-15AF §10.1 (linha 348) e G1-08 (linha 149) são as outras duas ocorrências cobertas.
- **Permanece uma quarta ocorrência:** D-15AF §9.1, item 4 (linha 328): "As seis
  divergências são reproduzidas, não corrigidas." O D-15AH não a lista nem a corrige
  (F-AH-03), embora o sumário afirme que "reproduzidas" foi substituído por classificação
  precisa.

**Resultado:** `CONFIRMADO_COM_RESSALVA`. A classificação é correta e não sugere execução;
a cobertura das ocorrências é incompleta. Severidade baixa preservada.

---

### F-06 — "P0-4R (167 MB)" (baixa)

**Observação do D-15AG.** O D-15AF §6 usa "167 MB" para um arquivo de 166 029 852 bytes.

**Tratamento no D-15AH.** §3/F-06 (linhas 333–363). Registra 166 029 852 B, 166,029852 MB
decimal e 158,33840560913086 MiB, e substitui por "166 029 852 bytes; ≈166,03 MB decimal;
≈158,34 MiB" (linha 358).

**Conferência.**

- D-15AE §5 (linhas 138–139): tamanho `166 029 852` bytes e SHA-256 `3da38833…`.
- Aritmética: 166 029 852 / 10⁶ = 166,029852 MB; 166 029 852 / 2²⁰ = 158,33840560913086
  MiB. Arredondar o valor decimal para inteiro dá 166, não 167. Correto.
- O D-15AF §8.1 já usa 166 029 852 bytes como critério; o D-15AH não o altera.

**Resultado:** `CONFIRMADO`. Severidade baixa preservada.

---

### F-07 — Exit codes entre G0-06/G0-07 e G0-09 (baixa)

**Observação do D-15AG.** O D-15AF trata "exit codes de CLI" como não executados, embora
"CLI exit codes" seja uma das quatro falhas do G0-P3.

**Tratamento no D-15AH.** §3/F-07 (linhas 367–401). Separa três objetos: exit codes dos
comandos G0 (R1 0, P1 0, P2 0, R2 1, P3 1), o caso v3 "CLI exit codes" entre as quatro
falhas, e a matriz dedicada de contrato 0/1 e 0/2 do G7 (`NOT_EXECUTED`).

**Conferência.**

- D-15AD §5.1 (linhas 162–168): exits 0, 0, 0, 1, 1 para G0-R1/P1/P2/R2/P3; G0-P3 com 95
  passed, 4 failed e 2 skipped.
- D-15AD §5.1 (linha 183): "Python: 4 failed (P2, P2-noconfig, parity case-by-case, CLI
  exit codes)".
- D-15AD §4.2 (linha 152): nenhum teste de exit code de CLI foi criado; pertence a G7.
- D-15AD §5.4 (linha 289): "exit codes de CLI: G7" entre os não executados.
- D-15AC §10.5 (linhas 792–801): CLI v1/v2 rejeita com 1; CLI v3 rejeita com 2; aceitação
  com 0. O contrato "0/1 e 0/2" está correto.

**Resultado:** `CONFIRMADO`. Nenhum exit code é promovido; o caso v3 continua falho por
fixture e a matriz G7 continua não executada.

**Observação (não é defeito do D-15AH):** o D-15AD §7.4 (linha 355) também afirma "Nenhum
teste de exit code de CLI foi executado; isso é G7", o que conflita com o §5.1 do próprio
D-15AD. O D-15AH não cita o §7.4, mas também não reproduz a frase; a correção de F-07
permanece válida. A tensão é da fonte e fica registrada como limitação herdada.

---

### F-08 — Não-alteração de D-15AD/D-15AE sem âncora (baixa)

**Observação do D-15AG.** "Nenhum predecessor foi editado" é mais forte do que a evidência
para D-15AD/D-15AE, que não têm hash registrado em documento anterior.

**Tratamento no D-15AH.** §3/F-08 (linhas 405–459). Declara a limitação, monta a tabela de
âncoras e distingue evento, primeira evidência de hash, uso, data do relatório, primeira
medição e ausência atual, sem inventar timestamps.

**Conferência.**

- D-15AD §2.3 registra `C3488420…`, `3A71C78E…` e `99EC9F60…`; os hashes atuais conferem.
  D-15AB §2.2 e D-15AC §1.2 registram `D14323A1…` para D-15Z rev. 01.
- D-15AD e D-15AE constam como não rastreados no Git (`??`), confirmando a premissa.
- D-15AE §6.1 (linhas 164–173): download em 16/11 por P0-4J §2; `40-hashes-before.txt`
  com mtime 17:37:03 UTC; `48-hashes-final.txt` com mtime 17:56:26 UTC; uso em 17/11 por
  P0-4R; uso em 18/11 por P0-4S §2.1; D-15AD em 04/12 registra ausência; "esta auditoria"
  em 05/12 confirma ausência.
- D-15AE tem data canônica 2026-12-04 e execução 2026-12-05 (cabeçalho, linhas 3–4), o que
  sustenta a linha "Data do relatório D-15AE | 2026-12-04 (execução em 2026-12-05)".
- Nenhum timestamp é inferido além dos registrados.

**Resultado:** `CONFIRMADO`. Severidade baixa preservada.

---

### F-09 — Proveniência do 21/21 D6-B (baixa)

**Observação do D-15AG.** O resultado "8 A / 13 R; 21/21" é do D-15AB; o G1 apenas reexecuta
o corpus congelado e não publica tabela 21/21 própria.

**Tratamento no D-15AH.** §3/F-09 (linhas 463–494). Atribui o número ao D-15AB §5.2/§5.3 e
qualifica a reexecução: "reexecutados pelos runners G1 sobre o corpus congelado; G1 não
publica tabela 21/21 independente" (linha 488).

**Conferência.**

- D-15AB §5.3, linha 261: "| 21 manifests | 8 A / 13 R | 8 A / 13 R | 21/21 |".
- D-15AD §5.2 (linhas 195–196): G1-R com 2 testes de corpus + 6 de unicidade; G1-P com 16
  testes. D-15AD §5.3 (linhas 219–249) publica matriz por caso G01–G17, sem linha 21/21.
- D-15AD §5.4 (linha 280) registra "T19: 21 D6-B, 8 aceitos / 13 rejeitados", isto é,
  transcrição do D-15AB, não uma reconciliação independente.

**Resultado:** `CONFIRMADO`. A distinção entre a execução original (D-15AB) e a reexecução
posterior (G1, sobre o corpus congelado) está explícita. Severidade baixa preservada.

---

## 4. Verificações especiais

### 4.1 OD-01

| Verificação | Resultado |
| --- | --- |
| O D-15AH declara `OD-01` pendente? | sim — §2 regra 3, F-01 e §7 |
| O envelope é tratado como aprovado em algum ponto? | não — a tabela de camadas diz "nenhuma das duas formas aprovada" |
| A preferência do plano é separada da decisão? | sim — rotulada "recomendação, não aprovação" |
| G2 continua condicionado a `OD-01`? | sim — "exigida antes de G2" |
| Fonte primária confirma? | D-15AC §4.4 e §11.3; D-15AA §4.3 |

**Conclusão:** `OD-01` permanece pendente; não houve aprovação implícita.

### 4.2 OD-10

| Verificação | Resultado |
| --- | --- |
| O D-15AH volta a chamar `OD-10` de contraditória? | não — a palavra só aparece citando o defeito original |
| A pendência é distinguida de decisão aprovada? | sim — "decisão pendente do proprietário, com recomendação" |
| B3.6 permanece bloqueado? | sim — `B3_6: BLOCKED` no cabeçalho, §2 e encerramento |
| Fonte primária confirma? | D-15AC §11.3, linha 887, e linha 889 |

**Conclusão:** a correção é fiel; nenhuma contradição é reafirmada e nenhuma liberação é
sugerida.

### 4.3 Recomputação independente do D-15AF

Método: leitura binária; `m = b"\n---\n\n## Anexo A"`; `off = b.find(m)`; recortes com
`b[a:b]`; SHA-256 com `hashlib.sha256`; índice de caractere com `t.find(m.decode())`, em que
`t = b.decode("utf-8")`.

| Item | Valor independente | Valor no D-15AH | Confere |
| --- | --- | --- | :---: |
| Bytes integrais | 21 884 | 21 884 | sim |
| SHA-256 integral | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | idêntico | sim |
| Ocorrências do delimitador | 1 | 1 | sim |
| Offset de byte do delimitador | 20 791 | 20 791 | sim |
| Índice de caractere do delimitador | 20 364 | 20 364 | sim |
| Bytes do delimitador | 16 | 16 | sim |
| Corpo `[0, 20 791)` | 20 791 B | 20 791 B | sim |
| SHA-256 do corpo | `b484dae73300b16641febd897faae28ed3d3145e2d9d277b6c007dbaf0e8c169` | idêntico | sim |
| Corpo + LF `[0, 20 792)` | 20 792 B | 20 792 B | sim |
| SHA-256 do corpo + LF | `b9b15e6bed814346e689416cfca3ec2e1d7867012b34641740160c984a9c6cf7` | idêntico | sim |
| Anexo A `[20 797, 21 884)` | 1 087 B | 1 087 B | sim |
| SHA-256 do Anexo A | `cddd3f9eb3667899ea509d7604bebf2a608fcc68952b76cee65ab110cd72b3d6` | idêntico | sim |
| Anexo A + linha em branco `[20 796, 21 884)` | 1 088 B | 1 088 B | sim |
| SHA-256 dessa variante | `e537c277a85c795cd6aa1ce9c5c1f56ffc2a4ddc900db2273cd08d9aa4538db7` | idêntico | sim |
| Corte `[0, 20 364)` | 20 364 B | 20 364 B | sim |
| SHA-256 do corte | `b990d28302f90dbed665e75eaa0bf48fca2d07b19f868b88fe2b80de794beca6` | idêntico | sim |

Estrutura do delimitador: o byte 20 791 é `0A` (LF); `---` ocupa 20 792–20 794; o LF
seguinte ocupa 20 795; a linha em branco ocupa 20 796; `## Anexo A` começa em 20 797 e
ocupa 10 bytes (20 797–20 806). Total: 16 bytes. Todos os limites publicados pelo D-15AH
reproduzem o arquivo real.

Contagens de linhas:

| Recorte | Linhas de conteúdo | Tokens de `split("\n")` | Não vazias |
| --- | ---: | ---: | ---: |
| Corpo `[0, 20 791)` | 377 | 378 | 297 |
| Anexo A `[20 797, 21 884)` | 19 | 20 | 16 |
| Integral | 399 | 400 | 314 |

O prefixo de 20 364 caracteres reencoda em 20 791 bytes, confirmando que 20 364 é índice de
caractere e 20 791 é o offset de byte. Os primeiros 20 364 **bytes** decodificam em 19 955
caracteres, mas **terminam em limite de caractere** — ver F-AH-02.

**Conclusão:** a ficha recalculada do D-15AH é integralmente reprodutível e corrige F-03.

### 4.4 Proveniência e execução

| Verificação | Evidência | Resultado |
| --- | --- | --- |
| 21/21 atribuído ao D-15AB | D-15AH F-09 cita D-15AB §5.2/§5.3; D-15AB §5.3 linha 261 | `CONFIRMADO` |
| Reexecução G1 distinguida da execução original | "reexecutados pelos runners G1 sobre o corpus congelado"; D-15AD §5.2/§5.3 sem tabela 21/21 | `CONFIRMADO` |
| Resultados históricos não apresentados como execução da errata | D-15AH §6: "Executado nesta errata: não"; "Transcrito: sim" | `CONFIRMADO` |
| G0 e G7 sem mistura de exit codes | D-15AH F-07 separa harness, caso v3 e matriz G7; D-15AD §5.1/§4.2/§5.4 e D-15AC §10.5 | `CONFIRMADO` |
| Seis divergências transcritas, não reexecutadas | D-15AF §5 idêntico a D-15AD §7.1; D-15AH §6 | `CONFIRMADO` |

Nenhuma linha do D-15AH alega execução de teste nesta etapa. A §8.2 lista apenas leitura,
medições e escrita do relatório.

---

## 5. Achados desta auditoria sobre o D-15AH

### F-AH-01 — SHA-256 incorreto do D-15Z revisão 01 (moderada)

**Local:** D-15AH §1.3, linha 99, e §7, linha 668.

**Texto registrado:**

```
| 6 | `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md` | 8 561 | `d14323a14286652fb894b1f9b6c6c31301aabe8b144eceaa5a842b8719bd6958` |
```

**Valor real medido:** `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958`
(8 561 bytes). A diferença é de um único caractere hexadecimal: o D-15AH registra
`…b6c6c313…`, o arquivo produz `…b6c6e313…`.

**Evidência cruzada.**

| Documento | Valor | Situação |
| --- | --- | --- |
| D-15Z rev. 01 (medido agora) | `…b6c6e313…` | correto |
| D-15AF §2, linha 81 | `…b6c6e313…` | correto |
| D-15AG §2.1, linha 92 | `…b6c6e313…` | correto |
| D-15AH §1.3, linha 99 | `…b6c6c313…` | **incorreto** |
| D-15AH §7, linha 668 | `…b6c6c313…` | **incorreto** |

**Impacto.** O D-15AH afirma, na linha 103, que "os seis primeiros mantêm os hashes já
registrados no D-15AF §2". Para o D-15Z isso é falso. Um leitor que use a tabela do D-15AH
como âncora pode concluir incorretamente que o D-15Z foi alterado, ou registrar um hash que
não corresponde a nenhum arquivo. É exatamente a classe de defeito que a errata existe para
corrigir, agora reintroduzida em uma célula criptográfica.

**Escopo do impacto.** Não afeta F-01–F-09, não afeta os hashes do D-15AF ou do D-15AG, não
altera gate nem decisão. O D-15AF e o D-15AG permanecem corretos e autoritativos para esse
valor.

**Correção exigida.** Substituir as duas ocorrências por
`d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` e reconferir a frase da
linha 103 contra os seis valores.

---

### F-AH-02 — Explicação falsa de truncamento multibyte (baixa)

**Local:** D-15AH §4.5, segundo bullet (linhas 560–562).

**Texto registrado:**

> Os primeiros 20 364 **bytes** decodificam para 19 955 caracteres; ou seja, o corte de
> 20 364 bytes termina no meio de um caractere multibyte e não coincide com o fim do corpo.

**Medição.** `b[:20364].decode("utf-8")` decodifica **sem erro**, produzindo 19 955
caracteres e terminando em `…de de autori`. Os bytes 20 364–20 367 são
`7a 61 c3 a7` (`z`, `a`, `ç`), isto é, o corte termina imediatamente antes de um `z` ASCII.
Portanto o corte está em limite de caractere; não há caractere multibyte dividido.

**Impacto.** O número 19 955 está certo e a conclusão "não coincide com o fim do corpo"
também (faltam 427 bytes). O erro é de raciocínio: a redução de 20 364 bytes para 19 955
caracteres decorre de caracteres multibyte **anteriores** ao corte, não de um caractere
partido. Um reprodutor que siga a explicação pode procurar um corte inválido que não existe.

**Correção exigida.** Substituir por: "os primeiros 20 364 bytes decodificam em 19 955
caracteres porque o texto anterior contém caracteres multibyte; o corte termina em limite
de caractere e fica 427 bytes antes do fim do corpo". Os hashes e as contagens não mudam.

---

### F-AH-03 — F-05 não cobre o §9.1 do D-15AF (baixa)

**Local:** D-15AH §3/F-05, "Locais no D-15AF" (linha 296), e §0 (linha 47).

**Defeito.** O D-15AF §9.1, item 4, linha 328, ainda diz:

> As seis divergências são reproduzidas, não corrigidas. Paridade integral não é afirmada.

O D-15AH cobre §5, G1-08 e §10.1, mas não essa ocorrência, embora o sumário executivo
declare que F-05 "substitui 'reproduzidas' por classificação precisa". A ambiguidade que
F-05 combate permanece em um dos quatro locais do próprio D-15AF.

**Evidência.** Busca por `reproduz` no D-15AF: linhas 149 (G1-08), 206 (§5), 328 (§9.1) e
348 (§10.1). As linhas 149, 206 e 348 estão cobertas; a 328 não.

**Impacto.** Baixo: a §6 do D-15AH classifica as seis divergências como transcritas e não
reproduzidas, o que mitiga a leitura. Ainda assim, o texto original segue ambíguo no ponto
que a errata deveria fechar.

**Correção exigida.** Estender F-05 ao §9.1, item 4, com a leitura "transcritas do D-15AD
§7.1 e conferidas documentalmente, não reexecutadas".

---

### F-AH-04 — Faixa de seções inexistente e citação redundante (baixa)

**Local:** D-15AH §5.1, linha do D-15AE (linha 598); e §3/F-04 (linhas 269–271 e 280).

**Defeito 1.** A tabela de fontes primárias registra "D-15AE | §1–§10", mas o D-15AE tem
apenas §0–§9 (Veredito, Baseline, Escopo, AE1–AE4, Limitações, Estado final, Conclusão).
Não existe §10.

**Defeito 2.** O texto de F-04 afirma que a lista original omitia "D-15AC §1.3 (contagem
T18/74)" e que "algumas afirmações não têm seção-fonte explícita". A contagem T18/74 está
em D-15AD §7.3 (linha 349), já coberta pela faixa "D-15AD §5–§7" da lista original. A
inclusão de §1.3 é legítima como fonte do corpus de 74 casos, mas o argumento de ausência
de fonte é exagerado para esse item. O D-15AG trazia a ressalva; o D-15AH a omitiu.

**Impacto.** Baixo, mas ocorre na seção que corrige exatamente a precisão das citações
(F-04), o que enfraquece o próprio remédio.

**Correção exigida.** Trocar "§1–§10" por "§1–§9"; qualificar §1.3 como fonte complementar
do corpus, mantendo D-15AD §7.3 como fonte da contagem T18.

---

### 5.5 Observações que não elevam o veredito

1. **F-01, "aprova apenas o template literal".** D-15AA §4.3 também confirma a
   reutilização de `v3.schema.duplicate_alias` e quatro regras de não alteração. A frase
   corrigida do D-15AH inclui o código, então não há efeito prático; a redação poderia dizer
   "aprova o template literal e a reutilização do código, sem decidir o envelope".
2. **D-15AD §7.4 versus §5.1.** O §7.4 diz que nenhum teste de exit code de CLI foi
   executado; o §5.1 lista "CLI exit codes" entre as quatro falhas. O D-15AH resolve a
   leitura no nível do D-15AF e não cita o §7.4; a tensão da fonte permanece registrada
   como limitação herdada, não como defeito da errata.
3. **F-09, "G1 apenas reexecuta".** A expressão é aceitável no contexto, mas G1 executa o
   corpus congelado como teste; "reexecuta" descreve corretamente a relação com a
   reconciliação original do D-15AB.

---

## 6. Integridade dos originais

| Arquivo | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AF | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | inalterado |
| D-15AG | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | inalterado |
| D-15AH | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | inalterado por esta auditoria |
| D-15AC | 70 582 | `c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110` | inalterado |
| D-15AD | 21 099 | `2c5f29a7a3932e5a5c7a89065a80ffb745fccbb16dfc6ea31d0771091d697ded` | inalterado |
| D-15AE | 12 582 | `f8954f2d45208a5e1b51d0f8b0b1b0d6139fc5fe1326b1e8f119d92ebe26fa27` | inalterado |
| D-15AB | 31 772 | `3a71c78ed77247c12a4b170b58f69c91b57331c35c2089d274a394e96c9167b2` | inalterado |
| D-15AA | 19 082 | `99ec9f605f0a8fb1b26073b182460c9ad39249dd33c115e85125994785ba4ce1` | inalterado |
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | inalterado |

Os hashes foram medidos antes e depois da leitura. O D-15AF e o D-15AG coincidem com o
enunciado e com os registros anteriores. Nenhum predecessor foi editado, renomeado ou
removido. O único arquivo novo desta etapa é este relatório.

**Nota sobre o D-15AH:** ele permanece byte a byte como foi entregue; esta auditoria não o
corrigiu. As correções de F-AH-01 a F-AH-04 pertencem a uma errata posterior.

---

## 7. Veredito

**`PASS_WITH_RESTRICTIONS`**

O D-15AH cumpre o objetivo central: os nove achados F-01 a F-09 do D-15AG estão tratados
com texto original localizado, defeito explicado, correção delimitada, fonte primária
identificada e rastreabilidade ao D-15AG. A ficha recalculada do D-15AF é reprodutível e
substitui corretamente 20 364/`b990d283…` por 20 791/`b484dae7…` (20 792/`b9b15e6b…` com
LF). `OD-01` e `OD-10` permanecem pendentes, sem aprovação implícita. Nenhum gate é
promovido, nenhum risco é fechado, nenhuma autorização é ampliada. O D-15AF e o D-15AG
permanecem byte a byte inalterados.

As restrições são:

1. **F-AH-01 (moderada):** o SHA-256 do D-15Z revisão 01 está errado em dois locais. Até a
   correção, o D-15AH não deve ser citado como âncora de integridade para esse arquivo;
   use D-15AF §2 ou D-15AG §2.1, que trazem o valor correto.
2. **F-AH-02, F-AH-03 e F-AH-04 (baixas):** explicam errado o corte de 20 364 bytes, deixam
   uma ocorrência de "reproduzidas" no D-15AF §9.1 e citam uma seção inexistente do D-15AE.
   Nenhum altera números, gates ou decisões.

**Recomendação:** registrar uma errata corretiva (D-15AJ) cobrindo F-AH-01 a F-AH-04, sem
tocar no D-15AF, no D-15AG ou no D-15AH. Enquanto ela não existir, o D-15AH é aceitável
como leitura documental dos nove achados, mas não como referência criptográfica autônoma.

**O que esta auditoria não confirmou:**

- a execução de G0/G1 ou de qualquer teste (etapa documental);
- a disponibilidade atual do checkpoint no disco (não reabrimos a busca);
- a não-alteração criptográfica de D-15AD/D-15AE por âncora anterior (não existe).

---

## 8. Estado final

### 8.1 Estado Git

| Item | Valor |
| --- | --- |
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` (inalterada) |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 109 (108 + este relatório) |
| Stash | 0 |
| Relatório novo | `docs/audits/2026-12-05-hpsi-d15ai-independent-d15ah-audit.md` |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

### 8.2 Operações executadas

Leitura de arquivos; `git rev-parse`; `git branch --show-current`; `git status
--porcelain=v1`; `git stash list`; `Get-FileHash`/`hashlib.sha256`; contagem de linhas e de
ocorrências; busca binária do delimitador do Anexo A; extração de headings e de tokens
hexadecimais; criação deste relatório. Nenhum `cargo test`, `pytest`, CLI, build, fuzz,
benchmark, download, fixture sintética, `git add`, commit, push, merge, rebase, tag,
release, deploy ou comando destrutivo.

### 8.3 Ficha deste relatório

| Campo | Valor |
| --- | --- |
| Bytes do arquivo | medido após a última edição; informado no encerramento |
| SHA-256 integral | medido após a última edição; informado no encerramento |
| Auto-referência | um arquivo não pode conter o hash integral de si mesmo; o valor é informado no encerramento |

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
