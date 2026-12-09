# D-15AK — Auditoria independente da errata documental D-15AJ

- **Data:** 2026-12-05 (America/Sao_Paulo)
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Objeto auditado:** `docs/audits/2026-12-05-hpsi-d15aj-d15ah-documentary-errata.md`
- **Documento corrigido por leitura pelo D-15AJ:** `docs/audits/2026-12-05-hpsi-d15ah-d15af-documentary-errata.md`
- **Origem dos achados:** `docs/audits/2026-12-05-hpsi-d15ai-independent-d15ah-audit.md`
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

**Síntese:** as quatro correções F-AH-01 a F-AH-04 estão substancialmente corretas no D-15AJ.
O SHA-256 do D-15Z revisão 01, o corte de 20 364 bytes, a extensão de F-05 ao D-15AF §9.1 e a
faixa `D-15AE §1–§9` com a atribuição de T18/74 a D-15AD §7.3 foram todos reproduzidos. A
auditoria encontrou três imprecisões de baixa severidade na narrativa de apoio de F-AH-03: a
contagem de ocorrências de `reproduz` não é literalmente reproduzível, a leitura corrigida do
§9.1 perde o qualificador "não corrigidas" e a descrição da tabela de classificação do D-15AH
não corresponde exatamente às linhas da tabela. Nenhuma delas altera a substância das quatro
correções, os gates, as decisões pendentes, o estado de R-2 ou a autorização de implementação.

---

## 0. Sumário executivo

### 0.1 Resultado dos quatro achados

| Achado | Correção registrada no D-15AJ | Resultado desta auditoria |
| --- | --- | --- |
| F-AH-01 | SHA-256 do D-15Z revisado para `…b6c6e313…` nos dois locais | `CONFIRMADO` |
| F-AH-02 | corte de 20 364 bytes reexplicado como decodificação limpa | `CONFIRMADO` |
| F-AH-03 | F-05 estendido ao D-15AF §9.1, item 4 | `CONFIRMADO_COM_RESSALVA` (F-AJ-01, F-AJ-02, F-AJ-03) |
| F-AH-04 | `D-15AE §1–§9`; T18/74 atribuído a D-15AD §7.3; §1.3 complementar | `CONFIRMADO` |

### 0.2 Achados desta auditoria contra o D-15AJ

| ID | Severidade | Local | Defeito | Impacto |
| --- | --- | --- | --- | --- |
| F-AJ-01 | Baixa | D-15AJ §3.3, linhas 259 e 290 | a busca declarada por `reproduz` não retorna exatamente as quatro linhas listadas; a linha 391 também contém `reproduzir`, e a linha 206 é `Reproduzidas` com maiúscula | precisão da trilha de auditoria; a correção de F-05 não é afetada |
| F-AJ-02 | Baixa | D-15AJ §3.3, linhas 276–277 | a leitura corrigida do D-15AF §9.1, item 4, perde o qualificador "não corrigidas" presente no original | baixo; o original continua citado nas linhas 262–263 e "paridade integral não é afirmada" preserva o sentido, mas o qualificador explícito desaparece da substituição proposta |
| F-AJ-03 | Baixa | D-15AJ §3.3, linhas 282 e 294 | o D-15AJ afirma que a tabela do D-15AH classifica as seis divergências como `Transcrita` e `Não reproduzida`; a tabela as coloca em `Verificada documentalmente` e `Não reproduzida`, e a linha `Transcrita` se aplica a resultados G0/G1 e aos 21 manifests | baixo; a classificação substancial é correta (o texto de correção do D-15AH usa "transcritas"), mas a referência à tabela é imprecisa |

Nenhum achado desta lista afeta os gates, as decisões pendentes, o estado de R-2, o bloqueio
de B3.6 ou a autorização de implementação. Os três são editoriais e não exigem reabrir
F-01–F-09.

### 0.3 Observações que não elevam o veredito

1. O D-15AH já listava `§9.1` na linha de rastreabilidade de F-05 (linha 329), embora não o
   incluísse em "Locais" (linha 296) nem no "Escopo" (linhas 324–327). O D-15AJ diz que F-05
   "não cobre" a linha 328; a leitura correta é "não corrige", não "não menciona".
2. O D-15AF §4, linha 142, não cita explicitamente D-15AD §4.1; os valores 6 360, 81 e 333
   coincidem com D-15AD §4.1. A expressão "usa as contagens de D-15AD §4.1" é uma inferência
   correta, mas não uma citação literal.
3. O D-15AC §1.3 contém, além da definição do corpus v3 de 74 casos, uma "Observação sobre
   T18" (74 rejeitados e `expect_codes` vazio). O D-15AJ o trata como fonte complementar do
   corpus; a atribuição da contagem T18/74 a D-15AD §7.3 está correta, mas a observação de
   T18 em §1.3 não é mencionada.

---

## 1. Baseline e integridade

### 1.1 Estado Git no início da auditoria

| Item | Valor esperado | Valor medido | Situação |
| --- | --- | --- | --- |
| Repositório | `C:/Users/lucas/HPSI` | `C:/Users/lucas/HPSI` | confere |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `feat/hpsi-v0.2-p0-4-smollm2-t0` | confere |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | confere |
| Staged | 0 | 0 | confere |
| Rastreados modificados | 0 | 0 | confere |
| Não rastreados | 110 | 110 | confere |
| Stash | 0 | 0 | confere |

Não houve divergência inesperada. As 110 entradas são as 109 do fechamento do D-15AJ mais o
próprio D-15AJ, todas preservadas.

### 1.2 Hashes recalculados

| Documento | Bytes | SHA-256 medido | Referência | Situação |
| --- | ---: | --- | --- | --- |
| D-15AF | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | idêntico | confere |
| D-15AG | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | idêntico | confere |
| D-15AH | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | idêntico | confere |
| D-15AI | 35 255 | `216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d` | idêntico | confere |
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | idêntico | confere |
| D-15AJ | 24 396 | `837b8d5cc6ec137d7250fccb127e207097536d8cb670da359fe135fa6886400c` | idêntico ao valor de encerramento do D-15AJ | confere |

O D-15AJ tem 522 terminadores LF (523 tokens de `split("\n")`), 402 linhas não vazias, 28
fences de código (número par), sem BOM e sem CRLF. O hash acima foi medido nesta auditoria e
coincide com o valor informado no encerramento do D-15AJ. O D-15AJ não contém o próprio hash
no corpo, o que é correto: um arquivo não pode conter o SHA-256 integral de si mesmo.

### 1.3 Fontes lidas

| Documento | Uso nesta auditoria |
| --- | --- |
| D-15AJ | objeto auditado, lido integralmente |
| D-15AI | origem dos quatro achados e critério de comparação |
| D-15AH | texto corrigido por leitura; §0, §1.3, §3/F-04, §3/F-05, §4.5, §5.1 e §7 |
| D-15AF | §2, §4, §5, §9.1, §10.1 e Anexo A |
| D-15AD | §2.3, §4.1, §5.1, §7.1, §7.3 e §7.4 |
| D-15AE | cabeçalho, §5, §6.1 e §9 |
| D-15AC | §1.3, §4.4, §10.5 e §11.3 |
| D-15AG | F-04, F-05 e §2.1 |
| D-15Z rev. 01 | hash integral e estrutura |
| `tests/fixtures/identity_uniqueness_cases.json` | array `divergences` com seis registros |

Todas as leituras foram feitas em modo texto; hashes e recortes, em modo binário. Nenhuma
fonte foi reescrita.

---

## 2. Método

1. Leitura integral do D-15AJ e do D-15AI; leitura dirigida do D-15AH, D-15AF, D-15AD, D-15AE,
   D-15AC e D-15AG.
2. Recomputação binária do SHA-256 de todos os documentos e do D-15AJ.
3. Recomputação do corte de 20 364 bytes, da decodificação UTF-8, do número de caracteres,
   do trecho final, dos bytes seguintes e da distância até o fim do corpo.
4. Verificação das seções do D-15AE por extração de headings e das ocorrências de `reproduz`
   no D-15AF por busca literal e por busca case-insensitive.
5. Verificação do array `divergences` da fixture `identity_uniqueness_cases.json` e comparação
   com o D-15AD §7.1 e o D-15AF §5.
6. Verificação das atribuições T18/74, D-15AD §2.3, D-15AD §4.1 e D-15AC §1.3.
7. Nenhuma escrita além deste relatório; nenhuma execução de teste, build, CLI ou download.

Ferramentas: leitura de arquivos, `git rev-parse`, `git branch --show-current`,
`git status --porcelain=v1`, `git stash list`, Python 3.14.6 (`hashlib`, `os`, `json`, `re`) e
`Get-FileHash`/`Get-Item` para conferência cruzada. Nenhum comando destrutivo.

---

## 3. Auditoria de F-AH-01 — SHA-256 do D-15Z revisão 01

### 3.1 O que o D-15AJ registra

O D-15AJ afirma, em §3.1:

- o valor correto é
  `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958`;
- o valor incorreto contém `…b6c6c313…`;
- a diferença está na posição 29 (1-based) da string de 64 caracteres;
- as duas ocorrências a corrigir são o D-15AH §1.3, linha 99, e o §7, linha 668;
- após a correção, os seis primeiros registros de §1.3 coincidem com o D-15AF §2.

### 3.2 Verificação independente

O arquivo `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md` foi medido
em modo binário:

| Item | Valor medido |
| --- | --- |
| Bytes | 8 561 |
| SHA-256 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` |
| Posição do caractere divergente | 29 (1-based), `e` no valor correto, `c` no valor incorreto |

As duas ocorrências corrigidas no D-15AJ estão nas linhas 162 e 168. O valor incorreto
aparece apenas como citação do texto original ou como descrição do defeito (linhas 89, 139,
145 e 148), não como correção. O D-15AH continua com o valor incorreto nas linhas 99 e 668,
exatamente como esperado: o D-15AJ não edita o D-15AH; registra a leitura corrigida.

A frase do D-15AH §1.3, linha 103 — "os seis primeiros mantêm os hashes já registrados no
D-15AF §2" — só é verdadeira depois de aplicar a correção de F-AH-01. Os seis valores
conferem:

| Documento | D-15AH §1.3 corrigido | D-15AF §2 | Confere |
| --- | --- | --- | :---: |
| D-15AC | `c3488420…` | `c3488420…` | sim |
| D-15AD | `2c5f29a7…` | `2c5f29a7…` | sim |
| D-15AE | `f8954f2d…` | `f8954f2d…` | sim |
| D-15AB | `3a71c78e…` | `3a71c78e…` | sim |
| D-15AA | `99ec9f60…` | `99ec9f60…` | sim |
| D-15Z rev. 01 | `d14323a1…b6c6e313…` | `d14323a1…b6c6e313…` | sim |

### 3.3 Resultado

`CONFIRMADO`. A correção é exata, as duas ocorrências estão identificadas, o valor confere
com o arquivo real e os demais hashes da tabela permanecem corretos. Nenhum achado contra o
D-15AJ neste ponto.

---

## 4. Auditoria de F-AH-02 — Corte de 20 364 bytes

### 4.1 O que o D-15AJ registra

O D-15AJ afirma, em §3.2:

- o corte tem 20 364 bytes;
- `b[:20364].decode("utf-8")` decodifica sem erro e produz 19 955 caracteres;
- o trecho final é `…de de autori`;
- os bytes seguintes são `7a 61 c3 a7`, que decodificam em `zaç`;
- o corte fica 427 bytes antes do fim do corpo;
- o SHA-256 do corte é `b990d28302f90dbed665e75eaa0bf48fca2d07b19f868b88fe2b80de794beca6`.

### 4.2 Verificação independente

| Item | Valor medido | Valor no D-15AJ | Confere |
| --- | --- | --- | :---: |
| Tamanho do corte | 20 364 bytes | 20 364 bytes | sim |
| Decodificação UTF-8 | sem exceção | sem erro | sim |
| Caracteres produzidos | 19 955 | 19 955 | sim |
| Trecho final | `de de autori` | `…de de autori` | sim |
| Bytes seguintes | `7a 61 c3 a7` | `7a 61 c3 a7` | sim |
| Texto dos bytes seguintes | `zaç` | `zaç` | sim |
| Distância até o fim do corpo | 427 bytes | 427 bytes | sim |
| SHA-256 do corte | `b990d283…` | `b990d283…` | sim |

A distância até o fim do **arquivo** é 1 520 bytes (`21 884 − 20 364`), mas o D-15AJ fala
corretamente do fim do **corpo** (`20 791 − 20 364 = 427`). Não há confusão entre bytes e
caracteres: o corte é medido em bytes; a decodificação produz 19 955 caracteres porque o
texto anterior contém caracteres multibyte.

### 4.3 Resultado

`CONFIRMADO`. O D-15AJ substitui a explicação falsa de truncamento multibyte pelo fato
medido, sem alterar os valores do D-15AH. Nenhum achado contra o D-15AJ neste ponto.

---

## 5. Auditoria de F-AH-03 — Cobertura de F-05

### 5.1 O que o D-15AJ registra

O D-15AJ afirma, em §3.3:

- o D-15AF §9.1, item 4, linha 328, contém "As seis divergências são reproduzidas, não
  corrigidas";
- o D-15AF tem quatro ocorrências de `reproduz` nas linhas 149, 206, 328 e 348;
- o D-15AH cobre §5, G1-08 e §10.1, mas não a linha 328;
- a correção é incluir §9.1, item 4, em "Locais" e propor a leitura "transcritas do D-15AD
  §7.1 e conferidas documentalmente, não reexecutadas";
- a tabela de classificação do D-15AH resolve a ambiguidade, classificando as seis
  divergências como `Transcrita` e `Não reproduzida`.

### 5.2 Verificação da existência e do conteúdo do §9.1

| Verificação | Resultado |
| --- | --- |
| D-15AF §9.1, item 4, existe na linha 328 | sim |
| Texto literal | "As seis divergências são reproduzidas, não corrigidas. Paridade integral não é afirmada." |
| D-15AF §9.1, linhas 321–323, declara que nenhum teste foi executado | sim |
| D-15AF §5 transcreve as seis divergências do D-15AD §7.1 | sim, seis linhas idênticas |
| A fixture `identity_uniqueness_cases.json` tem `divergences` com seis registros | sim |
| Os seis casos/versões da fixture coincidem com D-15AD §7.1 | sim: G05b/v2, G02/v2, G04/v3, G05b/v1, G13/v2 e G11/v1 |
| Nenhuma execução de Rust/Python foi feita nesta linhagem | sim, D-15AF §9.1 e D-15AH §6 |

O D-15AH F-05 tem três locais de correção textual — §5, G1-08 e §10.1 — e uma linha de
rastreabilidade que já lista §9.1 (linha 329). O que falta no D-15AH é a inclusão de §9.1 em
"Locais" (linha 296) e uma frase corrigida no "Escopo" (linhas 324–327), não a menção ao
documento. O D-15AJ acrescenta corretamente ambos.

### 5.3 Verificação das três ressalvas

**F-AJ-01 — a busca por `reproduz` não é literalmente reproduzível.** O D-15AJ diz, na linha
290, que a busca "retorna exatamente as linhas 149, 206, 328 e 348". O resultado real é:

| Busca | Linhas retornadas |
| --- | --- |
| `reproduz` case-sensitive | 149, 328, 348, 391 |
| `reproduz` case-insensitive | 149, 206, 328, 348, 391 |

A linha 206 é `Reproduzidas` com maiúscula; a linha 391 é `reproduzir o hash`, em outro
sentido. As quatro ocorrências **relevantes** para F-05 (o sentido de reprodução
experimental) são 149, 206, 328 e 348. A afirmação do D-15AJ está correta quanto ao mérito,
mas errada como descrição de uma busca literal. Impacto baixo: a correção de F-05 não muda.

**F-AJ-02 — a leitura corrigida perde "não corrigidas".** O original diz "As seis
divergências são reproduzidas, não corrigidas." A leitura proposta pelo D-15AJ diz "As seis
divergências são transcritas do D-15AD §7.1 e conferidas documentalmente, não reexecutadas."
O qualificador "não corrigidas" desaparece. "Paridade integral não é afirmada" preserva o
sentido, e o original continua citado nas linhas 262–263, mas a substituição proposta deveria
manter o qualificador explícito. Impacto baixo: não há alegação de que as divergências foram
corrigidas; apenas se perde a literalidade.

**F-AJ-03 — a tabela do D-15AH não classifica as seis divergências como `Transcrita`.** O
D-15AJ afirma, nas linhas 282 e 294, que a tabela de F-05 classifica as seis divergências como
`Transcrita` e `Não reproduzida`. A tabela real do D-15AH é:

| Classificação | Aplicação na tabela |
| --- | --- |
| Executada nesta etapa | nenhuma execução de teste |
| Verificada documentalmente | hashes e tamanhos; **literais das seis divergências** contra D-15AD §7.1 e contra `divergences` da fixture; contagens e offsets |
| Transcrita | resultados G0/G1 do D-15AD §5.1/§5.2 e a tabela 21 manifests do D-15AB §5.2/§5.3 |
| Não reproduzida | as seis divergências não foram reexecutadas; T17/T18 não foram rederivados; G7 não executado |

As seis divergências estão em `Verificada documentalmente` e `Não reproduzida`, não na linha
`Transcrita`. O texto de correção do D-15AH usa a palavra "transcritas" (§5), o que sustenta a
descrição do D-15AJ no plano do texto, mas não a atribuição à linha `Transcrita` da tabela.
Impacto baixo: a classificação substancial (verificada documentalmente, não reproduzida) está
correta; apenas a referência à linha da tabela é imprecisa.

### 5.4 Resultado

`CONFIRMADO_COM_RESSALVA`. A correção de F-05 é substancialmente correta: ela localiza a
quarta ocorrência, substitui a leitura que sugeria execução e não reabre F-05 do D-15AG nem
altera o D-15AF. As três ressalvas são de baixa severidade e atingem a narrativa de apoio, não
o núcleo da correção.

---

## 6. Auditoria de F-AH-04 — D-15AE §1–§9 e T18/74

### 6.1 O que o D-15AJ registra

O D-15AJ afirma, em §3.4:

- o D-15AE tem apenas §0–§9 e não existe §10;
- a faixa `D-15AE §1–§10` aparece no D-15AH §5.1, linha 598, e em F-04, linha 280;
- a correção é trocar para `D-15AE §1–§9` nas duas ocorrências;
- a contagem T18/74 está em D-15AD §7.3, linha 349;
- D-15AC §1.3 é fonte complementar do corpus de 74 casos;
- D-15AF §2, linha 84, cita D-15AD §2.3; D-15AF §4, linha 142, usa as contagens 6 360, 81 e
  333 de D-15AD §4.1.

### 6.2 Verificação do D-15AE

Headings reais do D-15AE:

| Seção | Linha |
| --- | ---: |
| §0 Veredito | 11 |
| §1 Baseline Git | 40 |
| §2 Escopo e método | 67 |
| §3 AE1 — Caminho esperado | 84 |
| §4 AE2 — Busca local limitada | 107 |
| §5 AE3 — Identidade e proveniência | 131 |
| §6 AE4 — Histórico e evidências locais | 160 |
| §7 Limitações | 198 |
| §8 Estado final do Git | 214 |
| §9 Conclusão | 233 |

Não existe §10. As duas ocorrências de `D-15AE §1–§10` no D-15AH são as linhas 280 e 598; o
D-15AJ as identifica e corrige corretamente. A linha 597, que diz `D-15AD §1–§10`, não é
afetada: o D-15AD tem §1–§11, e `§1–§10` ali é uma faixa de seções usadas, não uma afirmação
de que o documento termina no §10.

### 6.3 Verificação de T18/74 e D-15AC §1.3

| Verificação | Resultado |
| --- | --- |
| D-15AD §7.3, linha 349 | "A contagem T18 continua documentalmente divergente (74 casos, 71 com expect_codes não vazio); G7 deve reconciliar." |
| D-15AF Anexo A, linha 396 | "D-15AD §5–§7 e §10"; §7.3 está dentro da faixa |
| D-15AF §7/§9.1 T18 | linha 199: "T18 continua documentalmente divergente (74 casos, 71 com `expect_codes` não vazio)" |
| D-15AC §1.3, linha 77 | corpus v3 de 74 casos, `expect_codes` e golden-lines; T18 |
| D-15AC §1.3, linha 84 | "Observação sobre T18": 74 rejeitados, `cases.json` com `expect_codes: []`; G7 deve reconciliar |
| D-15AJ atribui a contagem T18/74 a D-15AD §7.3 | sim |
| D-15AJ trata D-15AC §1.3 como fonte complementar do corpus | sim, com a ressalva de que §1.3 também contém a observação de T18 |

A atribuição está correta. A contagem que o D-15AF usa — "74 casos, 71 com `expect_codes` não
vazio" — está em D-15AD §7.3 e é reproduzida no D-15AF §7/§9.1. O D-15AC §1.3 define o corpus
v3 de 74 casos e contém uma observação própria sobre T18 (74 rejeitados), mas não é a fonte da
contagem "74 casos, 71 com `expect_codes` não vazio". O D-15AJ poderia mencionar essa
observação de §1.3, mas sua classificação como fonte complementar não é falsa.

### 6.4 Verificação de D-15AD §2.3 e §4.1

| Verificação | Resultado |
| --- | --- |
| D-15AF §2, linha 84, cita D-15AD §2.3 | sim, para a verificação cruzada de hashes de D-15AC, D-15AB e D-15AA |
| D-15AD §2.3 existe e registra os hashes | sim |
| D-15AF §4, linha 142, contém 6 360, 81 e 333 | sim |
| D-15AD §4.1, linhas 126–128, contém 6.360, 81 e 333 | sim |
| A citação de D-15AD §4.1 no D-15AF §4 é explícita? | não; os valores coincidem, mas o D-15AF não escreve "D-15AD §4.1" nessa linha |

O D-15AJ diz que o D-15AF §4 "usa as contagens de D-15AD §4.1"; a vinculação é factual, mas
não é uma citação literal. É uma inferência correta, não uma atribuição cruzada indevida. O
D-15AF usa os mesmos números; a fonte documental desses números é D-15AD §4.1.

### 6.5 Nova redundância ou atribuição cruzada

Não foi encontrada nova redundância que afete a correção. O texto corrigido de F-04 separa
claramente:

- D-15AD §2.3 e §4.1: omissões reais da lista original;
- D-15AC §4.4/§11.3: origem de `OD-01`/`OD-10`, omissão real;
- D-15AC §1.3: fonte complementar do corpus;
- D-15AD §7.3: fonte da contagem T18/74, já coberta pela faixa original "D-15AD §5–§7".

A única imprecisão é a já registrada em 6.4: "usa" descreve uma coincidência de valores, não
uma citação explícita. Isso não constitui atribuição cruzada indevida.

### 6.6 Resultado

`CONFIRMADO`. As duas referências ao D-15AE são corrigidas, a atribuição T18/74 está no local
certo e o papel complementar de D-15AC §1.3 é compatível com a fonte. As observações de 6.3 e
6.4 são de baixa severidade e não alteram o veredito.

---

## 7. Achados desta auditoria

### 7.1 F-AJ-01 — Busca por `reproduz` não literal (baixa)

**Local:** D-15AJ §3.3, linhas 259 e 290.

**Texto registrado:**

```
**Defeito.** O D-15AF tem quatro ocorrências de `reproduz`: linhas 149 (G1-08), 206 (§5),
328 (§9.1, item 4) e 348 (§10.1).
```

```
- Busca por `reproduz` no D-15AF retorna exatamente as linhas 149, 206, 328 e 348.
```

**Evidência.** Busca literal no D-15AF:

| Busca | Resultado |
| --- | --- |
| `reproduz` case-sensitive | 149, 328, 348 e 391 |
| `reproduz` case-insensitive | 149, 206, 328, 348 e 391 |

A linha 206 é `Reproduzidas` (maiúscula); a linha 391 é `reproduzir o hash`, em contexto de
verificação do Anexo A. As quatro ocorrências relevantes para F-05 são 149, 206, 328 e 348;
a linha 391 não é uma ocorrência de "reproduzidas" no sentido experimental.

**Impacto.** Baixo. A correção de F-05 não é afetada: a quarta ocorrência relevante (328)
existe e continua sendo o alvo. O defeito é de precisão da trilha de auditoria, não de
substância.

**Correção sugerida.** Dizer "quatro ocorrências relevantes de 'reproduzidas' (149, 206, 328
e 348); a linha 391 usa 'reproduzir o hash' em outro sentido", ou declarar a busca como
case-insensitive e excluir explicitamente a linha 391.

### 7.2 F-AJ-02 — Leitura corrigida perde "não corrigidas" (baixa)

**Local:** D-15AJ §3.3, linhas 276–277.

**Texto registrado:**

```
> 4. As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente,
>    não reexecutadas. Paridade integral não é afirmada.
```

**Original no D-15AF §9.1, item 4, linha 328:**

```
4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é
   afirmada.
```

**Defeito.** A substituição troca "reproduzidas" por "transcritas ... não reexecutadas", mas
remove "não corrigidas". O D-15AJ está correto ao qualificar a execução, mas o original também
afirma que as divergências não foram corrigidas. "Paridade integral não é afirmada" preserva
parte do sentido, porém não substitui o qualificador explícito.

**Impacto.** Baixo. O original continua citado nas linhas 262–263 e o D-15AF §5 já diz "sem
correção nem reinterpretação". Não há risco de o leitor concluir que as divergências foram
corrigidas. A perda é de literalidade na leitura proposta.

**Correção sugerida.** Acrescentar "e não corrigidas" ou "permanecem não corrigidas" à leitura
corrigida.

### 7.3 F-AJ-03 — Descrição da tabela de classificação do D-15AH (baixa)

**Local:** D-15AJ §3.3, linhas 282 e 294.

**Texto registrado:**

```
A tabela de classificação de F-05 resolve a ambiguidade:
as seis divergências são **Transcrita** e **Não reproduzida**; a verificação é
**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture.
```

```
- O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.
```

**Evidência.** A tabela do D-15AH §3/F-05 (linhas 317–322) é:

| Classificação | Aplicação |
| --- | --- |
| Executada nesta etapa | nenhuma execução de teste |
| Verificada documentalmente | hashes, tamanhos, **literais das seis divergências** contra D-15AD §7.1 e `divergences`, contagens e offsets |
| Transcrita | resultados G0/G1 do D-15AD §5.1/§5.2 e a tabela 21 manifests do D-15AB §5.2/§5.3 |
| Não reproduzida | as seis divergências não foram reexecutadas; T17/T18 não rederivados; G7 não executado |

As seis divergências estão em `Verificada documentalmente` e `Não reproduzida`. A linha
`Transcrita` não as contém. O texto de correção do D-15AH usa a palavra "transcritas" (§5),
mas isso não é a mesma coisa que a linha `Transcrita` da tabela.

**Impacto.** Baixo. A classificação substancial — verificada documentalmente, não reproduzida
— está correta; o D-15AJ apenas atribui a classificação à linha errada da tabela. A
ambiguidade que F-05 combate continua resolvida.

**Correção sugerida.** Dizer "a tabela as classifica como `Verificada documentalmente` e `Não
reproduzida`; o texto de correção as descreve como transcritas do D-15AD §7.1".

### 7.4 Observações que não elevam o veredito

1. **Rastreabilidade já listava §9.1.** O D-15AH F-05, linha 329, já inclui `§9.1` na
   rastreabilidade. O D-15AJ diz que o D-15AH "não cobre" a linha 328; isso é verdade quanto
   à correção textual em "Locais"/"Escopo", mas não quanto à menção documental. A distinção
   não afeta a correção.
2. **D-15AF §4 e D-15AD §4.1.** A linha 142 do D-15AF contém os valores 6 360, 81 e 333, mas
   não cita explicitamente D-15AD §4.1. A atribuição é factual, não literal. Uma redação mais
   precisa seria "reproduz as contagens registradas em D-15AD §4.1".
3. **D-15AC §1.3 também tem observação de T18.** O §1.3 define o corpus v3 de 74 casos e
   contém uma "Observação sobre T18" (74 rejeitados, `expect_codes: []`). O D-15AJ o trata
   como fonte complementar do corpus; isso é correto, mas a observação de T18 em §1.3 poderia
   ser mencionada para evitar a leitura de que §1.3 é apenas a definição do corpus.

---

## 8. Integridade dos originais

| Arquivo | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AF | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | inalterado |
| D-15AG | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | inalterado |
| D-15AH | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | inalterado |
| D-15AI | 35 255 | `216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d` | inalterado |
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | inalterado |
| D-15AJ | 24 396 | `837b8d5cc6ec137d7250fccb127e207097536d8cb670da359fe135fa6886400c` | inalterado por esta auditoria |
| D-15AK (este relatório) | medido após a última edição | medido após a última edição | único arquivo novo; valor informado no encerramento |

Os seis documentos preexistentes foram medidos antes e depois da leitura. Nenhum foi editado,
renomeado ou removido. O D-15AJ continua com o mesmo hash que tinha ao ser entregue; esta
auditoria não o corrigiu. As correções de F-AJ-01 a F-AJ-03 pertencem a uma errata posterior,
se o proprietário decidir fazê-la.

**Nota sobre auto-referência:** o D-15AK não pode conter o próprio SHA-256 integral sem se
alterar. O valor é medido após a última edição e informado no encerramento, como já ocorreu no
D-15AH, no D-15AI e no D-15AJ.

---

## 9. Veredito

**`PASS_WITH_RESTRICTIONS`**

O D-15AJ cumpre o objetivo central: as quatro correções exigidas pelo D-15AI estão
registradas, os valores criptográficos de F-AH-01 e F-AH-02 reproduzem-se exatamente, a
extensão de F-05 ao D-15AF §9.1 é substancialmente correta e a correção de F-AH-04 identifica
as duas ocorrências do D-15AE, atribui T18/74 a D-15AD §7.3 e preserva o papel complementar de
D-15AC §1.3. O D-15AH, o D-15AI, o D-15AF, o D-15AG e o D-15Z revisão 01 permanecem byte a
byte inalterados. Nenhum gate, decisão, risco ou autorização foi alterado.

As restrições são:

1. **F-AJ-01 (baixa):** a busca declarada por `reproduz` não retorna exatamente as quatro
   linhas listadas. Use a lista das quatro ocorrências relevantes (149, 206, 328 e 348) ou
   qualifique a busca e exclua a linha 391.
2. **F-AJ-02 (baixa):** a leitura corrigida do §9.1, item 4, deve preservar "não corrigidas".
3. **F-AJ-03 (baixa):** a descrição da tabela do D-15AH deve dizer `Verificada documentalmente`
   e `Não reproduzida`, não `Transcrita`.

Nenhuma restrição afeta a substância de F-AH-01, F-AH-02, F-AH-03 ou F-AH-04, nem a cadeia
documental. Uma errata editorial posterior pode corrigir F-AJ-01 a F-AJ-03 sem reabrir gates ou
decisões. Enquanto ela não existir, o D-15AJ é aceitável como leitura corrigida dos quatro
pontos, mas sua narrativa de F-05 não deve ser citada como busca exaustiva nem como descrição
literal da tabela do D-15AH.

**O que esta auditoria não confirmou:**

- a execução de G0/G1 ou de qualquer teste (etapa documental);
- a disponibilidade atual do checkpoint no disco (não reabrimos a busca);
- a não-alteração criptográfica de D-15AD/D-15AE por âncora anterior (não existe âncora
  anterior; a conferência é contra os hashes publicados no D-15AF, no D-15AH e no D-15AI).

---

## 10. Estado final

### 10.1 Estado Git

| Item | Valor |
| --- | --- |
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` (inalterada) |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 111 (110 + este relatório) |
| Stash | 0 |
| Relatório novo | `docs/audits/2026-12-05-hpsi-d15ak-independent-d15aj-audit.md` |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

### 10.2 Operações executadas

Leitura de arquivos; `git rev-parse`; `git branch --show-current`; `git status
--porcelain=v1`; `git stash list`; `hashlib.sha256`; `os.path.getsize`; decodificação UTF-8 de
`b[:20364]`; inspeção hexadecimal dos bytes seguintes; extração de headings do D-15AE; busca
literal e case-insensitive por `reproduz`; leitura do JSON da fixture
`identity_uniqueness_cases.json`; conferência de `divergences`; criação deste relatório.
Nenhum `cargo test`, `pytest`, CLI, build, fuzz, benchmark, download, fixture sintética,
`git add`, commit, push, merge, rebase, tag, release, deploy ou comando destrutivo.

### 10.3 Ficha deste relatório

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
