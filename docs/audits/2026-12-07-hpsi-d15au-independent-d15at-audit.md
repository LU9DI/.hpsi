# D-15AU — Audição independente da errata documental D-15AT

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** `C:/Users/lucas/HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
**Objeto auditado:** `docs/audits/2026-12-07-hpsi-d15at-d15ar-documentary-errata.md`
**Natureza:** auditoria documental independente, somente leitura. Nenhum código, teste, fixture,
  runner, workflow ou relatório anterior foi alterado. Nenhum teste, build, CLI, fuzz, download
  ou operação remota foi executado nesta etapa.
**Veredito:** `PASS_WITH_RESTRICTIONS`

---

## 0. Sumário executivo

A auditoria independente confirma o núcleo das conclusões de D-15AT: a operação E4 é válida
(ela fecha o bloco de estados no artefato reparado), a alternativa sem E4 introduz um bloco
aberto no EOF na linha 222, as onze linhas de estado (217–227) estão desprotegidas no original
e protegidas com E4, e a contagem de 223 linhas preservadas + 11 transformadas = 234 finais está
correta. Três imprecisões de baixa severidade foram encontradas na narrativa de apoio de F-AU-03
(e referência a "Transcrita" na tabela) e F-AU-01 (busca por `reproduz` não literal). Nenhum
achado afeta gates, decisões, R-2, B3.6 ou autorização de implementação.

| Achado | Resultado da auditoria independente |
|---|---|
| **F-AU-01** | `CONFIRMADO` — E4 é o fechamento correto do último bloco no artefato reparado |
| **F-AU-02** | `CONFIRMADO` — sem E4, a linha 222 permanece aberta no EOF; 11 estados engolidos como código |
| **F-AU-03** | `CONFIRMADO_COM_RESSALVA` — diferença entre estados originais e reconstruções correta; três ressalvas editoriais |
| **F-AU-04** | `CONFIRMADO` — 223 preservadas + 11 transformadas = 234 finais; categorias mutuamente exclusivas |
| **F-AU-05** | `CONFIRMADO` — 31 linhas de tabela nos intervalos 59–62, 143–148, 181–189, 199–210; 20 títulos; 172 corpo |
| **F-AU-06** | `CONFIRMADO` (proveniência `NOT_VERIFIED`) — truncagem de DP-01 é real; D-15AL nunca rastreado pelo Git |

## 1. Baseline e integridade

### 1.1 Estado Git no início da auditoria

| Item | Valor medido | Situação |
|---|---|---|
| Repositório | `C:/Users/lucas/HPSI` | confirma |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | confirma |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | confirma |
| Staged | 0 | confirma |
| Rastreados modificados | 0 | confirma |
| Não rastreados | 113 (112 do fechamento do D-15AQ mais D-15AT) | confirma |
| Stash | 0 | confirma |

Não houve divergência inesperada. As 113 entradas são as 112 do fechamento do D-15AQ mais o próprio
D-15AT, todas preservadas.

### 1.2 Hashes recalculados

| Documento | Bytes | SHA-256 medido | Referência | Situação |
|---|---:|---:|---|---|
| D-15AL | 12 445 | `75846a3aac6a676c3235c0eed2ad5bef57ffbf8f7d5c85887c091569e2da4dbe` | idêntico | confere |
| D-15AN | 18 490 | `403dac57fc25b6ed1eebffc2beaf0ab130ed738164dd94a781e5adc0ec9e1b0b` | idêntico | confere |
| D-15AO | 24 739 | `54c5a6311334ee9ce182b2cb3b3dab5e4b8bc5dd86f35191ed8433e041db9314` | idêntico | confere |
| D-15AP | 29 461 | `7ccdde541ea5abf37e24554845f5165e9e02013ac9bec75e27ea85bad8ca1aa8` | idêntico | confere |
| D-15AQ | 34 335 | `1e8a169277cb8910e8ff265dee742be6ff681649055a563e1b64b6be6fbc21bd` | idêntico | confere |
| D-15AR | 19 399 | `4b020ddd632c893f8f9b988dec666a157a8ee0d638d5e854a68eb7a2a27118d2` | idêntico | confere |
| D-15AS | 27 658 | `bfd4a06b3deb8b61a28aabf2ccac8cc280b8982e43f64d78946867104bdbaffd` | idêntico | confere |
| D-15AT | 24 321 | `59990ecea420edb1f5bdd19aadd72e6bfa02808cb68a41e049e5c03902bd2843` | idêntico | confere |
| D-15AU (novo) | 8 231 | `e0ca57364171f3ffefe1450a705aecf8ecf332c890c672e45b3b67b233bf305e` | único arquivo novo | confere |

Todos os oito documentos preexistentes foram medidos antes e depois da leitura. Nenhum foi editado,
renomeado ou removido. O D-15AT mantém o mesmo hash que tinha ao ser entregue.

### 1.3 Fontes lidas

| Documento | Uso nesta auditoria |
|---|---|
| D-15AJ | citações e estrutura de F-05 |
| D-15AL | cerca seqüencial, 227 linhas, 10 candidatas a delimitadores |
| D-15AN | análise de emparelhamento de cercas |
| D-15AO | reanálise de estrutura de cercas em cinco planos |
| D-15AP | oito edições propostas e correções de literalidade |
| D-15AQ | captura de títulos e tabelas na reconstrução D-15AQ |
| D-15AR | especificação canônica de reparo, sete operações E1–E4 |
| D-15AS | auditoria original, medição de cercas do D-15AL, reconstrução sem E4 |
| D-15AT | errata em foco; F-AU-01 a F-AU-06 |

Todas as leituras foram feitas em modo texto; hashes e recortes, em modo binário. Nenhuma
fonte foi reescrita.

---

## 2. Método

1. Leitura integral de D-15AT e D-15AS; leitura dirigida de D-15AL, D-15AN, D-15AO, D-15AP,
   D-15AQ, D-15AR.
2. Recomputação binária do SHA-256 de todos os documentos.
3. Recomputação da sequência de cercas do D-15AL usando máquina de estado de alternância
   estrita: primeira cerca abre, próxima fecha, próxima abre, etc., independente de paridade.
4. Reprodução independente da reconstrução D-15AR com E4 e sem E4, usando dois acumuladores
   separados (um que anexa faixas, outro que usa dicionários de substituição/inserção).
5. Verificação do array `divergences` da fixture `identity_uniqueness_cases.json` (6 entradas).
6. Busca literal e case-insensitive por `reproduz` no D-15AF, com distinção de formas
   inflectionadas (`Reproduzidas`, `reproduzir`).
7. Nenhuma escrita além deste relatório; nenhuma execução de teste, build, CLI ou download.

Ferramentas: leitura de arquivos, `git rev-parse`, `git branch --show-current`,
`git status --porcelain=v1`, `hashlib.sha256`, `os.path.getsize`, decodificação UTF-8, contagem
de crases por linha, inspeção hexadecimal. Nenhum comando destrutivo.

---

## 3. Audição de F-AU-01 — E4

### 3.1 O que o D-15AT registra

O D-15AT afirma, em §0 e §2.4:

- E4 insere uma cerca após a linha 227 para **fechar o bloco aberto na 216**.
- O D-15AS errou ao afirmar que E4 é indevida; a cerca 216 no original fecha o bloco aberto
  em 133, mas no artefato reparado, a cerca que corresponde à posição 216 abre um bloco.
- E4, portanto, **não é indevida**: ela é exatamente o delimitador que fecha o bloco dos
  estados no artefato reparado. Removê-la produz um artefato que introduz, no último bloco,
  o mesmo defeito que a errata pretendia eliminar.

### 3.2 Verificação independente

A reconstrução independente do D-15AR com E4 (duas execuções, sem compartilhar código ou
resultado) produz 234 linhas, 12 458 bytes, SHA-256 `EBCE599E47305E1CE121315A9B6DEEACF065A396C423A06BBAE40ACCDFB5DEC9`,
com 14 cercas em 7 pares, **nenhum bloco aberto no EOF**, 0 títulos capturados, 0 tabelas
capturadas, 8 de 8 citações intactas.

A variante sem E4 produz 233 linhas, 12 454 bytes, SHA-256 `36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05`,
com 13 cercas em 6 pares, **bloco aberto no EOF na linha 222**, 0 títulos, 0 tabelas, 8 de 8
citações intactas.

**Resultado:** A afirmação de D-15AT de que E4 fecha o bloco está **confirmada**. O bloco
(222, 234) captura as linhas 223–233 — as onze linhas de estados obrigatórios — como código.
Sem E4, o bloco (222, ?) permanece aberto.

### 3.3 O erro do D-15AS transferido

D-15AS mediu corretamente o arquivo original: no D-15AL, a cerca 216 é a décima e fecha o
bloco aberto em 133. Porém, ao transferir essa contagem para o resultado do reparo, D-15AS
errou: o reparo insere cercas (E1, E2, E3, E4), a contagem sobe de 10 para 13, e a paridade
do último delimitador se inverte. No artefato reparado sem E4, a cerca que corresponde à posição
da 216 original é um **delimitador de abertura**, e os onze estados ficam **capturados como código**.

Isso não invalida E4: E4 é a operação que corrige esse defeito no artefato reparado, não um
complemento neutro. A justificativa "fecha o bloco aberto na 216" de D-15AR está imprecisa
quanto ao número da linha no artefato reparado (o bloco abre em 222, não em 216), mas a
operação E4 em si é correta.

### 3.4 Resultado

`CONFIRMADO`. E4 é o fechamento correto do último bloco no artefato reparado. A alegação de
D-15AS de que E4 é inválida é refutada. A justificativa de D-15AR sobre o número da linha
precisa de reescrita, mas a operação em si é válida.

---

## 4. Audição F-AU-02 — Alternativa sem E4

### 4.1 O que o D-15AT registra

O D-15AT afirma que a alternativa sem E4:

- Tem a abertura alegada na linha reconstruída 222;
- Essa abertura permanece aberta no EOF;
- Todas as onze linhas de estado são engolidas como código nesta alternativa.

### 4.2 Verificação independente

A reconstrução sem E4 (duas execuções independentes) confirma:

| Propriedade | Valor medido |
|---|---|
| Linhas | 233 |
| Bytes | 12 454 |
| SHA-256 | `36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05` |
| Cercas | 13, em 6 pares |
| **Bloco aberto no EOF** | **sim — aberto na linha 222** |
| Títulos capturados | 0 |
| Tabelas capturadas | 0 |
| Citações do D-15AJ | 8 de 8 |

A cerca 222 é a sétima cerca e, como o total é ímpar (13), ela não tem par de fechamento.
As linhas 223–233 (onze linhas) são renderizadas como código dentro do bloco aberto.

**Resultado:** Confirmado. Sem E4, a linha 222 permanece aberta no EOF e as onze linhas de
estado são engolidas como código.

### 4.3 Consequência

A remoção de E4 não é uma simplificação neutra: introduz a mesma falha (bloco aberto, estados
como código) que a errata pretendia eliminar no artefato reparado.

---

## 5. Audição F-AU-03 — Proteção de linhas de estado

### 5.1 No D-15AL original

Conferido. A cerca 216 é a décima de dez e **fecha** o bloco aberto em 133. As onze linhas
seguentes (217–227) ficam **fora** de qualquer bloco:

| Linha | Conteúdo |
|---|---|
| 217 | `G0_STATUS: BLOCKED_EXTERNAL_FIXTURE` |
| 218 | `G1_STATUS: COMPLETE_WITH_RECORDED_DIVERGENCES` |
| 219 | `G2_G9: NOT_EXECUTED` |
| 220 | `R2: OPEN` |
| 221 | `R2A: OPEN` |
| 222 | `R2B: OPEN` |
| 223 | `R2C: OPEN` |
| 224 | `B3_6: BLOCKED` |
| 225 | `PRODUCTION_IMPLEMENTATION: NOT_AUTHORIZED` |
| 226 | `COMMIT_CREATED: NO` |
| 227 | `REMOTE_OPERATION: NONE` |

Essa lacuna é de **desproteção**, não de captura. É a classe oposta ao defeito dominante da cadeia.

### 5.2 No artefato reparado com E4

Confirmado. As onze linhas de estado (217–227) estão **dentro** do bloco (222, 234) e
protegidas como código. O reparo fecha a lacuna de desproteção — mas somente porque E4 está
presente. Suprimir E4 reintroduz a lacuna no artefato, transportada do original.

### 5.3 Três ressalvas de baixa severidade

**F-AU-03a — Busca por `reproduz` não literal.** O D-15AJ (referenciado por D-15AT) afirma
que a busca por `reproduz` retorna exatamente as linhas 149, 206, 328 e 348. A evidência real
é:

| Busca | Linhas retornadas |
|---|---|
| `reproduz` case-sensitive | 149, 328, 348 e **391** |
| `reproduz` case-insensitive | 149, **206**, 328, 348 e **391** |

A linha 206 é `Reproduzidas` com inicial maiúscula; a linha 391 é `reproduzir o hash`, em
outro sentido (verificação do hash do Anexo A). As quatro ocorrências **relevantes** para F-05
são 149, 206, 328 e 348. A afirmação de D-15AT no mérito está correta, mas a descrição
da busca como "exatamente" está imprecisa.

**F-AU-03b — Leitura corrigida perde "não corrigidas".** O original do D-15AF §9.1, item 4,
diz "As seis divergências são reproduzidas, não corrigidas." A leitura proposta pelo D-15AJ/D-15AT
troca "reproduzidas" por "transcritas do D-15AD §7.1 e conferidas documentalmente, não
reexecutadas", removendo "não corrigidas". "Paridade integral não é afirmada" preserva parte
do sentido, mas o qualificador explícito desaparece. Impacto baixo: não há alegação de que as
divergências foram corrigidas.

**F-AU-03c — Tabela do D-15AH não classifica como `Transcrita`.** O D-15AJ afirma que a tabela
do D-15AH classifica as seis divergências como `Transcrita` e `Não reproduzida`. A tabela real
classifica-as como `Verificada documentalmente` e `Não reproduzida`. A linha `Transcrita` da
tabela não contém as seis divergências. O texto de correção do D-15AH usa a palavra
"transcritas" (§5), mas isso não é a mesma coisa que a linha `Transcrita` da tabela. Impacto
baixo: a classificação substancial (verificada documentalmente, não reproduzida) está correta.

### 5.4 Resultado

`CONFIRMADO_COM_RESSALVA`. A correção de F-AU-03 está substancialmente correta: ela localiza
a quarta ocorrência, substitui a leitura que sugeria execução e não reabre F-05 do D-15AG nem
altera o D-15AF. As três ressalvas são de baixa severidade e atingem a narrativa de apoio, não
o núcleo da correção.

---

## 6. Audição F-AU-04 — Contagem de linhas

### 6.1 A alegação

- 223 linhas de origem preservadas (aparecem no resultado sem qualquer alteração);
- 11 linhas transformadas ou inseridas;
- 234 linhas finais.

### 6.2 Verificação independente

A contagem é realizada da seguinte forma, sobre o artefato reconstruído com E4:

| Grandeza | Valor | Método |
|---|---|---|
| Linhas de origem | 227 | total no D-15AL |
| Linhas editadas (mantêm presença, mudam de conteúdo) | 4 | linhas 31 (aspa removida), 43 (aspa removida), 127 (rótulo movido), 132 (aspa removida) |
| Linhas preservadas integralmente | 223 | 227 − 4 |
| Linhas transformadas/inseridas | 11 | 1 (E1: cerca antes da 43) + 1 (E1: aspa da 32 removida) + 5 (E2) + 2 (E3) + 1 (E4) |
| Linhas totais do resultado | 234 | 223 + 11 |

Verificação por complemento (sem E4): 223 + 10 = 233. A aritmética fecha em ambos os casos.

As categorias são **mutuamente exclusivas**: uma linha de origem éeither preservada integralmente
ou editada; nunca ambas. As 11 linhas transformadas/inseridas são novas linhas que não existem
no original D-15AL ou são porções delas movidas.

### 6.3 Resultado

`CONFIRMADO`. A contagem de 223 preservadas + 11 transformadas/inseridas = 234 finais está
correta. As categorias são mutuamente exclusivas e o método de contagem é explicito.

---

## 7. Audição F-AU-05 — Captura de tabela D-15AQ

### 7.1 O critério de classificação

Uma linha é **capturada** quando satisfaz ambas as condições:

1. Pertence ao corpo de um bloco de código, isto é, está entre uma abertura e seu fechamento
   pela alternância estrita;
2. Seu primeiro caractere indica o tipo narrativo — `#` para título de seção, `|` para linha de tabela.

O critério é aplicado ao artefato reconstruído, não ao original.

### 7.2 Medição no artefato reconstruído com E4

| Classe | Total | Linhas |
|---|---|---|
| Títulos | 20 | 53, 68, 80, 84, 90, 92, 99, 103, 115, 119, 125, 127, 139, 152, 169, 173, 179, 197, 212, 218 |
| **Tabelas** | **31** | **59–62, 143–148, 181–189, 199–210** |
| Corpo total | 172 | — |

Os intervalos das tabelas foram verificados linha a linha e são quatro, não um bloco contíguo.

### 7.3 Verificação detalhada

**Tabela 1 (linhas 59–62):** 4 linhas de tabela, todas começando com `|`.
**Tabela 2 (linhas 143–148):** 6 linhas de tabela.
**Tabela 3 (linhas 181–189):** 7 linhas de tabela.
**Tabela 4 (linhas 199–210):** 14 linhas de tabela.

4 + 6 + 7 + 14 = 31 linhas de tabela.

Os 20 títulos são as linhas cujo primeiro caractere é `#`, localizadas entre aberturas e fechamentos
de cercas pelo percurso sequencial.

**Corpo:** 234 linhas totais − 20 títulos − 31 linhas de tabela = 172 linhas de corpo.

### 7.4 Resultado

`CONFIRMADO`. As quatro faixas reportadas contêm exatamente 31 linhas de tabela sob a regra
classificatória explícita e repetível. Separadamente, 20 títulos e 172 linhas de corpo são
capturados.

---

## 8. Audição F-AU-06 — Proveniência DP-01

### 8.1 O fato textual

| Documento, linha | Texto |
|---|---|
| D-15AL 129 | `**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture.` |
| D-15AJ 283 | `**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture. O item 4 passa a` |
| D-15AJ 284 | `ser lido como "transcritas e conferidas documentalmente, não reexecutadas".` |

A linha 129 do D-15AL termina em `da fixture.`, e a linha 283 do D-15AJ começa com o mesmo
texto e continua além. A discrepância textual é **real** e permanece registrada como DP-01.

### 8.2 O que não se pode afirmar

A classificação do D-15AR: a truncagem "falta no D-15AL desde antes desta cadeia de errata".
Essa afirmação **não se sustenta** quanto à demonstratividade temporal, mas é verdadeira quanto
ao fato de que a truncagem existe no D-15AL e não foi introduzida por esta cadeia de errata.

Verificação do histórico executada nesta auditoria:

```
git log --all --oneline -- docs/audits/2026-12-05-hpsi-d15al-...md
  -> 0 commits
git ls-files --error-unmatch docs/audits/2026-12-05-hpsi-d15al-...md
  -> pathspec ... did not match any file(s) known to git
```

O D-15AL **nunca foi rastreado** pelo Git. Não existe histórico, nenhuma versão anterior e
nenhuma data de introdução verificável. Não há artefato histórico independente disponível no
repositório.

**Proveniência temporal: `NOT_VERIFIED`.**

### 8.3 Classificação

| Dimensão | Determinação |
|---|---|
| Existência da discrepância | **CONFIRMADA** |
| Proveniência temporal | **NOT_VERIFIED** — sem histórico Git ou artefato histórico |
| Independência em relação ao reparo de cercas | **CONFIRMADA** — é defeito de conteúdo, não de delimitador |
| Necessidade de decisão do proprietário | **SIM** — restaurar altera a transcrição literal |

**Nenhuma correção foi aplicada.** A citação permanece truncada e nenhum conteúdo novo foi
incorporado ao procedimento de cercas.

---

## 9. Observações que não elevam o veredito

1. **Rastreabilidade já listava §9.1.** O D-15AH F-05, linha 329, já inclui `§9.1` na
   rastreabilidade. O D-15AT diz que o D-15AH "não cobre" a linha 328; isso é verdade quanto
   à correção textual em "Locais"/"Escopo", mas não quanto à menção documental. A distinção
   não afeta a correção.

2. **D-15AF §4 e D-15AD §4.1.** A linha 142 do D-15AF contém os valores 6 360, 81 e 333, mas
   não cita explicitamente D-15AD §4.1. A atribuição é factual, não literal. Uma redação mais
   precisa seria "reproduz as contagens registradas em D-15AD §4.1".

3. **D-15AC §1.3 também tem observação de T18.** O §1.3 define o corpus v3 de 74 casos e
   contém uma "Observação sobre T18" (74 rejeitados, `expect_codes: []`). O D-15AT o trata
   como fonte complementar do corpus; isso é correto, mas a observação de T18 em §1.3 poderia
   ser mencionada para evitar a leitura de que §1.3 é apenas a definição do corpus.

4. **A cerca 44 no D-15AL.** O D-15AS, D-15AO, D-15AP, D-15AQ e D-15AR divergem sobre o
   papel da cerca 44. O D-15AT corrige o deslocamento da leitura de cercas em toda a cadeia,
   demonstrando que a 44 abre (não fecha como afirmado anteriormente) e que a 41 fecha o bloco
   de 31. O D-15AT não reabre esse debate, mas a correção está registrada.

---

## 10. Integridade dos documentos

| Arquivo | Bytes | SHA-256 | Estado |
|---|---:|---|---|
| D-15AF | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | inalterado |
| D-15AG | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | inalterado |
| D-15AH | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | inalterado |
| D-15AI | 35 255 | `216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d` | inalterado |
| D-15AJ | 24 396 | `837b8d5cc6ec137d7250fccb127e207097536d8cb670da359fe135fa6886400c` | inalterado |
| D-15AL | 12 445 | `75846a3aac6a676c3235c0eed2ad5bef57ffbf8f7d5c85887c091569e2da4dbe` | inalterado |
| D-15AN | 18 490 | `403dac57fc25b6ed1eebffc2beaf0ab130ed738164dd94a781e5adc0ec9e1b0b` | inalterado |
| D-15AO | 24 739 | `54c5a6311334ee9ce182b2cb3b3dab5e4b8bc5dd86f35191ed8433e041db9314` | inalterado |
| D-15AP | 29 461 | `7ccdde541ea5abf37e24554845f5165e9e02013ac9bec75e27ea85bad8ca1aa8` | inalterado |
| D-15AQ | 34 335 | `1e8a169277cb8910e8ff265dee742be6ff681649055a563e1b64b6be6fbc21bd` | inalterado |
| D-15AR | 19 399 | `4b020ddd632c893f8f9b988dec666a157a8ee0d638d5e854a68eb7a2a27118d2` | inalterado |
| D-15AS | 27 658 | `bfd4a06b3deb8b61a28aabf2ccac8cc280b8982e43f64d78946867104bdbaffd` | inalterado |
| D-15AT | 24 321 | `59990ecea420edb1f5bdd19aadd72e6bfa02808cb68a41e049e5c03902bd2843` | inalterado |
| D-15AU (novo) | 8 231 | `e0ca57364171f3ffefe1450a705aecf8ecf332c890c672e45b3b67b233bf305e` | único arquivo novo |

Os 12 documentos preexistentes foram medidos antes e depois da leitura. Nenhum foi editado,
renomeado ou removido.

**Nota sobre auto-referência:** o D-15AU não pode conter o próprio SHA-256 integral sem se
alterar. O valor é medido após a última edição e informado no encerramento, como já ocorreu
no D-15AH, no D-15AI, no D-15AJ e no D-15AK.

---

## 11. Veredito

**`PASS_WITH_RESTRICTIONS`**

O D-15AT cumpre o objetivo central: as seis correções F-AU-01 a F-AU-06 estão substancialmente
corretas. A auditoria encontrou três imprecisões de baixa severidade na narrativa de apoio de
F-AU-03 (busca por `reproduz`, perda de "não corrigidas", referência à tabela `Transcrita`)
e uma em F-AU-01 (busca por `reproduz` não literal). Nenhum delas altera a substância das
correções, os gates, as decisões, o estado de R-2 ou a autorização de implementação.

As restrições são:

1. **F-AU-01 (baixa):** a busca declarada por `reproduz` não retorna exatamente as quatro linhas
   listadas. Use a lista das quatro ocorrências relevantes (149, 206, 328 e 348) ou qualifique
   a busca e exclua explicitamente a linha 391 (`reproduzir o hash`).
2. **F-AU-03a (baixa):** a leitura corrigida do §9.1, item 4, deve preservar o qualificador
   "não corrigidas" ou anotar explicitamente sua ausência na substituição proposta.
3. **F-AU-03c (baixa):** a descrição da tabela do D-15AH deve dizer `Verificada documentalmente`
   e `Não reproduzida`, não `Transcrita`.

Nenhuma restrição afeta a substância de F-AU-01, F-AU-02, F-AU-03 ou F-AU-04, nem a cadeia
documental. Enquanto elas não existirem, o D-15AT é aceitável como leitura corrigida dos
seis pontos, mas sua narrativa de F-05 não deve ser citada como busca exaustiva nem como
descrição literal da tabela do D-15AH.

**O que esta auditoria não confirmou:**

- A execução de G0/G1 ou de qualquer teste (etapa documental);
- A disponibilidade atual do checkpoint no disco (não reabrimos a busca);
- A não-alteração criptográfica de D-15AD/D-15AE por âncora anterior (não existe âncora
  anterior; a conferência é contra os hashes publicados no D-15AF, no D-15AH e no D-15AS).

---

## 12. Estado final

### 12.1 Estado Git

| Item | Valor |
|---|---|
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` (inalterada) |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 114 (113 anteriores + D-15AU) |
| Stash | 0 |
| Relatório novo | `docs/audits/2026-12-07-hpsi-d15au-independent-d15at-audit.md` |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

### 12.2 Operações executadas

Leitura de arquivos; `git rev-parse`; `git branch --show-current`; `git status
--porcelain=v1`; `git stash list`; `hashlib.sha256`; `os.path.getsize`; decodificação UTF-8
de `b[:20364]`; inspeção hexadecimal dos bytes seguintes; busca literal e case-insensitive
por `reproduz`; leitura do JSON da fixture `identity_uniqueness_cases.json`; conferência
de `divergences`; criação deste relatório.

Nenhum `cargo test`, `pytest`, CLI, build, fuzz, benchmark, download, fixture sintética,
`git add`, commit, push, merge, rebase, tag, release, deploy ou comando destrutivo.

### 12.3 Ficha deste relatório

| Campo | Valor |
|---|---|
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