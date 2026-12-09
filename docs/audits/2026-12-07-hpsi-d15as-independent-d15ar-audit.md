# D-15AS — Auditoria independente do D-15AR e da reconstrução de cercas Markdown

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** `C:/Users/lucas/HPSI`
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Objeto auditado:** `docs/audits/2026-12-07-hpsi-d15ar-d15ap-documentary-errata.md`
**Natureza:** auditoria documental somente. Nenhum documento D-15AL a D-15AR foi editado. Nenhum código, teste, fixture ou workflow foi tocado. Nenhum teste, build, CLI, download ou operação remota foi executado.

---

## 0. Veredito

**`CHANGES_REQUIRED`**

O diagnóstico central do D-15AR — de que a cerca 44 abre um bloco e não o fecha, e de que a leitura anterior estava deslocada — **está correto e foi confirmado por medição independente**. As duas reproduções do procedimento são idênticas byte a byte, o SHA-256 declarado é exato, e nenhum título ou tabela é capturado no resultado.

Quatro defeitos, porém, impedem o aceite:

1. **F-AS-01 (alta):** o D-15AR afirma que a linha 216 fica **sem par** e que há **bloco aberto no EOF**. Isso é **falso**. A alternância estrita fecha em 216. O erro é herdado do D-15AO e do D-15AQ, mas o D-15AR o reproduz como resultado medido, apesar de contradizê-lo no próprio corpo (linha 214 do D-15AR diz que "o bloco aberto em 133 fecha em 216").
2. **F-AS-02 (alta):** em consequência de F-AS-01, a operação **E4 é indevida**. Ela insere uma cerca após a linha 227 para "fechar um bloco aberto na 216" que não existe. A cerca 216 já é um fechamento; a cerca de E4 passa a **abrir** um bloco vazio no fim do arquivo.
3. **F-AS-03 (média):** a alegação de "229 content lines" é artefato de um contador defeituoso. O D-15AL tem 227 linhas; o número 229 surge de quatro linhas editadas contadas duas vezes.
4. **F-AS-04 (média):** o D-15AR declara `REPAIR_SPECIFICATION_DETERMINISTIC` como `CONCLUÍDO` apoiado em um procedimento que contém uma operação incorreta. A determinação é real; a corretude da operação E4 não é.

Sem E4, o procedimento é **integralmente correto**: 233 linhas, 12 454 bytes, 13 cercas, 6 pares, nenhum bloco aberto, zero títulos e tabelas capturados, 8/8 citações intactas.

---

## 1. Baseline

| Item | Valor medido |
| --- | --- |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| Staged | 0 |
| Rastreados modificados | 0 |
| Untracked | 118 |
| Stash | 0 |
| `docs/.hpsi` | `?? docs/.hpsi/` (untracked, sem alteração de conteúdo) |
| D-15AS preexistente | ausente |

Nenhuma divergência de baseline. Nada foi interrompido e nada foi modificado.

| Documento | Bytes | Linhas | SHA-256 | Situação |
| --- | ---: | ---: | --- | --- |
| D-15AL | 12 445 | 227 | `75846A3AAC6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE` | conforme o esperado |
| D-15AN | 18 490 | 321 | `403DAC57FC25B6ED1EEBFFC2BEAF0AB130ED738164DD94A781E5ADC0EC9E1B0B` | confirmado |
| D-15AO | 24 739 | 328 | `54C5A6311334EE9CE182B2CB3B3DAB5E4B8BC5DD86F35191ED8433E041DB9314` | confirmado |
| D-15AP | 29 461 | 435 | `7CCDDE541EA5ABF37E24554845F5165E9E02013AC9BEC75E27EA85BAD8CA1AA8` | confirmado |
| D-15AQ | 34 335 | 403 | `1E8A169277CB8910E8FF265DEE742BE6FF681649055A563E1B64B6BE6FBC21BD` | confirmado |
| D-15AR | 19 399 | 292 | `4B020DDD632C893F8F9B988DEC666A157A8EE0D638D5E854A68EB7A2A27118D2` | conforme o esperado (hash medido, não fornecido) |
| D-15AJ | (fonte externa) | 522 | — | consultado nas linhas 259–294 |
| D-15AH | (fonte externa) | — | — | consultado nas linhas 317–322 |

Os 19 399 bytes e as 292 linhas do D-15AR conferem com o baseline declarado. O SHA-256 foi **medido**, pois não foi fornecido.

---

## 2. Reconstrução independente das cercas do D-15AL

### 2.1 Método

O D-15AL foi lido como bytes e decodificado em UTF-8. O arquivo é LF-only (zero ocorrências de CR). Cada uma das 227 linhas foi percorrida, sem pular nenhuma, e classificada por seu **primeiro caractere não espaço**:

- são candidatas as linhas que começam com três ou mais crases ou três ou mais tis;
- o papel é atribuído por alternância a partir da primeira candidata, **sem exceção**;
- o que segue as crases é cadeia de informação e não altera o papel.

Nenhuma classificação de intervalo do D-15AO, do D-15AP, do D-15AQ ou do D-15AR foi reaproveitada. A sequência abaixo foi derivada apenas do arquivo.

### 2.2 Candidatas existentes

| Linha | Prefixo | Indentação | Corrida de crases | Conteúdo após as crases |
| ---: | --- | ---: | ---: | --- |
| 31 | ` ``` ` | 0 | 3 | `'**Defeito.** O D-15AF tem quatro ocorrências de `reproduz`: …` |
| 41 | ` ``` ` | 0 | 3 | *(vazio)* |
| 44 | ` ``` ` | 0 | 3 | *(vazio)* |
| 92 | ` ``` ` | 0 | 3 | *(vazio)* |
| 95 | ` ``` ` | 0 | 3 | *(vazio)* |
| 127 | ` ``` ` | 0 | 3 | `'**Texto registrado:**' A tabela de classificação de F-05 resolve …` |
| 130 | ` ``` ` | 0 | 3 | *(vazio)* |
| 132 | ` ``` ` | 0 | 3 | `'- O D-15AH §3/F-05 classifica as seis divergências como transcritas …` |
| 133 | ` ``` ` | 0 | 3 | *(vazio)* |
| 216 | ` ``` ` | 0 | 3 | *(vazio)* |

**Total: 10 candidatas.** Todas são cercas de crases, todas com três crases, todas na coluna zero. **Não existe cerca de til** no D-15AL. Nenhuma linha contém crases triplas sem iniciar com elas — portanto não há "texto que se parece com cerca" em posição interior que possa ser confundido.

### 2.3 Sequência de abertura e fechamento, do início ao fim

| Linha | Papel | Abre/fecha com |
| ---: | --- | ---: |
| 31 | **ABRE** | — |
| 41 | **FECHA** | 31 |
| 44 | **ABRE** | — |
| 92 | **FECHA** | 44 |
| 95 | **ABRE** | — |
| 127 | **FECHA** | 95 |
| 130 | **ABRE** | — |
| 132 | **FECHA** | 130 |
| 133 | **ABRE** | — |
| 216 | **FECHA** | 133 |
| EOF (227) | **nenhuma cerca pendente** | — |

A alternância é **fechada**: dez cercas, cinco pares, **nenhum bloco aberto no fim do arquivo**.

### 2.4 Tabela de delimitadores

| Bloco | Abertura | Fechamento | Corpo | Conteúdo capturado | Evidência textual |
| ---: | ---: | ---: | ---: | --- | --- |
| 1 | 31 | 41 | 9 | bloco do defeito — pretendido | linha 32 inicia `328 (§9.1, item 4) e 348 (§10.1).`; linha 40 conclui a correção |
| 2 | 44 | 92 | 47 | **texto corrido** — 6 títulos (51, 66, 78, 82, 88, 90) e 4 tabelas | linha 46 `Leitura corrigida do §9.1, item 4:`; linha 88 `## 2. F-AJ-02 …` |
| 3 | 95 | 127 | 31 | **texto corrido** — 6 títulos (97, 101, 113, 117, 123, 125) | linha 97 `### 2.2 Defeito identificado`; linha 123 `## 3. F-AJ-03 …` |
| 4 | 130 | 132 | 1 | **texto corrido** — 1 linha | linha 131 é vazia; o bloco guarda apenas um item de lista |
| 5 | 133 | 216 | 82 | **texto corrido** — 8 títulos (135, 148, 165, 169, 175, 193, 208, 214) e 27 tabelas | linha 135 `### 3.2 Defeito identificado`; linha 214 `## 7. Blocos obrigatórios` |

**Corpo total capturado como código: 170 linhas** (9 + 47 + 31 + 1 + 82).

**F-AS-05 (alta) — os onze estados obrigatórios estão desprotegidos.** As linhas 217–227 ficam **fora** de qualquer bloco, porque a cerca 216 as fecha. O §7 do D-15AL enuncia o bloco obrigatório em texto corrido, e o reproduce em seguida sem cerca de abertura própria. Isso é o inverso do defeito dominante: não há captura indevida, há **ausência de proteção**. Nenhum dos documentos da cadeia registra esse ponto.

Este valor coincide com a contagem que o próprio D-15AL registra em seu Passo 10 e com o total medido no D-15AO e no D-15AQ, o que corrobora a alternância estrita.

---

## 3. Análise de F-AR-01 — o erro na cadeia anterior

### 3.1 Verificação ponto a ponto

| Afirmação do D-15AR | Verificação independente | Situação |
| --- | --- | --- |
| Linha 41 fecha o bloco iniciado em 31 | 31 abre, 41 é a segunda cerca → **fecha** | **CONFIRMADO** |
| Linha 44 abre um novo bloco | 44 é a terceira cerca → **abre** | **CONFIRMADO** |
| Linhas 45–91 são capturadas como código | bloco 44–92 tem corpo 45–91, 47 linhas, 6 títulos e 4 tabelas | **CONFIRMADO** |
| Linha 92 fecha esse bloco | 92 é a quarta cerca → **fecha** | **CONFIRMADO** |
| Linhas 133–216 formam outro bloco incorretamente interpretado | bloco 133–216, corpo de 82 linhas, 8 títulos e 27 tabelas | **CONFIRMADO** |
| **A linha 216 fica sem par** | 216 é a décima cerca, par → **fecha o bloco de 133** | **REFUTADO** — F-AS-01 |
| **Há bloco aberto no EOF** | sequência fechada, nenhum bloco pendente | **REFUTADO** — F-AS-01 |

Cinco das sete afirmações estão corretas. As duas últimas são falsas, e são justamente as que sustentam a operação E4.

### 3.2 Conclusões anteriores que ficam invalidadas

| Documento | Conclusão anterior | Situação |
| --- | --- | --- |
| D-15AN §4.2.4 | "a contagem é par — dez linhas, portanto nenhum bloco fica aberto" | **o resultado está certo, o raciocínio está errado**: paridade de dez cercas não prova nada sobre emparelhamento; aqui a conclusão acerta por acaso |
| D-15AO | bloco aberto no EOF | **inválida** |
| D-15AQ §3.3 | 92, 95, 130 e 133 como aberturas | **inválida** — todas deslocadas em uma posição |
| D-15AQ §3.5 | 44 fecha o bloco de 31 | **inválida** |
| D-15AP | 44 é a abertura do bloco de locais | **inválida** |
| D-15AR §3.4 | 44 é fechamento sobrando, inserir cerca antes da 43 | **VÁLIDA** |

### 3.3 Conclusões anteriores que permanecem válidas

- o defeito da aspa parasita nas linhas 31, 127 e 132;
- a captura de texto corrido pelos blocos 44–92 e 133–216;
- a contagem de 170 linhas de corpo, declarada no D-15AL, no D-15AO, no D-15AQ e no D-15AR;
- a determinação de que as três reconstruções do D-15AQ falham.

### 3.4 Origem do erro

O erro nasce no D-15AN, que diagnostica o defeito sem enumerar as cercas, e é propagado pelo D-15AO e pelo D-15AQ, que passam a contar "quatro aberturas" onde existem cinco. O D-15AR corrige a enumeração das cercas e ainda assim conserva a conclusão de bloco aberto no EOF — herdada, não remedida. É um caso de conclusão anterior indevidamente preservada.

---

## 4. Auditoria da reconstrução do D-15AQ

O D-15AR alega que a reconstrução do §5.2 do D-15AQ, declarada como bem-sucedida, ainda capturava **20 títulos** e **172 linhas de corpo**.

Reconstruída de forma independente a partir da descrição do D-15AQ §5.2:

| Propriedade | Medido nesta auditoria | Alegado pelo D-15AR | Situação |
| --- | ---: | ---: | --- |
| Linhas | 231 | 231 | confere |
| Bytes | 12 285 | 12 285 | confere |
| Cercas | 14 | 14 | confere |
| Pares | 7 | 7 | confere |
| **Títulos capturados** | **20** | **20** | **confere** |
| **Linhas de corpo** | **172** | **172** | **confere** |
| **Tabelas capturadas** | **31** | "0 detectadas" | **o D-15AR subestima** |

A alegação central do D-15AR **se confirma**: a reconstrução tida como bem-sucedida mantém 20 títulos dentro de blocos de código. O D-15AR subestimou, porém, o dano real, porque não contou as tabelas: são 31 linhas de tabela capturadas, não zero.

Verificação separada dos quatro critérios:

| Critério | D-15AQ §5.2 | D-15AR |
| --- | --- | --- |
| Proteção dos blocos que deveriam ser código | alcançada | alcançada |
| Exclusão de títulos | **falha** (20) | satisfeita (0) |
| Exclusão de tabelas | **falha** (31) | satisfeita (0) |
| Exclusão de texto narrativo | **falha** (172 linhas) | satisfeita (28 linhas) |

Confirmado o ponto de fundo do D-15AR: proteger código não é suficiente. O D-15AQ verificou apenas a primeira linha desta tabela e declarou o resultado correto.

---

## 5. Revisão das operações do D-15AR

| Op. | Linha orig. | Texto original | Operação | Resultado | Cercas afetadas | Situação |
| --- | ---: | --- | --- | --- | --- | --- |
| E1 | 42 → 43 | `'**Locais no D-15AF:** §5 …` | inserir cerca após 42; remover apóstrofo da 43 | 43 vira cerca; 44 passa a **fechar** | substitui o par (44 abre) por (43 abre, 44 fecha) | **correta** |
| E2 | 127 | ` ```'**Texto registrado:**' A tabela …` | substituir 1 linha por 5 | cria bloco do rótulo e abre bloco da citação | +4 cercas | **correta** |
| E3 | 132 | ` ```'- O D-15AH §3/F-05 …` | substituir 1 linha por 2 | 132 vira abertura pura; 133 fecha | mantém paridade | **correta** |
| **E4** | **após 227** | — | **inserir cerca** | **abre um bloco vazio e não fecha nada** | **+1 cerca, +1 par indevido** | **INDEVIDA** — F-AS-02 |

### 5.1 E1, E2 e E3

As três primeiras operações estão corretamente ancoradas: citam a linha original, o texto exato e não dependem de posição relativa. A ordem de execução de baixo para cima elimina o deslocamento.

E2 merece uma nota de rigor, positiva. A linha 127 original é `` ```'**Texto registrado:**' A tabela de classificação de F-05 resolve a ambiguidade: `` — a aspa parasita envolve **apenas o rótulo**, e o restante da linha é texto da citação. A operação do D-15AR separa corretamente as duas partes: emite o rótulo em bloco próprio e a citação em outro. O mesmo vale para a linha 132, cuja aspa parasita fecha a linha e é removida sem perda — verifiquei que o último caractere descartado é exatamente a aspa, e nada mais. As duas operações são exatas.

### 5.2 E4 é indevida

O D-15AR justifica E4 dizendo que ela "fecha o bloco aberto na 216". A linha 216 **já é** um fechamento: é a décima cerca de uma sequência de dez. Não há bloco pendente.

A cerca inserida por E4, já no fim do arquivo, passa a **abrir** um bloco que nunca fecha. O resultado tem 14 cercas em 7 pares, o que parece correto na contagem e é estruturalmente errado:

| Variante | Linhas | Bytes | Cercas | Pares | Bloco aberto no EOF | Última cerca |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Com E4 (D-15AR) | 234 | 12 458 | 14 | 7 | **sim** — aberto na 222 | 234 = última linha, abrindo |
| **Sem E4** | **233** | **12 454** | **13** | **6** | **não** | 222, fechada |

A contagem par engana. Com E4, o bloco (222, 234) captura as linhas 223–233 — os onze estados obrigatórios — como código. É o inverso do defeito que a errata pretendia corrigir.

---

## 6. Reprodução independente

Duas reproduções executadas **sem compartilhar código, estado ou resultado**. A primeira aplicou as operações em ordem decrescente de linha, anexando a um acumulador. A segunda montou um dicionário de substituições e outro de inserções, então percorreu as linhas originais uma única vez, aplicando cada entrada. Nenhuma leu a saída da outra nem o arquivo do D-15AL como entrada do resultado parcial.

| Propriedade | Reprodução 1 | Reprodução 2 | Idênticas |
| --- | ---: | ---: | --- |
| Linhas | 234 | 234 | **sim** |
| Bytes | 12 458 | 12 458 | **sim** |
| SHA-256 | `EBCE599E47305E1CE121315A9B6DEEACF065A396C423A06BBAE40ACCDFB5DEC9` | `EBCE599E47305E1CE121315A9B6DEEACF065A396C423A06BBAE40ACCDFB5DEC9` | **sim** |
| Cercas | 31, 41, 43, 45, 93, 96, 128, 130, 131, 135, 137, 139, 222, 234 | idênticas | **sim** |
| Títulos capturados | 0 | 0 | **sim** |
| Tabelas capturadas | 0 | 0 | **sim** |
| Citações do D-15AJ | 8/8 | 8/8 | **sim** |

**As duas reproduções têm hash idêntico.** A reprodução é determinística no sentido estrito.

O SHA-256 declarado pelo D-15AR (`EBCE599E…B5DEC9`) é **exato**. Os 234 linhas e 12 458 bytes também conferem.

Isso não valida E4: a reprodução é determinística e o resultado é **reproduzivelmente incorreto** no que diz respeito ao fechamento do último bloco.

### 6.1 Verificação da variante sem E4

| Propriedade | Medido |
| --- | ---: |
| Linhas | 233 |
| Bytes | 12 454 |
| SHA-256 | `36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05` |
| Cercas | 13, em 6 pares, nenhuma ímpar |
| Blocos | (31,41)=9 (43,45)=1 (93,96)=2 (128,130)=1 (131,135)=3 (137,139)=1 |
| Títulos capturados | 0 |
| Tabelas capturadas | 0 |
| Texto narrativo capturado | 0 |
| Citações do D-15AJ | 8/8 |

A variante sem E4 satisfaz todos os critérios de aceitação do §4 e é a correção mínima recomendada.

---

## 7. DP-01 — Citação truncada

### 7.1 Verificação direta

| Documento e linha | Texto medido |
| --- | --- |
| D-15AL 129 | `**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture.` |
| D-15AJ 283 | `**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture. O item 4 passa a` |
| D-15AJ 284 | `ser lido como "transcritas e conferidas documentalmente, não reexecutadas".` |

As duas verificações procedem:

- a linha 129 do D-15AL **termina em** `da fixture.`;
- a linha 283 do D-15AJ **começa exatamente com o mesmo texto** e **continua** além desse ponto.

O término é, portanto, uma truncagem real da fonte, não uma coincidência de fim de parágrafo.

### 7.2 Classificação separada

| Dimensão | Determinação |
| --- | --- |
| **Existência do defeito** | **CONFIRMADA.** O D-15AL registra como citação literal algo que omite as linhas D-15AJ 283 (parte final) e 284 (integral). |
| **Impacto sobre a integridade da citação** | **ALTO.** A omissão suprime a conclusão normativa do trecho — que as seis divergências passam a ser lidas como "transcritas e conferidas documentalmente, não reexecutadas". O texto remanescente deixa a proposição sem seu desfecho. |
| **Relação com o reparo de cercas** | **INDEPENDENTE.** A truncagem é de conteúdo, não de delimitadores. Nenhuma operação de E1–E4 a agrava ou a corrige. O reparo altera onde o texto fica, não o que ele diz. |
| **Necessidade de decisão do proprietário** | **SIM.** Restaurar o trecho altera a transcrição literal de um documento histórico. Corrigi-lo ou preservá-lo é decisão de proprietário, não de auditor. |

### 7.3 Avaliação da classificação do D-15AR

O D-15AR classificou DP-01 corretamente: como decisão pendente, fora do escopo de cercas, sem correção aplicada. A classificação **procede** e é confirmada.

Uma ressalva de redação: o D-15AR afirma que a truncagem "falta no D-15AL desde antes desta cadeia de errata". Isso é verdade quanto ao documento, mas não é demonstrado — nenhuma versão anterior do D-15AL foi comparada. A afirmação deve ser lida como "não foi introduzida por esta cadeia", o que é o que de fato se verifica.

**Nenhuma correção foi aplicada.** A citação permanece truncada e nenhum conteúdo novo foi incorporado ao procedimento de cercas.

---

## 8. Títulos, tabelas e citações

### 8.1 Exclusão de títulos e tabelas

| Artefato | Títulos em bloco | Tabelas em bloco | Situação |
| --- | ---: | ---: | --- |
| D-15AL original | 20 | 31 | defeito |
| D-15AQ §5.2 | 20 | 31 | defeito não resolvido |
| D-15AR com E4 | 0 | 0 | conforme |
| **D-15AR sem E4** | **0** | **0** | **conforme** |

### 8.2 Integridade das oito citações

Referências do D-15AJ confrontadas: linhas 262, 263, 265, 266, 268, 271, 282 e 294.

| Citação | Presente no D-15AR |
| --- | --- |
| D-15AJ 262 | sim |
| D-15AJ 263 | sim |
| D-15AJ 265 | sim |
| D-15AJ 266 | sim |
| D-15AJ 268 | sim |
| D-15AJ 271 | sim |
| D-15AJ 282 | sim |
| D-15AJ 294 | sim |
| **Total** | **8 de 8, conferidas byte a byte** |

Nenhuma aspa, crase ou pontuação se perdeu em nenhuma das quatro edições. A única cerca que retém texto após as crases é a linha 31 do resultado, e isso é intencional: o texto ali é cadeia de informação, e não apóstrofo parasita — a aspa foi removida.

---

## 9. Novos achados

### F-AS-01 — Bloco aberto no EOF: conclusão herdada e não remedida

**Severidade:** alta.
**Localização:** D-15AR §0, §3.2 (tabela, linha do estado de partida), §5.2, §6 e §9.

**Evidência.** O D-15AR declara, em quatro lugares, que a cerca 216 fica "sem par" e que há bloco aberto no fim do arquivo. A alternância estrita mostra que a 216 é a **décima** cerca e, portanto, **fecha** o bloco aberto na 133. O próprio D-15AR afirma o contrário de si mesmo em sua linha 214: "o bloco aberto em 133 fecha em 216, capturando as linhas 134–215".

**Impacto.** Contradição interna em documento de auditoria. A conclusão de defeito no EOF é falsa e contamina o marco `ORIGINAL_DEFECT_DIAGNOSED` e a justificativa da operação E4.

**Recomendação.** Corrigir os quatro pontos para "nenhum bloco aberto no EOF" e registrar a 216 como fechamento do bloco 133–216.

### F-AS-02 — Operação E4 indevida

**Severidade:** alta.
**Localização:** D-15AR §3.3, operação E4; §5.2 e §6.

**Evidência.** E4 insere uma cerca após a linha 227 para "fechar o bloco aberto na 216". Não há bloco aberto. A cerca de E4 **abre** um bloco vazio que engole as linhas 223–233 do resultado.

**Impacto.** O procedimento declarado como reproduzido é estruturalmente incorreto. Ele desfaz, no último bloco, a correção que aplica nos demais: os onze estados obrigatórios, que no original já estavam desprotegidos, passam a ser capturados como código.

**Recomendação.** Remover E4. O resultado passa a 233 linhas, 12 454 bytes, SHA-256 `36F4D07F…61AC05`, com 13 cercas em 6 pares e nenhum bloco aberto.

### F-AS-03 — "229 content lines" é artefato de contador

**Severidade:** média.
**Localização:** D-15AR §5.2 e §9.

**Evidência.** O D-15AL tem 227 linhas. O número 229 surge de um teste de pertinência que verifica se cada linha do resultado existe em algum lugar do original. As quatro linhas editadas (31, 43, 127, 132) sobrevivem **na forma modificada** e são reencontradas como correspondência, inflando a contagem acima do próprio total do arquivo.

**Impacto.** Uma contagem superior ao número de linhas do documento de origem deveria ter chamado a atenção. O critério mede correspondência textual, não preservação.

**Recomendação.** Substituir por critério explícito de mapeamento, com a aritmética verificada: das 227 linhas de origem, **223 são preservadas integralmente** e **4 são substituídas** (31, 43, 127, 132). As substituições produzem 1 + 1 + 5 + 2 = **9 linhas**. As inserções puras somam **2** (a cerca de E1, antes da 43, e a cerca de E4). Total: 223 + 9 + 2 = **234**, que confere com o resultado. Preservação não é "229": é 223.

### F-AS-04 — Marco de especificação determinística apoiado em operação incorreta

**Severidade:** média.
**Localização:** D-15AR §9.

**Evidência.** O D-15AR marca `REPAIR_SPECIFICATION_DETERMINISTIC` como `CONCLUÍDO`. A determinação é real e foi reproduzida por mim com hash idêntico. A corretude da operação E4, porém, não foi verificada: o critério adotado confere a paridade das cercas e não o fechamento efetivo do último bloco.

**Impacto.** Determinismo e corretude foram tratados como equivalentes. Um procedimento pode ser determinístico e produzir sistematicamente o mesmo erro.

**Recomendação.** Separar os dois critérios e reabrir o marco até a remoção de E4.

### F-AS-05 — Estados obrigatórios desprotegidos, não registrado por documento algum

**Severidade:** alta.
**Localização:** D-15AL linhas 214–227; D-15AN; D-15AO; D-15AP; D-15AQ; D-15AR.

**Evidência.** A cerca 216 **fecha** o bloco aberto em 133. As linhas 217–227, que contêm os onze estados obrigatórios, ficam **fora** de qualquer bloco de código. O §7 do D-15AL enuncia o bloco em texto corrido e o reproduz sem cerca de abertura própria.

**Impacto.** Defeito de classe oposta ao dominante na cadeia: não é captura indevida de texto, e sim **ausência de proteção** do bloco mais normativo do documento. Nenhuma das seis errata e auditorias anteriores o menciona. Editores Markdown costumam reformatar linhas soltas `CHAVE: VALOR`, o que degrada o bloco.

**Recomendação.** Registrar como defeito próprio do D-15AL, distinto do defeito das cercas, e tratá-lo em documento dedicado. Não corrigir por tabela dentro do reparo de cercas.

### F-AS-06 — Subestimação de tabelas capturadas na reconstrução do D-15AQ

**Severidade:** baixa.
**Localização:** D-15AR §4, tabela comparativa.

**Evidência.** O D-15AR registra "0 detectadas" para tabelas na reconstrução do D-15AQ. A medição independente encontra **31** linhas de tabela capturadas (linhas 59–62, 143–148, 181–189, 199–210 do artefato reconstruído).

**Impacto.** O argumento do D-15AR permanece válido e até se fortalece, mas o número publicado está errado e não deve ser reutilizado.

**Recomendação.** Corrigir o valor de 0 para 31 e remover a expressão "0 detectadas".

---

## 10. Limitações

1. A reconstrução do D-15AQ §5.2 foi derivada da **descrição** que o D-15AQ faz de si mesmo, não de um artefato gravado. Ele não existe em disco. As propriedades medidas (20 títulos, 172 linhas, 31 tabelas) valem para a reconstrução que se obtém seguindo os passos declarados; uma execução diferente poderia produzir números ligeiramente diversos.
2. Nenhum artefato foi gravado. Os hashes desta auditoria são verificáveis pela reexecução dos procedimentos descritos, não por conferência de arquivo.
3. A afirmação de que a truncagem de DP-01 é anterior a esta cadeia **não** foi verificada por comparação com versões históricas do D-15AL. O histórico Git do arquivo não foi inspecionado.
4. A regra de cerca adotada é a de alternância estrita a partir da primeira candidata. É a única que reproduz o valor de 170 linhas de corpo que o próprio D-15AL declara, o que a corrobora empiricamente, mas não substitui uma conformidade formal com a CommonMark.
5. Esta auditoria não executou testes, builds, CLI, G0–G9 nem operações de rede.

---

## 11. Veredito

**`CHANGES_REQUIRED`**

| Objeto | Determinação |
| --- | --- |
| Diagnóstico central do D-15AR (a cerca 44 abre, não fecha) | **CONFIRMADO** |
| Tabela de delimitadores do D-15AL | **CONFIRMADA**, exceto a paridade da 216 |
| Determinação da reprodução | **CONFIRMADA** — hash idêntico em duas execuções independentes |
| SHA-256, 234 linhas e 12 458 bytes declarados | **EXATOS** |
| Ausência de títulos, tabelas e texto narrativo capturados | **CONFIRMADA** |
| Integridade das oito citações | **CONFIRMADA** — 8 de 8 |
| Classificação de DP-01 | **PROCEDENTE** |
| Alegação de bloco aberto no EOF | **REFUTADA** — F-AS-01 |
| Operação E4 | **INDEVIDA** — F-AS-02 |
| Contagem de "229 content lines" | **INVÁLIDA** — F-AS-03 |

O D-15AR avança de forma substantiva sobre o D-15AQ: corrige o deslocamento da leitura de cercas em toda a cadeia, demonstra que a reconstrução tida como bem-sucedida mantinha 20 títulos capturados e produz um procedimento reproduzível. Essas conclusões **subsistem** e devem ser preservadas.

O aceite é barrado por um erro único e localizado, repetido em quatro pontos do documento e convertido na operação E4. A correção é a remoção de E4 e o ajuste da afirmação sobre o EOF; com isso o procedimento passa a 233 linhas, 12 454 bytes e SHA-256 `36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05`, satisfazendo todos os critérios.

---

## 12. Estado final obrigatório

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

Esta auditoria não autoriza aplicar o reparo ao D-15AL, não corrige DP-01, não encerra R-2 e não libera B3.6. Ela também não altera o D-15AR: os achados F-AS-01 a F-AS-06 ficam registrados para tratamento em documento próprio.
