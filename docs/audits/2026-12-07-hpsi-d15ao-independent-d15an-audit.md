# D-15AO — Auditoria independente do D-15AN

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** C:/Users/lucas/HPSI
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Documento auditado:** docs/audits/2026-12-07-hpsi-d15an-d15al-documentary-errata.md
**Natureza:** auditoria documental independente. Nenhum documento de D-15AF a D-15AN foi editado. Nenhum teste, build, CLI, fuzz, download ou operação remota foi executado.
**Veredito:** PASS_WITH_RESTRICTIONS

---

## 0. Sumário executivo

O D-15AN corrige corretamente três dos quatro achados do D-15AM (F-AM-01, F-AM-03 e F-AM-04) e identifica corretamente os três blocos de citação parasitados de F-AM-02, reapresentando-os em forma literal e bem delimitada.

A ressalva decisiva é outra: a seção §4.2.4 do D-15AN, que se propõe a fazer a verificação estrutural de cercas do D-15AL inteiro, descreve um emparelhamento de delimitadores que não corresponde ao que o documento realmente produz. O D-15AL tem dez linhas de cerca, em número par, mas o emparelhamento alternado não forma cinco blocos curtos: forma um bloco de 31–41, um de 44–92, um de 95–127, um de 130–132 e um de 133–216. Os blocos 44–92 e 133–216 engolem, respectivamente, 47 e 82 linhas de corpo — incluindo §1.2, §1.3, o cabeçalho §2, §2.1 a §2.3 (onde está a linha 111), §3.3 (linha 152) e toda a tabela §4.

O D-15AN afirma, na linha 201, que "os blocos das linhas 92–95 e 216–227 estão bem formados e não exigem alteração". As linhas 92, 95, 133 e 216 não delimitam os blocos que a frase sugere. A conclusão de que a contagem par basta — "nenhum bloco fica aberto" — é verdadeira, mas insuficiente: nada fica aberto e, ainda assim, metade do documento fica dentro de blocos de código.

Isso não invalida a identificação dos três apóstrofos parasitas, que está correta. Invalida a conclusão estrutural e torna incompleta a instrução de reparo: nenhuma linha da tabela manda inserir o delimitador de abertura que falta antes da linha 43 do D-15AL, e é exatamente essa ausência que desalinha todas as cercas seguintes.

| Achado do D-15AM | Estado verificado no D-15AN |
| --- | --- |
| F-AM-01 | CORRIGIDO |
| F-AM-02 | CORRIGIDO_QUANTO_AOS_TRÊS_BLOCOS / REPARO_INCOMPLETO (F-AO-01) / TRANSCRIÇÃO_INEXATA (F-AO-02) |
| F-AM-03 | CORRIGIDO |
| F-AM-04 | CORRIGIDO |

---

## 1. Baseline

Estado registrado antes de qualquer leitura ou escrita desta auditoria:

| Item | Valor medido | Exigido | Situação |
| --- | --- | --- | --- |
| Top-level | C:/Users/lucas/HPSI | C:/Users/lucas/HPSI | conforme |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 | feat/hpsi-v0.2-p0-4-smollm2-t0 | conforme |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 | conforme |
| Staged | 0 | — | conforme |
| Rastreados modificados | 0 | — | conforme |
| Não rastreados | 114 | 114 | conforme |
| Stash | 0 | — | conforme |
| docs/.hpsi | 0 modificações | intocado | conforme |

O D-15AN declarava 113 itens não rastreados antes de sua própria criação. Com o D-15AN presente, o total é 114, coerente com a declaração do próprio documento.

O baseline não divergiu. A auditoria prosseguiu sem interrupção e sem qualquer escrita no repositório até a criação deste relatório.

---

## 2. Hashes e tamanhos recomputados

Medição binária direta, independente das tabelas do D-15AN. As comparações de SHA-256 são case-insensitive: o D-15AN registra minúsculas e a medição retorna maiúsculas.

| Documento | Bytes | SHA-256 recomputado | Declarado no D-15AN | Confere |
| --- | ---: | --- | --- | :---: |
| D-15AF | 21 884 | 34E6B4067ACC85BE6E016BEE9FB428C71E4EEE35A7933E252F9B4F089EC2FB27 | idem | sim |
| D-15AG | 33 040 | 3FCE41432D4C6B6FC42B31C519033A6671D9219EE1CFF29512A10EA5EFA7179C | não tabelado | n/a |
| D-15AH | 37 567 | 5B1E259553E36FDB94DBAE74848AB78DCB7E8BA96D759B4E0A1BA705A9E4FD24 | idem | sim |
| D-15AI | 35 255 | 216267E156175BD93A9A424604C09C4709C7696475B8ECC21FFEC26EF93DD83D | não tabelado | n/a |
| D-15AJ | 24 396 | 837B8D5CC6EC137D7250FCCB127E207097536D8CB670DA359FE135FA6886400C | idem | sim |
| D-15AK | 31 468 | F867F76C1981955C4B5B37BE304AE19C5DE015B18B4E2917F586F72387D923C2 | idem | sim |
| D-15AL | 12 445 | 75846A3AAC6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE | idem | sim |
| D-15AM | 20 348 | 18895DF63476C5CA8B3410C17563C09B0876836FF1A2834A0F2104FD5B1771EE | idem | sim |
| D-15AN | 18 490 | 403DAC57FC25B6ED1EEBFFC2BEAF0AB130ED738164DD94A781E5ADC0EC9E1B0B | medido após a edição | sim |

O D-15AN declara 18 490 bytes e 403DAC57...E1B0B; a medição confirma ambos exatamente. D-15AN tem 321 linhas; D-15AL tem 227 linhas.

O D-15AN §6 não tabela o D-15AG nem o D-15AI, embora o §7 os declare inalterados. Os dois foram recomputados por esta auditoria e conferem com a tabela do D-15AL §6 (linhas 180 e 182), de modo que a declaração do §7 é verdadeira; a omissão é de cobertura de tabela, não de conteúdo.

### 2.1 Artefato de fixture conferido

A existência do array `divergences` citado pelo D-15AH (linha 320) e reapresentado pelo D-15AN foi verificada diretamente:

| Item | Valor |
| --- | --- |
| Arquivo | tests/fixtures/identity_uniqueness_cases.json |
| Bytes | 207 302 |
| SHA-256 | 7867E93E1BCABB939407044EF8189D3DC944071248F122F6ACE6AD651D09CD88 |
| Chaves de topo | format, version, note, case_ids, cases, divergences, message_dialect_note, divergence_count |
| Tamanho de divergences | 6 |

O array contém exatamente seis entradas, coincidindo com `divergence_count` e com "as seis divergências". A referência do D-15AH à fixture não é nominal: aponta para um artefato real com a cardinalidade declarada.

---

## 3. Fontes inspecionadas

Todas lidas integralmente ou nas faixas citadas, diretamente dos arquivos:

- D-15AF — linhas 136–152 (§4, matriz consolidada G1) e 326–332 (§9.1, item 4).
- D-15AH — linha 47 (§0, tabela de F-05), 308–324 (§3, classificação de execução) e 640–649 (§6, classificação consolidada).
- D-15AJ — linhas 245–274 e 279–296 (§3.3, completude de F-05).
- D-15AK — contexto de severidade, sem novo achado.
- D-15AL — linhas 29–60, 86–96, 100–124, 125–133, 155–160, 176–190 e enumeração completa de cercas.
- D-15AM — linhas 19–30 (tabela de achados), 199–266 (§5.1 a §5.4) e 282–298 (veredito).
- D-15AN — integralmente, 321 linhas.

Nenhum arquivo foi editado durante a leitura.

---

## 4. Matriz F-AM-01 a F-AM-04

| ID | Severidade no D-15AM | Local no D-15AN | Correção apresentada | Verificação contra a fonte | Estado |
| --- | --- | --- | --- | --- | --- |
| F-AM-01 | Baixa | §4.1, linhas 87–115 | Fórmula substituta sem o termo questionado, com "não corrigidas" preservado | D-15AH 47, 310–313, 320, 322; D-15AF 328–329 | CORRIGIDO |
| F-AM-02 | Baixa | §4.2, linhas 117–203 | Três blocos reapresentados com delimitadores limpos | D-15AJ 259–271, 281–284, 294 | CORRIGIDO (blocos) / RESSALVA F-AO-01 e F-AO-02 |
| F-AM-03 | Baixa | §4.3, linhas 205–225 | Referência à célula G1-08 da matriz §4 | D-15AF 138, 140, 149 | CORRIGIDO |
| F-AM-04 | Baixa | §4.4, linhas 227–249 | Três evidências separadas e atribuídas | D-15AH 320; fixture divergences | CORRIGIDO |

---

## 5. Evidência por achado

### 5.1 F-AM-01 — atendido

A fórmula substituta (D-15AN, linha 97) é:

> 4. As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente contra o array divergences da fixture, **não corrigidas** (nenhuma foi alterada) e não reexecutadas. Paridade integral não é afirmada.

Verificações executadas:

1. O termo que F-05 manda substituir não aparece na fórmula. Confirmado por inspeção literal da linha 97.
2. O qualificador "não corrigidas" está presente e em negrito. O D-15AF, linhas 328–329, sustenta a origem do qualificador: "As seis divergências são reproduzidas, não corrigidas. Paridade integral não é afirmada."
3. A distinção exigida está explícita em três verbos distintos: "transcritas" e "conferidas" para a verificação documental, "não corrigidas" para a ausência de correção técnica, "não reexecutadas" para a ausência de execução. O D-15AH, linhas 310–313, é a fonte dessa tríplice distinção.
4. A redação não amplia o que foi feito: não afirma correção técnica nem execução. D-15AH, linha 320, classifica as divergências em Verificada documentalmente; a linha 322 registra que não foram reexecutadas.
5. A frase "Paridade integral não é afirmada" foi preservada do original.
6. A referência do D-15AN à linha 158 do D-15AL como redação já alinhada procede: a linha 158 registra que as divergências "foram confirmadas documentalmente ... e não foram reexecutadas", sem o termo questionado.

A tensão que o D-15AM descrevia — preservar "não corrigidas" sem repor o termo vetado por F-05 — está resolvida: os dois requisitos aparecem juntos e sem colisão.

### 5.2 F-AM-02 — blocos atendidos, verificação estrutural incorreta

Os três blocos foram conferidos linha a linha contra o D-15AJ:

| Trecho no D-15AN | Fonte no D-15AJ | Comparação literal |
| --- | --- | --- |
| linhas 135–136 | 259–260 | idêntica |
| linha 148 | 271 | idêntica |
| linhas 164–167 | 281–284 | idêntica |
| linha 179 | 294 | idêntica |
| **linhas 142–143** | **265–266** | **divergente (F-AO-02)** |

A reapresentação usa cercas de til em vez de crases porque o próprio bloco está aninhado nesta errata; o D-15AN declara isso na linha 151. A escolha é legítima e resolve a ambiguidade de aninhamento.

Sobre os apóstrofos parasitas: o D-15AN identifica corretamente as linhas 31, 127 e 132 do D-15AL como as três com aspa imediatamente após o delimitador. A enumeração das dez cercas do D-15AL (31, 41, 44, 92, 95, 127, 130, 132, 133, 216) também está correta e é par.

O que não se sustenta é o emparelhamento descrito na seção §4.2.4. Ver F-AO-01.

### 5.3 F-AM-03 — atendido

A correção proposta (D-15AN, linha 215) é:

> - **linha 149** — ocorrência de reproduzidas na célula G1-08 da matriz consolidada G1 (§4 do D-15AF).

Corresponde exatamente à correção sugerida pelo D-15AM (§5.3, linha 249). Verificações contra o D-15AF:

- linha 138: "## 4. Matriz consolidada G1" — o §4 existe e é a seção da matriz. A âncora do D-15AN está correta.
- linha 140: "| ID | Critério | Resultado registrado | Classificação |" — G1-08 é o valor da primeira coluna, "ID". É identificador de linha.
- linha 149: "| G1-08 | Seis divergências Rust/Python | registradas e reproduzidas na §5 | `PASS_EVIDENCE` (documentação) |" — a ocorrência do termo está na terceira célula, "Resultado registrado". O D-15AN descreve-a como "terceira célula", o que é exato.

A redação nova não apresenta G1-08 como relatório independente: qualifica-o como célula de uma linha da matriz, e a justificativa do D-15AN (linha 223) declara explicitamente que G1-08 "não é um artefato autônomo". A conclusão de que G1-08 recebeu PASS_EVIDENCE documental é preservada e coincide com a linha 149.

### 5.4 F-AM-04 — atendido

O D-15AH, linha 320, tem uma célula com exatamente três partes separadas por ponto e vírgula:

1. "hashes e tamanhos das oito fontes";
2. "literais das seis divergências contra D-15AD §7.1 e contra `divergences` da fixture";
3. "contagens de linhas e offsets".

O D-15AN (§4.4, linhas 237–240) decompõe a afirmação em exatamente três itens, com a mesma ordem e a mesma atribuição:

| Parte na fonte | Atribuição no D-15AN | Objeto correto | Sobrepõe-se às divergências |
| --- | --- | --- | :---: |
| hashes e tamanhos das oito fontes | integridade das fontes documentais | documentos | não |
| literais das seis divergências | verificação das divergências | divergências | sim, e é a única |
| contagens de linhas e offsets | verificação estrutural dos documentos | documentos | não |

A separação é sem sobreposição indevida. Nenhuma propriedade de integridade — hashes, tamanhos, contagens, offsets — é atribuída às seis divergências. A fixture `divergences` foi conferida como artefato real com seis entradas (§2.1), de modo que a segunda parte não é afirmação sem suporte.

O D-15AN mantém o rótulo Verificada documentalmente e não move as divergências para Transcrita nem para Não reproduzida, o que respeita o D-15AH, linhas 320–322.

---

## 6. Novos achados

### F-AO-01 — Emparelhamento de cercas do D-15AL descrito incorretamente; reparo de F-AM-02 incompleto (média)

**Local:** D-15AN §4.2.4, linhas 184–203, e §4.2.1, linhas 121–153.

**Evidência.** O D-15AL tem dez linhas de cerca, nas linhas 31, 41, 44, 92, 95, 127, 130, 132, 133 e 216. Em Markdown, uma cerca abre e a seguinte fecha. O emparelhamento real é:

| Bloco | Linhas | Linhas de corpo | O que fica dentro |
| --- | --- | ---: | --- |
| 1 | 31–41 | 9 | defeito de F-AJ-01, citação do item 4, sumário do D-15AH, linha de correção |
| 2 | 44–92 | 47 | §1.3 (linha 70), fecho de §1, §1.2 inteira e cabeçalho §2 |
| 3 | 95–127 | 31 | §2.1 a §2.3, incluindo a linha 111 |
| 4 | 130–132 | 1 | tabela de classificação de F-05 |
| 5 | 133–216 | 82 | §3.3 (linha 152), §4 completo, §5 e §6 |

O D-15AN descreve, para as linhas 92, 95, 133 e 216, posições que não correspondem a esse emparelhamento:

- linha 193: "92 — bloco do original do §9.1, correto". A linha 92 **fecha** o bloco aberto na 44; o bloco 92–95 não existe.
- linha 194: "95 — correto". A linha 95 **abre** o bloco que a 127 fecha.
- linha 198: "133 — correto". A linha 133 **abre** um bloco de 82 linhas de corpo.
- linha 199: "216 — bloco dos estados obrigatórios, correto". A linha 216 **fecha** o bloco aberto na 133; não abre 216–227.

A frase de conclusão (linha 201) afirma: "Os blocos das linhas 92–95 e 216–227 estão bem formados e não exigem alteração." Nenhum dos dois intervalos delimita um bloco. A conclusão anterior — "a contagem é par, portanto nenhum bloco fica aberto" — é formalmente verdadeira e materialmente enganosa: nada fica aberto, e ainda assim 129 linhas de corpo do D-15AL são renderizadas como código.

**Contradição interna.** O §4.2.1 apresenta a estrutura corrigida com um delimitador de abertura **antes** da linha "**Locais no D-15AF:**" (D-15AN, linhas 147–149). Isso é correto: sem esse delimitador, a linha 44 continua exercendo a função de abertura. Já a tabela do §4.2.4 (linha 192) registra a linha 44 como "mantém a abertura do bloco de locais", sem nunca mandar inserir a abertura que falta antes da linha 43. As duas seções prescrevem reparos diferentes para o mesmo ponto, e a tabela prescreve o que não funciona.

**Impacto.** Médio. O D-15AN diagnostica corretamente os três apóstrofos parasitas, mas a seção que deveria provar a integridade estrutural do documento inteiro chega a uma conclusão falsa sobre quatro das dez cercas, e a tabela de reparo, se seguida ao pé da letra, não desfaz o desalinhamento. O próprio F-AM-02 exigia verificação de abertura e fechamento em todo o documento; essa verificação foi declarada cumprida e não foi.

**Correção recomendada.** Reescrever o §4.2.4 com o emparelhamento real (31–41, 44–92, 95–127, 130–132, 133–216); registrar explicitamente a inserção de um delimitador de abertura imediatamente antes da linha "**Locais no D-15AF:**" do D-15AL; e substituir a frase da linha 201 por uma descrição do estado real, indicando que as linhas 45–91 e 134–215 do D-15AL estão hoje dentro de blocos de código.

### F-AO-02 — Bloco de citação do D-15AN não é literal e contradiz a própria declaração de literalidade (baixa)

**Local:** D-15AN linhas 142–143, confrontadas com a linha 153.

**Evidência.** O D-15AN apresenta o bloco das linhas 134–149 como "texto-fonte preservado literalmente" e, na linha 153, afirma que o texto "corresponde palavra por palavra a essas linhas, inclusive as crases de `reproduz` na linha 259 e a aspa simples em `reproduzidas` na linha 265".

A comparação binária das duas linhas do bloco com o D-15AJ mostra divergência:

| Linha no D-15AN | Texto no D-15AN | Texto no D-15AJ (265–266) |
| --- | --- | --- |
| 142 | O sumário do D-15AH (§0, linha 47) afirma que F-05 substitui reproduzidas por | O sumário do D-15AH (§0, linha 47) afirma que F-05 "substitui 'reproduzidas' por |
| 143 | classificação precisa, mas a cobertura não é completa. | classificação precisa", mas a cobertura não é completa. |

Foram removidas duas aspas duplas de delimitação da fala e o par de aspas simples que isolava o termo. A linha 153 declara expressamente que essa aspa simples foi preservada — e ela não está no texto.

**Impacto.** Baixo, mas da mesma classe do defeito que F-AM-02 combate: a fidelidade de pontuação das citações que servem de evidência primária. O sentido não muda; a afirmação de literalidade fica falsa, e o D-15AN passa a conter a mesma espécie de imprecisão que se propôs a eliminar no D-15AL.

**Correção recomendada.** Restaurar as aspas nas linhas 142–143, na forma do D-15AJ 265–266, ou retirar da linha 153 a menção à aspa simples.

### F-AO-03 — Crases de código removidas de citações rotuladas como literais (baixa)

**Local:** D-15AN linhas 211 e 233.

**Evidência.** As duas linhas são rotuladas "(literal, D-15AL linha 70)" e "(literal, D-15AL linha 152)", e ambas omitem o marcador de código literal presente na fonte:

| D-15AN | Texto transcrito | Texto no D-15AL |
| --- | --- | --- |
| 211 | ocorrência de reproduzidas em contexto | ocorrência de `reproduzidas` em contexto (linha 70) |
| 233 | Verificada documentalmente — ... e a fixture divergences; | `Verificada documentalmente` — ... e a fixture `divergences`; (linha 152) |

O mesmo ocorre nos textos corrigidos propostos: a linha 97 escreve "array divergences da fixture" sem crases, e a linha 215 escreve "reproduzidas" sem crases, embora tanto o D-15AH (linhas 311 e 320) quanto o D-15AL usem `divergences` e `reproduzidas` como tokens de código.

**Impacto.** Baixo. A palavra transcrita é a mesma; o que se perde é o marcador tipográfico que o original usa para distinguir token de código de palavra comum — distinção que a linhagem trata como relevante, já que o D-15AF §1 registra a diferença entre `reproduz` e `reproduzir o hash` justamente pela forma.

**Correção recomendada.** Restaurar as crases nas linhas 211 e 233, e mantê-las nos textos corrigidos das linhas 97 e 215.

### F-AO-04 — Atribuição do apóstrofo de fechamento à linha errada do D-15AL (baixa)

**Local:** D-15AN linha 125.

**Evidência.** O D-15AN escreve: "linha 31 abre com três crases seguidas de aspa simples, e a aspa final de sem tratamento: fecha a linha". No D-15AL, a linha 31 termina em "206 (§5)," e a expressão "sem tratamento:'" está na linha 32, onde também está o apóstrofo de fechamento. A aspa de fechamento pertence à linha 32, não à 31.

**Impacto.** Baixo. É erro de atribuição de linha em documento cuja proposta é precisamente registrar locais com precisão, e é o mesmo tipo de defeito que F-AM-03 apontou.

**Correção recomendada.** "linha 31 abre com três crases seguidas de aspa simples; a aspa de fechamento está ao final da linha 32, em 'sem tratamento:'".

---

## 7. Itens verificados sem achado

- O D-15AN não reedita o D-15AL: a linha 14 e a linha 264 declaram que as redações substitutas existem apenas na errata, e o D-15AL permanece com 12 445 bytes e o mesmo SHA-256.
- O D-15AN não reabre F-AJ-01 a F-AJ-03 e não reverte nenhuma conclusão do D-15AL sobre eles.
- Nenhuma afirmação de execução, build, CLI ou fuzz foi acrescentada. As correções continuam descrevendo leitura, transcrição e conferência.
- Nenhuma correção técnica das seis divergências é afirmada, e nenhuma é reexecutada.
- O D-15AN não altera gates, decisões nem estados. O bloco das linhas 307–319 contém exatamente as onze linhas obrigatórias, na ordem exigida.
- O bloco obrigatório do D-15AN está bem delimitado: as cercas de crase das linhas 307 e 319 formam o único par de crases do documento.
- Estrutura do próprio D-15AN: oito cercas de til, emparelhadas em quatro blocos (134–137, 147–149, 163–168, 178–180); nenhuma linha começa com apóstrofo; nenhuma cerca carrega apóstrofo parasita.
- As quatro referências de seção que o D-15AN faz ao D-15AM (§5.1 a §5.4) conferem com a localização real dos achados no D-15AM (linhas 199, 215, 235 e 251).
- As severidades declaradas na matriz §3 do D-15AN ("Baixa" para os quatro) conferem com a tabela do D-15AM (linhas 19–22).
- O veredito do D-15AM é PASS_WITH_RESTRICTIONS, tal como o D-15AN registra na linha 57.
- As referências do D-15AN aos locais do D-15AL conferem: linha 111 em §2.3, linha 70 em §1.3, linha 152 em §3.3, e as linhas 31, 127 e 132 nos blocos de citação de §1.
- A observação do D-15AN de que a linha 158 do D-15AL já traz a redação sem o termo vetado procede.

---

## 8. Limitações desta auditoria

1. Auditoria documental. Não reexecutei testes, builds, CLIs nem revalidei a matriz G0/G1.
2. A verificação de fidelidade literal foi feita por comparação de linha a linha com decodificação UTF-8, e não pela mesma ferramenta que gerou o D-15AN; nas linhas comparadas o resultado é inequívoco.
3. O emparelhamento de cercas foi calculado pela regra de alternância do Markdown. Renderizadores com extensões não padrão poderiam tratar cercas de forma diversa, mas nenhuma das partes em causa declarou usar extensão; a regra aplicada é a do CommonMark.
4. Não avaliei a qualidade técnica dos resultados de G0/G1 registrados no D-15AD ou no D-15AB; o escopo é a coerência documental do D-15AN.
5. Não verifiquei se as seis divergências da fixture correspondem, uma a uma, às descritas no D-15AD §7.1; confirmei a existência, a cardinalidade e a estrutura do array, que é o que o D-15AN afirma.
6. O SHA-256 do próprio D-15AO não está neste arquivo, pela mesma razão de auto-referência que a linhagem registra desde o D-15AH; é medido após a última edição e informado no encerramento.

---

## 9. Veredito

**PASS_WITH_RESTRICTIONS.**

Os quatro achados do D-15AM foram endereçados e três deles estão integralmente corretos: F-AM-01 elimina o termo vetado sem perder o qualificador que F-AJ-02 exige; F-AM-03 nomeia a célula G1-08 como célula de matriz, e não como relatório; F-AM-04 separa as três evidências do D-15AH sem sobreposição e sem transferir propriedades de integridade às divergências.

F-AM-02 está correto quanto ao diagnóstico e quanto à reapresentação dos três blocos: os apóstrofos parasitas foram localizados nas linhas certas, o conteúdo foi conferido linha a linha contra o D-15AJ e a nova apresentação é legível e inequívoca. O que falta é a verificação estrutural que o próprio achado exigia. A seção §4.2.4 descreve um emparelhamento que o documento não produz, conclui que dois intervalos estão bem formados quando nenhum deles delimita um bloco, e não prescreve o delimitador de abertura que falta antes da linha 43 do D-15AL — sem o qual todas as cercas seguintes permanecem desalinhadas.

A restrição, portanto, não recai sobre a redação corrigida que o D-15AN propõe, e sim sobre a prova que ele oferece de tê-la verificado. Antes de qualquer aplicação do D-15AN ao D-15AL, o §4.2.4 precisa ser reescrito, e os três defeitos menores de literalidade (F-AO-02, F-AO-03 e F-AO-04) precisam ser sanados, porque atacam exatamente a fidelidade de transcrição que é o objeto do achado que o D-15AN pretendia fechar.

Nenhum achado desta auditoria altera veredito de gate, decisão do proprietário, R-2 ou B3.6.

---

## 10. Estado final

```text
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

Esta auditoria é documental. Não autoriza implementação, não encerra R-2, R-2a, R-2b ou R-2c e não libera B3.6.

**Medição deste relatório.** O D-15AO tem 24 456 bytes e SHA-256 B7DCB55F153170E0E060B97A3AA4B26F551203E0A9FA9F5A9FFAA511E62E90C6. Este parágrafo foi acrescentado depois da medição e alterou o arquivo; a medição final deste relatório é informada no encerramento da etapa.