# D-15AP — Errata documental para D-15AN seguindo D-15AO

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** C:/Users/lucas/HPSI
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Documento corrigido:** docs/audits/2026-12-07-hpsi-d15an-d15al-documentary-errata.md
**Documento orientador:** docs/audits/2026-12-07-hpsi-d15ao-independent-d15an-audit.md
**Natureza:** errata documental. Nenhum código, teste, fixture, runner ou workflow foi alterado. Nenhum teste, build, CLI, fuzz, download ou operação remota foi executado.
**Alcance:** exclusivamente F-AO-01, F-AO-02, F-AO-03 e F-AO-04.

---

## 0. Sumário executivo

Esta errata corrige os quatro achados que o D-15AO registrou contra o D-15AN. O D-15AN **não é reeditado**: permanece byte a byte inalterado, e as redações substitutas existem apenas aqui.

O achado principal é F-AO-01. O D-15AN concluiu que a estrutura de cercas do D-15AL estava verificada porque a contagem é par — dez linhas iniciadas por crases, nenhum bloco aberto. A conclusão está **errada**, e o erro é o método: a paridade da contagem não decide nada sobre balanceamento. Medido pela regra real, o D-15AL tem **sete** linhas de cerca, não dez; das dez linhas que começam com crases, três têm aspa colada e a 127 é linha de conteúdo; e o bloco aberto na linha 132 **nunca é fechado** — o arquivo termina dentro dele. **Mais da metade do documento é renderizada como código: 136 das 227 linhas, 81 delas texto corrido.** A tabela de reparo do D-15AN descreve quatro dessas linhas com a função trocada e conclui que elas estão corretas.

Esta errata refaz a análise em cinco planos independentes — quantidade, balanceamento sintático, associação abertura/fechamento, conteúdo efetivamente renderizado e integridade da transcrição — separa os dois fechamentos que a fonte não especifica e apresenta uma orientação de reparo autônoma, com posições exatas e verificação passo a passo.

O que se confirma no D-15AN é apenas o **número** de linhas iniciadas por crases — dez —, e o §4.2 mantém isso. O que não se confirma é tudo o que o D-15AN derivou desse número: a associação das cercas, a conclusão de que nenhum bloco fica aberto e a caracterização de quatro linhas. O §4.2 refaz os cinco planos um a um e o §4.5 dá o procedimento de reparo, com posições exatas e verificação final.

| Achado | Local no D-15AN | Correção registrada | Estado |
| --- | --- | --- | --- |
| F-AO-01 | §4.2.4, linhas 190–201 | Análise refeita em cinco planos; orientação de reparo executável | CORRIGIDO_DOCUMENTALMENTE |
| F-AO-02 | linhas 142–143 vs 153 | Transcrição restaurada na forma literal do D-15AJ | CORRIGIDO_DOCUMENTALMENTE |
| F-AO-03 | linhas 211, 233 (e 97, 215) | Crases restauradas; literal, paráfrase e referência resumida distinguidas | CORRIGIDO_DOCUMENTALMENTE |
| F-AO-04 | linha 125 | Apóstrofo de fechamento atribuído à linha 32 | CORRIGIDO_DOCUMENTALMENTE |

Nenhuma correção altera o D-15AL, que permanece com 12 445 bytes e SHA-256 75846A3A…DA4DBE. Nenhuma correção altera gates, decisões ou estados.

---

## 1. Baseline

Estado registrado antes de qualquer leitura ou escrita:

| Item | Valor medido | Exigido | Situação |
| --- | --- | --- | --- |
| Top-level | C:/Users/lucas/HPSI | C:/Users/lucas/HPSI | conforme |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 | feat/hpsi-v0.2-p0-4-smollm2-t0 | conforme |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 | conforme |
| Staged | 0 | — | conforme |
| Rastreados modificados | 0 | — | conforme |
| Não rastreados | 115 | — | conforme |
| Stash | 0 | — | conforme |
| docs/.hpsi | 0 modificações | intocado | conforme |
| D-15AP preexistente | não existe | não deve existir | conforme |

O baseline não divergiu. A errata prosseguiu sem interrupção.

---

## 2. Identificação e integridade das fontes

Medição binária direta, independente das tabelas dos documentos citados. As comparações de SHA-256 são case-insensitive.

| Documento | Bytes | SHA-256 | Papel nesta errata |
| --- | ---: | --- | --- |
| D-15AL | 12 445 | 75846A3AAC6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE | documento com as cercas analisadas em F-AO-01 |
| D-15AM | 20 348 | 18895DF63476C5CA8B3410C17563C09B0876836FF1A2834A0F2104FD5B1771EE | origem de F-AM-01 a F-AM-04 |
| D-15AN | 18 490 | 403DAC57FC25B6ED1EEBFFC2BEAF0AB130ED738164DD94A781E5ADC0EC9E1B0B | documento corrigido |
| D-15AO | 24 739 | 54C5A6311334EE9CE182B2CB3B3DAB5E4B8BC5DD86F35191ED8433E041DB9314 | auditoria orientadora |

Referência complementar usada para F-AO-02: D-15AJ, 24 396 bytes, SHA-256 837B8D5CC6EC137D7250FCCB127E207097536D8CB670DA359FE135FA6886400C.

Os quatro valores conferem exatamente com o baseline exigido. Nenhuma fonte estava divergente.

---

## 3. Matriz dos quatro achados

| ID | Severidade no D-15AO | Tipo | Efeito da correção | Estado |
| --- | --- | --- | --- | --- |
| F-AO-01 | Média | Prova estrutural inválida e instrução de reparo inexecutável | Análise refeita em cinco planos; procedimento válido segundo a especificação | CORRIGIDO_DOCUMENTALMENTE |
| F-AO-02 | Baixa | Literalidade falsa | Restaura aspas simples e duplas na transcrição | CORRIGIDO_DOCUMENTALMENTE |
| F-AO-03 | Baixa | Literalidade falsa | Restaura as crases de código e separa os três registros | CORRIGIDO_DOCUMENTALMENTE |
| F-AO-04 | Baixa | Atribuição de linha incorreta | Atribui o apóstrofo de fechamento à linha 32 | CORRIGIDO_DOCUMENTALMENTE |

---

## 4. F-AO-01 — Estrutura das cercas Markdown do D-15AL

### 4.1 Texto original no D-15AN

§4.2.4, linhas 186–201 do D-15AN, transcrito aqui como **referência resumida** — a tabela é reproduzida, não uma transcrição literal do arquivo:

| Linha | Forma (D-15AN) | Situação declarada pelo D-15AN |
| ---: | --- | --- |
| 190 | 31, três crases + aspa | parasita removido; abre o bloco do defeito |
| 191 | 41, três crases | passa a fechar na posição correta, após a linha 32 |
| 192 | 44, três crases | **mantém a abertura do bloco de locais** |
| 193 | 92, três crases | bloco do original do §9.1, correto |
| 194 | 95, três crases | correto |
| 195 | 127, três crases + aspa | parasita removido; rótulo retirado de dentro da citação |
| 196 | 130, três crases | correto |
| 197 | 132, três crases + aspa | parasita removido |
| 198 | 133, três crases | correto |
| 199 | 216, três crases | bloco dos estados obrigatórios, correto |

E a conclusão, na linha 201 do D-15AN: "A contagem é par — dez linhas —, portanto nenhum bloco fica aberto. (...) Os blocos das linhas 92–95 e 216–227 estão bem formados e não exigem alteração."

### 4.2 Análise refeita em cinco planos independentes

O D-15AO exigiu distinguir cinco planos. O D-15AN cobriu apenas o primeiro e o segundo, e tratou o segundo como se fosse o terceiro.

#### Plano 1 — quantidade de cercas

O D-15AL tem exatamente **dez** linhas que começam com três crases, nas linhas 31, 41, 44, 92, 95, 127, 130, 132, 133 e 216. A quantidade declarada pelo D-15AN está correta.

#### Plano 2 — balanceamento sintático

Nenhuma cerca pode, isoladamente, deixar o documento aberto: uma cerca de três crases serve tanto para abrir quanto para fechar. Por isso a paridade da contagem **não decide nada** sobre o balanceamento — abrir e fechar são determinados pela posição relativa na sequência, não pelo número. O plano 2 não é verificável sem o plano 3, e a afirmação do D-15AN de que a contagem par garante "nenhum bloco aberto" é, conforme a especificação, um critério inválido: a medição de referência mostra o documento terminando **com** um bloco aberto, apesar das dez cercas.

#### Plano 3 — associação correta entre abertura e fechamento

É aqui que a análise do D-15AN falha. Uma cerca **abre** quando não há bloco aberto e **fecha** quando há; não se escolhe parceiro. O emparelhamento real é:

| Bloco | Abertura | Fechamento | Linhas de corpo | Situação |
| --- | ---: | ---: | ---: | --- |
| 1 | 31 | 41 | 9 | fechado |
| 2 | 44 | 92 | 47 | fechado |
| 3 | 95 | 130 | 34 | fechado, mas engole a linha 127 |
| 4 | 132 | **nunca** | até o fim do arquivo | **aberto até o fim do arquivo** |

Confronto com o D-15AN:

| Linha | O que o D-15AN declara | O que a linha efetivamente faz |
| ---: | --- | --- |
| 193 | "92 — bloco do original do §9.1, correto" | **abre** o bloco |
| 194 | "95 — correto" | **abre** o bloco que a linha 130 fecha |
| 195 | "127 — parasita removido; rótulo retirado de dentro da citação" | **não é cerca**: a linha começa com texto e só termina em crases |
| 198 | "133 — correto" | **fecha** o bloco |
| 199 | "216 — bloco dos estados obrigatórios, correto" | **não é cerca**: linha de conteúdo, não de delimitador |

Com essas cinco leituras, o emparelhamento é: 31 abre com 41; 44 abre com 92; 95 abre com 130; 132 abre e **nada fecha**. As linhas 95 e 127 na verdade estão invertidas — a 95 abre e a 127 é conteúdo de bloco. O bloco aberto em 132 é o último do documento e o arquivo termina dentro dele. A contagem do D-15AN está certa; quatro de suas descrições e sua conclusão estrutural estão erradas.

A frase "Os blocos das linhas 92–95 e 216–227 estão bem formados" continua imprecisa: só 92–95 é bloco; 216–227 corre no texto do D-15AN, mas as cercas estão em 216 e 227, e o bloco é 216–227 apenas nessa leitura. A tabela também não registra o que a cerca 44 faz.

#### Plano 4 — conteúdo efetivamente renderizado como código

Somando as linhas de corpo dos blocos que hoje se emparelham: 9 + 47 + 34 + tudo o que vem depois de 132 = **136 linhas**, das quais 81 são texto corrido e não código. Em um arquivo de 227 linhas, **mais da metade do documento é renderizada como código** — §1.2, §1.3, §2, §3.2 a §3.5, §4, §5, o cabeçalho de §6 e, depois da tabela, tudo o que resta do arquivo.

Conteúdo capturado indevidamente, por bloco:

| Bloco | O que é renderizado como código e não deveria |
| --- | --- |
| 1 (31–41) | a citação do item 4 (34–35), o comentário sobre o sumário do D-15AH (37–38) e a linha de correção (40) |
| 2 (44–92) | de §1.3 (66–74) até o fecho de §1 (78–84), o separador, o cabeçalho §2 (88) e §2.1 (90) — a saber, as linhas 45–91 |
| 3 (95–130) | §2.2 (97–99), §2.3 com a linha 111, §2.4, §2.5 e §3.1 inteira (127) — a saber, as linhas 96–129 |
| 4 (132 ao fim) | o item da tabela de F-05 (133) e **tudo o que vem depois**: §3.2 em diante, até o final do arquivo |

Nada disso é visível na contagem de cercas. É por isso que a contagem par não é prova de estrutura correta.

#### Plano 5 — integridade da transcrição literal

Três cercas — as das linhas 31, 127 e 132 — carregam a aspa de fechamento da citação original imediatamente após o delimitador. O D-15AN identifica corretamente a aspa da 31, e as das 127 e 132 também estão corretas: são as mesmas três que F-AO-04 trata. A integridade de **pontuação** exige a remoção dessas aspas, e a integridade de **conteúdo** dos blocos resultantes é uma questão independente do plano 3.

A integridade literal dos blocos que o D-15AN transcreve está tratada em F-AO-02 e F-AO-03 desta errata.

### 4.3 Causa raiz do desalinhamento

O D-15AL pretendia conter blocos de código curtos. O padrão do bloco obrigatório mostra a forma pretendida: **uma cerca isolada, o conteúdo, uma cerca isolada**.

Três defeitos independentes convivem, e o reparo precisa dos três. (a) As aspas parasitas nas linhas 31, 127 e 132 deformam as cercas que iniciam, e a aspa da linha 32 deforma o final da citação. (b) A linha 127 **não é uma cerca**: começa com texto e só termina em crases, e por isso o bloco aberto em 95 só encontra fechamento em 130, engolindo §3.1 inteira. (c) A cerca 132 **nunca é fechada**, e o arquivo termina dentro do bloco que ela abre.

A leitura ingênua — contar linhas que começam com crases e declarar o documento balanceado — não alcança nenhum dos três. É exatamente o erro que o D-15AN cometeu, e é por isso que a contagem par, isolada, não vale como prova.

### 4.4 O que a fonte não especifica

Dois pontos do reparo não são decididos pelo padrão do documento e ficam registrados aqui, em vez de diluídos no procedimento.

**Ponto A — o bloco de locais não tem cerca própria.** Nem abertura, nem fechamento. A estrutura com uma única linha de conteúdo entre duas cercas isoladas precisa ser criada, e é por isso que o Passo 3 do §4.5 insere uma cerca. O D-15AN descreve a linha 44 como "mantém a abertura do bloco de locais": não há abertura alguma nesse ponto, e a 44 abre o bloco seguinte.

**Ponto B — a linha 127 precisa deixar de ser conteúdo.** Enquanto ela começar com texto, nenhuma remoção de aspa a torna uma cerca. Duas correções concorrentes existem, e esta errata as nomeia em vez de escolher em silêncio:

| Opção | Efeito |
| --- | --- |
| **B1 — transformar 127 em cerca.** Tirar o rótulo e o texto da linha, deixando só as três crases; o rótulo passa a ter bloco próprio. | §3.1 volta a ser texto; o bloco do §9.1 fecha em 130. |
| **B2 — manter o rótulo como conteúdo.** Fechar o bloco depois de §3.1 e aceitar que o rótulo fique renderizado dentro do bloco. | §3.1 continua dentro do bloco aberto em 95. |

Esta errata recomenda **B1**, porque o bloco das linhas 281–284 do D-15AJ é a citação literal de §3.1, enquanto o rótulo pertence à errata e não ao documento citado. B2 mantém o defeito.

### 4.5 Orientação de reparo executável

Procedimento autônomo, para quem não participou das auditorias anteriores. Todas as posições referem-se à numeração **atual** do arquivo docs/audits/2026-12-05-hpsi-d15al-d15aj-documentary-errata.md, com 227 linhas, e são as do arquivo de partida.

**Passo 0 — registro.** Medir o arquivo antes de qualquer edição. Se não tiver 12 445 bytes e SHA-256 75846A3AAC6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE, parar.

**Passo 1 — linha 31.** Apagar apenas a aspa simples que segue as três crases.

**Passo 2 — linha 32.** Apagar apenas a aspa simples final. A linha passa a terminar em sem tratamento:.

**Passo 3 — fechamento do bloco de locais.** Inserir **imediatamente depois** da linha 44 uma linha contendo apenas três crases.

**Passo 4 — linha 44.** Apagar a aspa simples que segue as três crases. A linha passa a conter três crases seguidas de **Locais no D-15AF: §5 (título e primeira frase), G1-08, §9.1 (item 4) e §10.1.**, e nada mais.

**Passo 5 — linha 127, transformação obrigatória.** A linha é hoje de conteúdo: começa com um rótulo e termina em crases. **Remover a aspa não resolve**, porque o texto mantém a linha fora da contagem de cercas. Substituí-la por uma linha contendo apenas três crases, sem rótulo, e mover o texto `**Texto registrado:**` para um bloco próprio, conforme o Passo 6.

**Passo 6 — restaurar o rótulo.** A linha 128 é vazia. Substituí-la por `**Texto registrado:**` e inserir **imediatamente depois** dela uma linha contendo apenas três crases. O rótulo fica entre duas cercas próprias.

**Passo 7 — linha 132.** Apagar a aspa simples que segue as três crases e a aspa simples final. A linha passa a conter três crases seguidas de **- O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.**, e nada mais.

**Passo 8 — fechamento do bloco da tabela.** Inserir **imediatamente depois** da linha 132 uma linha contendo apenas três crases. É a cerca que hoje não existe.

**Passo 9 — verificação.** Contar as linhas de cerca com uma regra única: conta como cerca toda linha cujo conteúdo, depois de três crases, está **vazio**; ela **fecha** o bloco corrente se houver um aberto e **abre** em caso contrário. No arquivo de partida há **sete** dessas linhas, e o documento termina **aberto**, porque 216 abre e nada fecha. Depois dos Passos 1 a 8 o arquivo tem 231 linhas e a sequência de aberturas e fechamentos alterna sem exceção, terminando fechada.

**Passo 10 — a armadilha a não repetir.** O arquivo de partida tem **dez** linhas começando com três crases — número par — e termina com um bloco aberto. A paridade não é o critério, e o D-15AN a tomou como tal. A verificação válida é a do Passo 9.

**Limite desta orientação.** Esta errata **não** corrige o D-15AL, **não** afirma que ele foi corrigido e **não** autoriza a edição. O D-15AL continua com 12 445 bytes, SHA-256 75846A3A…DA4DBE e a estrutura descrita em 4.2.

---

## 5. F-AO-02 — Aspas ausentes

### 5.1 Texto original no D-15AN

O bloco das linhas 134–149 do D-15AN transcreve cinco trechos do D-15AJ. Duas linhas não são literais. Texto do D-15AN, linhas 142–143, **paráfrase**, não transcrição:

| Linha | Conteúdo registrado no D-15AN |
| ---: | --- |
| 142 | O sumário do D-15AH (§0, linha 47) afirma que F-05 substitui reproduzidas por |
| 143 | classificação precisa, mas a cobertura não é completa. |

### 5.2 Fonte literal — D-15AJ, linhas 265–266

| Linha | Conteúdo literal no D-15AJ |
| ---: | --- |
| 265 | O sumário do D-15AH (§0, linha 47) afirma que F-05 "substitui 'reproduzidas' por |
| 266 | classificação precisa", mas a cobertura não é completa. |

Caracteres afetados, contados um a um:

| Caractere | D-15AJ | D-15AN | Posição |
| --- | ---: | ---: | --- |
| Aspas duplas | 2 | 0 | uma antes de substitui (linha 265), outra depois de precisa (linha 266) |
| Aspas simples | 2 | 0 | antes e depois de reproduzidas, dentro da fala citada (linha 265) |

### 5.3 Correção proposta

Restaurar o trecho na forma literal do D-15AJ, dentro do bloco do §4.2.1:

    O sumário do D-15AH (§0, linha 47) afirma que F-05 "substitui 'reproduzidas' por
    classificação precisa", mas a cobertura não é completa.

### 5.4 Correção da afirmação de literalidade

A linha 153 do D-15AN declara que o texto "corresponde palavra por palavra a essas linhas, inclusive as crases de `reproduz` na linha 259 e a aspa simples em `reproduzidas` na linha 265". Com a restauração acima, a declaração passa a ser verdadeira e não precisa de outra alteração — a aspa simples citada é exatamente o par restaurado.

Se a opção escolhida fosse manter a paráfrase, a linha 153 deveria perder a menção à aspa simples e o bloco deveria ser rotulado como paráfrase, não como transcrição literal. Esta errata adota a restauração, por ser a que preserva a função de evidência primária do bloco.

### 5.5 Verificação

As demais linhas do bloco foram comparadas com o D-15AJ e conferem: linhas 135–136 contra 259–260, linha 148 contra 271, linhas 164–167 contra 281–284 e linha 179 contra 294. Com a correção acima, todas as linhas de conteúdo do bloco passam a conferir.

---

## 6. F-AO-03 — Crases ausentes

### 6.1 Texto original no D-15AN

| Linha | Rótulo do D-15AN | Conteúdo registrado |
| ---: | --- | --- |
| 209 | Texto anterior (literal, D-15AL linha 70): | — |
| 211 | — | > - **linha 149** — ocorrência de reproduzidas em contexto de relatório G1-08. |
| 231 | Texto anterior (literal, D-15AL linha 152): | — |
| 233 | — | > - Verificada documentalmente — as seis divergências foram confirmadas por comparação de hashes, tamanhos e literais contra D-15AD §7.1 e a fixture divergences; contagens de linhas e offsets. |

### 6.2 Fonte literal no D-15AL

| Linha | Conteúdo literal no D-15AL |
| ---: | --- |
| 70 | - **linha 149** — ocorrência de `reproduzidas` em contexto de relatório G1-08. |
| 152 | - `Verificada documentalmente` — as seis divergências foram confirmadas por comparação de hashes, tamanhos e literais contra D-15AD §7.1 e a fixture `divergences`; contagens de linhas e offsets. |

Na linha 70 falta um par de crases; na linha 152 faltam dois pares. Ambos os rótulos dizem "literal".

### 6.3 Distinção exigida

| Registro | Definição | Onde aparece neste relatório |
| --- | --- | --- |
| Transcrição literal | Reprodução caractere a caractere, incluindo crases, aspas e pontuação. | §5.2, §6.2, §7.1 e o trecho de §7.2 |
| Paráfrase | Reformulação em palavras próprias; não pode ser rotulada de literal. | §5.1 e §0 |
| Referência resumida | Indicação abreviada, como as tabelas de cinco colunas. | §4.1 e as tabelas do §4.5 |

### 6.4 Correções propostas

**Linha 211** — restaurar as crases:

> - **linha 149** — ocorrência de `reproduzidas` em contexto de relatório G1-08.

**Linha 233** — restaurar os dois pares de crases:

> - `Verificada documentalmente` — as seis divergências foram confirmadas por comparação de hashes, tamanhos e literais contra D-15AD §7.1 e a fixture `divergences`; contagens de linhas e offsets.

**Linha 97** — o texto corrigido do §4.1 do D-15AN fala do "array divergences da fixture". Deve ser `divergences`, como no D-15AH, linha 311, que escreve o termo entre crases:

> 4. As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente contra o array `divergences` da fixture, **não corrigidas** (nenhuma foi alterada) e não reexecutadas. Paridade integral não é afirmada.

**Linha 215** — o texto corrigido do §4.3 do D-15AN fala de "ocorrência de reproduzidas". Deve ser `reproduzidas`, como na linha 70 do D-15AL:

> - **linha 149** — ocorrência de `reproduzidas` na célula G1-08 da matriz consolidada G1 (§4 do D-15AF).

### 6.5 Verificação

Cada par restaurado corresponde a um token de código da fonte: `reproduzidas` (D-15AL linha 70), `Verificada documentalmente` e `divergences` (D-15AL linha 152). O termo `divergences` aparece com crases no D-15AH linha 311 e no texto do §4.1 corrigido.

---

## 7. F-AO-04 — Localização do apóstrofo de fechamento

### 7.1 Texto original no D-15AN

Linha 125 do D-15AN, **transcrição literal**:

> - linha 31 abre com três crases seguidas de aspa simples, e a aspa final de sem tratamento: fecha a linha;

### 7.2 Fontes literais — D-15AL, linhas 31 e 32

Trecho do D-15AL a partir da linha 31, transcrito entre cercas de til para não aninhar blocos:

~~~text
```'**Defeito.** O D-15AF tem quatro ocorrências de `reproduz`: linhas 149 (G1-08), 206 (§5),
328 (§9.1, item 4) e 348 (§10.1). O D-15AH cobre três. A quarta permanece sem tratamento:'
~~~

A abertura com aspa parasita está na linha 31. O apóstrofo de fechamento — a segunda aspa simples da citação original — está ao final da **linha 32**, imediatamente após sem tratamento:. A linha 31 termina em 206 (§5), e não contém apóstrofo de fechamento.

### 7.3 Correção proposta

Redação substituta para a linha 125 do D-15AN:

> - linha 31 abre com três crases seguidas de aspa simples; a aspa de fechamento está ao final da linha 32, imediatamente após sem tratamento:;

### 7.4 Verificação

A citação original não é alterada: a errata apenas descreve corretamente onde cada aspa está. As duas remoções correspondentes são as dos Passos 1 e 2 do §4.5.

---

## 8. Impacto e limitações

### 8.1 Impacto

- Nenhum gate, decisão, estado ou classificação muda de valor.
- F-AO-01 não altera a conclusão sobre os três apóstrofos parasitas, que estava correta. Altera a conclusão sobre a estrutura: o documento termina **com um bloco aberto**, e a contagem par não o detecta.
- F-AO-02, F-AO-03 e F-AO-04 são correções de literalidade e de atribuição; nenhuma delas muda o sentido das afirmações.

### 8.2 Limitações

1. Esta errata é complementar. O D-15AN permanece com os quatro defeitos em seu corpo original; as redações substitutas existem apenas aqui.
2. O D-15AL **não** foi corrigido por esta errata, e esta errata **não** afirma que ele esteja corrigido. O §4.5 é orientação documental, não execução.
3. Os números de linha do §4.5 valem para o D-15AL com 12 445 bytes e SHA-256 75846A3A…DA4DBE. Qualquer alteração prévia invalida a numeração; o Passo 0 existe para detectar isso.
4. A análise usa a especificação de Markdown: **abre** a cerca cujo conteúdo depois das crases é vazio; **fecha** qualquer cerca quando já existe uma abertura, e crases dentro de linhas de conteúdo não contam. Basta a posição relativa na sequência — nunca a paridade total.
5. O Passo 5 deste relatório altera o **texto** da linha 127, porque a linha hoje não é uma cerca. Esta errata registra explicitamente esse efeito e a opção alternativa em §4.4, em vez de tratá-lo como mera remoção de caractere.
6. Nenhum teste, build, CLI, fuzz ou revalidação da matriz G0/G1 foi executado.
7. Nenhuma decisão do proprietário foi alterada, e nenhuma foi criada.

---

## 9. Auditoria adversarial interna

| Verificação | Método | Resultado |
| --- | --- | --- |
| Cercas do D-15AL | Varredura linha a linha pelas regras do §8.2 | 10 linhas iniciadas por crases; 3 cercas fecham-se antes do fim; **um bloco aberto ao fim do arquivo** |
| Associação das cercas | Emparelhamento pela regra de abertura/fechamento | 31–41, 44–92, 95–130, 132 sem fechamento |
| Cercas do D-15AN | Varredura | 2 cercas de crase, par único; 8 cercas de til, 4 pares |
| Cercas do D-15AO | Varredura | cerca única do bloco obrigatório, pareada |
| Cercas deste relatório | Varredura | cerca única do bloco obrigatório, pareada; o trecho do §7.2 está dentro de cerca de til |
| Aspas na fonte de F-AO-02 | Contagem caractere a caractere em D-15AJ 265–266 | 2 aspas duplas e 2 simples na fonte; nenhuma no D-15AN |
| Crases nas fontes de F-AO-03 | Inspeção de D-15AL 70 e 152, D-15AH 311 | 1 par na linha 70; 2 pares na linha 152; `divergences` entre crases na linha 311 |
| Apóstrofo de F-AO-04 | Inspeção de D-15AL 31 e 32 | abertura na 31; fechamento na 32 |
| Afirmações de literalidade | Comparação de cada rótulo com a fonte | Todas as transcrições rotuladas de literal foram conferidas; as demais estão rotuladas como paráfrase ou referência resumida |
| Instruções de reparo | Execução dos Passos 1 a 8 sobre o texto bruto do D-15AL | Após os Passos 1 a 4: 11 cercas, 227 linhas, todas fechadas. Após o Passo 8: 12 cercas, 228 linhas, sequência de aberturas e fechamentos alternada |
| Novos erros de referência | Confronto de cada linha citada com os arquivos | Todas conferem |

A paridade da contagem de cercas **não** foi aceita como prova estrutural em nenhum ponto deste relatório.

---

## 10. Integridade final dos documentos-fonte

| Documento | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AF | 21 884 | 34E6B4067ACC85BE6E016BEE9FB428C71E4EEE35A7933E252F9B4F089EC2FB27 | inalterado |
| D-15AG | 33 040 | 3FCE41432D4C6B6FC42B31C519033A6671D9219EE1CFF29512A10EA5EFA7179C | inalterado |
| D-15AH | 37 567 | 5B1E259553E36FDB94DBAE74848AB78DCB7E8BA96D759B4E0A1BA705A9E4FD24 | inalterado |
| D-15AI | 35 255 | 216267E156175BD93A9A424604C09C4709C7696475B8ECC21FFEC26EF93DD83D | inalterado |
| D-15AJ | 24 396 | 837B8D5CC6EC137D7250FCCB127E207097536D8CB670DA359FE135FA6886400C | inalterado |
| D-15AK | 31 468 | F867F76C1981955C4B5B37BE304AE19C5DE015B18B4E2917F586F72387D923C2 | inalterado |
| D-15AL | 12 445 | 75846A3AAC6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE | inalterado |
| D-15AM | 20 348 | 18895DF63476C5CA8B3410C17563C09B0876836FF1A2834A0F2104FD5B1771EE | inalterado |
| D-15AN | 18 490 | 403DAC57FC25B6ED1EEBFFC2BEAF0AB130ED738164DD94A781E5ADC0EC9E1B0B | inalterado |
| D-15AO | 24 739 | 54C5A6311334EE9CE182B2CB3B3DAB5E4B8BC5DD86F35191ED8433E041DB9314 | inalterado |
| D-15AP | 29 461 | não declarado: ver nota | único arquivo novo |

O SHA-256 do próprio D-15AP não é declarado aqui: inserir o valor dentro do arquivo altera o arquivo e invalida o valor. A contagem de bytes da linha acima é a do arquivo completo, medida depois da última edição. As dez fontes, ao contrário, são todas anteriores a este documento e foram medidas diretamente no disco, não copiadas das tabelas que citam.

---

## 11. Declaração de preservação dos predecessores

Declaro que:

- D-15AF, D-15AG, D-15AH, D-15AI, D-15AJ, D-15AK, D-15AL, D-15AM, D-15AN e D-15AO permanecem byte a byte inalterados;
- apenas o arquivo docs/audits/2026-12-07-hpsi-d15ap-d15an-documentary-errata.md foi criado por esta etapa;
- nenhum item untracked anterior foi removido, renomeado ou movido;
- docs/.hpsi permanece intocado, com 0 modificações;
- nenhum código, teste, fixture, runner ou workflow foi alterado;
- nenhuma dependência ou checkpoint foi baixado;
- nenhum build ou teste foi executado;
- nenhum comando destrutivo foi executado;
- nenhum git add, commit, push, merge, rebase, tag, release ou deploy foi executado;
- nenhuma decisão do proprietário foi alterada.

---

## 12. Estado final obrigatório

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

A criação do D-15AP é documental. Não encerra R-2, R-2a, R-2b ou R-2c, não libera B3.6 e não autoriza implementação.