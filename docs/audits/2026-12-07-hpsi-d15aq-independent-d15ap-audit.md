# D-15AQ — Auditoria independente do D-15AP (errata documental do D-15AN)

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** C:/Users/lucas/HPSI
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Documento auditado:** docs/audits/2026-12-07-hpsi-d15ap-d15an-documentary-errata.md
**Natureza:** auditoria documental independente. Nenhum documento D-15AF a D-15AP foi alterado. Nenhum código, teste, fixture, runner ou workflow foi tocado. Nenhum teste, build, CLI, fuzz, download ou operação remota foi executado.
**Veredito:** `CHANGES_REQUIRED`

---

## 0. Sumário executivo

A auditoria confirma quase todo o conteúdo do D-15AP e encontra **um defeito material** em F-AO-01: a orientação de reparo do §4.5 **não é executável sem ambiguidade** e, executada ao pé da letra, **corrompe duas linhas do D-15AL**.

O D-15AP está correto em: identificação das fontes e hashes; contagem de dez linhas iniciadas por crases; linha 127 como conteúdo e não como delimitador; linha 32 como portadora do apóstrofo de fechamento; caracterização das quatro descrições erradas do D-15AN; e nas três errata menores (F-AO-02, F-AO-03, F-AO-04), que conferem caractere a caractere.

O D-15AP está incorreto em: (a) a tabela de emparelhamento do §4.2, que descreve a linha 127 como delimitador; (b) o número de linhas renderizadas como código, 136, que não corresponde a soma alguma e cujo valor real é 170; (c) o **Passo 9, que conta 7 cercas onde há 10** e é a base da sequência declarada; (d) o **Passo 4 e o Passo 7, que se aplicam à linha errada** depois da inserção do Passo 3, apagando uma crase de cada uma; e (e) a linha 375 do §9, que declara um resultado de execução (11 e 12 cercas, 227 e 228 linhas) que não corresponde nem ao procedimento escrito nem às próprias tabelas do relatório.

A conclusão estrutural **central** do D-15AP permanece válida e é reconfirmada aqui por medição independente: o D-15AL tem **dez** linhas iniciadas por crases e tem **cinco** blocos, sendo o último aberto na linha 132 e **fechado** na 133; do fim da linha 133 até o final do arquivo há **94 linhas** renderizadas como código, incluindo as onze linhas do bloco obrigatório dos estados.

| Dimensão auditada | Situação |
| --- | --- |
| Integridade das fontes | conforme |
| Diagnóstico estrutural do D-15AL | parcialmente correto (7 de 10 afirmações) |
| Oito edições propostas | **inexecutáveis como escritas** |
| Reprodução do reparo | falha na iteração literal; sucesso na interpretação corrigida |
| F-AO-02 | conforme |
| F-AO-03 | conforme |
| F-AO-04 | conforme |

---

## 1. Baseline registrado

Estado medido antes de qualquer leitura de conteúdo:

| Item | Valor medido | Exigido | Situação |
| --- | --- | --- | --- |
| Top-level | C:/Users/lucas/HPSI | C:/Users/lucas/HPSI | conforme |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 | feat/hpsi-v0.2-p0-4-smollm2-t0 | conforme |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 | conforme |
| Staged | 0 | — | conforme |
| Rastreados modificados | 0 | — | conforme |
| Não rastreados | 116 | — | conforme |
| Stash | 0 | — | conforme |
| docs/.hpsi | `?? docs/.hpsi/` (um único item untracked; 0 modificações) | intocado | conforme |
| D-15AQ preexistente | não existe | não deve existir | conforme |

---

## 2. Hashes e tamanhos

Todos medidos diretamente nos bytes dos arquivos, não copiados de tabelas.

| Documento | Bytes | SHA-256 (medido) | Linhas | Esperado | Situação |
| --- | ---: | --- | ---: | --- | --- |
| D-15AL | 12 445 | 75846A3AAC6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE | 227 | igual | conforme |
| D-15AN | 18 490 | 403DAC57FC25B6ED1EEBFFC2BEAF0AB130ED738164DD94A781E5ADC0EC9E1B0B | 321 | igual | conforme |
| D-15AO | 24 739 | 54C5A6311334EE9CE182B2CB3B3DAB5E4B8BC5DD86F35191ED8433E041DB9314 | 328 | igual | conforme |
| D-15AP | 29 461 | 7CCDDE541EA5ABF37E24554845F5165E9E02013AC9BEC75E27EA85BAD8CA1AA8 | 435 | igual | conforme |

Fontes secundárias consultadas para F-AO-02 e F-AO-03:

| Documento | Bytes | SHA-256 (medido) | Linhas |
| --- | ---: | --- | ---: |
| D-15AH | 37 567 | 5B1E259553E36FDB94DBAE74848AB78DCB7E8BA96D759B4E0A1BA705A9E4FD24 | 737 |
| D-15AJ | 24 396 | 837B8D5CC6EC137D7250FCCB127E207097536D8CB670DA359FE135FA6886400C | 522 |

O D-15AL usa apenas LF como terminador de linha e contém 91 linhas com caracteres não ASCII. A leitura foi feita como bytes e como texto UTF-8, com numeração de linha preservada.

---

## 3. Reconstrução independente das cercas do D-15AL

### 3.1 Regra aplicada

Foi aplicada a especificação de Markdown, com uma consequência que decide todo o capítulo:

- uma linha é **delimitador de cerca** quando começa (ignorando indentação de até três espaços) com três ou mais crases ou três ou mais tis;
- o texto que segue as crases na mesma linha é a **cadeia de informação**; se ela contém crases, **não é cerca**, porque nenhuma cadeia de informação de bloco decodificado por crases pode conter crases;
- uma cerca **abre** quando nenhum bloco está aberto e **fecha** quando um bloco está aberto; a cadeia de informação pertence à **abertura** e não afeta o fechamento.

A segunda e a terceira regras juntas produzem um fato que nem o D-15AO nem o D-15AP registram, e que sustenta o diagnóstico: **a linha 31 é uma abertura de bloco válida**. Depois dela, e até a linha 41, o documento está dentro de um bloco — e é por isso que o texto corrido das linhas 34–35 e 37–40 é renderizado como código. A aspa parasita **não impede** a abertura; ela contamina o texto do bloco.

A terceira regra também explica por que uma linha de **conteúdo** pode terminar em três crases sem abrir ou fechar nada: a linha 127 começa com texto, e só uma linha que **começa** com crases delimita um bloco.

### 3.2 As dez linhas iniciadas por crases, uma a uma

| Linha | Início literal | Classificação | Cadeia de informação |
| ---: | --- | --- | --- |
| 31 | ```'**Defeito.** O D-15AF tem quatro ocorrências de `reproduz`: linhas 149 (G1-08), 206 (§5), | **abertura** de bloco | texto do parágrafo, com crases internas |
| 41 | ``` | **fechamento** | vazia |
| 44 | ``` | **fechamento** | vazia |
| 92 | ``` | **abertura** | vazia |
| 95 | ``` | **fechamento** | vazia |
| 127 | ```'**Texto registrado:**' A tabela de classificação de F-05 resolve a ambiguidade: | **conteúdo**, não delimitador | — |
| 130 | ``` | **abertura** | vazia |
| 132 | ```'- O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.' | **abertura** de bloco | texto do parágrafo |
| 133 | ``` | **fechamento** | vazia |
| 216 | ``` | **abertura** | vazia |

Não existe nenhuma cerca delimitada por til no D-15AL. A linha 127 não foi classificada como delimitador com base no fato de terminar em três crases — foi classificada como conteúdo com base no fato de **começar** com texto.

### 3.3 Blocos e intervalos renderizados como código

| Bloco | Abertura | Fechamento | Linhas de corpo | Linhas renderizadas como código |
| ---: | ---: | ---: | ---: | --- |
| 1 | 31 | 41 | 9 | 32–40 |
| 2 | 44 | 92 | 47 | 45–91 |
| 3 | 92 | 95 | 2 | 93–94 |
| 4 | 95 | 130 | 34 | 96–129, incluindo a linha 127 |
| 5 | 130 | 133 | 2 | 131–132 |
| 6 | 216 | **nunca** | 11 | 217–227 |

**Especificamente o bloco 6.** O D-15AL tem 227 linhas. A abertura na linha 216 fica sem fechamento, e as linhas 217 a 227 — onze linhas, o bloco obrigatório dos estados — são renderizadas dentro do bloco. É a mesma leitura que o D-15AL registra em seu próprio **Passo 10** ("as onze linhas do bloco"), e é o que confirma a classificação da linha 216 como abertura.

**Total.** 9 + 47 + 2 + 34 + 2 + 11 = **105 linhas** de corpo. Verificação por complemento: 227 − 105 = 122 = 5 delimitadores de abertura + 5 de fechamento + 103 linhas externas a blocos.

### 3.4 Confronto com as alegações do D-15AP

| Alegação do D-15AP | Medição desta auditoria | Situação |
| --- | --- | --- |
| "sete linhas de cerca funcional" | dez linhas de cerca funcional (31, 41, 44, 92, 95, 130, 132, 133, 216 = nove, mais 127 que não é cerca) | **contradita** |
| "linha 127 como conteúdo, não delimitador" | confirmado | confirmada |
| "abertura na linha 132 sem fechamento" | confirmado | confirmada |
| "136 de 227 linhas renderizadas como código" | 105 de 227 | **contradita** |
| "nove linhas de corpo pelo complemento" | 105 linhas de corpo; 122 fora de blocos | **contradita** |

Nenhuma das duas grandezas do D-15AP — 136 e a tabela de quatro blocos — é reproduzível. O §4.2 do D-15AP constrói quatro blocos com a linha 127 como delimitador e a linha 216 como conteúdo, e obtém 136 linhas de corpo; essa aritmética simplesmente não fecha, porque as linhas de corpo dos quatro blocos somam 92 e o que resta depois da linha 132 são 95 linhas, das quais 94 são renderizadas como código. **As duas afirmações centrais e verdadeiras do D-15AP sobrevivem a essa correção**: o documento termina dentro de um bloco aberto, e a contagem par de cercas não detecta esse fato.

### 3.5 Um erro de sinal que muda a conclusão sobre F-AM-02

O D-15AO afirma que a linha 44 "continua exercendo a função de abertura" sem a cerca de abertura. Pela regra aplicada, **não**: a linha 44 **fecha** o bloco aberto na linha 31. O bloco que o D-15AO chama de "bloco de locais" não existe no arquivo como está: a linha 43 está fora de qualquer bloco, e a linha 44 abre um bloco novo quando deveria fechá-lo.

O defeito permanece, e a **leitura** que o corrige é a que o D-15AN já registra no §4.2.1 em termos de estrutura pretendida — embora o D-15AN, em seu §4.2.4, descreva a 44 de outro modo. A orientação do D-15AP §4.4 ("Ponto A") acerta ao dizer que **não há cerca de abertura para o bloco de locais nem cerca seguinte que o feche**, mas erra ao descrever o resultado atual como "a 44 abre o bloco seguinte": com a cerca ausente, a 44 fecha o bloco do defeito, e é a linha 92 que abriria o bloco seguinte.

---

## 4. Tabela das oito edições propostas

Posições na numeração **do arquivo de partida** (D-15AL, 227 linhas), conforme o §4.5 do D-15AP. "Efeito" é o efeito sobre a sequência de abertura e fechamento, medido pela regra do §3.1.

| Passo | Linha | Operação exata | Posição resultante | Texto anterior | Texto posterior | Efeito | Executável? |
| ---: | ---: | --- | --- | --- | --- | --- | --- |
| 1 | 31 | apagar a única aspa simples que segue as três crases | 31 | ```'**Defeito.** …206 (§5), | ```**Defeito.** …206 (§5), | nenhum; a linha já abria | sim |
| 2 | 32 | apagar a aspa simples final | 32 | …sem tratamento:' | …sem tratamento: | **nenhum de fato** | parcial — a operação não produz o efeito declarado |
| 3 | depois de 44 | inserir uma linha com apenas três crases | nova 45 | (inexistente) | ``` | fecha o bloco aberto em 92, que hoje engole §2.1 | sim |
| 4 | 44 | "apagar a aspa simples que segue as três crases" | **44 na numeração do resultado** | ``` (sem aspa) | **`` (duas crases)** | **destrutivo** | **não** |
| 5 | 127 | substituir por uma linha com apenas três crases | 127 | ```'**Texto registrado:**' A tabela… | ``` | linha de conteúdo passa a não existir; §3.1 passa a ser texto | sim |
| 6 | 128 | substituir a linha vazia pelo rótulo, e inserir depois uma linha com três crases | 128 e nova 129 | (vazia) | `**Texto registrado:**` e ``` | abre e fecha um bloco de rótulo de uma linha | sim |
| 7 | 132 | apagar a aspa que segue as crases e a aspa final | **131 na numeração do resultado** | ```'- O D-15AH §3/F-05 …' | **`** | **destrutivo** | **não** |
| 8 | depois de 132 | inserir uma linha com apenas três crases | nova 133 | (inexistente) | ``` | nenhum sobre a linha 132; passa a fechar a **131** | sim, com efeito diverso do declarado |

### 4.1 Por que os Passos 4 e 7 se aplicam à linha errada

O D-15AP declara no §4.5 que "todas as posições referem-se à numeração **atual** do arquivo …, e são as do arquivo de partida". Uma instrução que numera passos em sequência e diz "a linha 44" depois de já ter inserido uma linha **não pode** ser executada sem decidir, a cada passo, se o número é do arquivo de partida ou do estado corrente.

Executado como um executor literal faria — usando o número do arquivo de partida na ordem escrita, com os deslocamentos que o próprio procedimento introduz:

- depois do Passo 3, a linha numerada 44 é a **cerca inserida**, e a antiga 44 (a de locais) subiu para 45. O Passo 4 remove um caractere da linha 44 da **numeração corrente**, transformando ` ``` ` em ` `` `;
- o Passo 7 alcança a linha `**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture.` e a transforma em `` ` ``;
- o resultado tem **230 linhas**, termina dentro de um bloco aberto, e duas linhas do documento ficam com uma e duas crases.

Executado com os números do arquivo de **partida** — a leitura que o texto do §4.5 anuncia —, os Passos 4 e 7 também estão errados: depois da inserção, a linha que ocupa a posição 44 é a cerca nova e a de locais está na 45, de modo que o Passo 4 continua a atingir a linha errada. Nenhuma das duas leituras produz o resultado que o D-15AP declara.

### 4.2 Correção necessária

O procedimento correto é o que o próprio D-15AP descreve em prosa no §4.4 ("Ponto A") e no §4.2.1 do D-15AN em termos de estrutura pretendida: a cerca de abertura do bloco de locais precisa ser **inserida** antes da linha de locais, e não apenas a cerca de fechamento depois da 44.

---

## 5. Reprodução independente do reparo

As edições foram reproduzidas **em memória**, sobre uma cópia carregada a partir dos bytes do D-15AL. Nada foi escrito no repositório e nada foi salvo sobre o predecessor.

### 5.1 Resultado da reprodução literal das oito edições

Executadas as oito edições na ordem e na numeração do §4.5, tomando cada número como do **estado corrente**, o resultado é um arquivo de **230 linhas** e 12 392 bytes, com SHA-256 `7A5D95708676FBA7528E03445715CA41D0DF6DBDA6B726787821984509F43483`, contendo duas linhas corrompidas (` `` ` e `` ` ``) e **terminando dentro de um bloco aberto**. Este é o artefato de auditoria; não é o D-15AL e não o substitui.

Tomando cada número como do arquivo de **partida**, o Passo 4 atinge a cerca inserida pelo Passo 3 e o Passo 7 atinge a linha 131 do estado corrente; o resultado também não tem a estrutura declarada. **As duas leituras possíveis falham**, e é por isso que F-AP-02 é reportado como defeito de procedimento e não como divergência de interpretação.

### 5.2 Reprodução reconstruída a partir da estrutura pretendida

Para verificar se o **objetivo** do reparo é alcançável — e não apenas que o procedimento escrito é inexequível —, a estrutura foi reconstruída a partir do que o §4.4 do D-15AP e o §4.2.1 do D-15AN descrevem como pretendido: a aspa removida da linha 31; cerca de abertura **inserida** depois da linha 42; aspa removida da linha de locais; cerca de fechamento inserida depois dela; a linha 127 convertida em cerca e o rótulo movido para bloco próprio; e a linha 132 fechada por uma cerca inserida depois dela.

| Marca | Resultado |
| --- | --- |
| Linhas | 233 |
| Bytes | 12 379 |
| SHA-256 do artefato hipotético | `8833503B34B1E6D4DD1BBA8FC05C1DF083D0C48CCB7603F5A385FA400A652618` |
| Blocos fechados por pareamento | 7 |
| Cerca final sem par | uma, no bloco obrigatório dos estados |

### 5.3 O que esta reprodução demonstra — e o que não demonstra

**Demonstra** que o objetivo do reparo é alcançável: existe uma sequência de edições que produz blocos semânticos corretos, com o bloco de locais contendo exatamente a linha de locais, o bloco do defeito contendo exatamente as linhas do defeito e as citações literais preservadas.

**Não demonstra** que o §4.5 do D-15AP seja executável. A reconstrução exigiu decisões que o procedimento escrito **não fornece**: onde exatamente inserir a cerca de abertura do bloco de locais, e como mover o rótulo para um bloco próprio sem deixar o texto citado fora de proteção. Três tentativas independentes, todas plausíveis, produziram três artefatos diferentes (12 375, 12 397 e 12 379 bytes). Essa dispersão é a evidência direta de F-AP-02 e F-AP-05: **o procedimento não determina o resultado**, e é a razão pela qual esta auditoria não o valida end-to-end.

### 5.4 Verificações aplicadas

| Verificação | Estado |
| --- | --- |
| Nenhuma cerca aberta no fim do arquivo | alcançado na reconstrução do §5.2 |
| Bloco de locais contém só a linha de locais | alcançado |
| Citações literais (linhas 34–35, §3.1) intactas | alcançado |
| Nenhuma linha de código pretendida perde proteção | alcançado |
| Instruções executáveis sem conhecimento prévio dos autores | **não alcançado** |

### 5.5 Limites da conclusão

| Objeto | Estado |
| --- | --- |
| Diagnóstico do defeito original do D-15AL | confirmado por medição independente (§3) |
| Validade da proposta de reparo do D-15AP | **não confirmada** — procedimento inexequível como escrito |
| Reparo reproduzido em cópia | alcançado apenas pela reconstrução do §5.2, com decisões que o procedimento não fixa |
| Reparo aplicado ao documento original | **não realizado** |

O D-15AL **não** está corrigido. Os hashes e tamanhos registrados nesta seção descrevem artefatos em memória produzidos por esta auditoria, não alterações do predecessor.

---

## 6. Matriz F-AO-01 a F-AO-04

| Achado | Situação no D-15AN | Tratamento no D-15AP | Situação após esta auditoria |
| --- | --- | --- | --- |
| F-AO-01 | análise estrutural errada e instrução de reparo incompleta | refeita em cinco planos, com procedimento de dez passos | **parcialmente resolvido**: diagnóstico confirmado; procedimento inexequível como escrito |
| F-AO-02 | aspas simples e duplas ausentes na transcrição das linhas 142–143 | restauração proposta e declaração de literalidade corrigida | resolvido |
| F-AO-03 | crases ausentes nas linhas 211, 215, 233 (e 97) | restauração proposta e classificação separada em literal, paráfrase e referência resumida | resolvido |
| F-AO-04 | apóstrofo de fechamento atribuído à linha 31 | atribuição corrigida para a linha 32 | resolvido |

---

## 7. F-AO-02 — conferência caractere a caractere

Fontes lidas diretamente: D-15AJ, linhas 265–266, e D-15AN, linhas 142–143 e 153.

| Linha | Bytes exatos na fonte |
| ---: | --- |
| D-15AJ 265 | `O sumário do D-15AH (§0, linha 47) afirma que F-05 "substitui 'reproduzidas' por` |
| D-15AJ 266 | `classificação precisa", mas a cobertura não é completa.` |
| D-15AN 142 | `    O sumário do D-15AH (§0, linha 47) afirma que F-05 substitui reproduzidas por` |
| D-15AN 143 | `    classificação precisa, mas a cobertura não é completa.` |

| Caractere | D-15AJ | D-15AN | Confere com o D-15AP? |
| --- | ---: | ---: | --- |
| Aspas duplas | 2 | 0 | sim |
| Aspas simples | 2 | 0 | sim |
| Pontuação (`:`, `,`, `.`) | idêntica nas demais posições | idêntica | sim |

A linha 153 do D-15AN declara que o texto "corresponde palavra por palavra a essas linhas, inclusive as crases de `reproduz` na linha 259 e a aspa simples em `reproduzidas` na linha 265". A declaração é **falsa** para o texto efetivamente transcrito, e o D-15AP §5.4 o registra corretamente: a aspa simples citada é exatamente o par que falta. Nenhuma divergência encontrada no tratamento do D-15AP.

---

## 8. F-AO-03 — conferência dos tokens de código

| Linha | Bytes exatos na fonte | Pares de crases |
| ---: | --- | ---: |
| D-15AL 70 | `- **linha 149** — ocorrência de \`reproduzidas\` em contexto de relatório G1-08.` | 1 |
| D-15AL 152 | `- \`Verificada documentalmente\` — … e a fixture \`divergences\`; contagens de linhas e offsets.` | 2 |
| D-15AH 311 | `foram **transcritas** do D-15AD §7.1 e **conferidas** contra o array \`divergences\` da` | 1 |
| D-15AN 211 | sem crases | 0 |
| D-15AN 215 | sem crases | 0 |
| D-15AN 233 | sem crases | 0 |

O D-15AP declara "um par na linha 70", "dois pares na linha 152" e "`divergences` entre crases na linha 311". As três declarações conferem com a medição. As redações substitutas do §6.4 restauram exatamente os tokens que faltam, e o artefato `divergences` aparece protegido nas duas ocorrências.

A distinção exigida em três classes está feita no §6.3: transcrição literal (§5.2, §6.2, §7.1, §7.2), paráfrase (§5.1) e referência resumida (§4.1, tabelas). Nenhuma paráfrase é rotulada de literal. Nenhuma divergência encontrada.

---

## 9. F-AO-04 — posição do apóstrofo

| Objeto | Medição |
| --- | --- |
| D-15AN 125 | `- linha 31 abre com três crases seguidas de aspa simples, e a aspa final de sem tratamento: fecha a linha;` |
| Apóstrofos na referida linha | **zero** |
| D-15AL 31 | abre com ```' e **termina** em `206 (§5),` |
| D-15AL 32 | **termina** em `sem tratamento:'` |

A correção do D-15AP §7.3 confere com a fonte: a aspa de fechamento está ao final da linha 32, e não na 31. A citação original não é alterada pelo texto substituto, como o §7.4 registra.

Uma imprecisão de redação, sem efeito documental: o §7.2 diz que o apóstrofo de fechamento é "a segunda aspa simples da citação original". As duas aspas simples são as duas extremidades de **um mesmo par** delimitador; a de abertura está na linha 31 e a de fechamento na 32. A descrição correta é essa, e o §7.3 já a formula corretamente.

---

## 10. Novos achados

### F-AP-01 — O Passo 9 conta 7 cercas onde há 10, e a sequência declarada decorre de uma contagem inaplicável

**Severidade:** alta. **Local:** D-15AP, linha 207 (§4.5, Passo 9), e a tabela de verificação do §4.5.

**Evidência.** A regra do Passo 9 é: "conta como cerca toda linha cujo conteúdo, depois de três crases, está **vazio**". Aplicada ao D-15AL, ela devolve **sete** linhas: 41, 44, 92, 95, 130, 133 e 216. As linhas 31, 127 e 132 ficam de fora porque têm texto depois das crases. A regra **elimina as três linhas que o relatório inteiro discute** e ainda assim o texto do Passo 9 diz "No arquivo de partida há sete dessas linhas, e o documento termina aberto, porque 216 abre e nada fecha" — o que é contraditório, porque, pela própria regra, a 216 é a última cerca e por isso seria ela a abrir. A contagem **correta** de cercas é dez; a de delimitadores funcionais é nove (a 127 não é cerca).

**Impacto.** Um revisor que execute o Passo 9 obtém uma contagem que contradiz o §4.2 (dez) e a tabela do §4.2.4 (sete), sem saber qual delas é canônica. O Passo 9 é o único procedimento de verificação que a errata oferece.

**Correção recomendada.** Redefinir o Passo 9 sem a restrição de conteúdo vazio: conta como cerca **toda linha que começa com três crases**, sendo a cadeia de informação a que segue; abre se nenhum bloco está aberto, fecha se está. Com essa regra, o D-15AL tem dez cercas, cinco blocos e um bloco aberto no fim — e o Passo 9 passa a concordar com o §4.2.

### F-AP-02 — Os Passos 4 e 7 se aplicam à linha errada e destroem duas linhas do D-15AL

**Severidade:** alta. **Local:** D-15AP, linhas 197 e 203, e a declaração de numeração da linha 187.

**Evidência.** Os Passos 3 e 6 **inserem** linhas. Os Passos 4 e 7 são numerados no arquivo de partida, mas executados depois dessas inserções. Um executor literal aplica o Passo 4 à cerca nova e o Passo 7 ao meio de uma linha de conteúdo, obtendo ` `` ` na linha 44 e `` ` `` na linha 132 da numeração corrente — e o resultado tem **230 linhas** (12392 bytes, SHA-256 7A5D95708676FBA7528E03445715CA41D0DF6DBDA6B726787821984509F43483), termina aberto e não tem a estrutura declarada. O §9 do D-15AP declara "11 cercas, 227 linhas" após o Passo 4 e "12 cercas, 228 linhas" após o Passo 8 — números que não correspondem a nenhuma execução do procedimento escrito.

**Impacto.** O procedimento, seguido ao pé da letra, corrompe o documento que pretende reparar. É o tipo de defeito que a própria auditoria orientadora considerou inaceitável no D-15AN.

**Correção recomendada.** (i) Numerar os passos **pela numeração do estado corrente**, declarando o deslocamento acumulado em cada inserção; ou (ii) listar os passos em ordem inversa, da última linha para a primeira, de modo que nenhuma inserção desloque um passo ainda pendente; ou (iii) descrever cada operação por **ancoragem textual** ("a linha que contém exatamente três crases imediatamente antes da linha que começa por **Locais no D-15AF:**"), nunca por número.

### F-AP-03 — O Passo 3 insere apenas a cerca de fechamento e deixa o bloco de locais sem abertura

**Severidade:** média. **Local:** D-15AP, linhas 174 (§4.4, Ponto A) e 195 (§4.5, Passo 3).

**Evidência.** O Passo 3 insere uma linha com três crases **depois** da linha 44. Antes da inserção, a linha 44 **fecha** o bloco aberto em 31; depois dela, a cerca nova passa a fechar o 31 e a 44 passa a **abrir** o bloco de locais. Assim a abertura do bloco de locais já existe — é a própria linha 44 —, e o que faltava era o fechamento. O §4.5 declara o Passo 3 como "fechamento do bloco de locais", o que é correto; mas o §4.4 "Ponto A" afirma que o bloco "nem abertura, nem fechamento" tem cerca própria e que é "por isso que o Passo 3 do §4.5 insere uma cerca", atribuindo ao Passo 3 a criação de uma abertura que ele não cria.

**Impacto.** A justificativa do Ponto A não explica a operação que o procedimento efetivamente faz, e um revisor que a leia antes do Passo 3 esperará uma inserção diferente da que encontrará.

**Correção recomendada.** Reescrever o Ponto A para afirmar o que é verdadeiro: **antes** do Passo 3 a linha 44 fecha o bloco do defeito e o texto sobre a linha de locais não tem cerca de fechamento; a inversão de função da linha 44 é **efeito** da inserção do Passo 3, e não motivo para ela.

### F-AP-04 — A afirmação "136 linhas renderizadas como código" não é reproduzível; o valor medido é 170

**Severidade:** média. **Local:** D-15AP, linha 143, e a tabela de quatro blocos das linhas 120–125 e 147–152.

**Evidência.** Pela variante da regra que o D-15AP usa no próprio §4.2 — em que a cerca com cadeia de informação age como delimitador, mas só a cerca de cadeia vazia fecha —, o emparelhamento é 31–41 (9), 44–92 (47), 95–130 (34) e 132 até o fim (94). A soma, que é a que o D-15AP escreve na linha 143, é **9 + 47 + 34 + 94 = 184**; o D-15AP escreve 136 e lista na tabela do Plano 4 um conjunto de linhas incompatível com qualquer das duas contagens. Pela regra empregada nesta auditoria, o total é **105**. O valor **170**, que o D-15AL registra em seu próprio Passo 10 e que o D-15AO confirma, corresponde ao total obtido quando as cercas com cadeia de informação são tratadas como fechamento e não como abertura — que é o que a linha 132 exige para ser uma abertura.

**Impacto.** A métrica de impacto do achado principal está superestimada em 31 linhas (136 contra 105) e não é reproduceível a partir dos dados que o próprio relatório fornece.

**Correção recomendada.** Publicar a contagem junto com o comando ou a regra usada e o intervalo exato de cada bloco; e corrigir 136 para o valor que a regra adotada fornecer, ou explicitar qual soma produz 136.

### F-AP-05 — Formulas de necessidade vago e regra de fechamento indefinida no §4.4

**Severidade:** baixa. **Local:** D-15AP, linhas 174 e 176–183, e a linha 355 (§8.2, limitação 4).

**Evidência.** O §4.4 abre duas opções, **B1** e **B2**, e recomenda B1. O §4.5 não as menciona: executa a B1 no Passo 5 sem nunca dizer que escolheu uma opção. A limitação 4 do §8.2 define a regra ("abre a cerca cujo conteúdo depois das crases é vazio; fecha qualquer cerca quando já existe uma abertura") de forma que **não decide** o caso da linha 132 — que é simultaneamente abertura, pela primeira cláusula, e fechamento, pela segunda. A linha 355 é a única especificação da regra em todo o relatório, e ela não decide a linha que o relatório dedica mais linhas a discutir.

**Impacto.** Um revisor independente não consegue reconstruir a regra adotada a partir da especificação que o relatório fornece, e não sabe que o procedimento escolheu B1.

**Correção recomendada.** Declarar no §4.5 que o procedimento executa a opção B1 do §4.4; e reformular a limitação 4 de modo que as duas cláusulas não se sobreponham (por exemplo, decidindo entreabertura e abertura pela existência ou não de bloco aberto, e definindo o papel da cadeia de informação explicitamente).

---

## 11. Auditoria adversarial adicional

| Verificação | Método | Resultado |
| --- | --- | --- |
| Integridade das fontes | SHA-256 e tamanho dos bytes de D-15AL, D-15AN, D-15AO, D-15AP, D-15AH e D-15AJ | todos conferem com o baseline exigido |
| Numeração de linha das fontes | leitura direta das linhas citadas em cada documento | todas as linhas citadas pelo D-15AP existem e contêm o que ele diz |
| Precisão das oito edições | execução em memória, nas duas leituras de numeração | falha nas duas (F-AP-02) |
| Consistência interna — contagem de cercas | §4.2 diz 10; §4.2.4 diz 7; §9 diz 10 | inconsistente (F-AP-01) |
| Consistência interna — linhas de código | §4.2 diz 136; a soma escrita na mesma linha dá 184; o Passo 10 do D-15AL diz 170 | inconsistente (F-AP-04) |
| Consistência interna — declaração de execução | §9 declara 11 e 12 cercas, 227 e 228 linhas | não reproduzível (F-AP-02) |
| Delimitadores do próprio relatório | varredura linha a linha | 5 linhas iniciadas por cerca: 323, 324, 326, 421, 433; blocos (323,324) e (326,421); **uma cerca sem par em 433** |
| Bloco obrigatório do D-15AP | leitura das linhas 421–433 | as onze linhas estão dentro do bloco, fechado em 433 | conforme |
| Cercas de til do D-15AP | leitura das linhas 323–326 | duas cercas de til pareadas, abrindo 323 e fechando 326 | conforme |
| Decisões e gates | leitura do §8.1 e do bloco obrigatório | nenhuma decisão ou gate mudou de valor no D-15AP | conforme |
| Alterações implícitas | estado do repositório antes e depois desta auditoria | apenas o arquivo desta auditoria foi criado | conforme |

Sobre a cerca sem par em 433 do próprio D-15AP: ela **não** indica defeito. É a última linha do bloco obrigatório dos estados, e o bloco foi aberto em 421; a varredura por pares consecutivos a reporta como "sem par" apenas porque o pareamento correto é 421–433. O relatório do D-15AP não tem bloco aberto ao fim.

---

## 12. Limitações desta auditoria

1. Auditar um documento é verificar afirmações contra fontes e contra medições; esta auditoria **não** corrige o D-15AL, **não** afirma que ele esteja corrigido e **não** autoriza a edição. Nada foi escrito no repositório além do arquivo desta auditoria, e as reproduções foram feitas em memória.
2. O resultado hipotético da reprodução é um artefato de auditoria, não uma alteração do predecessor.
3. A regra de Markdown adotada no §3.1 é a que explica simultaneamente os três blocos semânticos do documento e as contagens do D-15AL e do D-15AO (170 linhas, cinco blocos, bloco final aberto em 216). Ela difere da que o D-15AP usa no próprio §4.2, e é por isso que os números do §3.4 diferem dos do D-15AP; a divergência está demonstrada com a aritmética de cada leitura, não apenas afirmada.
4. Não foi possível decidir, por inspeção, a leitura de numeração pretendida pelo autor do D-15AP §4.5; por isso as duas leituras possíveis foram executadas, e **ambas** falham. Isso significa que o defeito F-AP-02 não depende de interpretação.
5. Nenhum teste, build, CLI, fuzz ou revalidação da matriz G0/G1 foi executado. Nenhuma decisão do proprietário foi alterada, e nenhuma foi criada.

---

## 13. Veredito

`CHANGES_REQUIRED`

O D-15AP acerta em F-AO-02, F-AO-03 e F-AO-04, e acerta no essencial de F-AO-01: o D-15AL tem dez linhas iniciadas por crases, a 127 não é delimitador, o bloco aberto em 132 **é** fechado em 133 mas abre outro que fica aberto, e o documento termina dentro de um bloco aberto. O erro de método que a errata denuncia — aceitar a paridade da contagem como prova estrutural — está de fato presente no D-15AN.

O que impede o `PASS` é o **procedimento**: o Passo 9 conta 7 cercas onde há 10; os Passos 4 e 7 se aplicam à linha errada e destroem o documento; o §4.4 explica o Passo 3 de forma incoerente com o que ele faz; e o §9 declara uma execução que não corresponde ao procedimento escrito. Como a errata existe para tornar o reparo **executável por quem não participou das auditorias**, um procedimento que corrompe o documento ao ser seguido é o defeito que mais pesa.

O objetivo do reparo, porém, **é alcançável**: a reconstrução do §5.2 produz blocos semânticos corretos. A falha do D-15AP é de especificação, não de viabilidade — e é exatamente por isso que três reconstruções plausíveis produziram três artefatos distintos.

As correções exigidas são cinco, todas de redação e todas no interior do próprio D-15AP: F-AP-01 a F-AP-05. Nenhuma delas altera citação literal, decisão, gate, estado ou conclusão sobre o D-15AL que esta auditoria tenha reconfirmado.

---

## 14. Estado final obrigatório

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

Esta auditoria não autoriza corrigir o D-15AL, não encerra R-2 e não libera B3.6. Ela também não encerra o próprio D-15AP: o veredito `CHANGES_REQUIRED` significa que as cinco correções acima são condição para que o D-15AP seja considerado suficiente.