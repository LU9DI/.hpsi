# D-15AN — Errata documental para D-15AL seguindo D-15AM

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** C:/Users/lucas/HPSI
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Documento corrigido:** docs/audits/2026-12-05-hpsi-d15al-d15aj-documentary-errata.md
**Documento orientador:** docs/audits/2026-12-05-hpsi-d15am-independent-d15al-audit.md
**Natureza:** errata documental. Nenhum código, teste, fixture, runner ou workflow foi alterado. Nenhum teste, build, CLI, fuzz, download ou operação remota foi executado.
**Alcance:** exclusivamente F-AM-01, F-AM-02, F-AM-03 e F-AM-04.

## 0. Sumário executivo

Esta errata corrige os quatro achados de baixa severidade que o D-15AM registrou contra o D-15AL. O D-15AL **não é reescrito**: permanece byte a byte inalterado, e cada correção é apresentada aqui como texto anterior e texto corrigido com referência exata à fonte primária.

| Achado | Local no D-15AL | Correção registrada | Verificação contra a fonte |
| --- | --- | --- | --- |
| F-AM-01 | §2.3, linha 111 | Fórmula reescrita sem reproduzidas; não corrigidas preservado | D-15AH linhas 47, 310–313 e 320; D-15AF §9.1 item 4 |
| F-AM-02 | linhas 31, 41, 43, 44, 127 e 132 | Três blocos de citação recompostos; delimitadores balanceados | D-15AJ linhas 259–271, 281–284 e 294 |
| F-AM-03 | linha 70 | relatório G1-08 substituído pela referência à célula G1-08 da matriz §4 | D-15AF linhas 138, 140 e 149 |
| F-AM-04 | linha 152 | Evidências separadas: integridade das fontes, literais das divergências, contagens e offsets | D-15AH linha 320 |

Nenhuma correção altera gates, decisões ou estados. Nenhuma correção acrescenta afirmação de execução, de correção técnica das divergências ou de paridade.

---

## 1. Baseline e integridade

### 1.1 Estado Git antes de qualquer escrita

| Item | Valor |
| --- | --- |
| Top-level | C:/Users/lucas/HPSI (repositório principal, não docs/.hpsi) |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 113 |
| Stash | 0 |
| Status em docs/.hpsi | 0 modificações |

Branch e HEAD conferem com o exigido. Nenhuma interrupção foi necessária.

### 1.2 Integridade das fontes antes das correções

| Documento | Bytes | SHA-256 |
| --- | ---: | --- |
| D-15AL | 12 445 | 75846a3aac6a676c3235c0eed2ad5bef57ffbf8f7d5c85887c091569e2da4dbe |
| D-15AM | 20 348 | 18895df63476c5ca8b3410c17563c09b0876836ff1a2834a0f2104fd5b1771ee |

Ambos coincidem exatamente com o baseline exigido: 12 445 bytes e 75846a3a... para o D-15AL; 20 348 bytes e 18895df6... para o D-15AM. As fontes estavam íntegras e a errata pôde prosseguir.

---

## 2. Identificação do D-15AM

O D-15AM é a auditoria independente do D-15AL. Seu veredito é **PASS_WITH_RESTRICTIONS**: F-AJ-01, F-AJ-02 e F-AJ-03 foram considerados aplicados com ressalva, e quatro defeitos residuais de baixa severidade foram registrados nas seções §5.1 a §5.4 do próprio D-15AM.

Mapeamento direto entre as seções do D-15AM e os achados tratados aqui:

| Seção do D-15AM | Achado | Local no D-15AL |
| --- | --- | --- |
| §5.1 | F-AM-01 | §2.3, linha 111 |
| §5.2 | F-AM-02 | linhas 31, 127 e 132 |
| §5.3 | F-AM-03 | §1.3, linha 70 |
| §5.4 | F-AM-04 | §3.3, linha 152 |

Os achados F-AJ-01 a F-AJ-03 **não** são reabertos por esta errata. O D-15AM os considerou confirmados com ressalva, e as ressalvas são exatamente os quatro achados tratados abaixo.

---

## 3. Matriz dos quatro achados

| ID | Severidade no D-15AM | Tipo | Efeito da correção | Estado após esta errata |
| --- | --- | --- | --- | --- |
| F-AM-01 | Baixa | Consistência interna | Remove o termo que F-05 manda substituir | CORRIGIDO_DOCUMENTALMENTE |
| F-AM-02 | Baixa | Apresentação de evidência primária | Recompõe três blocos de citação | CORRIGIDO_DOCUMENTALMENTE |
| F-AM-03 | Baixa | Precisão de referência | Corrige a natureza do elemento citado | CORRIGIDO_DOCUMENTALMENTE |
| F-AM-04 | Baixa | Granularidade de evidência | Separa o que é das fontes do que é das divergências | CORRIGIDO_DOCUMENTALMENTE |

Corrigido documentalmente significa que a errata apresenta a redação substituta e sua fonte. Não significa que o D-15AL foi editado — ele permanece intacto — nem que alguma execução, teste ou revalidação técnica ocorreu.

---

## 4. Texto original e texto corrigido

### 4.1 F-AM-01 — Fórmula incompatível com F-05

**Local no D-15AL:** §2.3, linha 111.

**Texto anterior (literal, D-15AL linha 111):**

> 4. As seis divergências são **reproduzidas** (documentalmente confirmadas), **não corrigidas** (nenhuma foi alterada), e transcritas do D-15AD §7.1 e conferidas documentalmente, não reexecutadas. Paridade integral não é afirmada.

**Texto corrigido:**

> 4. As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente contra o array divergences da fixture, **não corrigidas** (nenhuma foi alterada) e não reexecutadas. Paridade integral não é afirmada.

**Referência exata à fonte:**

- D-15AH, linha 47: a entrada F-05 da tabela do sumário declara que a correção substitui reproduzidas por classificação precisa — fixa a obrigação de não reapresentar o termo.
- D-15AH, linhas 310–313: as seis divergências foram transcritas do D-15AD §7.1 e conferidas contra o array divergences da fixture; não houve reexecução de Rust ou Python; reproduzidas, sem qualificador, pode ser lido como reprodução experimental.
- D-15AH, linha 320: as divergências estão em Verificada documentalmente.
- D-15AH, linha 322: as divergências não foram reexecutadas.
- D-15AF, linhas 328–329: As seis divergências são reproduzidas, não corrigidas. Paridade integral não é afirmada. — origem do qualificador que precisa ser preservado.
- D-15AL, linha 158, já usava a redação sem reproduzidas; a fórmula da linha 111 era a única inconsistente.

**Justificativa.** O D-15AM §5.1 apontou que a fórmula mantinha em negrito exatamente o termo que F-05 manda substituir, deixando o parêntese documentalmente confirmadas como único desambiguador. A nova redação:

- não apresenta reproduzidas como termo da formulação corrigida;
- preserva o qualificador não corrigidas, agora em negrito por ser o elemento que F-AJ-02 exige conservar;
- distingue a verificação documental (transcritas e conferidas) da ausência de correção técnica (não corrigidas) e da ausência de execução (não reexecutadas);
- mantém Paridade integral não é afirmada, sem criar alegação de correção que as fontes não sustentam.

**Observação de escopo.** O item convertido não edita o D-15AF; apenas descreve a leitura corrigida que o D-15AJ deveria adotar, como já fazia a versão anterior.

### 4.2 F-AM-02 — Blocos de citação malformados

Três blocos do D-15AL receberam a aspa de fechamento da citação original imediatamente após o delimitador de abertura, e o primeiro bloco não era fechado no ponto correto.

#### 4.2.1 Bloco das linhas 31–44

**Texto anterior (D-15AL, linhas 31–44, trecho relevante):**

- linha 31 abre com três crases seguidas de aspa simples, e a aspa final de sem tratamento: fecha a linha;
- a citação do §9.1, item 4, nas linhas 34–35, fica dentro do mesmo bloco;
- a linha 41 fecha o bloco **após** a proposição de correção da linha 40;
- a linha 43 abre com aspa simples antes de **Locais no D-15AF:**.

O resultado é que o fechamento do primeiro bloco aparece depois da linha de correção, e a citação das linhas 34–35 é apresentada como se fosse parte da transcrição literal do D-15AJ, quando o D-15AJ a apresenta como bloco de citação separado (linhas 262–263).

**Texto corrigido** (estrutura, com o texto-fonte preservado literalmente):

    ~~~text
    **Defeito.** O D-15AF tem quatro ocorrências de `reproduz`: linhas 149 (G1-08), 206 (§5),
    328 (§9.1, item 4) e 348 (§10.1). O D-15AH cobre três. A quarta permanece sem tratamento:
    ~~~

    > 4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é
    >    afirmada.

    O sumário do D-15AH (§0, linha 47) afirma que F-05 substitui reproduzidas por
    classificação precisa, mas a cobertura não é completa.

    **Correção.** Incluir o §9.1, item 4, na lista de locais e registrar a leitura corrigida:

    ~~~text
    **Locais no D-15AF:** §5 (título e primeira frase), G1-08, §9.1 (item 4) e §10.1.
    ~~~

Nas linhas de bloco acima, ~~~ representa as três crases do delimitador. O aninhamento existe apenas para apresentação dentro desta errata.

**Referência exata à fonte:** D-15AJ, linhas 259–260 (defeito), 262–263 (citação do item 4), 265–266 (sumário do D-15AH), 268 (correção) e 271 (locais). O texto-fonte acima corresponde palavra por palavra a essas linhas, inclusive as crases de `reproduz` na linha 259 e a aspa simples em `reproduzidas` na linha 265.

#### 4.2.2 Bloco das linhas 127–130

**Texto anterior (D-15AL, linha 127):** três crases seguidas de aspa simples, depois o rótulo **Texto registrado:** entre aspas e, na mesma linha, o início do texto citado.

O prefixo **Texto registrado:** não pertence à citação do D-15AJ; é rótulo interno do D-15AL. Aparece dentro do bloco e com apóstrofo parasita.

**Texto corrigido:**

    ~~~text
    A tabela de classificação de F-05 resolve a ambiguidade:
    as seis divergências são **Transcrita** e **Não reproduzida**; a verificação é
    **documental**, contra o D-15AD §7.1 e o array `divergences` da fixture. O item 4 passa a
    ser lido como "transcritas e conferidas documentalmente, não reexecutadas".
    ~~~

**Referência exata à fonte:** D-15AJ, linhas 281–284, onde o texto aparece exatamente nessa forma, como parágrafo de corpo, sem rótulo. A linha 281 contém, antes da citação, a frase de encerramento do período anterior; a citação do D-15AJ começa em "A tabela de classificação de F-05 resolve a ambiguidade:".

#### 4.2.3 Bloco da linha 132

**Texto anterior (D-15AL, linha 132):** três crases, aspa simples, o item - O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas. e aspa de fechamento na mesma linha.

**Texto corrigido:**

    ~~~text
    - O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.
    ~~~

**Referência exata à fonte:** D-15AJ, linha 294.

#### 4.2.4 Verificação estrutural do documento inteiro

A varredura de todos os delimitadores do D-15AL encontrou exatamente dez linhas de cerca:

| Linha | Forma | Situação após a correção |
| ---: | --- | --- |
| 31 | três crases + aspa | parasita removido; abre o bloco do defeito |
| 41 | três crases | passa a fechar na posição correta, após a linha 32 |
| 44 | três crases | mantém a abertura do bloco de locais |
| 92 | três crases | bloco do original do §9.1, correto |
| 95 | três crases | correto |
| 127 | três crases + aspa | parasita removido; rótulo retirado de dentro da citação |
| 130 | três crases | correto |
| 132 | três crases + aspa | parasita removido |
| 133 | três crases | correto |
| 216 | três crases | bloco dos estados obrigatórios, correto |

A contagem é par — dez linhas —, portanto nenhum bloco fica aberto. As linhas 31, 127 e 132 são as únicas com aspa parasita; nenhuma outra linha do documento começa com delimitador seguido de aspa. Os blocos das linhas 92–95 e 216–227 estão bem formados e não exigem alteração.

Nenhum texto-fonte foi alterado: o conteúdo das citações corresponde literalmente ao D-15AJ, e nenhuma linha do D-15AF, do D-15AH ou do D-15AJ foi tocada.

### 4.3 F-AM-03 — Referência incorreta à célula G1-08

**Local no D-15AL:** §1.3, linha 70.

**Texto anterior (literal, D-15AL linha 70):**

> - **linha 149** — ocorrência de reproduzidas em contexto de relatório G1-08.

**Texto corrigido:**

> - **linha 149** — ocorrência de reproduzidas na célula G1-08 da matriz consolidada G1 (§4 do D-15AF).

**Referência exata à fonte:**

- D-15AF, linha 138: ## 4. Matriz consolidada G1 — o cabeçalho da seção.
- D-15AF, linha 140: | ID | Critério | Resultado registrado | Classificação | — o cabeçalho da tabela.
- D-15AF, linha 149: | G1-08 | Seis divergências Rust/Python | registradas e reproduzidas na §5 | PASS_EVIDENCE (documentação) | — a ocorrência está na **terceira célula** de uma linha identificada pelo ID G1-08.

**Justificativa.** G1-08 é um identificador de linha de matriz tabelar, não um artefato autônomo. A redação anterior, em contexto de relatório G1-08, sugere que a ocorrência está em um relatório chamado G1-08, o que não existe. A correção nomeia o elemento real: a célula registradas e reproduzidas na §5 da linha G1-08 da matriz consolidada G1 do D-15AF §4.

A correção não atribui à célula a natureza de relatório independente, não altera o número da linha citada e não modifica a conclusão de que G1-08 recebeu PASS_EVIDENCE documental.

### 4.4 F-AM-04 — Generalização indevida de evidências

**Local no D-15AL:** §3.3, linha 152.

**Texto anterior (literal, D-15AL linha 152):**

> - Verificada documentalmente — as seis divergências foram confirmadas por comparação de hashes, tamanhos e literais contra D-15AD §7.1 e a fixture divergences; contagens de linhas e offsets.

**Texto corrigido:**

> - Verificada documentalmente — a classificação cobre três evidências distintas, como registra o D-15AH:
>   - hashes e tamanhos das oito fontes documentais — verificação de integridade, não das divergências;
>   - literais das seis divergências contra o D-15AD §7.1 e contra o array divergences da fixture — verificação das divergências;
>   - contagens de linhas e offsets dos documentos — verificação estrutural, não das divergências.

**Referência exata à fonte:** D-15AH, linha 320, cuja célula tem exatamente três partes separadas por ponto e vírgula: hashes e tamanhos das oito fontes; literais das seis divergências contra D-15AD §7.1 e contra divergences da fixture; contagens de linhas e offsets. Apenas a segunda parte se refere às seis divergências.

**Justificativa.** A redação anterior fundia as três partes em uma única afirmação sobre as seis divergências, como se hashes, tamanhos, contagens e offsets se aplicassem a elas. A correção devolve a cada evidência o seu objeto:

1. hashes, tamanhos, contagens e offsets pertencem à verificação de integridade das fontes e à verificação estrutural dos documentos;
2. as seis divergências ficam limitadas à comparação literal contra o D-15AD §7.1 e contra o array divergences da fixture, que é o que os documentos pertinentes registram.

A correção não altera o rótulo Verificada documentalmente, não move as divergências para outro rótulo e não transfere para elas nenhuma propriedade de integridade.

---

## 5. Impacto e limites do escopo

### 5.1 Impacto

- Nenhum gate, decisão, estado ou classificação muda de valor.
- Nenhuma conclusão do D-15AL sobre F-AJ-01, F-AJ-02 ou F-AJ-03 é revertida; as correções apenas eliminam as ressalvas que o D-15AM registrou.
- Nenhuma afirmação de execução é acrescentada: as correções continuam descrevendo apenas leitura, transcrição e conferência documental.
- Nenhuma correção técnica das seis divergências é afirmada, e nenhuma delas é reexecutada.

### 5.2 Limites

1. Esta errata é complementar. O D-15AL permanece com os quatro defeitos em seu corpo original; as redações substitutas existem apenas aqui.
2. A produção do D-15AN não autoriza implementação, não encerra R-2 e não libera B3.6.
3. Nenhum teste, build, CLI, fuzz ou revalidação da matriz G0/G1 foi executado.
4. A errata não corrige o D-15AJ, o D-15AF nem qualquer predecessor; apenas descreve como a errata do D-15AJ deveria redigir cada ponto.
5. A errata não reabre os achados F-AJ-01 a F-AJ-03, já tratados no D-15AL e confirmados com ressalva pelo D-15AM.

---

## 6. Hashes e tamanhos finais

| Documento | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AF | 21 884 | 34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27 | inalterado |
| D-15AH | 37 567 | 5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24 | inalterado |
| D-15AJ | 24 396 | 837b8d5cc6ec137d7250fccb127e207097536d8cb670da359fe135fa6886400c | inalterado |
| D-15AK | 31 468 | f867f76c1981955c4b5b37be304ae19c5de015b18b4e2917f586f72387d923c2 | inalterado |
| D-15AL | 12 445 | 75846a3aac6a676c3235c0eed2ad5bef57ffbf8f7d5c85887c091569e2da4dbe | inalterado |
| D-15AM | 20 348 | 18895df63476c5ca8b3410c17563c09b0876836ff1a2834a0f2104fd5b1771ee | inalterado |
| D-15AN (este relatório) | medido após a edição final | valor informado no encerramento | único arquivo novo |

Os valores acima foram medidos antes da escrita deste relatório e remedidos depois para confirmação. O D-15AN não pode conter o próprio SHA-256 sem se alterar; o valor é medido após a última edição e informado no encerramento, como já ocorreu do D-15AH ao D-15AM.

---

## 7. Declaração de preservação dos predecessores

Declaro que:

- D-15AF, D-15AG, D-15AH, D-15AI, D-15AJ, D-15AK, D-15AL e D-15AM permanecem byte a byte inalterados;
- apenas o arquivo docs/audits/2026-12-07-hpsi-d15an-d15al-documentary-errata.md foi criado por esta etapa;
- nenhum item untracked anterior foi removido, renomeado ou movido;
- docs/.hpsi permanece intocado, com 0 modificações;
- nenhum código, teste, fixture, runner ou workflow foi alterado;
- nenhuma dependência ou checkpoint foi baixado;
- nenhum build ou teste foi executado;
- nenhum comando destrutivo foi executado;
- nenhum git add, commit, push, merge, rebase, tag, release ou deploy foi executado;
- nenhuma decisão do proprietário foi alterada.

---

## 8. Estado final obrigatório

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

A produção do D-15AN é documental e não constitui autorização de implementação. Não encerra R-2, R-2a, R-2b ou R-2c e não libera B3.6.
