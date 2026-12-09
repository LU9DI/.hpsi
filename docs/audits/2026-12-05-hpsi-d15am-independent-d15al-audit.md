# D-15AM — Auditoria independente da errata documental D-15AL

**Data:** 2026-12-05 (America/Sao_Paulo)
**Repositório:** C:/Users/lucas/HPSI
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Objeto auditado:** docs/audits/2026-12-05-hpsi-d15al-d15aj-documentary-errata.md
**Natureza:** auditoria documental independente, somente leitura. Nenhum código, teste, fixture, runner, workflow ou documento predecessor foi alterado. Nenhum teste, build, CLI, fuzz, download ou operação remota foi executado.
**Veredito:** PASS_WITH_RESTRICTIONS

## 0. Sumário executivo

As três correções F-AJ-01, F-AJ-02 e F-AJ-03 estão **substancialmente** aplicadas no D-15AL e sustentadas pelas fontes primárias. Nenhuma delas introduz alegação de correção técnica do D-15AJ, e o D-15AL não declara o D-15AJ corrigido.

A auditoria encontrou, porém, **quatro defeitos residuais de baixa severidade** no D-15AL:

| ID | Severidade | Local | Resumo |
| --- | --- | --- | --- |
| F-AM-01 | Baixa | D-15AL §2.3, linha 111 | A fórmula proposta reintroduz "reproduzidas", a palavra que F-05 manda substituir, e a qualifica como "documentalmente confirmadas" |
| F-AM-02 | Baixa | D-15AL §1.1, linhas 31, 43 e 125–133 | Três blocos de citação malformados: o delimitador de abertura recebeu a aspa de fechamento da citação original |
| F-AM-03 | Baixa | D-15AL §1.3, linha 70 | Atribui ao "relatório G1-08" uma ocorrência de "reproduzidas" que está na **célula** G1-08 da matriz §4 do D-15AF |
| F-AM-04 | Baixa | D-15AL §3.3, linha 152 | Atribui a Verificada documentalmente "hashes, tamanhos, contagens e offsets", que a tabela do D-15AH não lista nessa linha |

Nenhum achado é de substância decisória. Não há alteração implícita de gates, decisões ou estados, e nenhuma conclusão mais forte do que a evidência permite.

| Achado auditado | Correção no D-15AL | Resultado desta auditoria |
| --- | --- | --- |
| F-AJ-01 | Busca literal e case-insensitive separadas; linha 391 distinguida | CONFIRMADO_COM_RESSALVA (F-AM-03) |
| F-AJ-02 | "não corrigidas" preservado | CONFIRMADO_COM_RESSALVA (F-AM-01) |
| F-AJ-03 | Rótulos reais da tabela adotados | CONFIRMADO_COM_RESSALVA (F-AM-04) |

---

## 1. Baseline e integridade

### 1.1 Estado Git no início desta auditoria

| Item | Valor |
| --- | --- |
| Top-level | C:/Users/lucas/HPSI (repositório principal, não docs/.hpsi) |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 112 |
| Stash | 0 |
| Status em docs/.hpsi | 0 modificações |

O baseline confere com o solicitado. Nenhuma interrupção foi necessária. Os 112 itens untracked foram preservados; esta auditoria acrescentou apenas este relatório.

### 1.2 Integridade dos documentos medidos

| Documento | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AF | 21 884 | 34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27 | inalterado |
| D-15AG | 33 040 | 3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c | inalterado |
| D-15AH | 37 567 | 5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24 | inalterado |
| D-15AI | 35 255 | 216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d | inalterado |
| D-15AJ | 24 396 | 837b8d5cc6ec137d7250fccb127e207097536d8cb670da359fe135fa6886400c | inalterado |
| D-15AK | 31 468 | f867f76c1981955c4b5b37be304ae19c5de015b18b4e2917f586f72387d923c2 | inalterado |
| D-15AL (auditado) | 12 445 | 75846a3aac6a676c3235c0eed2ad5bef57ffbf8f7d5c85887c091569e2da4dbe | conforme baseline solicitado |

O tamanho e o SHA-256 do D-15AL medidos coincidem exatamente com o baseline esperado (12 445 bytes e 75846a3a...). O D-15AL tem 227 linhas físicas.

Os valores acima conferem com os declarados no próprio D-15AL §4, no D-15AK §8 e no D-15AJ §4.1. Nenhuma divergência de hash ou tamanho foi encontrada nos documentos-fonte.

**Nota sobre auto-referência:** este relatório não contém o próprio SHA-256; o valor é medido após a última edição e informado no encerramento, como já ocorreu em D-15AH a D-15AL.

---

## 2. Escopo e fontes verificadas

Fontes lidas diretamente, sem confiar nas afirmações do D-15AL:

| Fonte | Uso nesta auditoria |
| --- | --- |
| D-15AF | verificação literal de reproduz nas linhas 149, 206, 328, 348, 391; leitura do §9.1 item 4 e do §4 |
| D-15AG | F-05 e comparação literal das seis divergências |
| D-15AH | sumário linha 47; F-05 §3, linhas 294–329, com a tabela 317–322 |
| D-15AI | conferência de cadeia de auditoria (não reaberta) |
| D-15AJ | linhas 259–302 (§3.3) para confrontar F-AJ-01 a F-AJ-03 |
| D-15AK | §7.1, §7.2, §7.3, §7.4 e §8 para confrontar as correções propostas |
| D-15AL | documento auditado, lido integralmente |

Também foi lida, como evidência auxiliar e somente para leitura, a fixture tests/fixtures/identity_uniqueness_cases.json, apenas para conferir a existência do array divergences.

O escopo é estritamente documental. Nenhum parser, runner, fixture, workflow, gate ou decisão foi reavaliado.

---

## 3. Matriz F-AJ-01 a F-AJ-03

### 3.1 F-AJ-01 — Precisão da busca textual

| Critério exigido | Situação no D-15AL | Evidência |
| --- | --- | --- |
| Diferencia busca literal case-sensitive de morfológica/case-insensitive | ATENDIDO | tabela das linhas 57–60 com duas linhas distintas; linha 76 explica que a busca é case-sensitive e que 206 só aparece com correspondência case-insensitive |
| Não afirma que a busca literal retorna todas as quatro formas | ATENDIDO | linha 53 enuncia o defeito como não afirmar isso; linhas 59–60 mostram 149, 328, 348 e 391 na busca literal |
| Descreve corretamente referências e contexto de cada ocorrência | ATENDIDO_COM_RESSALVA | linhas 70–74 corretas para 206, 328, 348 e 391; linha 70 imprecisa quanto ao artefato de 149 (F-AM-03) |
| Não introduz novas afirmações de cobertura ou exaustividade | ATENDIDO | linha 64 fala em ocorrências "relevantes", não em resultado de busca; §1.4 (linha 80) restringe o alcance |

Resultado: CONFIRMADO_COM_RESSALVA.

### 3.2 F-AJ-02 — Qualificador "não corrigidas"

| Critério exigido | Situação no D-15AL | Evidência |
| --- | --- | --- |
| Preserva expressamente "não corrigidas" | ATENDIDO | linhas 99, 103, 106 e 111 |
| Distingue documentada/reproduzida de efetivamente corrigida | ATENDIDO | linha 106: "Ausência de correção dessas divergências — 'não corrigidas', preservada explicitamente" |
| Não transforma classificação documental em alegação de correção técnica | ATENDIDO_COM_RESSALVA | §2.4 (linha 115) mantém o escopo; a fórmula da linha 111 reintroduz "reproduzidas" (F-AM-01) |
| Não altera o significado da conclusão original | ATENDIDO | linha 111 mantém "Paridade integral não é afirmada" e acrescenta "nenhuma foi alterada" |

Resultado: CONFIRMADO_COM_RESSALVA.

### 3.3 F-AJ-03 — Classificação da tabela do D-15AH

| Critério exigido | Situação no D-15AL | Evidência |
| --- | --- | --- |
| Confirma os rótulos exatos da tabela | ATENDIDO | linhas 142 e 144 reproduzem Verificada documentalmente e Não reproduzida, tal como as linhas 320 e 322 do D-15AH |
| Não atribui à tabela o rótulo Transcrita para as seis divergências | ATENDIDO | linha 146: "A linha Transcrita não as contém" |
| Distingue classificação da tabela, descrição do D-15AJ e execução efetiva | ATENDIDO | itens 1–3 das linhas 157–159 |
| Não generaliza a classificação de uma evidência para outras | ATENDIDO_COM_RESSALVA | linha 152 amplia o conteúdo da linha 320 do D-15AH (F-AM-04) |

Resultado: CONFIRMADO_COM_RESSALVA.

---

## 4. Evidência textual e localização exata

### 4.1 F-AJ-01 — busca por reproduz no D-15AF

Busca literal case-sensitive (Select-String -CaseSensitive), executada nesta auditoria:

| Busca | Linhas retornadas |
| --- | --- |
| reproduz case-sensitive | 149, 328, 348, 391 |
| reproduz case-insensitive | 149, 206, 328, 348, 391 |

Conteúdo verificado:

- linha 149: "| G1-08 | Seis divergências Rust/Python | registradas e reproduzidas na §5 | PASS_EVIDENCE (documentação) |" — a ocorrência está na **célula** da matriz §4 "Matriz consolidada G1", cujo cabeçalho está na linha 138.
- linha 206: "Reproduzidas exatamente como registradas no D-15AD §7.1, sem correção nem" — primeiro verso do bloco do §5.
- linha 328: "4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é" — item 4 do §9.1.
- linha 348: "- As seis divergências Rust/Python estão documentadas e reproduzidas." — Anexo A.
- linha 391: "**Verificação:** o corpo é este arquivo sem o Anexo A; para reproduzir o hash, remova" — contexto de verificação do Anexo A, forma infinitiva.

O D-15AL reproduz esse quadro nas linhas 57–60 e 70–74. A separação entre busca literal e busca case-insensitive está correta, e o D-15AL **não** repete a frase defeituosa do D-15AJ (linha 290) sobre retorno exato.

O D-15AL cita corretamente o original do D-15AJ: a linha 29 ("linhas 259 e 290") e a transcrição das linhas 31–38 correspondem ao texto do D-15AJ linhas 259–266.

### 4.2 F-AJ-02 — original do §9.1, item 4

D-15AF, linhas 328–329:

    4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é
       afirmada.

D-15AJ, linhas 276–277 (leitura corrigida que perde o qualificador):

    > 4. As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente,
    >    não reexecutadas. Paridade integral não é afirmada.

D-15AL, linhas 92–95 e 99: transcreve o original e enuncia a perda. As linhas 103–107 separam explicitamente as três dimensões (documentação, ausência de correção e classificação de evidência). O qualificador "não corrigidas" está preservado nas linhas 99, 103, 106 e 111.

### 4.3 F-AJ-03 — tabela do D-15AH §3/F-05

Tabela real, D-15AH linhas 317–322:

| Classificação | Aplicação nesta linhagem documental |
| --- | --- |
| Executada nesta etapa | nenhuma execução de teste; nem o D-15AF nem esta errata executaram G0/G1 |
| Verificada documentalmente | hashes e tamanhos das oito fontes; literais das seis divergências contra D-15AD §7.1 e contra divergences da fixture; contagens de linhas e offsets |
| Transcrita | resultados G0/G1 do D-15AD §5.1/§5.2 e a tabela 21 manifests do D-15AB §5.2/§5.3 |
| Não reproduzida | as seis divergências não foram reexecutadas; T17 e T18 não foram rederivados; a matriz dedicada de exit codes G7 não foi executada |

O D-15AL reproduz os rótulos corretamente nas linhas 142–144 e 157–158, e não atribui Transcrita às seis divergências (linha 146). Também acerta ao separar o uso da palavra "transcritas" no texto de correção do D-15AH (linhas 324–326) da linha Transcrita da tabela.

Conferência auxiliar: a fixture tests/fixtures/identity_uniqueness_cases.json contém divergences com 6 entradas e divergence_count igual a 6, compatível com o que a tabela chama de seis divergências. O D-15AG §4.2 já havia feito a comparação literal das seis.

### 4.4 Referências de seção e linha conferidas

| Citação no D-15AL | Destino verificado | Situação |
| --- | --- | --- |
| linha 29: D-15AJ §3.3, linhas 259 e 290 | AJ 259 = Defeito; AJ 290 = Busca por reproduz | correta |
| linha 37: D-15AH §0, linha 47 | AH 47 = F-05 Baixa, substitui reproduzidas por classificação precisa | correta |
| linha 90 e 72: D-15AF §9.1, item 4, linha 328 | AF 328–329 | correta |
| linha 125: D-15AJ §3.3, linhas 282 e 294 | AJ 282 e AJ 294 | correta |
| linha 137: D-15AH §3/F-05, linhas 317–322 | AH 317 = cabeçalho da tabela; AH 322 = última linha | correta |
| linhas 84, 119, 171: D-15AK secções 7.1, 7.2, 7.3 | AK 411, 445, 475 | correta |
| linha 71: Reproduzidas exatamente como registradas no D-15AD §7.1 | AF 206–207 | correta |
| linha 73: Anexo A | AF 348 | correta |

Todas as referências de seção e linha verificadas estão corretas.

---

## 5. Novos achados

### 5.1 F-AM-01 — A fórmula proposta reintroduz "reproduzidas" (baixa)

**Local:** D-15AL §2.3, linha 111.

**Texto registrado:**

> 4. As seis divergências são **reproduzidas** (documentalmente confirmadas), **não corrigidas** (nenhuma foi alterada), e transcritas do D-15AD §7.1 e conferidas documentalmente, não reexecutadas. Paridade integral não é afirmada.

**Evidência.** A tabela do D-15AH, linha 320, classifica as seis divergências em Verificada documentalmente; a linha Transcrita (321) não as contém; e o próprio F-05 (D-15AH, linha 310) declara o defeito: "Reproduzidas, sem qualificador, pode ser lido como reprodução experimental". O §0 do D-15AH (linha 47) registra que F-05 "substitui 'reproduzidas' por classificação precisa". O D-15AL §3.3 (linha 158) descreve corretamente o que o D-15AJ deveria afirmar: "confirmadas documentalmente ... não foram reexecutadas", sem "reproduzidas".

**Defeito.** A fórmula que preserva o qualificador F-AJ-02 conserva a palavra que F-05 manda substituir e a deixa em negrito, com o parêntese "documentalmente confirmadas" como único desambiguador. Lida de forma rápida, repõe a ambiguidade que a linhagem documental declara resolvida.

**Impacto.** Baixo. O §2.3 não é o texto final do D-15AJ; é exemplo de redação. A linha 106 do próprio D-15AL e a linha 158 já trazem a redação alinhada a F-05. A perda é de consistência interna, não de substância.

**Correção sugerida.** Usar a formulação da linha 158 no exemplo, por exemplo: "As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente, não corrigidas e não reexecutadas."

### 5.2 F-AM-02 — Blocos de citação malformados (baixa)

**Local:** D-15AL linhas 31, 127 e 132.

**Texto registrado:**

linha 31: bloco aberto com três crases seguidas de aspa simples, contendo as linhas 31–32 do original e a citação das linhas 34–38.

linha 127: delimitador seguido de aspa simples e de **Texto registrado:** antes do texto da tabela.

linha 132: delimitador seguido de aspa simples e do item "- O D-15AH §3/F-05 classifica...".

**Evidência.** Em Markdown, a aspa simples logo após o delimitador de abertura é renderizada como conteúdo. Os três blocos exibem um apóstrofo parasita no início e, no caso da linha 31, o bloco não é fechado com o delimitador esperado antes da citação (o fechamento aparece na linha 41). O restante do documento usa blocos bem formados, por exemplo as linhas 140–144 e 216–227.

**Defeito.** Apresentação defeituosa de três citações literais que são justamente a evidência primária de F-AJ-01 e F-AJ-03.

**Impacto.** Baixo. O conteúdo textual das citações corresponde ao D-15AJ (linhas 259–266, 282–284 e 294); apenas o delimitador está corrompido. A mensagem é legível, mas o bloco não é fiel.

**Correção sugerida.** Remover a aspa parasita e fechar o bloco imediatamente antes da transcrição da leitura corrigida.

### 5.3 F-AM-03 — Atribuição imprecisa da linha 149 (baixa)

**Local:** D-15AL §1.3, linha 70.

**Texto registrado:**

> - **linha 149** — ocorrência de reproduzidas em contexto de relatório G1-08.

**Evidência.** No D-15AF, a linha 149 pertence à tabela "Matriz consolidada G1", cujo cabeçalho está na linha 138. G1-08 é o **identificador da linha** da matriz, não o nome do artefato. O D-15AJ, linha 259, usa a mesma forma abreviada ("linhas 149 (G1-08)"); o D-15AL apenas repete a abreviação na lista que diz "Registrar precisamente".

**Defeito.** A seção promete precisão e mantém uma referência que, lida literalmente, sugere tratar-se do relatório G1-08.

**Impacto.** Baixo. A linha citada está correta e a expressão "G1-08" aparece entre parênteses no original; a atribuição é abreviada, não falsa. Não altera nenhum veredito.

**Correção sugerida.** "linha 149 — célula G1-08 da matriz consolidada G1 (§4 do D-15AF)".

### 5.4 F-AM-04 — Ampliação do conteúdo da linha Verificada documentalmente (baixa)

**Local:** D-15AL §3.3, linha 152.

**Texto registrado:**

> - Verificada documentalmente — as seis divergências foram confirmadas por comparação de hashes, tamanhos e literais contra D-15AD §7.1 e a fixture divergences; contagens de linhas e offsets.

**Evidência.** A célula correspondente do D-15AH, linha 320, tem três partes separadas por ponto e vírgula: (i) "hashes e tamanhos das oito fontes", (ii) "literais das seis divergências contra D-15AD §7.1 e contra divergences da fixture", (iii) "contagens de linhas e offsets". O D-15AL funde as três numa única afirmação sobre "as seis divergências", fazendo parecer que hashes, tamanhos, contagens e offsets se aplicam às divergências.

**Defeito.** Generalização indevida entre evidências distintas dentro da mesma linha da tabela — exatamente o tipo de imprecisão que F-AJ-03 combate.

**Impacto.** Baixo. Os rótulos e o veredito de F-AJ-03 estão corretos; o defeito é de granularidade na descrição do conteúdo da célula.

**Correção sugerida.** Reproduzir a célula com as três partes, ou dizer "hashes e tamanhos das oito fontes; literais das seis divergências; contagens e offsets".

### 5.5 Itens verificados sem achado

- Hashes e tamanhos declarados no D-15AL §4 conferem com a medição binária.
- Afirmações de não execução (§0, linha 5, e §6, linha 212) são consistentes com o conteúdo: não há resultado de teste, build ou CLI apresentado no D-15AL.
- O D-15AL não altera gates, decisões ou estados; os blocos obrigatórios (linhas 216–227) são exatamente os exigidos.
- O D-15AL não afirma que o D-15AJ foi corrigido: as linhas 19, 183 e 187 são explícitas nesse ponto.
- O D-15AL não reabre F-05 do D-15AG nem amplia o que foi feito.

---

## 6. Limitações da auditoria

1. Auditoria documental: não reexecutou testes, builds ou CLIs, nem revalidou a matriz G0/G1.
2. As buscas por reproduz foram refeitas com Select-String literal, não com a mesma ferramenta do D-15AL; o resultado coincide com o registrado.
3. A conferência de divergences limitou-se a contar entradas na fixture; não repetiu a comparação literal das seis mensagens, já feita no D-15AG §4.2.
4. Os achados F-AM-01 a F-AM-04 são editoriais e de precisão da trilha; nenhum deles afeta o veredito de F-05, os gates, R-2 ou B3.6.
5. Este relatório não corrige o D-15AL; as correções pertencem a uma errata posterior, se o proprietário decidir fazê-la.

---

## 7. Veredito final

**PASS_WITH_RESTRICTIONS**

Justificativa:

- F-AJ-01, F-AJ-02 e F-AJ-03 estão aplicados no D-15AL de forma substancialmente correta e sustentada pelas fontes primárias.
- Os três achados do D-15AK foram eliminados: a busca não é mais declarada como literal exata; "não corrigidas" está preservado; os rótulos reais da tabela do D-15AH foram adotados e Transcrita não é atribuído às seis divergências.
- Nenhuma imprecisão de substância foi introduzida e nenhuma conclusão excede a evidência.
- Restam quatro defeitos de baixa severidade: F-AM-01 (fórmula reintroduz "reproduzidas"), F-AM-02 (blocos de citação malformados), F-AM-03 (atribuição imprecisa da linha 149) e F-AM-04 (ampliação do conteúdo da célula).

O veredito não é PASS porque F-AM-01 conflita internamente com a correção exata de F-05, e F-AM-02 atinge a apresentação das evidências primárias citadas.

### 7.1 Blocos obrigatórios de estado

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

### 7.2 Declaração de não alteração

Nenhum dos documentos D-15AF, D-15AG, D-15AH, D-15AI, D-15AJ, D-15AK ou D-15AL foi editado. Nenhum código, teste, fixture ou workflow foi alterado. Nenhum git add, commit, push, merge, rebase, tag, release ou deploy foi executado. A única operação de escrita foi a criação deste relatório.

O resultado desta auditoria não autoriza implementação, não encerra R-2 e não libera B3.6.
