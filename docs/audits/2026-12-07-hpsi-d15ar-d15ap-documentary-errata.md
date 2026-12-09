# D-15AR — Errata documental do D-15AP após o D-15AQ

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** C:/Users/lucas/HPSI
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Documento corrigido:** docs/audits/2026-12-07-hpsi-d15ap-d15an-documentary-errata.md
**Auditoria incorporada:** docs/audits/2026-12-07-hpsi-d15aq-independent-d15ap-audit.md
**Natureza:** documentação somente. Nenhum documento D-15AL a D-15AQ foi alterado. O reparo **não** foi aplicado ao D-15AL. Nenhum código, teste, fixture, runner ou workflow foi tocado. Nenhum teste, build, CLI, fuzz, download ou operação remota foi executado.

---

## 0. Sumário executivo

Esta errata corrige a insuficiência procedimental apontada pelo D-15AQ e vai além dela. A especificação determinística exigida pelo §3 só pôde ser construída depois de corrigir **um erro de diagnóstico herdado** que atravessa D-15AN, D-15AO, D-15AP — e o próprio D-15AQ.

O erro é o seguinte: **a cerca 44 não é a abertura do bloco de locais.** Contadas em ordem a partir da primeira cerca, a 31 abre, a **41 fecha**, a **44 abre de novo** e a **92 fecha**. A linha 44 existe no lugar da cerca de abertura de um bloco que nunca teve abertura própria, e como a 41 já havia fechado o bloco do defeito, a 44 acaba abrindo um bloco que engole **47 linhas de texto corrido** (45–91). O mesmo deslocamento se repete adiante — ídem no par 133–216, que engole **82 linhas** (134–215) — e a 216 fica sem par, deixando bloco aberto no fim do arquivo.

A consequência é direta: **a tentativa de reaproveitar a linha 44 como abertura é inútil.** Uma cerca inserida antes dela a converte em fechamento, e é isso que esta errata faz — sem excluir nenhuma linha, preservando a paridade e todas as 229 linhas de conteúdo.

| Marco | Estado |
| --- | --- |
| `ORIGINAL_DEFECT_DIAGNOSED` | `CONCLUÍDO` — diagnóstico medido |
| `REPAIR_SPECIFICATION_DETERMINISTIC` | `CONCLUÍDO` — 6 operações, executada e verificada |
| `REPAIR_REPRODUCED_IN_COPY` | `CONCLUÍDO` — 234 linhas, 12 458 bytes, SHA-256 `EBCE599E…B5DEC9` |
| `REPAIR_APPLIED_TO_ORIGINAL` | **`NÃO CONCLUÍDO`** — o D-15AL segue byte-idêntico |

---

## 1. Baseline e integridade

| Item | Valor medido |
| --- | --- |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 117 |
| Stash | 0 |
| docs/.hpsi | `?? docs/.hpsi/` (untracked; 0 modificações de conteúdo) |
| D-15AR preexistente | ausente |

| Documento | Bytes | SHA-256 | Situação |
| --- | ---: | --- | --- |
| D-15AL | 12 445 | `75846A3AA6C6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE` | conforme |
| D-15AN | 18 490 | `403DAC57FC25B6ED1EEBFFC2BEAF0AB130ED738164DD94A781E5ADC0EC9E1B0B` | conforme |
| D-15AO | 24 739 | `54C5A6311334EE9CE182B2CB3B3DAB5E4B8BC5DD86F35191ED8433E041DB9314` | conforme |
| D-15AP | 29 461 | `7CCDDE541EA5ABF37E24554845F5165E9E02013AC9BEC75E27EA85BAD8CA1AA8` | conforme |
| D-15AQ | 34 335 | `1E8A169277CB8910E8FF265DEE742BE6FF681649055A563E1B64B6BE6FBC21BD` | medido (nenhum hash esperado fornecido) |

O hash do D-15AQ foi **medido**, não presumido: o §1 não fornece valor esperado, e nenhum foi inventado. O D-15AJ (522 linhas) foi consultado diretamente nas linhas 259–294 como fonte externa das citações. Nenhuma divergência de baseline ou de integridade foi encontrada.

---

## 2. Resultados do D-15AQ, incorporados

| Achado | Severidade | Situação no D-15AR |
| --- | --- | --- |
| F-AP-01 — Passo 9 conta 7 cercas onde há 10 | alta | **corrigido** — substituído pela especificação do §3 |
| F-AP-02 — Passos 4 e 7 atingem a linha errada | alta | **corrigido** — substituído pela especificação do §3 |
| F-AP-03 — justificativa do Passo 3 incoerente | média | **corrigido** — diagnóstico reescrito em F-AR-01 |
| F-AP-04 — "136 linhas" não reproduzível | média | **corrigido** — contagem declarada no §5.6 |
| F-AP-05 — regra de fechamento indefinida | baixa | **corrigido** — regra única no §3.1 |

A medição de **dez** linhas iniciadas por crases, feita pelo D-15AQ, está **confirmada**. O que esta errata acrescenta é a classificação de abertura e fechamento, que o D-15AQ não aplicou de forma consistente com a regra que ele mesmo declara — ver F-AR-01.

---

## 3. Especificação canônica de reparo

### 3.1 Regra única

1. É cerca toda linha cuja sequência inicial, ignorando até três espaços de indentação, começa com três ou mais crases.
2. O que segue as crases é a cadeia de informação e **não** altera o papel da linha.
3. A primeira cerca abre; a próxima fecha; a próxima abre; e assim por diante, **em ordem de linha, sem exceção**.

Esta é a única regra usada. Nenhuma linha é classificada por "terminar em três crases", e nenhuma operação depende de decidir se uma cerca com texto abre ou fecha: pela regra 3, todas alternam.

### 3.2 Estado de partida medido

| Propriedade | Valor |
| --- | --- |
| Linhas | 227 |
| Bytes | 12 445 |
| SHA-256 | `75846A3AA6C6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE` |
| Cercas | 10: 31, 41, 44, 92, 95, 127, 130, 132, 133, 216 |
| Blocos pela regra do §3.1 | (31,41) (44,92) (95,127) (130,132) (133,216); 216 sem par |
| Corpo renderizado como código | 9 + 47 + 31 + 1 + 82 = **170** |
| Bloco aberto no EOF | **sim** |

### 3.3 Operações, na numeração do arquivo original

Cada operação identifica a linha **do arquivo de partida**. A ordem de execução é **E4, E3, E2, E1** (da linha maior para a menor), de modo que nenhuma inserção desloque uma operação ainda pendente.

| # | Linha orig. | Conteúdo original exato | Operação | Texto exato | Posição | Efeito na alternância |
| ---: | ---: | --- | --- | --- | --- | --- |
| E4 | após 227 | — | **inserir** | uma linha com exatamente ``` | após a linha 227 | fecha o bloco aberto na 216; o EOF deixa de ter bloco aberto |
| E3 | 132 | ```'- O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.' | **substituir uma linha por duas** | linha A: ```; linha B: `- O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.` | no lugar da 132 | a 132 vira cerca de abertura pura; o item passa a ser corpo; a cerca 133 fecha o bloco |
| E2 | 127 | ```'**Texto registrado:**' A tabela de classificação de F-05 resolve a ambiguidade: | **substituir uma linha por cinco** | ```, `**Texto registrado:**`, ```, ```, `A tabela de classificação de F-05 resolve a ambiguidade:` | no lugar da 127 | cria o bloco do rótulo (abre/fecha nas linhas 1 e 3 inseridas) e abre o bloco da citação na linha 4 inserida, que a cerca 130 fecha |
| E1 | 42 e 43 | 42 vazia; 43 = `'**Locais no D-15AF:** §5 (título e primeira frase), G1-08, §9.1 (item 4) e §10.1.` | **inserir uma linha** e **remover um caractere** | inserir ``` imediatamente após a linha 42; remover o primeiro caractere da linha 43 | cerca nova antes da 43 | a cerca nova abre o bloco de locais; a cerca original 44 **passa a fechá-lo**; a 43 é a única linha de corpo |

Nenhuma linha é excluída. Nenhuma operação usa posição relativa vaga. Toda operação cita o conteúdo exato da linha que altera.

### 3.4 Por que a cerca 44 é mantida

A tentação natural é excluir a 44, por ser um fechamento sobrando. Isso **quebra a paridade**: remover uma cerca desloca todas as seguintes em uma unidade e faz o bloco aberto em 133 engolir 82 linhas de texto corrido. Inserir uma cerca **antes** da 43, ao contrário, converte a 44 em fechamento legítimo **sem alterar a paridade do restante**.

Esta decisão não é livre: é determinada pelo próprio arquivo. O bloco do defeito precisa fechar na 41 (é a cerca imediatamente após a linha 40, que conclui a proposição de correção) e o bloco de locais precisa conter exatamente a linha de locais. A única inserção que satisfaz ambos é a de uma cerca entre as linhas 42 e 43.

---

## 4. Comparação com a reconstrução do D-15AQ

O D-15AQ registra a reconstrução do seu §5.2 como o artefato que "alcança blocos semânticos corretos". Medido nesta errata:

| Propriedade | D-15AQ §5.2 | **D-15AR canônica** |
| --- | ---: | ---: |
| Linhas | 231 | **234** |
| Bytes | 12 285 | **12 458** |
| Cercas | 14 | **14** |
| Pares | 7 | **7** |
| **Títulos dentro de bloco de código** | **20** | **0** |
| **Linhas de corpo** | **172** | **28** |
| **Tabelas dentro de bloco** | 0 detectadas, 20 títulos capturados | **0** |

A divergência é decisiva. As duas construções têm o mesmo número de cercas, mas enquanto a do D-15AQ mantém **20 títulos de seção renderizados como código**, a canônica não captura nenhum. O D-15AQ tratou a sua reconstrução como correta sem verificar esse critério, que é justamente um dos critérios de aceitação do §3.3.

A causa é única: a reconstrução do D-15AQ manteve a linha 44 como abertura, e portanto não fechou o bloco que engole o texto corrido.

---

## 5. Critérios de aceitação e resultado da reprodução

### 5.1 Estado da execução

`EXECUTED` — a especificação do §3 foi executada em memória, sobre os bytes do D-15AL. Nenhum arquivo foi escrito no repositório.

### 5.2 Resultado medido

| Critério | Valor esperado | Valor medido | Situação |
| --- | --- | --- | --- |
| Linhas | — | **234** | — |
| Bytes | — | **12 458** | — |
| SHA-256 | — | **`EBCE599E47305E1CE121315A9B6DEEACF065A396C423A06BBAE40ACCDFB5DEC9`** | — |
| Cercas | par | **14** | conforme |
| Blocos | pares | **7 pares** | conforme |
| Bloco aberto no EOF | nenhum | **nenhum** | conforme |
| Títulos capturados como código | 0 | **0** | conforme |
| Tabelas capturadas como código | 0 | **0** | conforme |
| Citações do D-15AJ intactas | 8 | **8 de 8** | conforme |
| Aspas parasitas em cercas | 0 | **0** | conforme |
| Determinismo (duas execuções) | idênticas | **idênticas** | conforme |
| Linhas de conteúdo preservadas | 229 | **229** | conforme |

### 5.3 Associação de abertura e fechamento

| Bloco | Abertura | Fechamento | Corpo | Conteúdo |
| ---: | ---: | ---: | ---: | --- |
| 1 | 31 | 41 | 9 | bloco do defeito |
| 2 | 43 | 45 | 1 | apenas a linha de locais |
| 3 | 93 | 96 | 2 | citação do item 4 do §9.1 |
| 4 | 128 | 130 | 1 | rótulo **Texto registrado:** |
| 5 | 131 | 135 | 3 | classificação de F-05, sem rótulo |
| 6 | 137 | 139 | 1 | item do D-15AH §3/F-05 |
| 7 | 222 | 234 | 11 | os onze estados obrigatórios |

O bloco 4 é novo e decorre da E2: o rótulo **Texto registrado:** não pertence à citação do D-15AJ, como o D-15AN §4.2.2 registra, e por isso passa a ocupar bloco próprio em vez de contaminar o corpo da citação.

### 5.4 Decisões pendentes

**DP-01 — truncagem da citação na linha 129.** O D-15AL, linha 129, termina a citação em `da fixture.`. O D-15AJ, linhas 283–284, continua com `O item 4 passa a` / `ser lido como "transcritas e conferidas documentalmente, não reexecutadas".`. A truncagem **não** é corrigida por esta errata, porque corrigi-la altera o conteúdo citado e não é operação de cerca. O resultado do §5.2 reproduz a truncagem existente.

Esta é a única decisão que não pôde ser derivada das fontes. Fica registrada como pendente, sem resposta inventada.

### 5.5 Contagem de linhas renderizadas como código

Estado de partida: 170 linhas de corpo. Resultado: 9 + 1 + 2 + 1 + 3 + 1 + 11 = **28 linhas** de corpo. A redução de 142 linhas é o efeito de impedir que as cercas 44 e 133 capturem texto corrido. O valor 28 é o número correto para esta especificação e **não** reutiliza o 136, o 184 ou o 170 de qualquer documento anterior.

---

## 6. Validação adversarial da especificação

| Cenário | Teste aplicado | Resultado |
| --- | --- | --- |
| Executor que não participou das auditorias | Cada operação cita linha, conteúdo exato e texto exato; nenhuma remete a conceito anterior | **passa** |
| Aplicação sequencial sem conhecimento tácito | Operações em ordem decrescente de linha; nenhuma inserção desloca operação pendente | **passa** |
| Interpretação alternativa de posição de linha | Posições são do arquivo original e ancoradas em conteúdo exato; executar fora de ordem é detectável pelo texto da linha | **passa** |
| Deslocamento após inserções anteriores | Eliminado por construção | **passa** |
| Confusão entre delimitador e conteúdo com crases | A regra do §3.1 exige que a linha **comece** com crases; a 127 e a 132 deixam de ser ambíguas | **passa** |
| Perda de aspas, crases ou pontuação | 8 de 8 citações do D-15AJ presentes e conferidas | **passa** |
| Bloco aberto no EOF | 14 cercas em 7 pares; nenhum bloco aberto | **passa** |
| Texto narrativo capturado como código | 0 títulos e 0 tabelas dentro de bloco | **passa** |

Os oito cenários passam. A especificação é **determinística** no sentido do §5.

---

## 7. Achados

### F-AR-01 — O D-15AQ inverte o sinal da cerca 44

**Severidade:** alta. **Local:** D-15AQ §3.2, §3.3 e §3.5.

**Evidência.** O D-15AQ afirma que "a linha 44 **fecha** o bloco aberto na linha 31" e que "é a linha 92 que abriria o bloco seguinte". Contadas em ordem, a 31 abre, a **41 fecha**, a **44 abre** e a **92 fecha**. A cerca 41 foi omitida ao raciocinar sobre o defeito, e é essa omissão que inverte todas as classificações seguintes. A tabela do §3.3 do D-15AQ lista 92, 95, 130 e 133 como aberturas — todas uma posição defasadas.

**Impacto.** O reparo construído sobre essa leitura mantém a 44 como abertura e, portanto, mantém o bloco que engole 47 linhas. Foi o que aconteceu na reconstrução do §5.2 do próprio D-15AQ, que conservou **20 títulos** renderizados como código.

**Correção recomendada.** Corrigir o §3.2, o §3.3 e o §3.5 do D-15AQ. Esta errata não edita o D-15AQ, por restrição do §7; a correção fica registrada aqui.

### F-AR-02 — A cerca 133 também captura texto corrido, e nenhuma errata registrou

**Severidade:** alta. **Local:** D-15AN §4.2.4; D-15AP §4.2; D-15AO §6.

**Evidência.** Pela alternância estrita, o bloco aberto em 133 fecha em 216, capturando as linhas 134–215 — **82 linhas** de texto corrido, incluindo títulos e tabelas. Nenhum dos três documentos examina esse intervalo. O D-15AN conclui que "nenhum bloco fica aberto" a partir da paridade de dez cercas, sem verificar como as dez se emparelham.

**Impacto.** É a maior captura individual do documento, maior que a causada pela aspa parasita da linha 31, à qual as erratas dedicam mais espaço.

**Correção recomendada.** Incluir o intervalo 134–215 na análise do D-15AN §4.2.4 e do D-15AP §4.2. A especificação do §3 desta errata já o corrige.

### F-AR-03 — A reconstrução do D-15AQ não satisfaz os critérios que ela mesma propõe

**Severidade:** média. **Local:** D-15AQ §5.2 e §5.3.

**Evidência.** O D-15AQ declara que a reconstrução alcança "blocos semânticos corretos", com "o bloco de locais contendo exatamente a linha de locais". Medida nesta errata, ela tem 14 cercas, 7 pares, e mantém **20 títulos** dentro de blocos de código, com **172** linhas de corpo — praticamente o mesmo dano do arquivo original (170).

**Impacto.** O critério de aceitação do D-15AQ §5.4 afirma "nenhuma linha de código pretendida perde proteção", mas não verifica a recíproca — texto corrido capturado como código. A reconstrução passou por esse critério sem verificá-lo.

**Correção recomendada.** Acrescentar ao D-15AQ §5.4 o critério explícito de que nenhum título ou tabela do documento pode estar dentro de bloco, e reexecutar.

### F-AR-04 — A numeração pós-reparo do D-15AP permanece inexata mesmo após corrigido o deslocamento

**Severidade:** baixa. **Local:** D-15AP §4.5, Passos 3 e 6.

**Evidência.** O D-15AQ já registrou em F-AP-02 que os Passos 4 e 7 usam números do arquivo de partida após inserções. Esta errata confirma o achado e acrescenta que, mesmo corrigida a numeração, o procedimento do D-15AP continua inaplicável: ele não corrige o emparelhamento da cerca 44.

**Impacto.** O D-15AP permanece inexequível após a simples correção de numeração.

**Correção recomendada.** Substituir o §4.5 do D-15AP pela especificação do §3 desta errata.

### F-AR-05 — O D-15AL trunca a citação do D-15AJ na linha 129

**Severidade:** média. **Local:** D-15AL linha 129; D-15AJ linhas 283–284.

**Evidência.** O D-15AL termina a citação em `da fixture.`; o D-15AJ continua por mais duas linhas, até `não reexecutadas".`.

**Impacto.** O D-15AL apresenta como transcrição o que é transcrição parcial não sinalizada. Nenhuma errata da cadeia registra isso.

**Correção recomendada.** Tratar como DP-01 do §5.4. Não é correção de cerca e não foi aplicada.

---

## 8. Limitações

1. Esta errata **não** corrige o D-15AL e **não** autoriza que ele seja corrigido. O hash e o tamanho do §5.2 descrevem um artefato em memória, não uma alteração do predecessor.
2. Nenhum documento D-15AL a D-15AQ foi editado, incluindo o D-15AQ, embora esta errata divirja do seu diagnóstico estrutural. A divergência está registrada em F-AR-01, não aplicada.
3. O artefato resultante **não foi gravado**, por restrição do §7. O hash `EBCE599E…` é verificável pela reexecução das operações do §3.3, não por conferência de arquivo existente.
4. DP-01 permanece aberta: o resultado reproduz a truncagem existente da linha 129.
5. A regra do §3.1 é a única que explica simultaneamente a alternância do D-15AL, a conclusão de que há bloco aberto no EOF e o valor 170 que o próprio D-15AL registra em seu Passo 10.
6. Nenhum teste, build, CLI ou revalidação de G0/G1 foi executado. Nenhuma decisão do proprietário foi criada ou alterada.

---

## 9. Estado separado dos quatro marcos

| Marco | Estado | Evidência |
| --- | --- | --- |
| `ORIGINAL_DEFECT_DIAGNOSED` | **`CONCLUÍDO`** | 10 cercas, 5 blocos, 170 linhas de corpo, bloco aberto no EOF; papel da cerca 44 descrito em §2 e §3.4 |
| `REPAIR_SPECIFICATION_DETERMINISTIC` | **`CONCLUÍDO`** | §3.3 com 4 operações ancoradas em conteúdo exato; §6 com 8 cenários aprovados |
| `REPAIR_REPRODUCED_IN_COPY` | **`CONCLUÍDO`** | 234 linhas, 12 458 bytes, SHA-256 `EBCE599E47305E1CE121315A9B6DEEACF065A396C423A06BBAE40ACCDFB5DEC9` |
| `REPAIR_APPLIED_TO_ORIGINAL` | **`NÃO CONCLUÍDO`** | D-15AL permanece com 12 445 bytes e SHA-256 `75846A3A…DA4DBE`; nenhuma edição aplicada |

O quarto marco **não** é marcado como concluído e não deve ser até que exista autorização explícita, distinta desta errata.

---

## 10. Estado final obrigatório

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

A criação do D-15AR não autoriza corrigir o D-15AL, não encerra R-2 e não libera B3.6. A cadeia tampouco se fecha: F-AR-01 a F-AR-05 exigem correções documentais em D-15AN, D-15AO, D-15AP e D-15AQ, e DP-01 exige decisão de conteúdo.
