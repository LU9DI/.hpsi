# D-15AT — Errata documental do D-15AR com base na auditoria independente D-15AS

**Data:** 2026-12-07 (America/Sao_Paulo)
**Repositório:** `C:/Users/lucas/HPSI`
**Branch:** feat/hpsi-v0.2-p0-4-smollm2-t0
**HEAD:** 7fefc8408efa9a7a2521c25b37b267f4a35f9936
**Documento corrigido:** `docs/audits/2026-12-07-hpsi-d15ar-d15ap-documentary-errata.md`
**Auditoria incorporada:** `docs/audits/2026-12-07-hpsi-d15as-independent-d15ar-audit.md`
**Natureza:** documentação somente. Nenhum predecessor foi alterado. O reparo **não** foi aplicado ao D-15AL.

---

## 0. Aviso — a premissa desta errata está parcialmente invertida

Esta errata foi encomendada para invalidar a operação **E4** do D-15AR, com fundamento no D-15AS. A verificação independente **não sustenta essa invalidação**.

O D-15AS mediu corretamente o **arquivo original**: no D-15AL, a cerca 216 é a décima e **fecha** o bloco aberto em 133. Isso está confirmado.

O D-15AS errou, porém, ao transferir essa contagem para o **resultado do reparo**. O reparo insere cercas: a contagem sobe de 10 para 13, e a paridade do último delimiteiro se inverte. No artefato reparado sem E4, a cerca que corresponde à posição da 216 original é um **delimitador de abertura**, e os onze estados ficam **capturados como código**.

E4, portanto, **não é indevida**: ela é exatamente o delimitador que fecha o bloco dos estados no artefato reparado. Removê-la produz um artefato que introduz, no último bloco, o mesmo defeito que a errata pretendia eliminar.

| Afirmação encomendada | Resultado da verificação |
| --- | --- |
| F-AT-01 — E4 é inválida | **REFUTADA** — ver §2 |
| F-AT-02 — resultado correto tem 233 linhas e nenhum bloco aberto | **REFUTADA** — tem bloco aberto na 222 |
| F-AT-03 — estados desprotegidos | **CONFIRMADA no original**, **FALSA no reparo** |
| F-AT-04 — "229 content lines" é artefato | **CONFIRMADA** |
| F-AT-05 — 31 linhas de tabela na reconstrução do D-15AQ | **CONFIRMADA** |
| F-AT-06 — proveniência de DP-01 não verificável | **CONFIRMADA** |

Três das seis correções procedem. As três primeiras — as de maior severidade — não procedem, e a razão é um erro de paridade no D-15AS que esta errata demonstra em §3.

**Nenhuma operação do D-15AR é invalidada por esta errata.**

---

## 1. Baseline e porta de preservação

| Item | Valor medido | Esperado | Situação |
| --- | --- | --- | --- |
| Branch | feat/hpsi-v0.2-p0-4-smollm2-t0 | idem | conforme |
| HEAD | 7fefc8408efa9a7a2521c25b37b267f4a35f9936 | idem | conforme |
| Staged | 0 | 0 | conforme |
| Rastreados modificados | 0 | 0 | conforme |
| Untracked | 119 | — | preservados |
| Stash | 0 | 0 | conforme |
| `docs/.hpsi` | `?? docs/.hpsi/` | inalterado | conforme |
| D-15AT preexistente | ausente | ausente | conforme |

Branch e HEAD conferem. Nenhuma parada foi necessária. Nenhum arquivo untracked foi removido ou alterado.

| Documento | Bytes | Linhas | SHA-256 |
| --- | ---: | ---: | --- |
| D-15AL | 12 445 | 227 | `75846A3AAC6A676C3235C0EED2AD5BEF57FFBF8F7D5C85887C091569E2DA4DBE` |
| D-15AN | 18 490 | 321 | `403DAC57FC25B6ED1EEBFFC2BEAF0AB130ED738164DD94A781E5ADC0EC9E1B0B` |
| D-15AO | 24 739 | 328 | `54C5A6311334EE9CE182B2CB3B3DAB5E4B8BC5DD86F35191ED8433E041DB9314` |
| D-15AP | 29 461 | 435 | `7CCDDE541EA5ABF37E24554845F5165E9E02013AC9BEC75E27EA85BAD8CA1AA8` |
| D-15AQ | 34 335 | 403 | `1E8A169277CB8910E8FF265DEE742BE6FF681649055A563E1B64B6BE6FBC21BD` |
| D-15AR | 19 399 | 292 | `4B020DDD632C893F8F9B988DEC666A157A8EE0D638D5E854A68EB7A2A27118D2` |
| D-15AS | 27 658 | 449 | `BFD4A06B3DEB8B61A28AABF2CCAC8CC280B8982E43F64D78946867104BDBAFFD` |

Os sete documentos acima são **byte-idênticos** aos valores registrados nas auditorias anteriores. A verificação foi refeita ao final e está no §8.

Os hashes abreviados usados pelo D-15AS (`36F4D07F…61AC05`, `EBCE599E…B5DEC9`) foram tratados como **abreviações**, não como hashes completos. Todos os hashes desta errata foram recalculados a partir dos artefatos produzidos em memória; nenhum foi copiado de D-15AS ou D-15AR.

---

## 2. F-AT-01 — Estado de E4: **REFUTADA**

### 2.1 O que se confirmou

A sequência do **arquivo original**, em alternância estrita, está correta e é reproduzida:

| Cerca | Papel | Fecha/abre de |
| ---: | --- | ---: |
| 31 | abre | — |
| 41 | fecha | 31 |
| 44 | abre | — |
| 92 | fecha | 44 |
| 95 | abre | — |
| 127 | fecha | 95 |
| 130 | abre | — |
| 132 | fecha | 130 |
| 133 | abre | — |
| 216 | **fecha** | 133 |

A linha 216 é a **décima** cerca de dez e portanto **fecha**. Os onze estados, linhas 217–227, ficam **fora** de qualquer bloco. Até aqui, o D-15AS acertou.

### 2.2 Onde o raciocínio deixa de valer

A conclusão de que E4 "fecha um bloco que não existe" só seria verdadeira se o reparo **preservasse o número de cercas**. Ele não preserva. Cada operação altera a contagem:

| Operação | Efeito na contagem de cercas |
| --- | --- |
| E1 — insere uma cerca antes da 43 | **+1** |
| E2 — a linha 127 vira cinco linhas contendo três cercas | **+2** |
| E3 — a linha 132 vira duas linhas contendo uma cerca | **0** (a 133 já era cerca e permanece) |
| E4 — insere uma cerca no fim | **+1** |

Total: **10 → 13** sem E4, e **10 → 14** com E4.

Com **13** cercas, a última é **ímpar** e **abre**. A posição que no original era um fechamento passa a ser uma abertura. É essa inversão — e não a linha 216 — que decide o papel do último delimitador do artefato.

### 2.3 Medição

Percurso de alternância sobre o artefato reparado, sem inferência por paridade:

| Variante | Blocos | Bloco aberto no EOF | Estados dentro de bloco | Estados fora |
| --- | --- | --- | ---: | ---: |
| **Sem E4** | (31,41) (43,45) (93,96) (128,130) (131,135) (137,139) | **222** | **0** | **11** |
| **Com E4** | (31,41) (43,45) (93,96) (128,130) (131,135) (137,139) (222,234) | nenhum | **11** | 0 |

Sem E4, a cerca 222 **abre** um bloco que **não fecha**: as linhas 223–233 são os onze estados, renderizados como código. Com E4, esse bloco fecha na 234 e os estados ficam protegidos.

### 2.4 Consequência

**E4 não é indevida. Ela é o fechamento correto do último bloco do artefato reparado.**

A justificativa registrada no D-15AR — "fecha o bloco aberto na 216" — é imprecisa quanto ao número da linha: no artefato reparado, o bloco abre na 222, não na 216. A operação, porém, é correta; apenas sua justificativa deve ser reescrita.

Ressalva importante: no **original**, os estados realmente estão desprotegidos (§4). E4 não corrige o original — ela apenas não introduz a mesma falha no artefato reparado.

---

## 3. Origem do erro: inferência de paridade

### 3.1 O defeito de método

O D-15AS concluiu, em sua linha 25, que o artefato sem E4 tem "13 cercas, 6 pares, nenhum bloco aberto". Os três números não são compatíveis.

Com 13 cercas, o agrupamento par a par forma 6 pares e **descarta a décima terceira**. A cerca 222 — a última — desaparece da lista de pares, e o teste "existe bloco aberto?" devolve falso porque nenhum par fica incompleto. O bloco que a 222 abre não é representado em lugar algum.

| Método | Cercas | Pares | Bloco aberto no EOF | Correto? |
| --- | ---: | ---: | --- | --- |
| Agrupamento par a par | 13 | 6 | "nenhum" | **não** — a 13ª cerca é silenciosamente descartada |
| Percurso sequencial de alternância | 13 | 6 pares + 1 abertura pendente | **222** | **sim** |

O mesmo método, aplicado ao D-15AL original, também descarta a décima cerca — a 216 — e por isso o D-15AS não percebeu que ali havia bloco pendente do lado oposto. O método erra **nos dois sentidos**: some com a última cerca quando ela abre, e some com a última cerca quando ela fecha.

No original o erro passou despercebido porque o D-15AS fez, ali, a verificação correta por percurso (linhas 92–105 do D-15AS). No artefato reparado, recorreu ao agrupamento e herdou o defeito.

### 3.2 Lição de método

Contagem de cercas e **paridade** de cercas são critérios distintos, e nenhum dos dois decide se há bloco aberto no fim de um documento. A única verificação válida é o **percurso sequencial**, com estado explícito de abertura e fechamento, linha a linha, até o fim do arquivo.

Esta errata aplica o percurso a todos os artefatos que discute. É por isso que seus resultados divergem do D-15AS em F-AT-01, F-AT-02 e F-AT-03.

---

## 4. F-AT-02 — Resultado corrigido: **REFUTADA como enunciada**

A errata foi instruída a registrar o artefato sem E4 como correto. O artefato foi reproduzido duas vezes, de forma independente, com os números do D-15AS; eles conferem. O que não confere é a conclusão de que ele está correto.

| Propriedade | D-15AS afirmou | Medido | Situação |
| --- | ---: | ---: | --- |
| Linhas | 233 | **233** | confere |
| Bytes | 12 454 | **12 454** | confere |
| SHA-256 | `36F4D07F…61AC05` | **`36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05`** | confere |
| Cercas | 13 | **13** | confere |
| Pares | 6 | **6** | confere |
| **Bloco aberto no EOF** | **nenhum** | **222 (aberto)** | **DIVERGE** |
| Títulos capturados | 0 | **0** | confere |
| Linhas de tabela capturadas | 0 | **0** | confere |
| Citações intactas | 8/8 | **8/8** | confere |

Nove de dez propriedades conferem. A décima é a que decide a corretude do artefato, e é justamente a que o método do §3 não podia ver.

### 4.1 Reprodução independente

Duas execuções, **sem compartilhar código, estado ou resultado**:

- **Execução 1:** acumulador sequencial, anexando faixas do original e as linhas transformadas em ordem crescente de linha de origem;
- **Execução 2:** dois dicionários (substituições por linha, inserções por linha) e um único percurso sobre as 227 linhas originais, aplicando as entradas;
- nenhuma leu a saída da outra;
- ambas leram o D-15AL diretamente dos bytes.

| Propriedade | Execução 1 | Execução 2 |
| --- | --- | --- |
| SHA-256 (sem E4) | `36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05` | `36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05` |
| Linhas | 233 | 233 |
| Bytes | 12 454 | 12 454 |
| SHA-256 (com E4) | `EBCE599E47305E1CE121315A9B6DEEACF065A396C423A06BBAE40ACCDFB5DEC9` | idem |
| Linhas (com E4) | 234 | 234 |

**Os hashes são idênticos entre as duas execuções.** A reprodução é determinística. Os valores do D-15AR (234 linhas, 12 458 bytes, `EBCE599E…`) também se confirmam.

Determinismo, porém, não é corretude: o artefato sem E4 é **reproduzivelmente** portador de bloco aberto no fim.

---

## 5. F-AT-03 — Estados desprotegidos: **CONFIRMADA no original, FALSA no reparo**

### 5.1 No D-15AL original

Confirmado. A cerca 216 é a décima de dez e **fecha** o bloco aberto em 133. As onze linhas seguintes ficam fora de qualquer bloco:

| Linha | Conteúdo |
| ---: | --- |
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

A lacuna é de **desproteção**, não de captura. É a classe oposta ao defeito dominante da cadeia, e a suposição de que a 216 abre um bloco é a origem do erro que a cadeia inteira carregava.

**Nenhum reparo é prescrito para o D-15AL.** A lacuna fica identificada e não alterada, por restrição do §6.

### 5.2 No artefato reparado — a correção da afirmação encomendada

A instrução de F-AT-03 estende a lacuna ao artefato reparado. Isso **não** se verifica:

| Artefato | Estados dentro de bloco | Estados fora |
| --- | ---: | ---: |
| D-15AL original | 0 | **11** |
| D-15AR com E4 | **11** | 0 |
| Variante sem E4 | 0 | **11** |

O reparo **fecha** a lacuna de desproteção — mas somente porque E4 está presente. Suprimir E4 reintroduz a lacuna no artefato, transportada do original.

Isso revela que E4 não é um enfeite estrutural: é a única operação do procedimento que atua sobre a desproteção dos estados. Sua remoção não é uma simplificação neutra.

---

## 6. F-AT-04 — Contagem de linhas: **CONFIRMADA**

A alegação "229 content lines" do D-15AR é inválida, e a razão é a que o D-15AS deu.

O teste de pertinência do D-15AR pergunta, para cada linha do resultado, se ela existe em alguma posição do original. As quatro linhas editadas — 31, 43, 127 e 132 — sobrevivem **na forma modificada** e são reencontradas como correspondência. O total apurado sobe para 229, valor **maior que as 227 linhas do próprio arquivo de origem**, o que deveria ter sido tomado como sinal de erro.

### 6.1 As três grandezas, separadas

| Grandeza | Valor | Definição |
| --- | ---: | --- |
| **Linhas de origem preservadas** | **223** | linhas do D-15AL que aparecem no resultado sem qualquer alteração |
| **Linhas transformadas ou inseridas** | **11** | ver decomposição abaixo |
| **Linhas do resultado** | **234** | 223 + 11 |

Decomposição das 11:

| Origem | Linhas produzidas |
| --- | ---: |
| Linha 31 editada (aspa removida) | 1 |
| Cerca inserida antes da 43 (E1) | 1 |
| Linha 43 editada (aspa removida) | 1 |
| Linhas de E2 (rótulo + três cercas + citação) | 5 |
| Linhas de E3 (cerca + item) | 2 |
| Cerca inserida no fim (E4) | 1 |
| **Total** | **11** |

Conferência: 227 − 4 (substituídas) = 223 preservadas; 223 + 11 = **234**. A aritmética fecha.

Sem E4: 223 + 10 = **233**.

As três grandezas não devem ser somadas nem comparadas entre si: 223 mede preservação, 11 mede transformação, 234 mede saída.

---

## 7. F-AT-05 — Contagem de tabelas: **CONFIRMADA**

O D-15AR registra "0 detectadas" para tabelas na reconstrução do D-15AQ. O valor correto é **31**.

### 7.1 Critério de classificação

Uma linha é **capturada** quando satisfaz as duas condições:

1. pertence ao corpo de um bloco de código, isto é, está entre uma abertura e seu fechamento pela alternância estrita;
2. seu primeiro caractere indica o tipo narrativo — `#` para título de seção, `|` para linha de tabela.

O critério é aplicado ao artefato reconstruído, não ao original, e é o mesmo para as três classes. É por isso que o D-15AS pôde encontrar títulos e tabelas onde o D-15AR só encontrou títulos: a classe das tabelas simplesmente não foi testada.

### 7.2 Medição

| Classe | Total | Linhas |
| --- | ---: | --- |
| Títulos | 20 | 53, 68, 80, 84, 90, 92, 99, 103, 115, 119, 125, 127, 139, 152, 169, 173, 179, 197, 212, 218 |
| **Tabelas** | **31** | **59–62, 143–148, 181–189, 199–210** |
| Corpo total | 172 | — |

Os intervalos das tabelas foram verificados linha a linha e são quatro, não um bloco contíguo. Conferem com o D-15AS.

Blocos da reconstrução: (31,41) (43,45) (46,94) (97,129) (130,133) (135,136) (137,220). Nenhum bloco aberto no EOF — aqui o número de cercas é par (14), e o percurso sequencial confirma a conclusão que o agrupamento também daria.

O argumento do D-15AR permanece válido e **se fortalece**: a reconstrução tida como bem-sucedida pelo D-15AQ capturava 20 títulos, 31 linhas de tabela e 172 linhas de corpo.

---

## 8. F-AT-06 — Proveniência de DP-01: **CONFIRMADA como não verificada**

### 8.1 O fato textual

| Documento, linha | Texto |
| --- | --- |
| D-15AL 129 | `**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture.` |
| D-15AJ 283 | `**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture. O item 4 passa a` |
| D-15AJ 284 | `ser lido como "transcritas e conferidas documentalmente, não reexecutadas".` |

A linha 129 do D-15AL termina em `da fixture.`, e a linha 283 do D-15AJ começa com o mesmo texto e continua além. A discrepância textual é **real** e permanece registrada como DP-01.

### 8.2 O que não se pode afirmar

O D-15AR afirmou que a truncagem "falta no D-15AL desde antes desta cadeia de errata". Essa afirmação **não se sustenta**, e o D-15AS corretamente a contestou.

Verificação do histórico executada nesta errata:

```
git log --all --oneline -- docs/audits/2026-12-05-hpsi-d15al-...md
  -> 0 commits
git ls-files --error-unmatch <D-15AL>
  -> pathspec ... did not match any file(s) known to git
```

O D-15AL **nunca foi rastreado** pelo Git. Não existe histórico, nenhuma versão anterior e nenhuma data de introdução verificável. Não há artefato histórico independente disponível no repositório.

**Proveniência temporal: `NOT_VERIFIED`.**

### 8.3 Classificação

| Dimensão | Determinação |
| --- | --- |
| Existência da discrepância | **CONFIRMADA** |
| Proveniência temporal | **NOT_VERIFIED** — sem histórico Git ou artefato histórico |
| Independência em relação ao reparo de cercas | **CONFIRMADA** — é defeito de conteúdo, não de delimitador |
| Necessidade de decisão do proprietário | **SIM** — restaurar altera a transcrição literal |

**Nenhuma correção foi aplicada à citação.**

---

## 9. Matriz de reconciliação fonte a fonte

| Alegação corrigida | D-15AR (seção/linha) | D-15AS (achado/linha) | Enunciado corrigido | Método de verificação | Limitação residual |
| --- | --- | --- | --- | --- | --- |
| Estado de E4 | §3.3, linha 97 | F-AS-02, linhas 21 e 25 | E4 é **válida**: fecha o bloco 222–234 do artefato reparado | percurso sequencial com e sem E4 | nenhuma |
| Papel da 216 no original | §3.2, linha 87 ("216 sem par") | §2.3, linhas 92–105 | a 216 **fecha** o bloco de 133 no original | percurso sequencial | nenhuma |
| Estado do EOF no original | §3.2, linha 89 ("sim") | linha 104 | **nenhum** bloco aberto no original | percurso sequencial | nenhuma |
| Estado do EOF no artefato sem E4 | §5.2, linha 147 ("nenhum") | linha 25 | **222 aberto** — há bloco aberto | percurso sequencial | nenhuma |
| "229 content lines" | §5.2, linha 153 | F-AS-03, linha 22 | **223 preservadas + 11 transformadas = 234** | mapeamento explícito por linha de origem | nenhuma |
| Títulos capturados (D-15AQ) | §4, linha 119 | §4 | **20** — confere | contagem por classe no artefato reconstruído | nenhuma |
| Corpo capturado (D-15AQ) | §4, linha 119 | §4 | **172** — confere | contagem de corpo por bloco | nenhuma |
| Tabelas capturadas (D-15AQ) | §4 ("0 detectadas") | §4 | **31**, nos intervalos 59–62, 143–148, 181–189, 199–210 | contagem por classe | nenhuma |
| DP-01 proveniência | §5.4 | §7 e §10 | **NOT_VERIFIED** — D-15AL nunca rastreado pelo Git | `git log --all` e `git ls-files` | nenhuma versão histórica existe |
| Estados desprotegidos | não registrado | F-AS-05, linha 118 | **CONFIRMADA no original**; **falsa no reparo com E4** | percurso sequencial em três artefatos | nenhuma |

### 9.1 Revisão do próprio documento D-15AS

| Propriedade do D-15AS | Verificação | Situação |
| --- | --- | --- |
| Hashes abreviados (`36F4D07F…`, `EBCE599E…`) | recalculados integralmente | conferem |
| Tamanho e linhas declarados | 27 658 bytes, 449 linhas | conferem |
| Sequência de cercas do original | refeita por percurso | **confere** |
| Contagem de títulos e tabelas do D-15AQ | refeita por classe | **confere** |
| Reproduções duplas sem E4 | refeitas do zero | **conferem** |
| Conclusão de "nenhum bloco aberto" no artefato sem E4 | percurso sequencial | **incorreta** |
| Classificação de E4 como indevida | decorre do item anterior | **incorreta** |

O D-15AS é sólido em seis de oito propriedades. As duas falhas decorrem de uma única causa, demonstrada no §3: substituição do percurso sequencial por agrupamento par a par na análise final.

---

## 10. Verificação estrutural independente

| # | Verificação | Resultado |
| ---: | --- | --- |
| 1 | Reconstrução sem E4, em memória | 233 linhas, 12 454 bytes |
| 2 | Percurso de todas as cercas em ordem estrita | 13 cercas, até a 222 |
| 3 | Alternância e fechamento | 6 pares fechados; **222 aberta, sem par** |
| 4 | Títulos e tabelas capturados | **0** e **0** |
| 5 | Oito citações do D-15AJ, byte a byte | **8/8** |
| 6 | Onze linhas de estado fora de bloco | **11 de 11 fora** |
| 7 | Linhas, bytes e SHA-256 exatos | 233 / 12 454 / `36F4D07F62EF91866BDDB2A38070A6D59D5586093CAA5618DB6FD689FF61AC05` |
| 8 | Segunda reconstrução independente | hash idêntico ao da primeira |

A verificação 3 e a verificação 6 **reprovam** o artefato sem E4 segundo os critérios do próprio D-15AR §5.2, que exigem nenhum bloco aberto no EOF.

Para o artefato **com E4**, as oito verificações passam: 234 linhas, 12 458 bytes, `EBCE599E47305E1CE121315A9B6DEEACF065A396C423A06BBAE40ACCDFB5DEC9`, 7 pares fechados, zero títulos, zero tabelas, 8/8 citações, 11 estados protegidos.

---

## 11. Limitações

1. Esta errata **não** corrige o D-15AL e não prescreve reparo para ele. A lacuna de desproteção dos estados (§5.1) fica identificada e intacta.
2. Nenhum predecessor foi editado, incluindo o D-15AR e o D-15AS, apesar das divergências registradas. As correções valem apenas como registro.
3. Os artefatos reconstruídos existem **somente em memória**. Os hashes são verificáveis pela reexecução dos procedimentos descritos, não por conferência de arquivo.
4. A proveniência de DP-01 permanece `NOT_VERIFIED`. Como o D-15AL nunca foi rastreado pelo Git, **nenhuma** afirmação sobre quando a truncagem surgiu é verificável a partir do repositório.
5. A regra de cerca adotada é a alternância estrita a partir da primeira candidata, aplicada por percurso sequencial. É a única que reproduz as 170 linhas de corpo que o próprio D-15AL declara.
6. Não foram executados testes, builds, CLI, G0–G9 ou operações de rede.

---

## 12. Estado final

| Item | Situação |
| --- | --- |
| Arquivo criado | `docs/audits/2026-12-07-hpsi-d15at-d15ar-documentary-errata.md` |
| Bytes | 24321 |
| Linhas | 453 |
| SHA-256 | ver nota abaixo |
| Seis predecessores byte-idênticos | **sim** |
| Duas reconstruções independentes idênticas | **sim** |

**SHA-256 do próprio D-15AT:** não é auto-referenciado. Um documento não pode registrar o hash de si mesmo, porque gravá-lo alteraria o valor calculado. O hash completo foi medido após a gravação e consta do relatório de entrega da tarefa, fora deste arquivo.

### 12.1 Situação de cada achado

| Achado | Status |
| --- | --- |
| F-AT-01 | **REFUTADA** |
| F-AT-02 | **REFUTADA** (números confirmados; conclusão de corretude não) |
| F-AT-03 | **CONFIRMADA** no original / **FALSA** no reparo |
| F-AT-04 | **CONFIRMADA** |
| F-AT-05 | **CONFIRMADA** |
| F-AT-06 | **CONFIRMADA** (proveniência `NOT_VERIFIED`) |

### 12.2 Contradições remanescentes

1. O D-15AR justifica E4 dizendo que ela fecha "o bloco aberto na 216". No artefato reparado o bloco abre na 222. A operação é correta; a justificativa deve ser reescrita.
2. O D-15AR afirma bloco aberto no EOF do **original**. É falso: o original não tem bloco aberto, mas tem os estados **desprotegidos**. A afirmação correta é de desproteção, e não de captura.
3. O D-15AS afirma que o artefato sem E4 não tem bloco aberto. É falso: a cerca 222 abre e não fecha.
4. O D-15AR e o D-15AS divergem sobre o número de tabelas capturadas na reconstrução do D-15AQ. O valor correto é 31.

Nenhuma dessas contradições foi resolvida por edição. Todas exigem documento próprio.

---

## 13. Estado obrigatório

```
D15AT_STATUS: DOCUMENTARY_ERRATA_COMPLETE_WITH_RESTRICTIONS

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

O status é `WITH_RESTRICTIONS` porque três das seis correções encomendadas foram refutadas pela medição. As correções F-AT-04, F-AT-05 e F-AT-06 foram integralmente verificadas.

Esta errata não autoriza aplicar reparo ao D-15AL, não corrige DP-01, não encerra R-2 e não libera B3.6.
