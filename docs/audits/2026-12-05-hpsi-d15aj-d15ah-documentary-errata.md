# D-15AJ — Errata documental da errata D-15AH após a auditoria D-15AI

- **Data:** 2026-12-05 (America/Sao_Paulo)
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Documento corrigido por leitura:** `docs/audits/2026-12-05-hpsi-d15ah-d15af-documentary-errata.md`
- **Origem dos achados:** `docs/audits/2026-12-05-hpsi-d15ai-independent-d15ah-audit.md`
- **Natureza:** errata documental de segunda camada, somente leitura sobre os predecessores.
  Nenhum arquivo anterior é editado. Nenhum teste, build, CLI, fuzz, download, fixture ou
  operação remota foi executado.
- **Status:** `DOCUMENTARY_ERRATA_RECORDED`
- **D-15AH:** `UNCHANGED`
- **D-15AI:** `UNCHANGED`
- **D-15AF:** `UNCHANGED`
- **D-15AG:** `UNCHANGED`
- **Implementação de produção:** `NOT_AUTHORIZED`
- **G2–G9:** `NOT_EXECUTED`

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

**Síntese:** esta errata registra, em camada separada, as quatro correções exigidas pelo
D-15AI contra o D-15AH: F-AH-01 (SHA-256 do D-15Z revisão 01), F-AH-02 (explicação do corte
de 20 364 bytes), F-AH-03 (cobertura do D-15AF §9.1 em F-05) e F-AH-04 (faixa `§1–§10` do
D-15AE e justificativa redundante em F-04). O D-15AH permanece byte a byte inalterado; o
D-15AI permanece byte a byte inalterado; o D-15AF e o D-15AG permanecem byte a byte
inalterados. Nenhuma decisão, gate, risco ou autorização é reaberto ou alterado.

---

## 0. Sumário executivo

| ID | Severidade no D-15AI | Local no D-15AH | Correção registrada nesta errata | Estado |
| --- | --- | --- | --- | --- |
| F-AH-01 | **Moderada** | §1.3, linha 99; §7, linha 668 | hash do D-15Z revisão 01 corrigido para `…b6c6e313…` | `REGISTRADO_DOCUMENTALMENTE` |
| F-AH-02 | Baixa | §4.5, segundo bullet (linhas 560–562) | substituída a explicação de truncamento multibyte pelo fato medido | `REGISTRADO_DOCUMENTALMENTE` |
| F-AH-03 | Baixa | F-05, "Locais" (linha 296), e §0 (linha 47) | F-05 estendido ao D-15AF §9.1, item 4 | `REGISTRADO_DOCUMENTALMENTE` |
| F-AH-04 | Baixa | §5.1 (linha 598); F-04 (linhas 269–272 e 280) | D-15AE §1–§9; §1.3 como fonte complementar; T18/74 atribuído a D-15AD §7.3 | `REGISTRADO_DOCUMENTALMENTE` |

"Registrado documentalmente" significa que a leitura correta está nesta errata. **Não**
significa que o D-15AH foi editado, que os testes foram executados ou que o estado dos
gates mudou.

Nenhum dos quatro achados afeta F-01–F-09, os valores já corrigidos no D-15AH, o estado de
R-2, a pendência de `OD-01`/`OD-10`, o bloqueio de B3.6 ou a autorização de implementação.

---

## 1. Baseline e integridade

### 1.1 Estado Git no início desta errata

| Item | Valor esperado | Valor medido | Situação |
| --- | --- | --- | --- |
| Repositório | `C:/Users/lucas/HPSI` | `C:/Users/lucas/HPSI` | confere |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` | `feat/hpsi-v0.2-p0-4-smollm2-t0` | confere |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` | confere |
| Staged | 0 | 0 | confere |
| Rastreados modificados | 0 | 0 | confere |
| Não rastreados | 109 | 109 | confere |
| Stash | 0 | 0 | confere |

O baseline confere integralmente. A errata prosseguiu sem interrupção e sem tocar em
qualquer arquivo preexistente.

### 1.2 Hashes de referência confirmados

| Documento | Bytes | SHA-256 medido | Situação |
| --- | ---: | --- | --- |
| D-15AF | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | confere com o enunciado |
| D-15AG | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | confere com o enunciado |
| D-15AH | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | confere com o enunciado |
| D-15AI | 35 255 | `216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d` | confere com o enunciado |
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | confere com o valor correto |

O D-15Z revisão 01 foi medido diretamente em modo binário. O valor contém `…b6c6e313…`;
o D-15AH registra `…b6c6c313…` em dois locais, o que constitui F-AH-01.

### 1.3 Fontes lidas

| Documento | Uso nesta errata |
| --- | --- |
| D-15AH | objeto corrigido por leitura; lido integralmente |
| D-15AI | origem dos quatro achados; lido integralmente |
| D-15Z revisão 01 | hash integral, seções e natureza da revisão |
| D-15AD | §2.3, §4.1, §5.1, §5.4, §7.1, §7.3 e §7.4 |
| D-15AE | cabeçalho, §5, §6.1, §7 e §9 |
| D-15AF | §2, §4, §5, §9.1, §10.1 e Anexo A |
| D-15AG | F-04, F-05 e §2.1 |
| D-15AA | §4.3 |

Todas as leituras foram feitas em modo texto; bytes e hashes, em modo binário. Nenhuma
fonte foi reescrita.

---

## 2. Regras desta errata

1. **O D-15AH não é editado.** O texto original de cada defeito é citado literalmente; a
   correção é registrada apenas nesta errata. Não há substituição, remoção ou reescrita no
   arquivo corrigido.
2. **O D-15AI não é editado.** Ele permanece como o registro independente dos quatro
   achados.
3. **Nenhum valor de gate é alterado.** G0 continua `BLOCKED_EXTERNAL_FIXTURE`, G1 continua
   `COMPLETE_WITH_RECORDED_DIVERGENCES`, G2–G9 continuam `NOT_EXECUTED`, R-2 e residuais
   continuam `OPEN` e B3.6 continua `BLOCKED`.
4. **Nenhuma decisão pendente é declarada tomada.** `OD-01` e `OD-10` continuam pendentes.
5. **Nenhum predecessor é editado.** D-15AF, D-15AG, D-15AH, D-15AI e D-15Z revisão 01
   permanecem byte a byte inalterados.
6. **F-01 a F-09 não são reabertos.** Esta errata só completa a leitura de quatro defeitos
   próprios do D-15AH; não reexamina o mérito dos nove achados originais.
7. **Escopo fechado.** Só os quatro pontos F-AH-01 a F-AH-04 são tratados. Qualquer outro
   ajuste exige etapa própria.

Para os quatro pontos corrigidos, esta errata prevalece sobre o texto do D-15AH. Para todo
o restante, o D-15AH continua sendo a referência documental.

---

## 3. Correções

### 3.1 F-AH-01 — SHA-256 do D-15Z revisão 01

**Texto original no D-15AH.** §1.3, linha 99:

```
| 6 | `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md` | 8 561 | `d14323a14286652fb894b1f9b6c6c31301aabe8b144eceaa5a842b8719bd6958` |
```

§7, linha 668:

```
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6c31301aabe8b144eceaa5a842b8719bd6958` | inalterado |
```

**Defeito.** O hash incorreto contém `…b6c6c313…`; o arquivo real contém `…b6c6e313…`.
A diferença é de um único caractere hexadecimal, na posição 29 (1-based) da string de 64
caracteres. Com isso, a frase do D-15AH §1.3, linha 103 — "os seis primeiros mantêm os
hashes já registrados no D-15AF §2" — é falsa para o D-15Z até a correção.

**Correção.** O valor correto, para os dois locais, é:

```
d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958
```

Texto corrigido de §1.3, linha 99:

```
| 6 | `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md` | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` |
```

Texto corrigido de §7, linha 668:

```
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | inalterado |
```

Após a correção, os seis primeiros registros de §1.3 coincidem com o D-15AF §2:

| Documento | D-15AH §1.3 (corrigido) | D-15AF §2 | Confere |
| --- | --- | --- | :---: |
| D-15AC | `c3488420…` | `c3488420…` | sim |
| D-15AD | `2c5f29a7…` | `2c5f29a7…` | sim |
| D-15AE | `f8954f2d…` | `f8954f2d…` | sim |
| D-15AB | `3a71c78e…` | `3a71c78e…` | sim |
| D-15AA | `99ec9f60…` | `99ec9f60…` | sim |
| D-15Z rev. 01 | `d14323a1…b6c6e313…` | `d14323a1…b6c6e313…` | sim |

**Evidência.**

- Medição binária do arquivo `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md`:
  8 561 bytes, SHA-256 `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958`.
- D-15AF §2, linha 81, registra o mesmo valor.
- D-15AG §2.1, linha 92, registra o mesmo valor.
- D-15AI §5/F-AH-01, linhas 467–503, documenta a divergência e o valor correto.

**Escopo.** Corrige duas células criptográficas. Não altera bytes, hashes, gates,
decisões ou qualquer outro registro do D-15AH. O D-15AF e o D-15AG permanecem
autoritativos para esse valor enquanto o D-15AH não for corrigido.

**Rastreabilidade:** D-15AI §0.2 e §5/F-AH-01 (linhas 61 e 467–503); D-15AF §2, linha
81; D-15AG §2.1, linha 92; D-15Z revisão 01.

---

### 3.2 F-AH-02 — Explicação do corte de 20 364 bytes

**Texto original no D-15AH.** §4.5, segundo bullet (linhas 560–562):

> Os primeiros 20 364 **bytes** decodificam para 19 955 caracteres; ou seja, o corte de
> 20 364 bytes termina no meio de um caractere multibyte e não coincide com o fim do corpo.

**Defeito.** A afirmação "termina no meio de um caractere multibyte" é falsa. O corte de
20 364 bytes decodifica em UTF-8 sem erro, em limite de caractere. A redução para 19 955
caracteres decorre dos caracteres multibyte que aparecem **antes** do corte, não de um
caractere partido. Os valores numéricos e os hashes do D-15AH estão corretos; apenas a
explicação causal está errada.

**Correção.** Substituir o bullet pela descrição do fato medido:

> Os primeiros 20 364 **bytes** decodificam sem erro em UTF-8 e produzem 19 955
> caracteres. O corte termina em limite de caractere, no trecho final `…de de autori`; os
> bytes seguintes são `7a 61 c3 a7` (`z`, `a`, `ç`). A diferença entre 20 364 bytes e
> 19 955 caracteres vem dos caracteres multibyte anteriores ao corte. O corte fica 427
> bytes antes do fim do corpo (`20 791 − 20 364 = 427`) e, por isso, não coincide com o fim
> do corpo.

**Evidência (medição independente).**

| Item | Valor medido |
| --- | --- |
| Tamanho do corte | 20 364 bytes |
| Decodificação UTF-8 de `b[:20364]` | concluída sem erro |
| Caracteres produzidos | 19 955 |
| Trecho final do texto decodificado | `de de autori` |
| Primeiros bytes após o corte | `7a 61 c3 a7` |
| Texto desses bytes | `zaç` |
| Distância até o fim do corpo | 427 bytes |
| SHA-256 do corte | `b990d28302f90dbed665e75eaa0bf48fca2d07b19f868b88fe2b80de794beca6` |

**Escopo.** Corrige apenas a explicação. Não altera 20 364, 19 955, 427, os hashes, as
contagens de linhas nem qualquer valor da ficha do D-15AF.

**Rastreabilidade:** D-15AI §0.2 e §5/F-AH-02 (linhas 62 e 507–528); D-15AH §4.5
(linhas 555–565); D-15AF Anexo A.

---

### 3.3 F-AH-03 — Cobertura incompleta de F-05

**Texto original no D-15AH.** F-05, "Locais no D-15AF" (linha 296):

```
**Locais no D-15AF:** §5 (título e primeira frase), G1-08 e §10.1.
```

Trecho de escopo (linhas 324–327):

```
**Escopo.** As frases corrigidas passam a ser: "transcritas do D-15AD §7.1 e conferidas
documentalmente contra a fixture" (§5), "registradas e verificadas documentalmente"
(G1-08) e "documentadas e conferidas documentalmente" (§10.1). A classificação
`PASS_EVIDENCE` de G1-08 permanece, porque se refere à documentação, não a execução.
```

**Defeito.** O D-15AF tem quatro ocorrências de `reproduz`: linhas 149 (G1-08), 206 (§5),
328 (§9.1, item 4) e 348 (§10.1). O D-15AH cobre três. A quarta permanece sem tratamento:

> 4. As seis divergências são reproduzidas, não corrigidas. Paridade integral não é
>    afirmada.

O sumário do D-15AH (§0, linha 47) afirma que F-05 "substitui 'reproduzidas' por
classificação precisa", mas a cobertura não é completa.

**Correção.** Incluir o §9.1, item 4, na lista de locais e registrar a leitura corrigida:

```
**Locais no D-15AF:** §5 (título e primeira frase), G1-08, §9.1 (item 4) e §10.1.
```

Leitura corrigida do §9.1, item 4:

> 4. As seis divergências são transcritas do D-15AD §7.1 e conferidas documentalmente,
>    não reexecutadas. Paridade integral não é afirmada.

**Por que a frase precisa ser lida com a classificação de evidência.** O próprio §9.1
declara que nenhum teste foi executado. Lido isoladamente, "são reproduzidas" pode sugerir
reprodução experimental. A tabela de classificação de F-05 resolve a ambiguidade:
as seis divergências são **Transcrita** e **Não reproduzida**; a verificação é
**documental**, contra o D-15AD §7.1 e o array `divergences` da fixture. O item 4 passa a
ser lido como "transcritas e conferidas documentalmente, não reexecutadas".

**Evidência.**

- D-15AF §9.1, linha 328, contém literalmente "As seis divergências são reproduzidas, não
  corrigidas."
- Busca por `reproduz` no D-15AF retorna exatamente as linhas 149, 206, 328 e 348.
- O D-15AH cobre §5 (linha 206), G1-08 (linha 149) e §10.1 (linha 348), mas não a linha
  328.
- O D-15AF §9.1, linhas 321–323, declara que nenhum teste foi executado.
- O D-15AH §3/F-05 classifica as seis divergências como transcritas e não reproduzidas.

**Escopo.** Completa a cobertura de F-05. Não edita o D-15AF, não reabre F-05 do D-15AG e
não introduz evidência nova. A frase original do D-15AF permanece no arquivo; a leitura
correta fica registrada nesta errata.

**Rastreabilidade:** D-15AI §0.2 e §5/F-AH-03 (linhas 63 e 532–552); D-15AH §3/F-05
(linhas 294–329); D-15AF §9.1, item 4 (linha 328); D-15AD §7.1.

---

### 3.4 F-AH-04 — Faixa de seções do D-15AE e justificativa redundante em F-04

**Texto original no D-15AH.** §5.1, linha do D-15AE (linha 598):

```
| D-15AE | §1–§10, com §3, §5, §6.1 e §6.2 | proveniência, tamanho exato, hash histórico e ausência atual |
```

A mesma faixa aparece em F-04, tabela de fontes primárias (linha 280):

```
D-15AE §1–§10, com §3, §5, §6.1 e §6.2;
```

Trecho de F-04 que trata da redundância (linhas 269–272):

```
**Defeito.** A lista omite seções efetivamente usadas pelo D-15AF: D-15AD §2.3
(verificação cruzada de hashes) e §4.1 (contagens de linhas das fixtures); D-15AC
§4.4/§11.3 (origem de `OD-01`/`OD-10`, usadas em §7 e §8) e §1.3 (contagem T18/74). A
trilha de auditoria fica incompleta e algumas afirmações não têm seção-fonte explícita.
A correção não deve atribuir a uma fonte o que ela não contém.
```

**Defeito 1 — seção inexistente.** O D-15AE tem apenas §0–§9: Veredito (§0), Baseline
(§1), Escopo (§2), AE1–AE4 (§3–§6), Limitações (§7), Estado final (§8) e Conclusão (§9).
Não existe §10. A faixa `§1–§10` é, portanto, inválida nas duas ocorrências.

**Defeito 2 — justificativa redundante.** O D-15AH afirma que a lista original omitia
"D-15AC §1.3 (contagem T18/74)" e que "algumas afirmações não têm seção-fonte explícita".
A contagem T18/74 está em D-15AD §7.3, linha 349, que já é alcançada pela faixa
"D-15AD §5–§7" da lista original. A citação de D-15AC §1.3 é legítima como fonte do corpus
de 74 casos, mas não é a fonte da contagem. O argumento de ausência de fonte é exagerado
para esse item, e o D-15AG já trazia essa ressalva.

**Correção.**

1. Trocar `D-15AE §1–§10` por `D-15AE §1–§9` nas duas ocorrências: D-15AH §5.1, linha
   598, e F-04, linha 280.
2. Reescrever a justificativa de F-04 para separar as duas funções:

```
**Defeito.** A lista omite seções efetivamente usadas pelo D-15AF: D-15AD §2.3
(verificação cruzada de hashes) e §4.1 (contagens de linhas das fixtures); D-15AC
§4.4/§11.3 (origem de `OD-01`/`OD-10`, usadas em §7 e §8). D-15AC §1.3 é fonte
complementar do corpus de 74 casos; a contagem T18/74 propriamente dita está em D-15AD
§7.3, já coberta pela faixa "D-15AD §5–§7" da lista original. As omissões verificadas são
as de D-15AD §2.3 e §4.1 e as de D-15AC §4.4/§11.3.
```

**Evidência.**

- Headings reais do D-15AE: §0 na linha 11, §1 na 40, §2 na 67, §3 na 84, §4 na 107,
  §5 na 131, §6 na 160, §7 na 198, §8 na 214 e §9 na 233. Não há §10.
- D-15AD §7.3, linha 349: "A contagem T18 continua documentalmente divergente (74 casos,
  71 com expect_codes não vazio); G7 deve reconciliar."
- D-15AF §2, linha 84, cita D-15AD §2.3 para a verificação cruzada de hashes.
- D-15AF §4, linha 142, usa as contagens de D-15AD §4.1: 6 360, 81 e 333.
- O D-15AF Anexo A já listava "D-15AD §5–§7 e §10"; §7.3 está dentro dessa faixa.
- D-15AI §5/F-AH-04, linhas 556–574, registra os dois defeitos e a correção exigida.

**Nota de escopo.** A instrução menciona "a justificativa redundante de D-15AH §1.3". O
D-15AH §1.3 é a tabela de fontes medidas e não contém justificativa sobre T18/74; a
redundância identificada pelo D-15AI está em §3/F-04, na justificativa sobre D-15AC §1.3.
Esta errata corrige a redundância no local real (F-04) e não altera a tabela de §1.3 além
da correção de hash de F-AH-01.

**Escopo.** Corrige duas faixas de seção e uma justificativa. Não altera os hashes, os
gates, as decisões ou o conteúdo do D-15AF. Não amplia a lista de fontes para seções não
verificadas.

**Rastreabilidade:** D-15AI §0.2 e §5/F-AH-04 (linhas 64 e 556–574); D-15AH §5.1
(linha 598) e §3/F-04 (linhas 261–290); D-15AE §0–§9; D-15AD §7.3 e §4.1; D-15AF §2,
§4 e Anexo A.

---

## 4. Revalidação

### 4.1 SHA-256 integral dos documentos

| Documento | Bytes | SHA-256 medido | Referência | Situação |
| --- | ---: | --- | --- | --- |
| D-15AF | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | idêntico | confere |
| D-15AG | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | idêntico | confere |
| D-15AH | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | idêntico | confere |
| D-15AI | 35 255 | `216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d` | idêntico | confere |
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | idêntico | confere |
| D-15AJ (este arquivo) | medido após a última edição | medido após a última edição | não auto-referenciável | informado no encerramento |

Nenhum dos cinco documentos preexistentes mudou durante esta etapa. O D-15AJ não pode
conter o próprio hash integral sem se alterar; o valor é medido e informado no encerramento,
como já ocorreu no D-15AH e no D-15AI.

### 4.2 Tamanho, linhas e estrutura do D-15AJ

| Verificação | Resultado |
| --- | --- |
| Bytes do arquivo | medido após a última edição; informado no encerramento |
| SHA-256 integral | medido após a última edição; informado no encerramento |
| Contagem de linhas | medida após a última edição; informada no encerramento |
| Linhas não vazias | medida após a última edição; informada no encerramento |
| Terminadores LF | medidos após a última edição; informados no encerramento |
| CRLF | nenhum (verificado após a última edição) |
| BOM | ausente (verificado após a última edição) |
| Fences de código | número par (verificado após a última edição) |

### 4.3 Checklist de correção

| Item | Verificação | Situação |
| --- | --- | --- |
| F-AH-01 | hash do D-15Z corrigido nos dois locais; valor conferido contra o arquivo | `OK` |
| F-AH-01 | frase de §1.3, linha 103, reconferida contra os seis valores | `OK` |
| F-AH-02 | afirmação de truncamento multibyte removida; fato medido registrado | `OK` |
| F-AH-03 | §9.1, item 4, incluído em F-05 com a leitura classificada | `OK` |
| F-AH-04 | `§1–§10` trocado por `§1–§9` nas duas ocorrências | `OK` |
| F-AH-04 | justificativa de §1.3/T18/74 separada e atribuída a D-15AD §7.3 | `OK` |
| Escopo | nenhum arquivo preexistente editado | `OK` |
| Gates | nenhum gate, decisão ou autorização alterado | `OK` |

---

## 5. Declaração de não alteração

| Arquivo | Bytes | SHA-256 | Estado |
| --- | ---: | --- | --- |
| D-15AH (objeto corrigido por leitura) | 37 567 | `5b1e259553e36fdb94dbae74848ab78dcb7e8ba96d759b4e0a1ba705a9e4fd24` | **byte a byte inalterado** |
| D-15AI (origem dos achados) | 35 255 | `216267e156175bd93a9a424604c09c4709c7696475b8ecc21ffec26ef93dd83d` | **byte a byte inalterado** |
| D-15AF (objeto original) | 21 884 | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` | **byte a byte inalterado** |
| D-15AG (auditoria original) | 33 040 | `3fce41432d4c6b6fc42b31c519033a6671d9219ee1cff29512a10ea5efa7179c` | **byte a byte inalterado** |
| D-15Z rev. 01 | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | **byte a byte inalterado** |

Declarações expressas:

1. **O D-15AH permanece byte a byte inalterado.** As quatro correções são registradas
   apenas nesta errata; nenhuma linha do D-15AH foi reescrita.
2. **O D-15AI permanece byte a byte inalterado.** Ele continua sendo o registro
   independente dos achados F-AH-01 a F-AH-04.
3. **O D-15AF e o D-15AG permanecem byte a byte inalterados.** Nenhuma das correções toca
   o objeto original nem a auditoria de origem.
4. **Esta errata não reabre decisões ou gates técnicos.** G0, G1, G2–G9, R-2, R-2a, R-2b,
   R-2c, B3.6, `OD-01`, `OD-10` e a autorização de implementação permanecem exatamente no
   estado anterior.
5. **Nenhum predecessor foi renomeado ou removido.** O único arquivo novo é este relatório.

---

## 6. Estado final e operações

### 6.1 Estado Git

| Item | Valor |
| --- | --- |
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` (inalterada) |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 110 (109 + este relatório) |
| Stash | 0 |
| Relatório novo | `docs/audits/2026-12-05-hpsi-d15aj-d15ah-documentary-errata.md` |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

### 6.2 Operações executadas

Leitura de arquivos; `git rev-parse`; `git branch --show-current`; `git status
--porcelain=v1`; `git stash list`; `hashlib.sha256`; `os.path.getsize`; decodificação
UTF-8 do recorte de 20 364 bytes; busca binária do delimitador do Anexo A; extração de
headings e de trechos citados; criação deste relatório. Nenhum `cargo test`, `pytest`,
CLI, build, fuzz, benchmark, download, fixture sintética, `git add`, commit, push, merge,
rebase, tag, release, deploy ou comando destrutivo.

### 6.3 Ficha deste relatório

| Campo | Valor |
| --- | --- |
| Bytes do arquivo | medido após a última edição; informado no encerramento |
| SHA-256 integral | medido após a última edição; informado no encerramento |
| Auto-referência | um arquivo não pode conter o hash integral de si mesmo; o valor é informado no encerramento |

---

## 7. Conclusão

**`DOCUMENTARY_ERRATA_RECORDED`**

As quatro correções exigidas pelo D-15AI estão registradas nesta errata:

1. F-AH-01: o SHA-256 do D-15Z revisão 01 passa a ser
   `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` nos dois locais.
2. F-AH-02: o corte de 20 364 bytes é descrito como decodificação limpa em 19 955
   caracteres, terminando em `…de de autori`, 427 bytes antes do fim do corpo.
3. F-AH-03: F-05 passa a cobrir o D-15AF §9.1, item 4, com a leitura "transcritas e
   conferidas documentalmente, não reexecutadas".
4. F-AH-04: a faixa do D-15AE passa a ser `§1–§9` nas duas ocorrências; D-15AC §1.3 fica
   como fonte complementar do corpus, e a contagem T18/74 é atribuída a D-15AD §7.3.

O D-15AH, o D-15AI, o D-15AF, o D-15AG e o D-15Z revisão 01 permanecem byte a byte
inalterados. Nenhum gate, decisão pendente, risco ou autorização foi reaberto ou alterado.

**O que esta errata não fez:** não editou o D-15AH; não reexecutou testes; não reabriu
F-01–F-09; não resolveu `OD-01` ou `OD-10`; não liberou B3.6; não autorizou implementação;
não criou commit; não fez operação remota.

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
