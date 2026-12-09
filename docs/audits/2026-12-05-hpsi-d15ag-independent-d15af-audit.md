# D-15AG — Auditoria independente da consolidação D-15AF

- **Data:** 2026-12-05 (America/Sao_Paulo)
- **Repositório:** `C:/Users/lucas/HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Objeto auditado:** `docs/audits/2026-12-05-hpsi-d15af-evidence-consolidation-and-resumption-plan.md`
- **Natureza:** auditoria documental independente, somente leitura. Nenhum código, teste, fixture, runner, workflow ou relatório predecessor foi alterado. Nenhum teste, build, CLI ou fuzz foi executado nesta etapa.
- **Veredito:** `PASS_WITH_RESTRICTIONS`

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

**Síntese:** o D-15AF representa fielmente os valores das matrizes G0/G1, os seis
documentos-fonte, os sete artefatos G1, as seis divergências Rust/Python e o estado das
decisões e gates. Não foi encontrada evidência fabricada, promoção indevida de G0,
fechamento de R-2 ou liberação de B3.6. Foram encontrados nove achados documentais,
dois de severidade moderada (F-01, envelope do template D4 versus `OD-01`; F-03, ficha
de integridade do corpo) e sete de severidade baixa. Os achados exigem errata no D-15AF,
mas não invalidam a consolidação nem alteram qualquer gate.

---

## 1. Baseline e integridade do objeto auditado

### 1.1 Estado Git no início da auditoria

| Item | Valor |
| --- | --- |
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Staged | 0 |
| Arquivos rastreados modificados | 0 |
| Entradas não rastreadas | 106 |
| Stash | 0 |

Branch e HEAD coincidem exatamente com o baseline exigido. Não houve divergência
inesperada; a auditoria prosseguiu. As 106 entradas são as 105 registradas no
fechamento do D-15AE mais o próprio D-15AF.

### 1.2 Métricas e hash do D-15AF

| Métrica | Valor |
| --- | ---: |
| Bytes | 21 884 |
| Linhas de conteúdo | 399 |
| Linhas não vazias | 314 |
| Bytes do corpo (antes do Anexo A) | 20 791 |
| Linhas de conteúdo do corpo | 377 |
| Linhas não vazias do corpo | 297 |
| SHA-256 do corpo (20 791 B) | `b484dae73300b16641febd897faae28ed3d3145e2d9d277b6c007dbaf0e8c169` |
| SHA-256 do corpo + newline (20 792 B) | `b9b15e6bed814346e689416cfca3ec2e1d7867012b34641740160c984a9c6cf7` |
| SHA-256 integral | `34e6b4067acc85be6e016bee9fb428c71e4eee35a7933e252f9b4f089ec2fb27` |

O valor integral acima confere com o hash informado no encerramento do D-15AF. A ficha
do Anexo A, porém, registra 20 364 bytes e SHA-256 `b990d283…`: 20 364 é o índice de
**caracteres** do marcador `\n---\n\n## Anexo A`, não o tamanho em bytes do corpo, e
`b990d283…` é o hash dos primeiros 20 364 **bytes** — um corte que termina 427 bytes
antes do fim do corpo. O corpo real tem 20 791 bytes e hash `b484dae7…`; com o newline
que antecede `---`, 20 792 bytes e `b9b15e6b…`. A contagem "Linhas do corpo: 297"
corresponde a linhas não vazias (377 físicas). A discrepância é registrada como F-03,
de severidade moderada, por afetar a reprodutibilidade da ficha, sem invalidar o hash
integral.

---

## 2. Auditoria das seis fontes

### 2.1 Existência, tamanho e SHA-256

Todos os seis arquivos foram lidos integralmente e hasheados nesta etapa.

| # | Documento | Bytes | SHA-256 medido | SHA-256 no D-15AF | Confere |
| ---: | --- | ---: | --- | --- | :---: |
| 1 | `docs/audits/2026-12-04-hpsi-d15ad-g0-g1-characterization.md` | 21 099 | `2c5f29a7a3932e5a5c7a89065a80ffb745fccbb16dfc6ea31d0771091d697ded` | idêntico | sim |
| 2 | `docs/audits/2026-12-04-hpsi-d15ae-g0-fixture-reconciliation.md` | 12 582 | `f8954f2d45208a5e1b51d0f8b0b1b0d6139fc5fe1326b1e8f119d92ebe26fa27` | idêntico | sim |
| 3 | `docs/audits/2026-12-04-hpsi-d15ac-r2-implementation-readiness-plan.md` | 70 582 | `c348842084f72ecf5fa0784916553aa9c76c2b53ccf20ed75f204f27a8e1a110` | idêntico | sim |
| 4 | `docs/audits/2026-12-04-hpsi-d15ab-d6b-local-manifest-reconciliation.md` | 31 772 | `3a71c78ed77247c12a4b170b58f69c91b57331c35c2089d274a394e96c9167b2` | idêntico | sim |
| 5 | `docs/audits/2026-12-04-hpsi-d15aa-owner-decisions-record.md` | 19 082 | `99ec9f605f0a8fb1b26073b182460c9ad39249dd33c115e85125994785ba4ce1` | idêntico | sim |
| 6 | `docs/audits/2026-12-04-hpsi-d15z-owner-decision-matrix-revision-01.md` | 8 561 | `d14323a14286652fb894b1f9b6c6e31301aabe8b144eceaa5a842b8719bd6958` | idêntico | sim |

Nenhum documento está ausente. Não houve necessidade de reconstruir conteúdo.

### 2.2 Âncoras independentes e alteração retroativa

| Documento | Âncora anterior | Situação |
| --- | --- | --- |
| D-15AC | D-15AD §2.3 registra `C3488420…` | hash atual confere |
| D-15AB | D-15AD §2.3 e D-15AC §1.2 registram `3A71C78E…` | hash atual confere |
| D-15AA | D-15AD §2.3, D-15AB §2.2, D-15AC §1.2 e D-15Z §1.1 registram `99EC9F60…` | hash atual confere |
| D-15Z rev. 01 | D-15AB §2.2 e D-15AC §1.2 registram `D14323A1…` | hash atual confere |
| D-15AD | nenhuma âncora anterior localizada; primeira medição é a do D-15AF | não há prova criptográfica retroativa |
| D-15AE | nenhuma âncora anterior localizada; primeira medição é a do D-15AF | não há prova criptográfica retroativa |

Para D-15AC, D-15AB, D-15AA e D-15Z revisão 01, a cadeia de hashes é independente e
fecha. Para D-15AD e D-15AE, a não-alteração é **inferida** da coerência interna e da
cadeia de contagens (96 → 104 → 105 → 106 entradas não rastreadas), não provada por
uma âncora anterior. Git não detecta alteração em arquivo não rastreado; portanto a
afirmação "nenhum predecessor foi editado" é sustentável como ausência de evidência de
edição, não como prova criptográfica para esses dois arquivos. Isso é registrado em
F-08.

### 2.3 Sete artefatos G1 e fixture histórica

| Artefato | Bytes | SHA-256 medido | D-15AD §6.1 | Confere |
| --- | ---: | --- | --- | :---: |
| `tests/fixtures/identity_uniqueness_cases.json` | 207 302 | `7867e93e1bcabb939407044ef8189d3dc944071248f122f6ace6ad651d09cd88` | idêntico | sim |
| `tests/fixtures/identity_message_encoding_cases.json` | 3 065 | `1a7474fcbd4cf388c5e4cc53ce516748b52a47c0d3d311e1d78612e9e180f180` | idêntico | sim |
| `tests/fixtures/identity_corpus_baseline.json` | 13 273 | `f32a67faf733adf64c223f0a8628062e295be50c59f52a432475580bf825011e` | idêntico | sim |
| `crates/hpsi-ops/tests/identity_uniqueness.rs` | 9 575 | `3dc11100d517b33d42f8748952e8f303a511d89c6991f2fbf467166a7377c8d5` | idêntico | sim |
| `crates/hpsi-ops/tests/identity_corpus_baseline.rs` | 3 978 | `2a71b7010f46526059827612357290ca5856a28d528757f738afff872f321133` | idêntico | sim |
| `tests/test_identity_uniqueness.py` | 7 290 | `faaf44a82b180b313275985e56a59ec63f28245a5c27690e157a3ab58a5c56e4` | idêntico | sim |
| `tests/test_identity_corpus_baseline.py` | 2 933 | `e73782540a329290e43ac41cee9cf6aaad9747679e247f4d4596f9b12b7fcc05` | idêntico | sim |
| `tests/fixtures/identity_alias_cases.json` (histórica) | 15 571 | `2abe3823e73f36f097a367259604209c12ad3849ac3ff44cb04a6324ee05e727` | idêntico | sim |

Os 7 artefatos G1 e a fixture histórica conferem byte a byte. Não houve aceitação de
referência textual sem conferência do arquivo correspondente.

---

## 3. Auditoria G0

### 3.1 Resultados individuais

| ID | Valor registrado no D-15AF | Fonte | Auditoria |
| --- | --- | --- | --- |
| G0-01 | Rust 5 + 22 passed; 0 failed | D-15AD §5.1 | `CONFIRMADO` |
| G0-02 | Python 8 testes; OK | D-15AD §5.1 | `CONFIRMADO` |
| G0-03 | Python 18 passed em 8,37 s | D-15AD §5.1 | `CONFIRMADO` |
| G0-04 | Rust v2 11/11 | D-15AD §5.1 | `CONFIRMADO` |
| G0-05 | Rust v3 12 passed, 1 failed (`every_case_matches_the_frozen_report`) | D-15AD §5.1 | `CONFIRMADO`; falha é a única do v3 |
| G0-06 | Python v3 95 passed, 4 failed, 2 skipped | D-15AD §5.1 | `CONFIRMADO` |
| G0-07 | Rust 1 + Python 4 falhas pelo fixture ausente | D-15AD §5.1 | `CONFIRMADO`; Python 4 = P2, P2-noconfig, paridade caso a caso, CLI exit codes |
| G0-08 | 2 skipped pelo modelo Pythia ausente | D-15AD §5.1 | `CONFIRMADO` |
| G0-09 | T10, T15/T15-C1, T17, T18 e exit codes de CLI não executados | D-15AD §5.4 | `CONFIRMADO_COM_RESSALVA` (F-07) |
| G0-10 | Evidência histórica de existência (16/11; uso 17–18/11) | D-15AE §6.1 | `CONFIRMADO` como histórico |
| G0-11 | Disponibilidade atual ausente (04/12 e 05/12) | D-15AD e D-15AE | `CONFIRMADO` documentalmente |
| G0-12 | Identidade criptográfica atual não mensurável | D-15AE §5 | `CONFIRMADO` |
| G0-13 | Identidade criptográfica histórica `3da38833…` | D-15AE §6.1 | `CONFIRMADO` como histórico |

Nenhum valor da matriz G0 está incorreto. A distinção entre existência histórica e
disponibilidade atual está explícita no D-15AF §3 e no §6: G0-10 e G0-13 são
`PASS_EVIDENCE` somente histórica; G0-11 e G0-12 permanecem bloqueados. O D-15AF não
transforma a existência de 16/11 em disponibilidade atual.

### 3.2 Identidade esperada do checkpoint

| Campo | Valor | Onde está registrado | Auditoria |
| --- | --- | --- | --- |
| Caminho | `C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors` | D-15AE §3; D-15AD §5.1 | referência correta; não reabrimos busca |
| Tamanho | 166 029 852 bytes | D-15AE §5; D-15AF §6 e §8.1 | `CONFIRMADO` |
| SHA-256 | `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd` | D-15AE §5; D-15AF §6 e §8.1 | `CONFIRMADO` |
| Revisão | `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` | D-15AE §5; D-15AF §6 e §8.1 | `CONFIRMADO` |
| Repositório de origem | `EleutherAI/pythia-70m-deduped` | D-15AE §5; D-15AF §6 | `CONFIRMADO` |

Não procuramos novos arquivos, não baixamos checkpoint e não criamos fixture
substituta. A ausência atual é a registrada no D-15AE; esta auditoria não a
re-verificou no disco, por respeito à restrição da missão.

### 3.3 Classificação

- **Evidência de execução:** G0-01 a G0-06; os números são transcrições exatas do
  D-15AD.
- **Evidência histórica:** G0-10 e G0-13; corretamente qualificadas como históricas.
- **Falha por dependência externa:** G0-07 e G0-08; a causa é o fixture ausente, não
  uma regressão de parser.
- **Não executado:** G0-09; a ressalva F-07 é que os "CLI exit codes" aparecem também
  entre as 4 falhas do G0-P3, o que merece separação entre os casos v3 executados e a
  matriz dedicada de exit codes do G7.
- **Bloqueado:** G0-11 e G0-12; não há arquivo atual para medir.

A conclusão do D-15AF de que G0 é **parcial, não aceito**, é correta: o critério de
aceitação do D-15AC §9.1 inclui "o golden v3 fecha", e ele não fecha.

---

## 4. Auditoria G1

### 4.1 Fixtures, runners e contagens

| Item | D-15AF | Verificação independente | Resultado |
| --- | --- | --- | --- |
| Fixtures | 3 | 17 casos em `identity_uniqueness_cases.json`; 10 vetores em `identity_message_encoding_cases.json`; 21 casos em `identity_corpus_baseline.json` | `CONFIRMADO` |
| Linhas das fixtures | 6 360 / 81 / 333 | linhas não vazias; o conteúdo físico tem 6 361 / 82 / 334 linhas (uma linha final adicional em cada arquivo) | `CONFIRMADO` (convenção não vazia) |
| Runners | 4 (2 Rust + 2 Python) | existem e têm os hashes do D-15AD §6.1 | `CONFIRMADO` |
| Testes Rust | 8 | 6 `#[test]` em `identity_uniqueness.rs` + 2 em `identity_corpus_baseline.rs` | `CONFIRMADO` |
| Testes Python | 16 | 6 `def test_` em `test_identity_uniqueness.py` + 2 em `test_identity_corpus_baseline.py` + 8 históricos | `CONFIRMADO` |
| AC1 | 7/7 | sete grupos da AC1 mapeados em G01–G17 | `CONFIRMADO` |
| D6-B | 21/21; 8 aceitos / 13 rejeitados | `identity_corpus_baseline.json` contém 21 casos: 8 `accept`, 13 `reject`; 19 embutidos + 2 standalone | `CONFIRMADO` |
| Divergências | 6 | `divergences` tem exatamente 6 entradas: G05b/v2/veredito, G02/v2/mensagem, G04/v3/mensagem, G05b/v1/mensagem, G13/v2/mensagem, G11/v1/mensagem | `CONFIRMADO` |
| Alvos D4 | G01/G02/G08/G09/G13/G14 | o fixture registra target nesses seis casos, com v1/v2 conforme o D-15AD | `CONFIRMADO` |

As contagens de linhas das fixtures no D-15AD/D-15AF são contagens de linhas não
vazias. O conteúdo físico tem uma linha final adicional em cada arquivo; a diferença é
de convenção, não de conteúdo. A contagem "Linhas do corpo: 297" do Anexo A segue a
mesma convenção; a ficha, porém, tem também o erro de bytes/hash registrado em F-03.

### 4.2 As seis divergências, comparação literal

| Caso | Versão | Tipo | Texto no D-15AD §7.1 | Texto no D-15AF §5 | Fidelidade |
| --- | --- | --- | --- | --- | :---: |
| G05b | v2 | veredito | "Rust aceita; Python rejeita. Rust descarta a entrada sem orientação/roles antes do bridge v1; Python valida a evidência duplicada. R-2b conhecido." | idêntico | literal |
| G02 | v2 | mensagem | "Rust: names another manifest entry; Python: is declared more than once. Mesmo veredito R." | idêntico | literal |
| G04 | v3 | mensagem | "Rust: collides with the name or another alias of this entry; Python: already belongs to. O parser Python declara o conjunto local, mas não o alimenta, e cai no dono global. Mesmo código e veredito." | idêntico | literal |
| G05b | v1 | mensagem | "Rust: appears twice in role_evidence; Python: states neither weight_orientation nor tensor_role. Mesmo veredito R." | idêntico | literal |
| G13 | v2 | mensagem | "Rust: names another manifest entry; Python: is declared more than once. Mesmo veredito R." | idêntico | literal |
| G11 | v1 | mensagem | "Rust: declares the same tensor twice; Python: declares it twice. Mesmo veredito R." | idêntico | literal |

A fixture `identity_uniqueness_cases.json` contém as seis entradas e as mensagens
completas por dialeto; a leitura confirma os mesmos casos, versões e tipos. Não há
sétima divergência semântica: a diferença de aspas (`Debug`/`repr`) é uma diferença de
apresentação, registrada em `message_dialect_note`, e o D-15AF a mantém separada das
seis, sem numerá-la como sétima. A classificação `G1-09: PARTIAL_EVIDENCE` é correta:
não existe paridade integral.

### 4.3 Estado G1

O D-15AF classifica G1 como `COMPLETE_WITH_RECORDED_DIVERGENCES`. A auditoria confirma:
G1 está completo no escopo autorizado, com 3 fixtures, 4 runners, 8 testes Rust, 16
testes Python, 7/7 AC1, 21/21 D6-B e 6 divergências registradas. A palavra
"reproduzidas" no D-15AF deve ser lida como reprodução **documental** (transcrição e
conferência), não como reexecução de testes; o próprio D-15AF §9.1 declara que nenhum
teste foi executado. Isso é registrado em F-05.

---

## 5. Decisões e gates

### 5.1 As seis decisões do proprietário

| Seq. | ID original | D-15AA / D-15Z rev. 01 | D-15AF | Auditoria |
| --- | --- | --- | --- | --- |
| D1 | `D1-A` | aprovada; execução e implementação `NOT_AUTHORIZED`; R-2c `OPEN` | preservada | `CONFIRMADO` |
| D2 | `DEC-INTRA` / `INTRA-3` | aprovada; sem mudança de runtime; R-2b `OPEN` | preservada | `CONFIRMADO` |
| D3 | `D4` — template | aprovada; template literal; código `v3.schema.duplicate_alias`; texto não executado | preservada, com ressalva de envelope | `CONFIRMADO_COM_RESSALVA` (F-01) |
| D4 | `CONV-EQUIV` | aprovada; somente `T15-C1`; sem conversor de produção | preservada | `CONFIRMADO` |
| D5 | `R-2a` — alternativa A | aprovada; self-alias v1 preservado; R-2a `OPEN` | preservada | `CONFIRMADO` |
| D6 | `D6-B` | aprovada; execução `NOT_AUTHORIZED` na D-15AA; executada em leitura na D-15AB | preservada com a distinção | `CONFIRMADO` |

O template literal está correto:

```text
alias "<alias>" of "<alias_entry>" names the canonical tensor "<canonical_entry>"; one name belongs to one parameter
```

A ressalva F-01 é que o D-15AF §7 descreve a decisão D3 como "mensagem sem
`{alias_entry}: `", enquanto o D-15AC §4.4 e §9.3 tratam o envelope como a decisão
pendente `OD-01`, com recomendação de mensagem inteira sem prefixo, mas sem decisão
tomada. O próprio D-15AF §8.2 exige `OD-01` resolvida antes de G2, o que preserva a
condição; a contradição é de redação da matriz de decisões, não de estado operacional.

### 5.2 Estados preservados

| Item | Estado no D-15AF | Auditoria |
| --- | --- | --- |
| R-2 | `OPEN` | `CONFIRMADO` |
| R-2a | `OPEN` (alternativa A aprovada, residual preservado) | `CONFIRMADO` |
| R-2b | `OPEN` | `CONFIRMADO` |
| R-2c | `OPEN` | `CONFIRMADO` |
| B3.6 | `BLOCKED` | `CONFIRMADO` |
| Implementação de produção | `NOT_AUTHORIZED` | `CONFIRMADO` |
| G2–G9 | `NOT_EXECUTED` | `CONFIRMADO` |
| D6-B rerun | depende de autorização futura | `CONFIRMADO` |

Nenhuma decisão foi reaberta. Nenhuma autorização foi ampliada. O D-15AF não declara
R-2 fechada nem B3.6 liberada.

### 5.3 Retomada de G0

O D-15AF §8.1 exige, corretamente:

1. arquivo `model.safetensors` presente e legível no caminho declarado, com diretório
   pai existente;
2. SHA-256 exato `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`;
3. tamanho exato `166 029 852` bytes;
4. proveniência e revisão `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c` documentadas;
5. testes afetados executados com o artefato real, sem fixture sintética e sem ajuste
   de expectativas;
6. autorização específica para a reexecução.

A auditoria confirma os seis elementos. O D-15AF não promove G0 a `PASS` e mantém
`BLOCKED_EXTERNAL_FIXTURE`.

### 5.4 Retomada de G2

O D-15AF §8.2 exige:

1. revisão completa de G0/G1 após G0 fechar;
2. reconciliação documentada das seis divergências ou decisão explícita de preservá-las
   como residual;
3. verificação dos critérios e dependências do D-15AC §9.3 e §11.2, em especial
   `G1 aceito`, `OD-01` resolvida e os arquivos nomeados;
4. autorização explícita do proprietário, nomeando gate e escopo;
5. baseline sem alteração pendente de código/fixture.

A auditoria confirma os cinco elementos. O D-15AF não libera G2 automaticamente e
mantém G2–G9 `NOT_EXECUTED`.

### 5.5 B3.6

O D-15AF §8.3 mantém B3.6 `BLOCKED` e exige fechamento formal e autorização específica.
A recomendação do D-15AC é não liberar B3.6. A palavra "contraditória" aplicada a
`OD-10` não tem apoio no D-15AC; isso é registrado em F-02, sem alterar o estado.

---

## 6. Achados

### 6.1 Resumo

| ID | Severidade | Local | Assunto | Correção |
| --- | --- | --- | --- | --- |
| F-01 | Moderada | D-15AF §7, linha D3 | "mensagem sem `{alias_entry}: `" apresentada como decisão, mas `OD-01` está pendente no D-15AC | qualificar como interpretação sujeita a `OD-01` |
| F-02 | Baixa | D-15AF §8.3 | "OD-10 contraditória" sem apoio | remover "contraditória"; registrar que `OD-10` não foi tomada |
| F-03 | Moderada | D-15AF Anexo A | ficha registra 20 364 B e hash `b990d283…`; o corpo tem 20 791 B e hash `b484dae7…` | corrigir bytes/hash; rotular 297 como linhas não vazias |
| F-04 | Baixa | D-15AF Anexo A | "Fontes efetivamente consultadas" omite seções usadas (D-15AD §2.3 e §4.1; D-15AC §4.4/§11.3) | completar a lista |
| F-05 | Baixa | D-15AF §5, G1-08 e §10.1 | "reproduzidas" pode sugerir reexecução de testes | usar "transcritas/reproduzidas documentalmente" |
| F-06 | Baixa | D-15AF §6 | "P0-4R (167 MB)" arredonda o valor exato de 166 029 852 B | usar o valor exato ou "≈167 MB" |
| F-07 | Baixa | D-15AF §3 G0-09 e §4.2 | exit codes aparecem como não executados, mas 4 falhas do G0-P3 incluem "CLI exit codes" | separar casos v3 executados da matriz G7 |
| F-08 | Baixa | D-15AF §1.2 e §2 | "nenhum predecessor foi editado" não é criptograficamente provável para D-15AD/D-15AE | declarar a limitação de âncora |
| F-09 | Baixa | D-15AF §4, G1-07 | o resultado 21/21 e 8/13 é do D-15AB; G1 apenas o reexecuta | declarar a proveniência cruzada |

### 6.2 Detalhamento

#### F-01 — Envelope do template D4 versus `OD-01` (moderada)

- **Referência:** D-15AF §7, tabela de decisões, linha D3, coluna "Decisão":
  "mensagem sem `{alias_entry}: `; código `v3.schema.duplicate_alias`".
- **Evidência:** D-15AA §4.3 aprova o template literal, que começa em `alias "…"` e não
  contém prefixo. D-15AC §4.4 diz que o plano **interpreta** "exato" como mensagem
  inteira sem prefixo e que, se o proprietário pretendia o envelope `{alias_entry}: `,
  isso é a decisão pendente `OD-01`, a ser resolvida antes de G2. D-15AC §11.3 lista
  `OD-01` como pendente e afirma que nenhuma dessas decisões foi tomada. O próprio
  D-15AF §8.2 exige `OD-01` resolvida antes de G2.
- **Impacto:** a matriz de decisões pode ser lida como se o envelope já estivesse
  decidido, ampliando D3. A conseqüência operacional está preservada em §8.2, mas a
  redação de §7 fica internamente inconsistente.
- **Correção necessária:** substituir a descrição por "template literal aprovado;
  envelope com/sem prefixo pendente de `OD-01`", ou remeter explicitamente a §8.2.
  Não é necessário reabrir D3; é errata de redação.

#### F-02 — "OD-10 contraditória" (baixa)

- **Referência:** D-15AF §8.3.
- **Evidência:** D-15AC §11.3, `OD-10`: "Liberar B3.6? | Não; B3.6 continua `BLOCKED`
  e exige etapa própria." O documento não chama `OD-10` de contraditória e afirma que
  nenhuma decisão pendente foi tomada.
- **Impacto:** caracterização sem apoio, que pode confundir a razão pela qual B3.6
  segue bloqueada.
- **Correção necessária:** trocar por "`OD-10` não foi tomada; a recomendação é não
  liberar B3.6".

#### F-03 — Ficha de integridade do corpo incorreta (moderada)

- **Referência:** D-15AF Anexo A, campos "Bytes do corpo (todo o texto acima deste
  anexo)" e "SHA-256 do corpo".
- **Evidência:** medição byte a byte do arquivo: o marcador `\n---\n\n## Anexo A`
  começa no byte 20 791 (índice de caractere 20 364). O corpo tem, portanto, **20 791
  bytes**, 377 linhas de conteúdo e 297 linhas não vazias; seu SHA-256 é
  `b484dae73300b16641febd897faae28ed3d3145e2d9d277b6c007dbaf0e8c169`. Com o newline
  que antecede `---`, são 20 792 bytes e
  `b9b15e6bed814346e689416cfca3ec2e1d7867012b34641740160c984a9c6cf7`. O valor
  `b990d28302f90dbed665e75eaa0bf48fca2d07b19f868b88fe2b80de794beca6` registrado no
  anexo é o hash dos primeiros **20 364 bytes**, um corte que termina 427 bytes antes do
  fim do corpo; 20 364 é a posição em caracteres, não o tamanho em bytes. O hash
  integral do arquivo (`34e6b406…`) está correto.
- **Impacto:** a ficha de integridade não reproduz o corpo que descreve. A conclusão da
  consolidação não depende desse valor, e o hash integral permanece válido, mas a ficha
  é internamente inconsistente e não serve como verificação independente.
- **Correção necessária:** trocar por 20 791 bytes e `b484dae7…` (ou registrar
  explicitamente 20 791 B sem o newline e 20 792 B com o newline) e rotular 297 como
  linhas não vazias. A instrução "remova deste ponto até o fim" deve ser substituída por
  "os bytes anteriores ao newline que precede `---`".

#### F-04 — Lista de fontes efetivamente consultadas incompleta (baixa)

- **Referência:** D-15AF Anexo A, parágrafo "Fontes efetivamente consultadas".
- **Evidência:** a lista cita D-15AD §5–§7 e §10, mas o D-15AF também usa D-15AD §2.3
  (verificação cruzada de hashes) e §4.1 (contagens de linhas das fixtures). Cita
  D-15AC §9.1, §9.3, §11.2, §12.3 e §13, mas não §4.4/§11.3 (origem de `OD-01` e
  `OD-10`, usadas em §7 e §8) nem §1.3 (contagem T18/74); a contagem T18 também está em
  D-15AD §7.3, que está listado.
- **Impacto:** a trilha de auditoria fica incompleta; nem toda afirmação tem seção-fonte
  explícita.
- **Correção necessária:** acrescentar D-15AD §2.3 e §4.1, D-15AC §4.4/§11.3 e §1.3, e
  revisar a lista contra as citações efetivas.

#### F-05 — "Reproduzidas" pode sugerir execução (baixa)

- **Referência:** D-15AF §5, G1-08 e §10.1.
- **Evidência:** o D-15AF §9.1 declara que nenhum teste foi executado; as seis
  divergências foram transcritas do D-15AD §7.1 e conferidas contra o array
  `divergences` da fixture. Não houve reexecução de Rust/Python nesta etapa.
- **Impacto:** leitor pode confundir reprodução documental com reprodução
  experimental, contrariando a distinção exigida entre auditoria documental e execução.
- **Correção necessária:** usar "transcritas e conferidas documentalmente" ou
  "reproduzidas documentalmente".

#### F-06 — "P0-4R (167 MB)" (baixa)

- **Referência:** D-15AF §6, linha "Uso documentado".
- **Evidência:** D-15AE §6.1 registra o uso do arquivo de 166 029 852 B; o D-15AF usa
  166 029 852 B em §6 (download) e §8.1, mas "167 MB" na linha de uso.
- **Impacto:** perda de precisão em uma cadeia de proveniência que, fora isso, é exata.
- **Correção necessária:** usar "166 029 852 B" ou "≈167 MB".

#### F-07 — Exit codes entre G0-06/G0-07 e G0-09 (baixa)

- **Referência:** D-15AF §3, G0-09, e §4.2.
- **Evidência:** D-15AD G0-P3 lista 4 falhas, incluindo "CLI exit codes", e diz que as
  quatro falhas apontam para o fixture ausente. D-15AD §5.4 lista "exit codes de CLI:
  G7" entre os não executados. O D-15AF reproduz ambos sem separar os casos v3 que
  rodaram dos testes dedicados de exit code do G7.
- **Impacto:** a matriz pode sugerir que nenhum teste de exit code rodou, quando os
  casos v3 rodaram e falharam por dependência externa; a matriz dedicada do G7
  permanece não executada.
- **Correção necessária:** separar "casos v3 de exit code: executados, falharam pelo
  fixture (G0-06/G0-07)" de "matriz dedicada de exit codes: `NOT_EXECUTED` (G7)".

#### F-08 — Não-alteração de D-15AD/D-15AE sem âncora anterior (baixa)

- **Referência:** D-15AF §1.2 ("Nenhum predecessor foi editado") e §2.
- **Evidência:** D-15AC, D-15AB, D-15AA e D-15Z rev. 01 têm hashes registrados em
  documentos anteriores e conferem. D-15AD e D-15AE são arquivos não rastreados, e a
  primeira medição de seus hashes é a do próprio D-15AF; não há âncora anterior
  independente. A cadeia de contagens 96 → 104 → 105 → 106 é coerente, mas não prova
  criptograficamente a não-alteração.
- **Impacto:** a afirmação é mais forte do que a evidência disponível. Não há indício de
  edição, mas a prova é de consistência, não de hash anterior.
- **Correção necessária:** declarar "nenhuma alteração detectada; D-15AD e D-15AE não
  têm âncora de hash anterior, então a não-alteração é inferida por consistência".

#### F-09 — Proveniência do 21/21 D6-B (baixa)

- **Referência:** D-15AF §4, linha G1-07.
- **Evidência:** o resultado "8 aceitos / 13 rejeitados; 21/21" é a tabela do D-15AB
  (`21 manifests | 8 A / 13 R | 8 A / 13 R | 21/21`). O G1 apenas reexecuta os 21 casos
  embutidos no `identity_corpus_baseline.json`; os comandos G1-R/G1-P registram 2+6
  testes Rust e 16 testes Python, sem publicar uma tabela 21/21 própria. A classificação
  `PASS_EVIDENCE` é sustentável porque o runner G1 reexecuta o corpus, mas a origem do
  número é o D-15AB.
- **Impacto:** baixo; pode sugerir que G1 produziu uma reconciliação independente dos 21
  manifests, quando produziu uma reexecução do corpus já reconciliado.
- **Correção necessária:** declarar "21/21 conforme D-15AB, reexecutado pelos runners
  G1".

### 6.3 Observações herdadas das fontes (não contam como achados contra o D-15AF)

- O D-15AD §7.2 diz que "v3 rejeita self e intra"; a matriz G07 mostra que o v3 aceita
  self derivado. A afirmação é uma simplificação da fonte, reproduzida pelo D-15AF; a
  matriz corrige a leitura caso a caso.
- As contagens de linhas das fixtures (6 360 / 81 / 333) são de linhas não vazias; o
  conteúdo físico tem uma linha final adicional. O D-15AF reproduz a convenção da fonte.
- T17 (6/9) é uma contagem documental do D-15AC/D-15AD, não uma rederivação; o D-15AF
  declara corretamente que T17 não foi rederivado.

---

## 7. Veredito

**`PASS_WITH_RESTRICTIONS`**

A consolidação D-15AF é substancialmente fiel às seis fontes:

- os seis documentos existem, têm os tamanhos e hashes registrados, e quatro deles têm
  âncoras independentes que fecham;
- os sete artefatos G1 e a fixture histórica conferem byte a byte com o D-15AD §6.1;
- todos os valores das matrizes G0 e G1 conferem com o D-15AD/D-15AB;
- as seis divergências estão literais, e a diferença de aspas não foi convertida em
  sétima divergência;
- as seis decisões estão preservadas, sem reabertura ou ampliação de autorização;
- R-2, R-2a, R-2b e R-2c permanecem `OPEN`; B3.6 permanece `BLOCKED`; implementação
  permanece `NOT_AUTHORIZED`; G2–G9 permanecem `NOT_EXECUTED`.

As restrições são documentais: F-01 (envelope D4/`OD-01`) e F-03 (ficha de integridade
do corpo) exigem errata; F-02 e F-04 a F-09 exigem ajustes de precisão, rastreabilidade
e distinção entre reprodução documental e execução. Nenhum achado altera um valor de
gate, promove G0, fecha R-2, libera B3.6 ou autoriza implementação. Por isso o veredito
é `PASS_WITH_RESTRICTIONS`, e não `PASS` nem `CHANGES_REQUIRED`: a consolidação pode ser
aceita como base documental, com errata registrada, sem reexecução de G0–G9.

O que **não** foi confirmado por esta auditoria:

- a disponibilidade atual do checkpoint no disco (não reabrimos a busca, por
  restrição);
- a não-alteração criptográfica de D-15AD/D-15AE (não há âncora anterior);
- a execução dos testes de G0/G1 (esta etapa é documental).

---

## 8. Distinção entre auditoria documental e execução

Esta etapa foi exclusivamente documental. Foram feitas apenas leituras, medições de
hash, parsing de JSON e contagens de testes por inspeção textual. Não houve:

- execução de `cargo test`, `pytest`, CLI, build, fuzz ou benchmark;
- download de modelo ou dependência;
- criação de fixture sintética;
- busca de novos arquivos do checkpoint;
- alteração de código, fixture, runner, teste, workflow ou predecessor;
- `git add`, commit, push, merge, rebase, tag, release ou deploy;
- operação remota.

Os resultados de G0/G1 citados são os registrados no D-15AD/D-15AB, não reexecutados
nesta auditoria. A conferência de hashes, contagens de casos e contagens de testes foi
feita sobre os arquivos existentes.

---

## 9. Limitações

1. A ausência atual do checkpoint não foi re-verificada no disco; a conclusão de
   indisponibilidade é a do D-15AE, aceita como evidência documental.
2. D-15AD e D-15AE não têm hash registrado em documento anterior; a não-alteração é
   inferida por consistência, não provada por âncora criptográfica.
3. As contagens de linhas usam a convenção de linhas não vazias em alguns pontos e
   linhas físicas em outros; o relatório explicita as duas quando necessário.
4. O hash do corpo registrado no Anexo A do D-15AF não corresponde ao corpo; a medição
   correta é a de F-03 (20 791 bytes, `b484dae7…`).
5. Esta auditoria não substitui G8 do plano D-15AC; é uma auditoria documental
   independente do D-15AF, não a auditoria de implementação da R-2.
6. Não foram consultados journal forense, Lixeira de sistema ou logs de eventos; a
   cadeia de proveniência é a dos registros locais acessíveis.
7. Um arquivo não pode conter o hash integral de si mesmo; o hash do D-15AG é medido
   após a última edição e informado no encerramento.

---

## 10. Estado final

| Item | Valor |
| --- | --- |
| Repositório | `C:/Users/lucas/HPSI` |
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` (inalterado) |
| Staged | 0 |
| Rastreados modificados | 0 |
| Não rastreados | 107 (106 + este relatório) |
| Stash | 0 |
| Relatório novo | `docs/audits/2026-12-05-hpsi-d15ag-independent-d15af-audit.md` |
| Bytes do D-15AG | medido após a última edição; informado no encerramento |
| Linhas do D-15AG | medido após a última edição; informado no encerramento |
| SHA-256 integral do D-15AG | medido após a última edição; informado no encerramento |
| Commit criado | NÃO |
| Operação remota | NENHUMA |

Operações executadas nesta auditoria: `git rev-parse`, `git status`, `git stash list`,
`Get-Item`, `Get-FileHash`, `Get-Content`, `ConvertFrom-Json`, `Select-String` e leitura
de arquivos (incluindo busca byte a byte do marcador do Anexo A). Nenhuma operação de
escrita além deste relatório. Nenhum teste, build, download ou comando destrutivo.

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
