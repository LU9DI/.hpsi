# B2.4 — Imutabilidade, TOCTOU e ciclo de vida do `MaskSet`

**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
**HEAD-base exigido:** `2883d39aa6b36ba05e6b88bb334aa662b1331146`
**HEAD inicial observado:** `2883d39aa6b36ba05e6b88bb334aa662b1331146` — idêntico
**HEAD final do código:** `6c3c569` · **HEAD final do repositório:** este commit de documentação
**Relatórios de referência:** P0-4S (`2026-11-18-hpsi-p04s-…`, 884 linhas), B2.1
(`2026-11-19-hpsi-b21-cpu-lookup.md`), B2.2 (`2026-11-19-hpsi-b22-differential-validation.md`),
B2.3 (`2026-11-19-hpsi-b23-mask-validation-consumption.md`)
**Veredito:** `B2_4_PASS` (§15)

GPT-NeoX permanece `UNSUPPORTED`. B2.5 e B2.6 não foram iniciados. O kernel de B2.1 não foi
tocado.

---

## 0. Resumo

B2.3 provou que uma máscara é validada antes de ser lida. B2.4 perguntou outra coisa: **depois
que o conjunto existe, alguma coisa que aconteça ao container pode mudar o que um consumidor
recebe?**

A resposta medida é: sim, e o código de B2.3 não garantia isso por construção. `MaskSet` não
guardava byte nenhum, e `read_window` reabria o caminho lógico a cada chamada:

| Fase | Leitura da origem (antes) |
| --- | --- |
| digest do plano `source` do v3 | 64 leituras de 64 KiB = 4 MiB por máscara |
| varredura do predicado v3 | 2 048 leituras de 2 048 B = 4 MiB por máscara |
| digest da camada de máscara | **0** — reaproveitava o digest em cache do v3, de *outra* leitura |
| varredura do triângulo da camada de máscara | 2 048 leituras de 2 048 B = 4 MiB por máscara |
| janela completa consumida | 64 leituras de 64 KiB = 4 MiB por máscara |

O digest confiado, as linhas varridas e os bytes entregues ao consumidor vinham de **três
conjuntos de leituras diferentes** de um arquivo que ninguém mantinha parado. `FileSource` lê
com `pread`/`seek_read`, então cada leitura devolve o que o arquivo contém naquele instante.

Uma descoberta decide a classificação da ameaça, e ela é registrada aqui antes de qualquer
conclusão: **substituir o conteúdo não permitia aceitar bytes diferentes dos validados.** O
predicado `causal_mask_tril` é total e injetivo para um lado fixo — `check_pattern` exige
exatamente `1` em `column <= row` e exatamente `0` acima, então existe uma única sequência de
bytes por lado que o satisfaz. Enumeração exaustiva para lado 4 (§5, caso H): 65 536
candidatos, **1** conforme. Para lado 2 048 o espaço é `2^4194304` e o número de conformes
continua sendo 1. Portanto qualquer payload que passasse na checagem *era* o payload validado.

O que **não** era garantido, e é uma exploração real:

1. **Buffer parcialmente escrito.** `read_logical` escreve bloco a bloco no buffer do
   chamador. Uma falha de I/O no meio de uma janela deixa os blocos que deram certo já
   escritos e o resto obsoleto. Medido no artefato real: **2 097 152 B** escritos antes do
   erro ao truncar o arquivo, e **65 536 B** escritos antes do erro numa falha injetada no
   bloco 2 de 64. Um chamador que não confira o erro usa uma máscara em que as primeiras 32
   linhas são válidas e o resto é lixo — sobre-mascaramento silencioso, exatamente o modo de
   falha que B2.3 existe para impedir.
2. **Inconsistência entre identidade e conteúdo.** O `sha256` registrado vinha da leitura do
   v3 e a varredura vinha de outra leitura. As duas nunca podiam discordar *e* ser aceitas
   (pelo lema acima), mas o código não tinha nenhuma propriedade que garantisse isso: ela era
   um acidente do predicado atual.
3. **Ausência de ownership.** Nada no tipo dizia que os bytes consumidos eram os bytes
   validados; a garantia dependia de o chamador passar o *mesmo* `ContainerSource`, e mesmo
   assim a comparação era só de metadados (forma e span do payload), nunca de conteúdo.
4. **Nenhum limite de memória declarado**, porque não havia memória: a leitura ia ao disco a
   cada janela.

A solução implementada é a alternativa B+D de §4: `MaskSet::verify` materializa cada payload
**uma única vez** num buffer imutável que o conjunto possui (`Arc<[u8]>`), calcula o SHA-256 e
a varredura do triângulo **sobre esse mesmo buffer**, e `read_window`/`read_row` **não recebem
mais o container** — depois da verificação não existe caminho, handle nem armazenamento mutável
no caminho de consumo. A janela é provada antes de ser copiada, então ou a janela inteira é
escrita ou o buffer do chamador fica exatamente como estava, e não há mais I/O no consumo.

Custo declarado e medido: `MAX_SNAPSHOT_BYTES = 256 MiB`, decidido **antes** da primeira
alocação; Pythia-70M usa **24 MiB** (seis máscaras de 4 MiB, nunca os 29,8 MB do container).
Pico de working set no artefato real: **32,36 MiB** (era 5,32 MiB em B2.3). As leituras do gate
não mudam — a camada de máscara lê os mesmos 4 MiB por máscara, antes em 2 048 chamadas de
linha e agora em 64 chamadas de bloco; o acréscimo é um SHA-256 sobre 24 MiB, medido em
**+112 ms** de mediana sobre a verificação v3 na mesma execução.

---

## 1. Pré-check e preservação

| Verificação | Comando | Resultado |
| --- | --- | --- |
| Repositório | `git rev-parse --show-toplevel` | `C:/Users/lucas/HPSI` |
| Branch | `git rev-parse --abbrev-ref HEAD` | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `git rev-parse HEAD` | `2883d39…` — igual à base exigida |
| Índice | `git diff --cached --stat` | vazio |
| Rastreados modificados | `git status --porcelain` | 0 |
| Não rastreados | `git status --porcelain` | **60** preexistentes |
| Stash | `git stash list` | vazio |
| Operações destrutivas | — | nenhuma |

Os 60 itens não rastreados foram preservados byte a byte. Conferência ao final: o conjunto é
idêntico ao inicial a menos do diretório de scratch desta fase (§13.3) —
`diff` entre `git status --porcelain | grep '^??'`, filtrado por `phaseB24`, e a lista inicial
não produziu diferença. Nenhum item foi movido, reescrito, renomeado ou removido.

Documentos lidos antes de qualquer código: P0-4S (884 linhas, com atenção a §3.3–§3.7, §8 e
portão 3), B2.1 (477), B2.2 (420), B2.3 (564). Implementações lidas integralmente:
`crates/hpsi-ops/src/attention_mask.rs`, `crates/hpsi-format/src/source.rs` (`FileSource`,
`MemorySource`, `RandomAccessSource`), `crates/hpsi-format/src/reader.rs` (abertura, diretório
de tensores, blocos), `crates/hpsi-ops/src/orientation/manifest_v3/container.rs`
(`ContainerSource`, `Artifact`, `digest`, `read_logical`, `read_payload`, `identity`),
`planes.rs`, `crates/hpsi-ops/examples/mask_evidence.rs`,
`crates/hpsi-ops/tests/attention_mask.rs`, `tests/test_attention_mask_parity.py`,
`tools/manifest_v3_container_mutate.py`. Nada foi baixado; nenhuma toolchain foi instalada.

Superfície de evidência reutilizada, aberta em modo leitura:
`.tmp-phase4/phaseV3R/pythia94.hpsi` (29 844 284 B),
`tests/fixtures/manifest_v3/real-pythia70m/{manifest-v3.json,config.json}`,
`tests/fixtures/manifest_v3/container/containers/bound.hpsi`.

---

## 2. Objetivo e escopo

Determinar se existe janela TOCTOU entre (a) a verificação estrutural do container, (b) a
validação do manifesto v3 e dos hashes, (c) a validação semântica das máscaras, (d) a criação
do `MaskSet` e (e) o consumo por `read_window`/`read_row`; e provar que nenhum byte consumido
pode diferir do conteúdo efetivamente validado.

Fora de escopo, e não feito: `matvec`, runtime de inferência, loader GPT-NeoX, deduplicação de
máscaras, formato físico v0.1, contratos v1/v2, codecs novos, downloads, toolchains, B2.5,
B2.6. O kernel de B2.1 não foi tocado: nenhuma linha de `lookup` foi alterada.

---

## 3. Superfície auditada

### 3.1 A abstração de leitura, e por que um handle aberto não é uma garantia

```rust
pub trait RandomAccessSource: Send + Sync {
    fn len(&self) -> Result<u64>;
    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> Result<()>;
}
```

`FileSource` guarda `File` + `len` e lê com `read_at` (Unix) / `seek_read` (Windows). Duas
consequências, ambas medidas:

1. **`pread` não congela conteúdo.** Um handle aberto impede que o descritor seja trocado; não
   impede que outro descritor escreva nos mesmos blocos. A alternativa A de §4 não se sustenta
   por si: manter o arquivo aberto não estabiliza nada. É por isso que a missão proíbe escolher
   A apenas porque o arquivo permanece aberto.
2. **`len` é capturado na abertura.** Um truncamento posterior não é detectado pela checagem
   `end > self.len`; só a leitura curta do sistema operacional o revela, e ela acontece
   *depois* de os primeiros blocos já terem sido copiados para o buffer do chamador.

`MemorySource` guarda `Arc<[u8]>`: é imutável e suficiente, o que mostra que a abstração já
suportava um backing imutável — o que faltava era o consumidor depender dele.

### 3.2 O caminho de B2.3, em ordem

`MaskSet::verify(document, container, config, expected)` → `parse` → `verify_container`
(quatro planos, `BindingMode::Required`) → `assemble`:

1. `check_entry`: classe `mask`, `U8`, rank 4, `[1,1,side,side]`, `side <= MAX_MASK_SIDE`,
   predicado `causal_mask_tril` sem `base`/`dim`, `layer.index` presente, `sha256` de 64 dígitos;
2. `container_identity`: código de codec RAW, dtype e forma do artefato, bytes lógicos iguais a
   `side*side`, span de payload, `tensor_id`/`first_block`/`block_count` únicos;
3. `container.digest(name)` → **leitura nº 1** (streaming de 64 KiB);
4. `scan_mask` → **leituras nº 2..2049** (uma linha por chamada);
5. `MaskIdentity` montada com o digest do passo 3 e o `ones` do passo 4.

E o consumo: `read_window` revalidava o artefato (forma e span, **metadados**, não conteúdo),
fazia `read_logical` direto no buffer do chamador e só então revalidava o triângulo das linhas.

### 3.3 Os três achados estruturais

| # | Achado | Evidência |
| --- | --- | --- |
| 3.3.1 | O digest e a varredura de B2.3 são **duas leituras**: o `sha256` registrado não descreve os bytes que foram varridos | probe A: v3 isolado faz 1 leitura de digest + 2 048 de linha; a camada de máscara faz 2 048 chamadas e **0 bytes de hash** (reusa o cache `RefCell` do `ContainerSource`) |
| 3.3.2 | `read_window` **copia antes de validar**, então uma falha de I/O deixa a janela parcialmente escrita | probe D/E: 2 097 152 B e 65 536 B escritos antes do erro no artefato real |
| 3.3.3 | `MaskSet` **não possui byte nenhum**; a única ligação com os bytes validados é o par (nome, forma, span) conferido contra o `ContainerSource` que o chamador passa | `MaskSet` de B2.3 tinha só `group`, `fingerprint`, `manifest_sha256`, `side`, `masks` |

---

## 4. Auditoria de ameaças

As dez ameaças da missão e três derivadas desta auditoria — buffer parcial com origem viva,
falha de I/O durante a verificação e inconsistência entre identidade e conteúdo —, cada uma com
a classificação e a evidência reproduzível. A coluna "antes" é o comportamento de `2883d39`;
"depois" é o de `HEAD`.

Legenda de classificação: **explorável** (muda o que o consumidor recebe), **parcial**
(explorável por um chamador que ignore erro), **mitigada** (recusada de forma determinística),
**não aplicável**.

| # | Ameaça | Antes | Depois | Evidência |
| --- | --- | --- | --- | --- |
| 1 | Modificação concorrente do arquivo após a verificação | **parcial** — a revalidação do triângulo recusa bytes não triangulares (lema §5), mas a leitura passa a falhar e pode deixar buffer parcial | **mitigada** — o arquivo não participa do consumo | probe C: antes `semantics`, depois `accepted` com `bytes_equal_to_validated=true` |
| 2 | Truncamento | **parcial** — erro determinístico, com buffer parcial (32 B na fixture, 2 MiB no artefato real) | **mitigada** — irrelevante | probe D: antes `consumption` + 2 097 152 B escritos; depois `accepted`, 4 MiB iguais aos validados |
| 3 | Substituição do conteúdo por outro payload com CRC recalculado | **mitigada** pelo predicado, não por construção | **mitigada** por construção | probe H (unicidade) + teste `a_verified_set_ignores_a_substituted_payload_with_a_recomputed_crc` (o substituto passa em `verify_all()` e não é consumido) |
| 4 | Escrita concorrente em blocos ainda não consumidos | **explorável** como negação/parcial: a próxima janela relê o bloco | **mitigada** | teste `modifying_unconsumed_and_consumed_blocks_after_verification_changes_nothing` (linhas 1..7 depois da reescrita) |
| 5 | Escrita em blocos já consumidos | **mitigada** hoje (a linha já foi entregue) | **mitigada** | mesmo teste, linha 0 |
| 6 | Alteração por outro handle/processo | **parcial** — `pread` devolve o conteúdo corrente | **mitigada** | testes 1 e 2 abrem o arquivo com um segundo `File`/`fs::write` e depois leem |
| 7 | Substituição do backing storage | **explorável em princípio**: o par (forma, span) é metadado; um segundo `ContainerSource` com a mesma geometria passava a checagem e era lido | **não aplicável** — `read_window` não aceita container | assinatura de `read_window`/`read_row` (§7) |
| 8 | Mutabilidade interna compartilhada entre `MaskSet` e o leitor | **não compartilhada, mas bloqueante**: `ContainerSource::digests` é `RefCell<HashMap>`, o que torna `ContainerSource` `!Sync`; leitura concorrente exigia uma instância por thread, cada uma relendo o arquivo | **inexistente** — `MaskSet` é `Sync` (só `String`, `u64`, `Vec`, `Arc<[u8]>`) | teste `concurrent_reads_from_a_shared_set_agree_while_the_origin_is_rewritten` (8 threads × 32 leituras, 0 divergências) e probe L |
| 9 | Clones de `MaskSet` e compartilhamento de estado | **explorável**: `Clone` copiava só metadados, então dois clones dependiam do mesmo arquivo vivo | **mitigada**: clone compartilha o `Arc<[u8]>` imutável, provado por identidade de ponteiro | teste `a_clone_keeps_the_same_immutable_bytes_when_the_origin_changes`; probe K: `shares_one_allocation=true` |
| 10 | Leitura repetida de janelas/linhas após alteração da origem | **parcial**: a segunda leitura falhava depois de escrever parte do buffer | **mitigada**: idênticas | probe F: antes `second_equals_first=false`; depois `true` |
| 11 | Falhas parciais de leitura e erros de I/O | **explorável por chamador que ignora o erro**: buffer parcial com bytes válidos no início | **mitigada**: validação antes da cópia, e nenhum I/O no consumo | teste `a_window_is_validated_before_it_is_written` e `a_failed_window_leaves_the_callers_buffer_untouched`; probe E |
| 12 | Corrida entre a verificação e a criação do objeto consumível | **explorável como inconsistência** (3.3.1): identidade de uma leitura, conteúdo de outra | **mitigada**: uma leitura, um buffer, uma prova | probe A/B: antes a camada de máscara faz 2 048 chamadas e 0 bytes de hash; depois 64 chamadas e exatamente `payload_bytes` |
| 13 | Falha de I/O durante a verificação deixa conjunto parcialmente populado | **mitigada** (nenhum conjunto era construído) | **mitigada** e explícita (`MaskFailure::Origin`) | teste `an_io_failure_during_verification_produces_no_set_and_no_partial_buffer`, incluindo falha no bloco 39 de 64 do artefato real |

**Nenhuma ameaça era explorável para aceitar bytes diferentes dos validados.** Isso é um
resultado, não uma suposição: §5 dá a prova. As explorações reais eram de disponibilidade e de
buffer parcial (ameaças 1, 2, 11) e de inconsistência de evidência (12).

---

## 5. Por que substituir conteúdo nunca foi suficiente — e por que isso não bastava

`check_pattern` exige, para a linha `r` e a coluna `c`, exatamente `u8::from(c <= r)`. Não é
uma checagem de "0 ou 1": é igualdade com uma função total de `(r, c, side)`. Logo:

> **Lema.** Para um `side` fixo existe exatamente um payload de `side*side` bytes que satisfaz
> `check_pattern` em todas as linhas.

Prova exaustiva para `side = 4` (caso H da sonda, `2^16 = 65 536` candidatos): **1** conforme,
e é `tril(4)`. Para `side = 2 048` o espaço é `2^4194304` e o número de conformes continua 1,
pela mesma igualdade ponto a ponto.

Consequência: em B2.3, um byte consumido nunca podia ser *diferente e aceito*. Duas
consequências secundárias, e é aí que o desenho importava:

1. A garantia era **incidental ao predicado atual**. O dia em que a máscara for uma tendência
   aditiva (`masked_bias` em `F16`, com `-inf` acima da diagonal) ou uma máscara de padding, o
   predicado deixa de ser injetivo — mais de um payload o satisfaz — e a mesma estrutura de
   código aceitaria bytes que o digest nunca viu. B2.4 não pode depender da forma acidental do
   predicado de hoje.
2. O lema não cobre nada do que acontece **antes** da cópia nem **durante** ela: o buffer
   parcial (ameaça 11), o digest de outra leitura (12) e a ausência de ownership (3.3.3)
   continuam de pé.

A implementação, portanto, não troca o predicado por um snapshot: mantém a revalidação
linha a linha no consumo (defesa em profundidade, e o que faz a garantia valer também se um
snapshot for corrompido em memória por um bug futuro) **e** acrescenta a origem imutável que o
lema não dava.

---

## 6. Alternativas comparadas

| Critério | **A** Handle aberto | **B** Snapshot dos payloads | **C** Revalidar hash a cada consumo | **D** Tipo de origem imutável |
| --- | --- | --- | --- | --- |
| Segurança | **Não garante nada.** `pread` devolve o conteúdo corrente; um handle aberto não impede escrita por outro descritor. Só funcionaria com lock consultivo ou `O_SNAPSHOT`, não portáveis | Alta: os bytes são movidos uma vez e nunca mais relidos | Média: fecha o conteúdo, mas mantém a janela entre o hash e a cópia e não fecha o buffer parcial | Alta: o tipo é a garantia |
| Memória | 0 | 24 MiB (declarado e limitado) | 0 (revalida; não guarda) | 24 MiB |
| Custo de leitura | 4 MiB de disco por janela completa | 0 no consumo; 4 MiB por máscara na verificação (o que B2.3 já lia) | **4 MiB de leitura + SHA-256 por janela**, mesmo para 1 linha: uma linha de 2 KiB passaria a custar 4 MiB | 0 no consumo |
| Concorrência | leitura concorrente exige uma instância por thread, cada uma relendo | trivial: `Arc<[u8]>` é `Sync` | pior: cada leitura concorrente paga o hash | trivial |
| Complexidade | baixa e inútil | baixa | média e mal posicionada (custo no caminho quente) | baixa |
| Compatibilidade | nenhuma mudança | muda a assinatura de `read_window`/`read_row` | não muda assinatura | muda assinatura |

**Escolhida: B + D.** `MaskSet` é o tipo de origem imutável (D) cujo conteúdo é o snapshot (B).
C foi descartada como mecanismo primário — transformaria uma leitura de 2 KiB em 4 MiB e não
resolve o buffer parcial — mas sobrevive como a revalidação do triângulo por janela, que custa
`O(janela)` e não `O(payload)`. A foi descartada exatamente pelo motivo que a missão aponta: um
handle aberto não impede alterações concorrentes, e a evidência mostra que o caminho de leitura
não tem como distinguir "mesmo arquivo" de "mesmo conteúdo".

---

## 7. Solução implementada

`crates/hpsi-ops/src/attention_mask.rs`:

1. **Uma leitura, um buffer, uma prova.** `snapshot_payload` lê o payload inteiro uma vez
   (`side*side` bytes, com `try_reserve_exact`, e o comprimento já conferido contra
   `logical_nbytes` do artefato). O SHA-256 (`digest_hex(&payload)`) e a varredura do triângulo
   (`scan_snapshot`) são calculados **sobre esse buffer e sobre nada mais**. O digest declarado
   no documento vinculado é a autoridade: o snapshot só entra no conjunto se o seu próprio
   digest for o declarado.
2. **Ownership.** `MaskSet` ganha `payloads: Vec<Arc<[u8]>>`, um por máscara, na mesma ordem de
   `masks`. `Arc<[u8]>` é imutável, `Send + Sync`, sem `Cell`/`RefCell`/`Mutex` em lugar nenhum
   do conjunto: leituras concorrentes a partir de `&MaskSet` são seguras pelo sistema de tipos,
   não por convenção. `Clone` compartilha a alocação (contagem de referência), nunca duplica e
   nunca expõe estado mutável — provado por identidade de ponteiro no teste 7.
3. **O container sai do caminho de consumo.**

   ```rust
   pub fn read_window(&self, index: usize, start_row: u64, output: &mut [u8]) -> Result<(), MaskError>
   pub fn read_row(&self, index: usize, row: u64, output: &mut [u8]) -> Result<(), MaskError>
   ```

   Sem `&ContainerSource` não há caminho, handle nem armazenamento mutável a consultar depois da
   verificação. A checagem antiga "the container is not the artifact this mask set was verified
   against" deixa de existir porque a situação que ela tentava detectar deixou de ser
   representável.
4. **Validar antes de copiar.** A janela é recortada do snapshot (`payload.get(start..end)`,
   sem indexação direta), cada linha é provada com o seu índice absoluto, e só então
   `output.copy_from_slice(window)`. Toda recusa deixa o buffer do chamador intacto.
5. **Falha de origem é explícita.** Novo `MaskFailure::Origin` (`"origin"`): o payload não pôde
   ser lido por inteiro, então nenhum conjunto é construído. O buffer é construído, preenchido e
   só então movido para dentro do conjunto, então não existe snapshot parcial em lugar nenhum.
6. **Sem `unsafe`.** `unsafe_code = "forbid"` no workspace continua valendo; nenhum `unsafe` foi
   introduzido.
7. **Sem deduplicação.** Seis máscaras continuam seis identidades e seis snapshots — 24 MiB, não
   4 MiB com aliasing. P0-4S §3.5 permite o aliasing de leitura em RAM, mas B2.4 §9 proíbe
   deduplicação de máscaras, e a decisão de dedup é o portão 5 de P0-4S, não esta fase.

A assinatura nova tem consequência de compatibilidade, registrada em §11: dois chamadores
internos (`examples/mask_evidence.rs`, `tests/attention_mask.rs`) foram ajustados, e o exemplo
de evidência passou a reportar `snapshot_payload_bytes` e `window_payload_bytes_read = 0`.

---

## 8. Limite de memória

```rust
pub const MAX_SNAPSHOT_BYTES: u64 = 256 * 1024 * 1024;
```

Decidido **antes** da primeira alocação: `expect_snapshot_budget(side, members, name)` roda no
primeiro membro, antes de `snapshot_payload`, e recusa por `structure` com overflow checado.

O limite é sobre o payload, nunca sobre o container: um container de 29,8 MB com seis máscaras
custa 24 MiB, não 29,8 MB. A conta:

| Caso | Bytes residentes | Fração do limite |
| --- | --- | --- |
| Fixture `bound.hpsi` (2 máscaras de 8×8) | 128 B | 5·10⁻⁷ |
| Pythia-70M (6 máscaras de 2 048²) | 25 165 824 B = **24,0 MiB** | **9,4%** |
| GPT-NeoX-20B (44 camadas de 2 048²) — maior conjunto que o roadmap contempla | 184 549 376 B = 176 MiB | 68,8% |
| 65 camadas de 2 048² | 272 629 760 B = 260 MiB | recusado |
| `[1,1,1048576,1048576]` declarado | ~1 TiB | recusado antes de alocar |

`MAX_MASK_SIDE` (1 048 576) sozinho permitiria 1 TiB por máscara; o orçamento é o segundo limite,
independente, e é o que transforma "uma constante documentada" em recusa observável.

---

## 9. Testes

Todo teste é determinístico: sem `sleep`, sem asserção sobre tempo, sem corrida probabilística.
A concorrência usa threads que são *joinadas*; "outro processo" é um segundo `File::open` no
mesmo caminho; uma fonte compartilhada com o container é reescrita num ponto que o teste
escolhe; a falha de I/O é injetada por contagem de leitura, não por atraso.

| # | Exigência da missão | Teste | Resultado |
| --- | --- | --- | --- |
| 1 | validar e depois modificar o arquivo | `a_verified_set_ignores_a_later_modification_of_the_file` | janela = `tril(8)`, digest igual ao registrado |
| 2 | validar e depois truncar | `a_verified_set_ignores_a_later_truncation_of_the_file` | janela = `tril(8)` |
| 3 | substituir por outro payload com CRC recalculado | `a_verified_set_ignores_a_substituted_payload_with_a_recomputed_crc` | `verify_all()` Ok no substituto, byte consumido = validado |
| 4 | modificar blocos não consumidos | `modifying_unconsumed_and_consumed_blocks_after_verification_changes_nothing` | linhas 1..7 inalteradas |
| 5 | modificar blocos já consumidos | idem | linha 0 inalterada |
| 6 | leituras concorrentes | `concurrent_reads_from_a_shared_set_agree_while_the_origin_is_rewritten` | 8 threads × 32 leituras, 0 divergências, origem reescrita antes do join |
| 7 | clonar e tentar alterar a origem | `a_clone_keeps_the_same_immutable_bytes_when_the_origin_changes` | clones iguais; `as_ptr()` igual; `snapshot_bytes` não dobra |
| 8 | falha de leitura no meio de uma janela | `an_io_failure_during_verification_produces_no_set_and_no_partial_buffer` + `a_failure_on_a_late_block_of_a_real_mask_still_leaves_no_partial_window` | `Origin`, nenhum conjunto; falha isolada no bloco 39/64 do artefato real |
| 9 | nenhum byte alterado é consumido | `no_byte_of_a_modified_origin_reaches_a_window` | 64 sobrescritas × 8 linhas, nenhuma contém `0xFF` |
| 10 | leituras repetidas idênticas | `repeated_reads_are_identical_after_the_origin_changes` + `the_triangular_predicate_admits_exactly_one_payload_per_side` | 32 repetições idênticas; 1 de 65 536 conformes |
| 11 | falhas não expõem buffer parcial | `a_window_is_validated_before_it_is_written` + `a_failed_window_leaves_the_callers_buffer_untouched` | 3 índices × 10 linhas × 8 tamanhos: ou a janela inteira, ou `0x5A` intacto |
| 12 | memória dentro do limite declarado | `the_snapshot_is_bounded_by_the_declared_constant_and_holds_only_the_masks` + `a_snapshot_above_the_declared_bound_is_refused` (unitário) | `snapshot_bytes == 2*64`; 6×2048² aceito; 65×2048² recusado; overflow recusado |

Contagem: **18 → 20** testes unitários no módulo, **12** de integração de B2.3 (um deles
reescrito), **14** de integração novos em `attention_mask_origin.rs`, **19 → 20** de paridade
Python.

A distinção que a missão pede — alterações externas versus alterações legítimas no snapshot
interno — é explícita: os testes 1–9 mudam **só** a origem externa e exigem que o consumo não
mude; o teste 10 muda a origem externa e exige leituras idênticas; o único caminho que altera o
snapshot interno é `MaskSet::verify`, e o teste 10 do bloco §9 (`scan_snapshot`) prova que um
snapshot de comprimento errado ou com uma célula vazada é recusado com coordenada.

---

## 10. Medições

Host: Windows, `rustc` 1.85.0, `x86_64-pc-windows-msvc`, release. Artefato real de 29 844 284 B
com seis máscaras de 4 MiB. Nada aqui é portável; o que é portável são as razões.

### 10.1 Sonda de origem, antes e depois

Comandos em §12.3. `antes` = módulo de `2883d39`; `depois` = `HEAD`.

| Caso | Fixture antes | Fixture depois | Pythia antes | Pythia depois |
| --- | --- | --- | --- | --- |
| A: chamadas de leitura da camada de máscara | 8 | **1** | 2 048 | **64** |
| A: bytes lidos pela camada de máscara | 64 | 64 | 4 194 304 | 4 194 304 |
| A: bytes hasheados pela camada de máscara | 0 (cache) | **64** | 0 (cache) | **4 194 304** |
| A: leituras de uma janela completa | 1 | **0** | 64 | **0** |
| B: a leitura da camada de máscara é desonesta | `semantics` | `identity` | `semantics` | `identity` |
| C: arquivo modificado depois de verificar | `semantics` | `accepted`, bytes = validados | `semantics` | `accepted`, bytes = validados |
| D: arquivo truncado depois de verificar | `consumption`, 32 B parciais | `accepted`, 64 B = validados | `consumption`, 2 097 152 B parciais | `accepted`, 4 MiB = validados |
| E: falha de I/O no meio da janela | `consumption`, 0 B escritos (1 bloco) | `accepted`, = validados | `consumption`, 65 536 B parciais | `accepted`, = validados |
| F: leituras repetidas depois da mudança | não idênticas | **idênticas** | não idênticas | **idênticas** |
| H: payloads triangulares de lado 4 | 1 de 65 536 | 1 de 65 536 | — | — |
| J: digest do snapshot = `sha256` registrado | (sonda não tinha o caso) | **true** | — | **true** |
| K: clone compartilha uma alocação | — | **true** | — | **true** |
| L: 8 threads × 16 leituras | — | 0 divergências | — | 0 divergências |

Os casos J, K e L foram acrescentados à sonda junto com a implementação, porque antes não havia
snapshot para medir; os casos A–I rodaram nas duas versões.

### 10.2 Memória

Pico de working set por `GetProcessMemoryInfo` com polling, mediana de 5 execuções,
`mask_evidence --file-backed` sobre o artefato real:

| Versão | Pico | Δ |
| --- | --- | --- |
| B2.3 (citado de §11.1 do relatório de B2.3, mesmo host e mesmo artefato) | 5,32 MiB | — |
| B2.4 | **32,36 MiB** (33 931 264 B; 5 execuções: 33 914 880 / 33 931 264 ×4) | +27,0 MiB |

Decomposição: 24,0 MiB de snapshot + ~8,4 MiB do verificador v3, do documento, do JSON de
evidência e do alocador. O snapshot é o custo, e é o custo que a missão autoriza desde que
declarado e limitado.

### 10.3 Tempo

`mask_evidence --file-backed`, 5 execuções, mediana:

| Fase | Mediana | min–max |
| --- | --- | --- |
| `verify_container` isolado | 648 ms | 626–768 ms |
| `MaskSet::verify` (inclui a verificação v3 de novo) | 858 ms | 706–900 ms |
| **delta da camada de máscara** | **112 ms** | 57–223 ms |
| 18 janelas de evidência (122 880 B) | 12,3 ms | 11,0–15,2 ms |
| parede do processo | 1 502 ms | 1 354–1 626 ms |

O delta de 112 ms é um SHA-256 sobre 24 MiB mais a cópia de 24 MiB e a varredura do triângulo,
que B2.3 também fazia. **As leituras não aumentaram**: dentro de `MaskSet::verify` são
50 331 756 B (~48 MiB) — 24 MiB da passagem do predicado do v3 (o digest está em cache) mais
24 MiB do snapshot; B2.3 lia 24 MiB de predicado e 24 MiB de varredura linha a linha. A
granularidade mudou (2 048 chamadas de linha → 64 chamadas de bloco), a quantidade não.

As janelas ficaram **mais lentas** (5,9 → 12,3 ms na mesma carga de 18 janelas), e a causa
provável é a localidade: 122 880 B lidos de um buffer residente de 24 MiB disputam cache, enquanto
antes eram 122 880 B contíguos lidos do arquivo. O custo absoluto é 0,7 ms por janela, e a janela
deixa de fazer I/O.

### 10.4 Separação medido / estimado / teórico

- **Medido:** todos os números de §10.1–§10.3, os bytes e chamadas de leitura, o pico de working
  set, os tempos, a unicidade do lema para lado 4.
- **Estimado:** o pico para 44 camadas (176 MiB de snapshot + ~8 MiB de verificador).
- **Teórico:** a unicidade do predicado para lado 2 048 (igualdade ponto a ponto, não enumerável).

---

## 11. Paridade Rust/Python

A abstração de consumo **faz** parte do contrato espelhado — `tests/test_attention_mask_parity.py`
compara as janelas emitidas por `mask_evidence` contra o payload relido por um leitor de
container independente em Python — então a referência foi atualizada, e só no que o espelho
alcança:

| Item | Antes | Depois |
| --- | --- | --- |
| `window_payload_bytes_read` | `sum(rows * side)` | **0** (a janela não lê o container) |
| `snapshot_payload_bytes` | não existia | `sum(side*side)` por máscara |
| bytes da janela | = payload nas linhas | **inalterado** — o contrato espelhado é o byte |
| `mask_verify_payload_bytes_read` | 48 MiB | 48 MiB |

Novo teste `test_the_window_origin_is_the_snapshot_and_not_the_container` afirma exatamente o
que o espelho pode afirmar: a contagem é 0, o residente é a soma dos payloads, e os bytes
continuam sendo os do container, rederivados por um leitor independente.

**Diferenças inevitáveis, registradas em vez de fingidas** (também no cabeçalho do arquivo
Python): ownership, empréstimo e concorrência são do Rust. CPython não tem modelo de ownership
para espelhar `Arc<[u8]>` contra `&mut [u8]`; imutabilidade de `bytes` em Python é convenção de
outro nível, e o driver Python só vê o JSON que o exemplo Rust emite. O que o Python verifica é
o **resultado** (bytes e contagem), nunca o mecanismo. Não há teste Python que afirme "o
snapshot é imutável", porque esse teste seria uma encenação.

Nenhum dos 74 casos dourados foi tocado: `python tools/manifest_v3_suite.py --check` →
`casos: 74; falhas: 0`.

---

## 12. Gates executados

### 12.1 Comandos e resultados

| Gate | Comando | Resultado |
| --- | --- | --- |
| Unitários do módulo | `cargo test -p hpsi-ops --lib attention_mask` | 20 passed |
| Integração B2.3 | `cargo test -p hpsi-ops --test attention_mask` | 12 passed |
| Integração B2.4 | `cargo test -p hpsi-ops --test attention_mask_origin` | 14 passed |
| Workspace Rust | `cargo test --workspace` | **494 passed, 0 failed, 1 ignored** |
| Suíte Python | `python -m pytest tests -q` | **753 passed** |
| Casos dourados | `python tools/manifest_v3_suite.py --check` | **casos: 74; falhas: 0** |
| Lint | `cargo clippy --workspace --all-targets` | 0 warnings |
| Formatação | `cargo fmt --all --check` | limpo |
| `unsafe` | `Cargo.toml` → `unsafe_code = "forbid"` | inalterado; nenhum `unsafe` novo |
| CLI, manifesto v3 | `hpsi manifest-verify tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json --container .tmp-phase4/phaseV3R/pythia94.hpsi --config …/config.json` | exit 0, `violacoes=0 achados=0`, `identidade: recomputada=68 declarada=26` |
| CLI, integridade | `hpsi verify .tmp-phase4/phaseV3R/pythia94.hpsi` | exit 0 |

Baseline de B2.3: 478 Rust, 752 Python, 74 dourados. Delta: **+16 Rust** (2 unitários +
14 de integração), **+1 Python**, 74 inalterado. Nenhum teste preexistente mudou de resultado
além do `a_window_reads_only_the_rows_it_returns` de B2.3, reescrito como
`a_window_is_served_from_the_verified_snapshot_and_costs_no_container_read` porque a propriedade
que ele afirmava ("uma janela custa uma janela") deixou de ser verdadeira: uma janela custa zero
leitura de container.

### 12.2 Gate de lint atrasado

`cargo fmt --check` e `clippy` não estavam limpos quando o commit de implementação e o de testes
foram fechados. Como a missão proíbe `rebase`, a normalização virou um commit próprio
(`6c3c569`), sem mudança de comportamento, em vez de ser diluída no relatório.

### 12.3 Reprodução da evidência da sonda

```bash
# depois (HEAD)
cargo run --release -p hpsi-ops --example mask_origin_probe -- \
  --document tests/fixtures/manifest_v3/container/documents/manifest-clean.json \
  --container tests/fixtures/manifest_v3/container/containers/bound.hpsi \
  --config tests/fixtures/manifest_v3/container/documents/config.json --expected 2

cargo run --release -p hpsi-ops --example mask_origin_probe -- \
  --document tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json \
  --container .tmp-phase4/phaseV3R/pythia94.hpsi \
  --config tests/fixtures/manifest_v3/real-pythia70m/config.json --expected 6
```

Para os números "antes", no commit `232dae0` (sonda) com o módulo de `2883d39`:

```bash
git checkout 2883d39 -- crates/hpsi-ops/src/attention_mask.rs
# mesmos quatro comandos acima
```

Saídas preservadas em `.tmp-phase4/phaseB24/probe-{fixture,pythia}-{before,after}.json`
(não rastreado, §13.3). A sonda nunca escreve em nada rastreado; as cópias temporárias do
container vão para `%TEMP%` e são removidas por ela mesma.

---

## 13. Git

### 13.1 SHA

- Inicial: `2883d39aa6b36ba05e6b88bb334aa662b1331146`
- Final do código: `6c3c569`
- Final do repositório: o commit que introduz este arquivo; confirmar com
  `git log -1 --format=%H -- docs/audits/2026-11-19-hpsi-b24-toctou-immutability.md`

### 13.2 Commits

| SHA | Finalidade |
| --- | --- |
| `232dae0` | auditação: sonda de origem dos bytes consumidos (contra o módulo de B2.3) |
| `50e341e` | implementação: snapshot imutável e `read_window`/`read_row` sem container |
| `e129ce2` | testes de regressão: 14 testes de ameaça + paridade aplicável |
| `6c3c569` | rustfmt e clippy (sem mudança de comportamento) |
| o de `git log -1` sobre este arquivo | este relatório |

`git add -A` não foi usado em nenhum commit; cada um adicionou caminhos explícitos, com
`git status --porcelain` e `git diff --cached --stat` conferidos antes. Nenhum push, merge,
rebase, reset, clean, tag, release, publicação ou deploy.

### 13.3 Diffstat

```
 crates/hpsi-ops/examples/mask_evidence.rs      |   6 +-
 crates/hpsi-ops/examples/mask_origin_probe.rs  | 728 ++++++++++++++++++++
 crates/hpsi-ops/src/attention_mask.rs          | 383 ++++++++---
 crates/hpsi-ops/tests/attention_mask.rs        |  93 +--
 crates/hpsi-ops/tests/attention_mask_origin.rs | 902 +++++++++++++++++++++++++
 tests/test_attention_mask_parity.py            |  45 +-
 6 files changed, 2021 insertions(+), 136 deletions(-)
```

### 13.4 Itens não rastreados

- Início: **60**.
- Fim: **61** — os mesmos 60, sem exceção, mais `.tmp-phase4/phaseB24/` com as quatro saídas
  JSON da sonda.

Conferência: `diff` entre a lista de `git status --porcelain | grep '^??'` sem `phaseB24` e a
lista inicial → nenhuma diferença. Nada foi movido, reescrito, renomeado ou apagado; os
`*.bak`, `prepare_gpt2_test.py`, `fuzz/coverage/` e `.tmp-phase4/*` continuam onde estavam.

---

## 14. Limitações

1. **Um host, um build.** Windows, `rustc` 1.85.0, release. Os tempos e o pico de working set não
   são portáveis. O pico de 5,32 MiB de B2.3 foi medido em outra execução daquele relatório; a
   comparação direta de memória depende dessa citação, e a de tempo não depende: o delta
   medido dentro da mesma execução (v3 isolado versus `MaskSet::verify`) é 112 ms.
2. **As janelas ficaram 2× mais lentas em tempo absoluto** (12,3 ms contra 5,9 ms para 18
   janelas). A hipótese é localidade de cache, não foi instrumentada, e o custo por janela é
   0,7 ms. Ficou registrado em vez de escondido.
3. **O snapshot é por conjunto, não por processo.** Dois `MaskSet` verificados para o mesmo
   modelo custam 48 MiB. Não há cache entre conjuntos, e isso é deliberado: um cache
   compartilhado seria justamente o estado mutável compartilhado que B2.4 fecha.
4. **A verificação continua sendo feita duas vezes** quando o chamador já verificou o par
   (`MaskSet::verify` chama `verify_container` por conta própria). Limitação herdada de B2.3 §16
   item 5 e mantida de propósito: aceitar um `Report` de fora reabriria a porta.
5. **O artefato real é scratch não rastreado.** O teste de bloco 39 de 64 e o de seis máscaras
   são pulados, com mensagem, quando `.tmp-phase4/phaseV3R/pythia94.hpsi` não existe. Nenhum
   teste baixa modelo.
6. **O snapshot pin o conteúdo, não o resto do plano v3.** Outros tensores que o v3 verifica
   continuam sujeitos à mesma janela; B2.4 fecha as máscaras, porque são o único payload que
   este módulo consome. Fechar o container inteiro exigiria o snapshot de 29,8 MB ou de todo o
   modelo, que a missão exclui.
7. **`ContainerSource::digests` continua sendo um `RefCell`** e portanto `ContainerSource`
   continua `!Sync`. Não foi tocado: está fora de B2.4, e depois desta fase o consumo não
   depende dele.
8. **Sem medição de atenção.** Não existe consumidor de atenção; o módulo entrega a leitura
   validada, não um kernel nem uma taxa de tokens.
9. **A identificação do bloco 39 na sonda e no teste é por contagem de leitura.** É
   determinística (a mesma chamada produz a mesma sequência), mas acoplada ao padrão de leitura
   atual do verificador v3. Se o v3 mudar a granularidade, o teste falha de forma visível em vez
   de passar silenciosamente — o que é o comportamento desejado, e está anotado no teste.

---

## 15. Critérios de saída e veredito

| # | Critério de `B2_4_PASS` | Evidência | Estado |
| --- | --- | --- | --- |
| 1 | Origem imutável demonstrada durante todo o consumo | §7 itens 1–3; `read_window` sem container; testes 1, 2, 4, 5, 6, 9 | cumprido |
| 2 | Nenhuma janela TOCTOU explorável | §4 (13 ameaças), §5 (lema + o que ele não cobre), testes 1–12 | cumprido |
| 3 | Snapshot ou abstração com ownership comprovado | `Vec<Arc<[u8]>>` em `MaskSet`; `payload(i)`; identidade de ponteiro no clone | cumprido |
| 4 | Clones e leituras concorrentes seguros | teste 6 (8 threads), teste 7 (clone), probe K/L | cumprido |
| 5 | Modificações externas não alteram os bytes consumidos | testes 1, 2, 3, 4, 5, 9; probe C/D/E/F depois | cumprido |
| 6 | Falhas de I/O não expõem resultados parciais como válidos | teste 8 (1º payload, falha tardia, bloco 39/64), teste 11 (todas as combinações) | cumprido |
| 7 | Limite de memória documentado e medido | §8 (`MAX_SNAPSHOT_BYTES`, 5 casos) e §10.2 (32,36 MiB medidos) | cumprido |
| 8 | Testes determinísticos para todas as ameaças aplicáveis | 14 testes, §9; sem `sleep`, sem asserção temporal | cumprido |
| 9 | Testes Rust/Python e regressões pertinentes aprovados | 494 Rust, 753 Python, clippy e fmt limpos, CLI exit 0 | cumprido |
| 10 | 74 casos dourados preservados | `casos: 74; falhas: 0` | cumprido |

### `B2_4_PASS`

A auditoria mostrou que a janela TOCTOU existia e que a garantia de B2.3 era incidental: o
digest confiado, as linhas varridas e os bytes consumidos vinham de três conjuntos de leituras
diferentes de um arquivo que `pread` não congela. Nenhum desses caminhos permitia aceitar bytes
*diferentes* dos validados — o predicado triangular é total e injetivo, provado por enumeração
exaustiva para o lado 4 e por igualdade ponto a ponto para qualquer lado — mas permitia três
coisas reais: buffer do chamador parcialmente escrito numa falha de I/O (medido: 2 MiB de 4 MiB),
evidência internamente inconsistente (identidade de uma leitura, conteúdo de outra) e ausência
total de ownership do que se consome.

`MaskSet` agora possui um snapshot imutável por máscara, calculado uma vez, hasheado e varrido
sobre o mesmo buffer, autenticado pelo `sha256` declarado no documento vinculado. O consumo não
recebe mais o container, então não há caminho externo a consultar depois da verificação; a janela
é provada antes de ser copiada, então uma falha não deixa resultado parcial acessível; o snapshot
é `Arc<[u8]>`, então clones compartilham sem duplicar e leituras concorrentes são seguras pelo
sistema de tipos. O residente é 24 MiB no modelo real, contra um limite declarado de 256 MiB
decidido antes da primeira alocação. As leituras do gate não mudaram; o acréscimo é 112 ms de
SHA-256 e 27 MiB de pico.

Os 74 casos dourados permanecem idênticos, nenhuma suíte preexistente mudou de resultado, nenhum
`unsafe` foi introduzido, o kernel de B2.1 não foi tocado e os 60 itens não rastreados estão
intactos.

B2.4 encerrada. B2.5 não foi iniciada. GPT-NeoX permanece `UNSUPPORTED`.
