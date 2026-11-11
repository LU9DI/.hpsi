# HPSI — Validação técnica do achado F-01 (complexidade quadrática em `audit_container`)

**Data:** 2026-11-10
**Repositório:** `C:\Users\lucas\HPSI`
**Branch de trabalho:** `feat/hpsi-v0.2-planning`
**HEAD antes desta missão:** `c74804954e98b7f5d579f49e4ba30a1eea8fbc79`
**Referência v0.1:** branch `feat/hpsi-core-container` = `80913dd72ce3f1681804266edc3cae073426f6ab` (= `origin/feat/hpsi-core-container`)
**Natureza:** validação técnica e registro documental. Nenhum código do produto foi alterado, nenhum container existente foi modificado, nenhum decoder foi implementado, nenhuma correção foi aplicada. Nenhum push, merge, tag, release ou publicação.

**Achado validado:** F-01 de `docs/roadmap/HPSI-V0.2-SECURITY-PLAN.md` — possível custo quadrático em `audit_container` (`crates/hpsi-ops/src/orientation.rs`), alcançável por `inspect` e `verify`.

**Conclusão antecipada:** F-01 **confirmado** por evidência experimental e por análise formal de complexidade, e **explorável como negação de serviço local (disponibilidade)**, com impacto limitado a CPU, memória e tamanho de saída; não há impacto de confidencialidade, integridade ou execução de código. Recomendação: **correção na implementação normal do v0.2 (P0-1)**, não hotfix do v0.1, com gatilho de reconsideração descrito na §11.

---

## 1. Objetivo e escopo

A missão P0.0 pede validação técnica do achado F-01 somente até o ponto em que a evidência permita uma classificação honesta. Em particular:

1. reproduzir o comportamento com containers sintéticos em diretório temporário externo ao repositório;
2. medir tempo total, memória de pico e crescimento com o número de registros de proveniência;
3. determinar a alcançabilidade externa e o efeito dos limites já existentes;
4. comparar estratégias de correção sem implementá-las;
5. classificar o achado e recomendar hotfix v0.1 versus implementação normal no v0.2.

Não fazem parte do escopo: alterar código, adicionar testes ao repositório, alterar o contrato público, alterar containers existentes, avaliar codecs, executar fuzzing ou declarar exploração contra sistemas de terceiros. Todos os experimentos foram locais, contra containers gerados pela própria ferramenta.

## 2. Estado preservado

Verificado antes e depois dos experimentos (comandos na §12):

| Item | Estado |
|---|---|
| Branch ativa | `feat/hpsi-v0.2-planning` |
| HEAD | `c74804954e98b7f5d579f49e4ba30a1eea8fbc79` |
| Documentos de planejamento | `docs/roadmap/HPSI-V0.2-SECURITY-PLAN.md`, `HPSI-V0.2-FORMAT-DECODER-PLAN.md`, `HPSI-V0.2-REAL-MODEL-VALIDATION.md`, `HPSI-V0.2-ROADMAP.md` intactos |
| Alterações rastreadas | nenhuma (`git diff --stat 80913dd HEAD -- crates apps` vazio) |
| Itens não rastreados | 41, preservados |
| Branch v0.1 | `feat/hpsi-core-container` inalterada, local e remota, em `80913dd` |
| Containers sintéticos | somente em `%TEMP%\hpsi-f01-data\`, fora do repositório |
| Sonda de medição | somente em `%TEMP%\hpsi-f01-probe\`, fora do repositório |

O diff de código entre o HEAD do v0.1 e o HEAD desta branch é **vazio**. Portanto as medições abaixo descrevem exatamente o código do v0.1, não uma variante de planejamento.

## 3. Orçamento de recursos declarado e observado

Limites definidos **antes** dos experimentos, aplicados a cada execução individual:

| Recurso | Limite declarado | Máximo observado |
|---|---|---|
| Tempo de parede por execução | 120 s | 61,4 s (auditoria de 128.000 entradas) |
| Memória de pico (RSS) por execução | 1 GiB | 273.232 KB ≈ 267 MiB |
| Entradas de proveniência por container | 128.000 | 128.000 |
| Tamanho do container | 2,5 MB | 2.321.372 B ≈ 2,21 MiB |
| Arquivos em disco | apenas diretório temporário | 12 containers, sem exclusões destrutivas |

Nenhum teste excedeu o orçamento; nenhum precisou ser interrompido. Os limites foram escolhidos para obter o expoente de crescimento sem se aproximar do máximo teórico permitido pelo leitor (1.000.000 de entradas, §7.2), que é analisado por extrapolação e não executado.

## 4. Metodologia

### 4.1 Sonda externa

Foi criado um crate independente em `%TEMP%\hpsi-f01-probe\` (fora do repositório e da workspace do produto), com dependências de caminho para `crates/hpsi-format` e `crates/hpsi-ops`. A sonda usa **somente API pública**: `ModelWriter::write_streaming_with_metadata`, `ModelReader::open`, `ReaderLimits::default`, `audit_container`, `verify_all`. Nenhum símbolo interno, nenhum patch no repositório, nenhum `#[allow]` no produto.

Motivo da sonda externa: medir o caminho real do CLI sem acoplar a medição a formatação de saída, e sem adicionar dependências de benchmarking ao produto.

### 4.2 Containers sintéticos

Cada container tem:

- exatamente 1 tensor `w` F32 com dimensões `[1, 1]` e 1 bloco de 4 bytes (payload mínimo válido);
- `user.source_tensors` com `n` objetos `{"name":"t<i>"}` (nomes únicos) ou `n` objetos `{"name":"dup"}` (controle de duplicatas);
- CRC32C, diretórios e integridade gerados pelo `ModelWriter` público, portanto containers estruturalmente válidos.

As entradas contêm **apenas** `name`: nenhuma tem `disposition`. Isso é deliberado e relevante (§5.4) — é o caminho mais barato possível por entrada.

### 4.3 Série intercalada, mínimo de rodadas e calibração

Medições iniciais em execuções isoladas variaram de 3× a 5× (ex.: 32k entre 2,31 s e 13,05 s) por concorrência com `MsMpEng.exe` (Windows Defender) e por variação de frequência de CPU. Para reduzir o viés:

- todos os containers da série são construídos **antes** da medição;
- as medições são **intercaladas**: cada rodada percorre todos os tamanhos em ordem, então ruído afeta todos os pontos;
- reporta-se o **mínimo** por tamanho (mínimo é o estimador mais estável para custo determinístico);
- cada rodada executa antes uma carga de calibração fixa (2.000 nomes × `windows(2)` × 1.000 passagens) e registra o melhor tempo de calibração, permitindo detectar deriva da máquina entre séries.

Build em perfil `release` (opt-level 3, LTO padrão do perfil do crate de sonda). Sonda compilada uma única vez; as medições usam o mesmo binário.

### 4.4 Memória de pico

`K32GetProcessMemoryInfo` (`kernel32`) é chamado via FFI ao final da execução, retornando `PeakWorkingSetSize` do processo. Não foi usada medição externa por PowerShell porque excedia repetidamente o orçamento de 30–60 s. A leitura inclui o AST JSON completo, o `Vec<Value>` clonado em `provenance_entries` e as estruturas de auditoria.

### 4.5 Caminho do CLI

Para confirmar que o custo é alcançável pela interface real, os containers `n=1.000` e `n=32.000` foram processados com o binário `hpsi-cli` compilado do próprio repositório:

- `hpsi inspect <arquivo>` (chama `report_orientation` → `audit_container`, `apps/hpsi-cli/src/main.rs:120`);
- `hpsi verify <arquivo>` (chama `report_orientation` e depois rejeita se `audit.invalid` não estiver vazio, `apps/hpsi-cli/src/main.rs:131`).

Saídas redirecionadas para arquivos no diretório temporário; tamanhos medidos em bytes.

### 4.6 O que foi e o que não foi medido

Medido: tempo de `audit_container`, tempo de `verify_all`, tempo de abertura/parse, RSS de pico, tamanho do container, tamanho da saída do CLI, taxa de comparações por segundo.

Não medido: tempo de `tensor_by_name` para entradas válidas (§5.3), segundo laço com muitos tensores rank-2, comportamento em Linux/macOS, comportamento com `n > 128.000`, exploração contra serviço real. Esses pontos estão declarados como lacunas na §8, não como resultados.

## 5. Análise formal de complexidade

### 5.1 Caminho de código

`audit_container` (`crates/hpsi-ops/src/orientation.rs:1753`) executa dois laços:

1. **Laço de proveniência** (`:1761–1786`): para cada entrada de `user.source_tensors`, verifica duplicidade por varredura linear do vetor `described`:

```rust
if described.iter().any(|known| known == entry_name) {   // :1766
    invalid.push(format!("{entry_name}: ... more than once"));
    continue;
}
described.push(entry_name.to_owned());                   // :1772
```

2. **Laço de tensores não declarados** (`:1798–1839`): para cada tensor rank-2 do container, verifica se o nome está em `described`, novamente por varredura linear (`:1812`).

`provenance_entries` (`:841`) faz `.cloned()` do array inteiro de `serde_json::Value` antes de qualquer validação, duplicando o AST da proveniência. `audit_entry` (`:1487`) retorna erro imediatamente quando `disposition` está ausente (`:1503`), ou seja, entradas mínimas como `{"name":"t1"}` não chegam a `tensor_by_name`.

### 5.2 Custo do laço de proveniência

Sejam `n` entradas com nomes distintos. A entrada `i` (0-based) compara contra `i` nomes já presentes, totalizando

```
C(n) = Σ_{i=0}^{n-1} i = n(n−1)/2
```

comparações de string. Para nomes duplicados, a primeira repetição encontra igualdade no início da varredura, mas o laço continua para as `n` entradas; o pior caso é sempre nomes distintos. Comparações de `String` são O(comprimento); com nomes curtos e distintos no prefixo, cada comparação é O(1) na prática, o que o experimento confirma (§6.4).

### 5.3 Termos adicionais

- **Segundo laço:** `n · m`, onde `m` é o número de tensores rank-2 cujo nome não está em `described`. Não foi exercitado nas medições (o container de sonda tem 1 tensor e nenhuma entrada chega a esse ponto), mas é um segundo termo quadrático disponível ao atacante: `m` é limitado por `max_tensors` = 1.000.000.
- **`tensor_by_name` (`:822`):** varredura linear dos tensores por entrada auditada, `O(n · t)`, só alcançada por entradas com `disposition` válido. Nas medições o custo dominante foi apenas `C(n)`.

### 5.4 Por que o caminho "barato" ainda é quadrático

A verificação de duplicidade ocorre **antes** de `audit_entry` (`:1766` vs `:1779`) e o `push` em `described` (`:1772`) também. Portanto uma entrada inválida — sem `disposition`, sem `source_shape`, sem qualquer campo além de `name` — paga o custo da varredura linear. O atacante não precisa construir proveniência semanticamente válida; precisa apenas de nomes distintos. Isso foi confirmado: todas as entradas da sonda são inválidas (`invalid == n`) e o tempo ainda cresce quadraticamente (§6.1).

### 5.5 Alcançabilidade no código de entrada

`inspect` (`apps/hpsi-cli/src/main.rs:120`) e `verify` (`:131`) chamam `report_orientation` (`:257`), que chama `audit_container` (`:258`) sem qualquer limite próprio de entradas. O `verify` executa a auditoria **antes** de decidir se falha; o container de 32.000 entradas inválidas termina com `exit 1` depois de 5–7,5 s de CPU e ~2,3 MB de stderr.

## 6. Medições

Ambiente: Windows 10 19045, x64, Rust 1.99.1, build `release`, máquina local do operador, Windows Defender ativo. Todos os tempos em ms; `min` = menor valor entre as rodadas da série.

### 6.1 Série A — 1.000 a 32.000 entradas (3 rodadas, calibração 17,272 ms)

| n | min (ms) | razão vs calibração | comparações C(n) | comparações/s |
|---:|---:|---:|---:|---:|
| 1.000 | 3,571 | 0,207 | 499.500 | 139,9 M |
| 2.000 | 10,639 | 0,616 | 1.999.000 | 187,9 M |
| 4.000 | 40,757 | 2,360 | 7.998.000 | 196,2 M |
| 8.000 | 182,720 | 10,579 | 31.996.000 | 175,1 M |
| 16.000 | 486,142 | 28,147 | 127.992.000 | 263,3 M |
| 32.000 | 2.360,218 | 136,650 | 511.984.000 | 216,9 M |

A taxa de comparações por segundo é aproximadamente constante (140–263 M), e todos os pontos são explicados por `C(n)` com o mesmo custo unitário. Dobrar `n` multiplica o tempo por ≈3,0; ≈3,8; ≈4,5; ≈2,7; ≈4,9 — ruído em torno do fator 4 esperado.

### 6.2 Série B — 32.000 e 64.000 entradas (2 rodadas, calibração 34,568 ms)

| n | min (ms) | comparações C(n) | comparações/s |
|---:|---:|---:|---:|
| 32.000 | 3.296,716 | 511.984.000 | 155,3 M |
| 64.000 | 15.772,174 | 2.047.968.000 | 129,8 M |

Fator observado 32k→64k = 4,78 (esperado 4,01 para o termo quadrático); a taxa cai 16%, compatível com pressão de cache e alocação, não com mudança de expoente.

### 6.3 Série C — 128.000 entradas e execução isolada

| Execução | n | tempo de auditoria (ms) | comparações C(n) | comparações/s |
|---|---:|---:|---:|---:|
| Série C (1 rodada, calibração 20,127 ms) | 128.000 | 61.422,986 | 8.191.872.000 | 133,4 M |
| Isolada, com RSS e `verify_all` | 128.000 | 47.671 | 8.191.872.000 | 171,8 M |

Execução isolada: container 2.321.372 B; `open` 107 ms; `verify_all` 6,6 ms; RSS de pico 273.232 KB. Ou seja, a validação estrutural do container é **linear e barata**; todo o custo está na auditoria de proveniência.

### 6.4 Expoente observado e ajuste

De 1.000 (3,571 ms) a 128.000 (47.671–61.423 ms): fator de tempo 13.347–17.199× para fator de entradas 128×

```
log(13.347)/log(128) = 1,96
log(17.199)/log(128) = 2,01
```

Expoente observado **1,96–2,01**, consistente com `C(n) = n(n−1)/2` (expoente 2 assintótico) e incompatível com O(n log n) (expoente ≈1,14 para esse intervalo). Custo unitário implícito: 3,8–7,7 ns por comparação de string curta.

### 6.5 Controle de nomes duplicados (32.000 entradas)

| Cenário | tempo (ms) | comparações esperadas |
|---|---:|---:|
| 32.000 nomes únicos | 2.312–3.297 | 511.984.000 |
| 32.000 nomes iguais (`dup`) | 35,789 | 31.999 (curto-circuito na posição 0) |

Fator ≈65–92×. Isso confirma que o custo vem da **varredura de duplicidade com nomes distintos**, não de parse ou de alocação por entrada.

### 6.6 Memória de pico

| n | RSS de pico (KB) | RSS incremental por entrada |
|---:|---:|---:|
| 0 | 3.796 | — |
| 1.000 | 6.368 | 2,57 KB |
| 2.000 | 8.160 | 2,18 KB |
| 4.000 | 12.288 | 2,12 KB |
| 8.000 | 20.792 | 2,12 KB |
| 16.000 | 37.700 | 2,12 KB |
| 32.000 | 71.376 | 2,11 KB |
| 64.000 | 138.608 | 2,11 KB |
| 128.000 | 273.232 | 2,11 KB |

Crescimento linear em `n`, ≈2,11 KB por entrada. O valor é alto para um objeto `{"name":"..."}` por causa do AST `serde_json::Value` e da clonagem integral em `provenance_entries`. Memória é linear, mas com constante grande, o que importa na extrapolação (§7.3).

### 6.7 Interface real (`hpsi-cli`)

| Comando | n | tempo de parede | stdout | stderr | código de saída |
|---|---:|---:|---:|---:|---:|
| `inspect` | 1.000 | 89 ms | 90.244 B | 0 B | 0 |
| `verify` | 1.000 | 218 ms | 90.092 B | 68.926 B | 1 |
| `inspect` | 32.000 | 3,0–10,3 s | 2.902.246 B | 0 B | 0 |
| `verify` | 32.000 | 5,1–7,5 s | 2.902.093 B | 2.260.926 B | 1 |

O `verify` falha (`exit 1`, até em n=1.000) porque as entradas não têm `disposition`; a falha é **diagnóstico**, não mitigação: a auditoria completa já foi executada antes da decisão, e o operador/CI pagou o custo. Saída do `inspect` cresce ≈90,2 B por entrada; a do `verify` soma ≈90–70 B por entrada entre stdout e stderr.

## 7. Alcançabilidade

### 7.1 Controle externo

O número de registros de proveniência é escolhido por quem constrói o container. Não há validação de cardinalidade específica de `user.source_tensors`; o array é lido do metadata e clonado integralmente. O atacante controla: quantidade de entradas, nomes e demais campos. Não é necessário possuir chave, credencial ou privilégio: basta que um operador, um pipeline de CI ou um serviço processe um container não confiável com `inspect` ou `verify`.

### 7.2 Limites existentes e derivação do máximo

| Limite | Valor | Efeito sobre F-01 |
|---|---|---|
| `max_metadata_bytes` (16 MiB) | 16.777.216 B | limita bytes do metadata, não operações |
| `max_json_container_items` | 1.000.000 | limita itens do array |
| `max_nodes` = 4 × itens | 4.000.000 | 1M de entradas ≈ 2.000.001 nós: **permitido** |
| Tamanho do container | ilimitado acima do metadata | irrelevante; container mínimo já basta |
| `max_tensors` | 1.000.000 | limita o segundo laço e `tensor_by_name`, não o primeiro |

Bytes por entrada medidos: 16,4 B (n=1.000) a 18,1 B (n=128.000) com nomes `t<i>`. Com nomes de 4 caracteres (`{"name":"aaab"}` = 16 B por entrada com separador), o metadata comporta `⌊16.777.216 / 16⌋ = 1.048.576` entradas; o teto de itens do array (1.000.000) é o vínculo efetivo:

```
n_max = min(1.000.000; 1.048.576) = 1.000.000
```

O limite de 16 MiB **não impede** o ataque; ele apenas fixa o teto em 1.000.000 de entradas.

### 7.3 Extrapolação para n = 1.000.000

| Grandeza | Modelo | Estimativa |
|---|---|---:|
| Comparações | n(n−1)/2 | 499.999.500.000 |
| CPU de auditoria | 130–172 M comparações/s observados | 2.907–3.846 s ≈ **48–64 min** |
| RSS de pico | 3,8 MB + 2,11 KB × n | ≈2.109 MB ≈ **2,01 GiB** |
| Saída do `inspect` | 90,2 B × n | ≈**90 MB** |
| Saída do `verify` | 90,1 B stdout + 69,0 B stderr por entrada | ≈**159 MB** |
| Container | 1M × 16 B + diretórios | ≈**16,0 MB** |

Extrapolação é justificada por: expoente medido 1,96–2,01; taxa de comparações aproximadamente constante em duas décadas de `n`; memória incremental constante em 2,11 KB/entrada de 1k a 128k. Ainda assim, é **extrapolação**, não medição — declarada como tal.

### 7.4 Explorabilidade

Pré-condições: (a) o alvo processa um container não confiável com `inspect` ou `verify`; (b) o metadata passa pela validação estrutural (o que é trivial: container mínimo válido com um array de nomes). Não é necessária autenticação, privilégio, rede ou interação do usuário além de apontar a ferramenta para o arquivo.

Impacto: uma única invocação consome ~50–65 min de CPU de um núcleo, até ~2 GiB de RSS e dezenas de MB de saída. Repetível quantas vezes o atacante conseguir entregar arquivos ao fluxo. Em CI, isso queima orçamento e pode derrubar jobs; em serviço, serializa ou esgota o worker.

### 7.5 O que F-01 não é

- Não permite execução de código, leitura de memória alheia, escrita fora do diretório de saída do operador ou corrupção de containers.
- Não afeta confidencialidade nem integridade.
- Não é uma falha de parsing: `verify_all` e a abertura são lineares e baratas (6,6 ms e 107 ms em 128k).
- Não depende de arquivos gigantes: 2,2 MiB bastam para ~1 min de CPU; 16 MiB bastam para ~1 h.
- Não foi testado contra serviço real; a classificação é sobre a ferramenta e o fluxo de uso, não sobre um alvo específico.

## 8. Limitações das medições

1. **Uma máquina, um sistema operacional.** Windows 10, uma CPU desconhecida do relatório, com Windows Defender ativo. Números absolutos não são transferíveis; a forma de crescimento é.
2. **Ruído alto.** Execuções isoladas variaram 3–5×. As séries intercaladas com mínimo e calibração reduzem, não eliminam, o viés. Por isso o argumento principal é o expoente e a taxa de comparações, não um tempo absoluto.
3. **`n > 128.000` não executado.** O teto de 1.000.000 é analítico; a estimativa de 48–64 min e 2 GiB é extrapolação.
4. **Segundo laço e `tensor_by_name` não medidos.** São termos `O(n·m)` e `O(n·t)` identificados por leitura de código, não por experimento.
5. **Entradas mínimas.** As medições usam `{"name":...}` sem os demais campos; entradas completas têm custo por entrada maior (parsing, `audit_entry`), mas não mudam a ordem assintótica.
6. **Sonda fora do repositório.** Não é reproduzível por `cargo test`; o código essencial está no apêndice e os comandos na §12.
7. **Sem medição de contenção multi-processo.** O efeito em concorrência (vários containers auditados em paralelo) não foi medido.

## 9. Estratégias de correção (não implementadas)

Todas são do lado do leitor, não alteram bytes de container nem o contrato público, e preservam a ordem da saída atual (a ordem vem das entradas e dos tensores, não de `described`).

| Estratégia | Complexidade | Memória | Determinismo | Compatibilidade | Observações |
|---|---|---|---|---|---|
| `HashSet<String>` de nomes descritos, mantendo `Vec` para a ordem | O(n) esperado | ≈`Vec` + tabela de hash (~1,3–1,8× o atual, ainda linear) | pertinência determinística; iteração não pode ser usada para saída | nenhuma mudança de formato; nenhuma mudança de saída | menor mudança de código; usar o set só para pertinência |
| Ordenar nomes e busca binária / dedup | O(n log n) garantido | índices (8 B/entrada) em vez de strings duplicadas; menor que a solução atual | ordem total sobre strings; estável | idem | precisa de bitmask para preservar a mensagem por entrada na ordem original |
| Dedup em passada única durante o parse | O(n) esperado | igual ao `HashSet` | idem | idem | elimina a segunda estrutura; requer alterar `provenance_entries` para não clonar tudo |
| Limite de cardinalidade (ex.: ≤ `max_tensors` ou limite dedicado) | O(1) adicional | 0 | determinístico | **adiciona** um erro/limite novo; pode rejeitar containers legítimos grandes | defesa em profundidade, não substitui a correção algorítmica |

Avaliação: a correção algorítmica (`HashSet` ou dedup em passada única) resolve o crescimento; o limite de cardinalidade é complementar e deve ser decidido com cuidado porque altera a superfície de erros. Nenhuma dessas mudanças exige bump de versão do container. A escolha final e a implementação pertencem ao item P0-1 do roadmap v0.2 e **não** foram feitas nesta missão.

## 10. Classificação

**F-01: confirmado e explorável — negação de serviço local (disponibilidade), limitada pelos controles existentes.**

Evidência que sustenta "confirmado": expoente 1,96–2,01 medido em 1k→128k; taxa de comparações explicada por `C(n)=n(n−1)/2`; controle de duplicatas 65–92× mais rápido; caminho de código identificado linha a linha; custo presente em `inspect` e `verify` reais.

Evidência que sustenta "limitado": metadata ≤ 16 MiB e array ≤ 1.000.000 fixam o teto em ~48–64 min de CPU, ~2 GiB de RSS e ~90 MB de saída por invocação; sem execução de código, sem confidencialidade/integridade; exige que o alvo processe arquivo não confiável.

Não se enquadra em "não reproduzido" nem "inconclusivo": o comportamento foi reproduzido e formalmente explicado. Também não deve ser descrito como vulnerabilidade crítica, porque o impacto é disponibilidade local e o teto é finito.

## 11. Recomendação

**Implementação normal no v0.2 (P0-1 do roadmap), não hotfix do v0.1.**

Justificativa: o v0.1 não anuncia auditoria de containers não confiáveis como fluxo de segurança; o impacto é disponibilidade local com teto finito; a correção toca o núcleo de auditoria e merece teste de regressão com orçamento (ex.: 128k entradas dentro de um limite de tempo declarado) e a decisão conjunta sobre limite de cardinalidade.

Reconsiderar hotfix do v0.1 se qualquer condição abaixo se tornar verdadeira:

1. o v0.1 for usado para inspecionar/verificar arquivos recebidos de terceiros em CI ou serviço;
2. houver release do v0.1 planejada antes do v0.2;
3. o v0.1 for embarcado em contexto multi-tenant, onde um container hostil afeta outros usuários.

Recomendação secundária: registrar no P0-1 que a correção deve cobrir também o segundo laço (`:1812`) e `tensor_by_name` (`:822`), e que o teste de regressão deve medir tempo, não apenas correção funcional.

## 12. Comandos reproduzíveis

Verificação de estado (somente leitura):

```bash
cd /c/Users/lucas/HPSI
git branch --show-current
git rev-parse HEAD
git diff --stat 80913dd72ce3f1681804266edc3cae073426f6ab HEAD -- crates apps
git status --porcelain
git rev-parse feat/hpsi-core-container origin/feat/hpsi-core-container
```

Construção da sonda (fora do repositório):

```bash
PROBE="$LOCALAPPDATA/Temp/hpsi-f01-probe"   # %TEMP%\hpsi-f01-probe no Windows
cargo build --release --manifest-path "$PROBE/Cargo.toml"
```

Medições (o binário recebe `n` e o modo; a sonda está descrita no apêndice):

```bash
BIN="$PROBE/target/release/hpsi-f01-probe"
DATA="$LOCALAPPDATA/Temp/hpsi-f01-data"
mkdir -p "$DATA"

# séries intercaladas (n em entradas, rodadas)
"$BIN" series 1000,2000,4000,8000,16000,32000 3
"$BIN" series 32000,64000 2
"$BIN" series 128000 1

# controle de duplicatas e execução isolada com RSS
"$BIN" audit 32000 duplicate 1
"$BIN" write 128000 "$DATA/n128000.hpsi"
"$BIN" open "$DATA/n128000.hpsi"

# interface real
hpsi inspect "$DATA/n128000.hpsi" > "$DATA/inspect-128000.out"
hpsi verify  "$DATA/n128000.hpsi" > "$DATA/verify-128000.out" 2> "$DATA/verify-128000.err"
```

## 13. Evidência do estado final

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-planning` |
| HEAD antes | `c748049` |
| Alterações em `crates/` e `apps/` desde o v0.1 | 0 linhas |
| Documentos de roadmap | 4/4 intactos |
| Itens não rastreados | 41 preservados |
| v0.1 (`feat/hpsi-core-container`, local e remoto) | `80913dd`, inalterada |
| Containers da sonda | apenas em `%TEMP%\hpsi-f01-data\` |
| Sonda | apenas em `%TEMP%\hpsi-f01-probe\` |
| Correção implementada | nenhuma |
| Push / merge / tag / publicação | nenhum |
| Este documento | único arquivo adicionado nesta missão, em commit próprio |

---

## Apêndice A — código essencial da sonda

Trecho representativo, executado fora do repositório com dependências de caminho para `crates/hpsi-format` e `crates/hpsi-ops`:

```rust
fn build_container(n: usize, unique: bool) -> Vec<u8> {
    let inputs = vec![StreamingTensorInput {
        tensor_id: 1,
        name: "w".to_owned(),
        dtype: DType::F32,
        dimensions: vec![1, 1],
        block_lengths: vec![4],
    }];
    let entries: Vec<serde_json::Value> = (0..n)
        .map(|i| serde_json::json!({
            "name": if unique { format!("t{i}") } else { "dup".to_owned() }
        }))
        .collect();
    let mut output = Cursor::new(Vec::new());
    ModelWriter::write_streaming_with_metadata(
        &mut output,
        &inputs,
        Some(serde_json::json!({ "user": { "source_tensors": entries } })),
        |tensor_index, _block_index, sink: &mut dyn Write| {
            if tensor_index != 0 {
                return Err(FormatError::InvalidBlock("unexpected tensor index"));
            }
            sink.write_all(&[0_u8; 4])
                .map_err(|_| FormatError::InvalidBlock("probe write failed"))?;
            Ok(4)
        },
    )
    .expect("probe container must be writable");
    output.into_inner()
}
```

Laço de medição (mínimo entre rodadas, com calibração por rodada):

```rust
for _ in 0..rounds {
    let calib_start = Instant::now();
    let mut hits = 0usize;
    for _ in 0..1000 {
        for pair in names.windows(2) {
            if pair[0] == pair[1] { hits += 1; }
        }
    }
    let calib_ms = calib_start.elapsed().as_secs_f64() * 1000.0;
    std::hint::black_box(hits);
    calib_best = calib_best.min(calib_ms);

    for (index, &n) in sizes.iter().enumerate() {
        let source = Arc::new(MemorySource::new(containers[index].1.clone()));
        let reader = ModelReader::open(source, &ReaderLimits::default()).expect("open");
        let start = Instant::now();
        let audit = audit_container(&reader, None);
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        std::hint::black_box(audit.invalid.len());
        best[index] = best[index].min(ms);
    }
}
```

Memória de pico (Win32, sem crates externas):

```rust
#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    // demais campos conforme PROCESS_MEMORY_COUNTERS
    // ...
}

#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentProcess() -> isize;
    fn K32GetProcessMemoryInfo(
        process: isize,
        counters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}
```

## Apêndice B — datasets

| Arquivo | n | bytes |
|---|---:|---:|
| `%TEMP%\hpsi-f01-data\n1000.hpsi` | 1.000 | 16.372 |
| `%TEMP%\hpsi-f01-data\n32000.hpsi` | 32.000 | 565.372 |
| `%TEMP%\hpsi-f01-data\n128000.hpsi` | 128.000 | 2.321.372 |

Nenhum container foi adicionado ao repositório; todos permanecem no diretório temporário.
