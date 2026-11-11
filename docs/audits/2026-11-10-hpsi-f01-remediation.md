# HPSI — Remediação do achado F-01 (auditoria de proveniência linear)

**Data:** 2026-11-10
**Repositório:** `C:\Users\lucas\HPSI`
**Branch de implementação:** `feat/hpsi-v0.2-p0-1-linear-audit`
**Base:** `feat/hpsi-v0.2-planning` em `119b1ff3d8a5e9fdbe295001be2fd1c9cbf56bf4`
**Commits desta missão:** `865a120` (código), `9c13310` (testes), mais o commit deste documento
**Referência v0.1:** `feat/hpsi-core-container` = `80913dd72ce3f1681804266edc3cae073426f6ab`, inalterada
**Natureza:** correção de código com testes e documentação. Sem push, merge, tag, release, publicação ou deploy. Nenhum outro item P0 foi implementado. Nenhum formato, codec ou contrato de metadata foi alterado.

---

## 1. Preservação e isolamento

| Verificação | Resultado |
|---|---|
| HEAD inicial | `119b1ff3d8a5e9fdbe295001be2fd1c9cbf56bf4` |
| Branch de planejamento | intacta, não modificada por esta missão |
| Índice | limpo antes do início |
| Alterações rastreadas | nenhuma antes do início |
| Itens não rastreados | 41, preservados |
| Branch v0.1 local e remota | `80913dd…`, inalteradas |
| `main` | não existe localmente; nada foi tocado |
| Containers de teste | apenas em `%TEMP%\hpsi-f01-data\`, fora do repositório |
| Sonda de medição | apenas em `%TEMP%\hpsi-f01-probe\`, fora do repositório |

## 2. Causa raiz

Confirmada no relatório `docs/audits/2026-11-10-hpsi-f01-validation.md` e reconfirmada no código:

1. **Duplicidade de proveniência** (`orientation.rs`, laço de entradas): para cada entrada, `described.iter().any(...)` varria todos os nomes já vistos. Com `n` nomes distintos, `n(n−1)/2` comparações. O custo era pago antes de `audit_entry`, portanto entradas inválidas mínimas (`{"name": ...}`) já o disparavam.
2. **Segundo laço** (`described.iter().any(...)` para tensores rank-2 não declarados): `O(n·m)`.
3. **`tensor_by_name`**: varredura linear do diretório de tensores, chamada até cinco vezes por entrada auditada (tensor, codebook, índices, mais as duas verificação de layout), resultando em `O(n·t)`.
4. **Clonagem integral** de `user.source_tensors` em `provenance_entries` (`.cloned()`), duplicando o AST JSON antes de qualquer validação — custo de memória linear com constante alta, sem necessidade.

## 3. Estratégia escolhida e alternativas descartadas

**Escolhida:** índice hash de nomes descritos (`HashSet<&str>`) + índice hash de descritores por nome (`HashMap<&str, (&TensorDescriptor, usize)>`) construído uma vez por auditoria + empréstimo da fatia de proveniência em vez de clonagem.

- Duplicidade em passada única: `described.insert(name)` retorna `false` na repetição, preservando exatamente a semântica anterior (a duplicata não é auditada, a mensagem continua sendo emitida na posição da entrada repetida).
- Segundo laço vira `described.contains(name)`, `O(1)` esperado.
- `TensorIndex::build` percorre o diretório uma vez e mantém **o primeiro descritor** para nomes repetidos, que é o que a varredura linear anterior retornava (`.find`).
- `provenance_entries` passa a devolver `&[Value]`, eliminando a cópia do AST.

| Alternativa | Complexidade | Motivo da rejeição |
|---|---|---|
| Ordenar nomes e busca binária | `O(n log n)` garantido | Exige bitmask adicional para manter uma mensagem por entrada na ordem original; mais código para o mesmo resultado observável |
| Deduplicação em passagem única separada | `O(n)` esperado | O `insert` já faz verificação e inserção na mesma passada; uma segunda estrutura seria redundante |
| Limite de cardinalidade | `O(1)` adicional | Proibido como substituto da correção algorítmica pela missão; alteraria a superfície de erros e poderia rejeitar containers legítimos |
| Índice de nomes dentro de `hpsi-format` | `O(1)` global | Alteraria struct público do formato; fora do escopo e desnecessário para o audit |

**Determinismo:** não há iteração sobre os conjuntos. A ordem de `invalid` continua sendo a ordem das entradas; a ordem de `tensors` continua sendo entradas auditadas seguidas de tensores não declarados na ordem do diretório. O `RandomState` do `HashSet`/`HashMap` afeta apenas o custo interno, nunca a saída.

## 4. Arquivos alterados

| Arquivo | Mudança |
|---|---|
| `crates/hpsi-ops/src/orientation.rs` | `TensorIndex` (`:831`), `provenance_entries` sem clone (`:857`), `check_physical_layout`/`vq_selector_facts`/`audit_entry` usando o índice (`:1450`, `:1494`, `:1505`), `audit_container` com `HashSet` (`:1771–1830`), `resolve_vq_layout` com índice único (`:1927`) |
| `crates/hpsi-ops/tests/orientation_contract.rs` | 5 testes de regressão (`:1114`, `:1143`, `:1162`, `:1173`, `:1206`) |
| `crates/hpsi-ops/tests/audit_scaling.rs` | novo guarda de escala `10k` vs `80k`, limite 24× (`:24`, `:72`) |
| `docs/audits/2026-11-10-hpsi-f01-remediation.md` | este documento |

Nenhum arquivo de formato, CLI, writer, reader, manifesto ou CI foi alterado. A API pública de `hpsi-ops` não mudou (`audit_container`, `resolve_vq_layout`, `OrientationAudit` idênticos); apenas funções privadas trocaram de assinatura.

## 5. Testes de regressão

| Teste | O que fixa |
|---|---|
| `provenance_findings_keep_entry_order_and_wording` | Ordem e texto exato dos diagnósticos com entrada válida, sem `name`, duplicata, nome em branco e `disposition` desconhecida; apenas uma matriz auditada |
| `repeated_entries_are_reported_once_and_not_audited_again` | Duplicatas geram uma mensagem cada e não são auditadas de novo (a terceira entrada tem `disposition` inválida que **não** deve aparecer) |
| `empty_provenance_declares_nothing_and_reports_the_matrix_as_undeclared` | Array vazio: sem `invalid`, tensor rank-2 reportado como `undeclared` |
| `declared_entries_resolve_tensors_by_name_not_by_directory_order` | Entradas em ordem inversa à do diretório resolvem o descritor correto (substitui `tensor_by_name`) |
| `quantized_entries_resolve_companions_through_the_tensor_index` | Par VQ válido resolve codebook/índices; par sem codebook mantém a mensagem `no codebook tensor` |
| `provenance_audit_grows_linearly_not_quadratically` | Guarda de escala: 8× entradas deve custar < 24× tempo (linear ≈8×, quadrático ≈64×); mínimo de 3 rodadas, sem orçamento absoluto |

Testes existentes de containers válidos e inválidos (`duplicate_and_undeclared_entries_are_visible_in_the_summary`, `unknown_disposition_and_non_array_provenance_are_findings`, `orientation_metadata_on_a_non_matrix_tensor_is_not_a_logical_claim`, além dos 40+ de orientação/VQ) continuam passando sem alteração.

## 6. Validação executada

Todos os comandos foram executados neste workspace, nesta branch, com o código commitado em `865a120` e os testes de `9c13310`.

| Comando | Resultado |
|---|---|
| `cargo fmt --all -- --check` | exit 0 |
| `cargo test --workspace --all-targets` | **293 passed, 0 failed**, 19 suítes, exit 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | exit 0, **0 warnings** |
| `cargo test -p hpsi-ops --test orientation_contract` | 52 passed |
| `cargo test -p hpsi-ops --test audit_scaling` | 1 passed (4,80 s no primeiro run; 5,93 s na suíte completa) |

Suítes com contagem: `hpsi` (4), `hpsi-cli` cli (15), cli_meta (9), `hpsi-format` lib (46), reader (14), source (3), writer (9), `hpsi-ops` lib (78), audit_scaling (1), direct_vq (11), embedding_contract_e2e (11), embedding_layout_parity (3), identity_alias_contract (16), identity_alias_parity (5), orientation_contract (52), reconstruction_regression (13), vq_quality (3), dois exemplos (0).

**Containers reais via CLI (`target/release/hpsi.exe`), todos em `%TEMP%`:**

| Cenário | Comando | Resultado |
|---|---|---|
| Container válido (import de Safetensors `[4,32]` + bias) | `safetensors-import` | exit 0, 3 tensores, `physical_layout=consistent` |
| Mesmo container | `inspect` | exit 0 |
| Mesmo container | `verify` | exit 0, 4 registros CRC32C |
| 32.000 entradas inválidas | `inspect` | exit 0, stdout 2.902.246 B |
| 32.000 entradas inválidas | `verify` | exit 1, stdout 2.902.093 B, stderr 2.260.926 B (semântica preservada) |
| 128.000 entradas inválidas | `inspect` | exit 0, stdout 11.666.248 B |
| 128.000 entradas inválidas | `verify` | exit 1, stdout 11.666.093 B, stderr 9.104.926 B |

## 7. Resultados antes/depois

Sonda idêntica à do relatório F-01 (crate externo, release, API pública, mínimo entre rodadas, calibração por rodada). Antes = relatório F-01; depois = esta branch.

### 7.1 Tempo de `audit_container` (ms, mínimo por série)

| n | antes (A) | depois (A) | ganho |
|---:|---:|---:|---:|
| 1.000 | 3,571 | 1,339 | 2,7× |
| 2.000 | 10,639 | 2,518 | 4,2× |
| 4.000 | 40,757 | 5,258 | 7,8× |
| 8.000 | 182,720 | 9,542 | 19,1× |
| 16.000 | 486,142 | 18,813 | 25,8× |
| 32.000 | 2.360,218 | 63,036 | 37,4× |
| 64.000 (B) | 15.772,174 | 96,291 | 163,8× |
| 128.000 (C) | 61.422,986 | 193,979 | 316,6× |

Calibrações: antes A 17,272 ms / B 34,568 / C 20,127; depois A 25,330 / B 25,082 / C 52,623 (máquina mais carregada nas medições de depois, o que torna os ganhos conservadores).

**Expoente observado (1k→128k):** antes 1,96–2,01; depois **1,03** (193,979 / 1,339 = 144,9× para 128× entradas). O ponto 16k→32k (3,35×) está acima de 2× por variação de alocador/cache — ainda muito abaixo de 4×, e a série B dá 32k em 55,220 ms, contra 63,036 ms na série A.

### 7.2 Controle de duplicatas (32.000 entradas)

| Cenário | antes | depois |
|---|---:|---:|
| 32k nomes únicos | 2.312–3.297 ms | 55,220–63,036 ms |
| 32k nomes iguais | 35,789 ms | 9,896 ms |

Ambos os caminhos são lineares depois da correção; a diferença restante reflete o trabalho por entrada (hash + mensagem) e a auditoria de uma entrada.

### 7.3 Memória de pico (modo `open`, container de 128.000 entradas, 2.321.372 B)

| Antes | Depois | Variação |
|---:|---:|---:|
| 273.232 KB | 115.016 KB | −57,9% (≈154 MiB, 158.216 KB a menos) |

A redução vem da eliminação da clonagem do AST de proveniência (o índice de tensores adiciona uma entrada por tensor, desprezível neste container de 3 tensores). Medição `open` não inclui a construção do container pela sonda; a série de 32k em modo `open` deu 32.184 KB.

### 7.4 CLI real

| Comando | antes | depois |
|---|---:|---:|
| `inspect` 32k | 3,0–10,3 s | 1,441 s |
| `verify` 32k | 5,1–7,5 s | 1,701 s |
| `inspect` 128k | não medido (extrapolado 48–64 min só de auditoria) | 3,380 s |
| `verify` 128k | não medido | 3,784 s |

O tempo restante do CLI é dominado pela renderização e escrita de ~11,7 MB de diagnósticos (90 B por entrada), não pela auditoria: a auditoria de 128k isolada leva 170–194 ms. `verify` continua retornando `exit 1` quando há achados, agora depois de segundos, não de dezenas de minutos.

## 8. Compatibilidade e contrato

- Nenhuma alteração em bytes de container, versão de formato, IDs de codec, chaves de metadata ou limites (`ReaderLimits` intocado).
- Mensagens de erro e sua ordem preservadas; os testes comparam vetores completos de `invalid`.
- `OrientationAudit` e as funções públicas mantêm assinatura e semântica. `resolve_vq_layout` continua emitindo as mesmas mensagens, agora com um único índice por chamada.
- Nomes de tensor repetidos no diretório continuam resolvendo para o primeiro descritor, como antes.
- Determinismo da saída preservado: nenhum conjunto é iterado.
- Containers v0.1 existentes continuam legíveis e auditáveis; o container de 128k usado nas medições foi escrito pelo código anterior e lido pelo novo.

## 9. Limitações e riscos residuais

1. **Pior caso teórico do hash:** `HashSet`/`HashMap` usam `RandomState` (SipHash com semente aleatória); colisões adversariais práticas não são viáveis, mas o pior caso assintótico continua `O(n²)`. Ordenação + busca binária seria `O(n log n)` garantido ao custo de mais código (descartada na §3).
2. **Memória do índice de tensores:** `O(t)` entradas adicionais por auditoria. Em `max_tensors` = 1.000.000 isso é mensurável, embora linear; não foi medido nesse extremo.
3. **Saída do CLI:** o volume de diagnósticos (≈90 B por entrada, ~90 MB em 1M) não foi alterado e não fazia parte do F-01. `inspect`/`verify` continuam imprimindo todos os achados por entrada.
4. **Benchmark de uma máquina:** Windows 10, Defender ativo, variação de até 3–5× entre execuções isoladas; por isso o argumento é a forma de crescimento e o teste de escala usa razão, não tempo absoluto.
5. **Sonda externa não versionada:** `%TEMP%\hpsi-f01-probe` reproduz as medições, mas não faz parte do repositório; o guarda `audit_scaling.rs` é a proteção permanente em CI.
6. **Escala do teste de CI em debug:** 10k vs 80k entradas leva ~5 s; não exercita 1M nem memória. O limite de 24× separa linear (≈8×) de quadrático (≈64×) com margem, mas não é um teste estatístico.
7. **Sem campanha de fuzzing nova:** a correção não foi submetida a fuzz nesta missão; o alvo de fuzzing existente compila o crate e continua válido.
8. **Nenhuma medição Linux/macOS.**

## 10. Reprodução

```bash
cd /c/Users/lucas/HPSI
git checkout feat/hpsi-v0.2-p0-1-linear-audit

# gates
cargo fmt --all -- --check
cargo test --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p hpsi-ops --test orientation_contract --test audit_scaling

# sonda externa (mesma do relatório F-01, fora do repositório)
PROBE="$LOCALAPPDATA/Temp/hpsi-f01-probe"
DATA="$LOCALAPPDATA/Temp/hpsi-f01-data"
cargo build --release --manifest-path "$PROBE/Cargo.toml"
"$PROBE/target/release/f01-probe.exe" series 1000,2000,4000,8000,16000,32000 3
"$PROBE/target/release/f01-probe.exe" series 32000,64000 2
"$PROBE/target/release/f01-probe.exe" series 128000 1
"$PROBE/target/release/f01-probe.exe" write 128000 "$DATA/n128000.hpsi"
"$PROBE/target/release/f01-probe.exe" open "$DATA/n128000.hpsi"

# CLI real sobre container não confiável e sobre container válido
target/release/hpsi.exe inspect "$DATA/n128000.hpsi" | wc -c
target/release/hpsi.exe verify  "$DATA/n128000.hpsi" > /dev/null 2> "$DATA/v.err"; echo $?
target/release/hpsi.exe safetensors-import "$DATA/valid.safetensors" "$DATA/valid.hpsi"
target/release/hpsi.exe inspect "$DATA/valid.hpsi" | tail -3
target/release/hpsi.exe verify  "$DATA/valid.hpsi" | head -3
```

## 11. Commits e estado

| Commit | Conteúdo |
|---|---|
| `865a120` | `fix(hpsi-ops): audit provenance in linear time` — apenas `crates/hpsi-ops/src/orientation.rs` |
| `9c13310` | `test(hpsi-ops): cover audit diagnostics and linear scaling` — `orientation_contract.rs` + `audit_scaling.rs` |
| commit deste documento | `docs: record F-01 remediation` |

O staging foi conferido com `git diff --cached --name-only` antes de cada commit; nunca foi usado `git add -A`. A branch v0.1, a branch de planejamento e os 41 itens não rastreados permanecem intactos.
