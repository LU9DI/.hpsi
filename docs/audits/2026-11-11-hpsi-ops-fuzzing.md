# HPSI — Fuzzing de `hpsi-ops` (P0-2)

**Data:** 2026-11-11
**Repositório:** `C:\Users\lucas\HPSI`
**Branch:** `feat/hpsi-v0.2-p0-2-hpsi-ops-fuzz`
**Base:** `feat/hpsi-v0.2-p0-1-linear-audit` em `cbf09a2a96dd58e4b74fd3a9fa74957e561c75ea`
**Commits desta missão:** `1b7fc6a` (targets), `56d0f70` (seeds), mais o commit deste documento
**Referência v0.1:** `feat/hpsi-core-container` = `80913dd72ce3f1681804266edc3cae073426f6ab`, inalterada
**Natureza:** fuzzing e documentação. Nenhum código de produto foi alterado, nenhum target existente foi substituído, nenhum modelo ou dataset foi baixado. Sem push, merge, tag, release, publicação ou deploy.

---

## 1. Pré-verificação

| Verificação | Resultado |
|---|---|
| Branch inicial | `feat/hpsi-v0.2-p0-1-linear-audit` |
| HEAD inicial | `cbf09a2a96dd58e4b74fd3a9fa74957e561c75ea` (esperado, confirmado) |
| Índice | limpo |
| Alterações rastreadas | nenhuma |
| Itens não rastreados | 41, preservados |
| `docs/roadmap/` | 4 documentos intactos |
| Relatórios F-01 | `2026-11-10-hpsi-f01-validation.md` e `2026-11-10-hpsi-f01-remediation.md` intactos |
| Branch v0.1 local/remota | `80913dd…`, inalteradas |

Nenhuma divergência; a branch de implementação foi criada a partir do HEAD confirmado.

## 2. Superfícies analisadas

| # | Superfície | Código | Cobertura nesta missão |
|---|---|---|---|
| 1 | Abertura e parsing de containers | `hpsi-format::ModelReader::open`, validação de diretórios, metadata e integridade | `fuzz_ops_audit` e `fuzz_ops_vq` abrem containers arbitrários; `fuzz_model_reader` existente continua cobrindo o leitor puro |
| 2 | Auditoria de metadata e proveniência | `hpsi_ops::audit_container` (parsing de `user.source_tensors`, disposição, papéis, calibração) | `fuzz_ops_audit` audita todo container aceito |
| 3 | Resolução de nomes de tensores | `resolve_vq_layout` + índice de descritores por nome (correção P0-1) | `fuzz_ops_audit` resolve até 8 nomes por execução; `fuzz_ops_vq` resolve pares VQ |
| 4 | Validação de layout físico | `check_physical_layout`, `validate_entry_layout`, `index_payload_bytes` | `fuzz_ops_vq` (pares reais) e `fuzz_entry_layout` (tabela de regras) |
| 5 | Estruturas e relações VQ | `HpsiVqExecutor::new`, `matvec_rows`, codebook/índices | `fuzz_ops_vq` constrói o executor e executa uma faixa de linhas limitada |
| 6 | Offsets, comprimentos e entradas inválidas | validação de regiões/blocos no leitor; `read_block` no executor | exercitados por containers truncados/malformados e por payloads VQ alterados |

O foco são as operações de `hpsi-ops`; o alvo não substitui os alvos existentes de `hpsi-format`.

## 3. Targets implementados

Mantidos sem alteração: `fuzz_header` e `fuzz_model_reader`, com seus 42 e 627 arquivos de corpus.

| Target | Entrada | O que executa | Limites próprios |
|---|---|---|---|
| `fuzz_ops_audit` (`fuzz_targets/fuzz_ops_audit.rs:22`) | container HPSI arbitrário | `ModelReader::open` → `audit_container` → `resolve_vq_layout` (estrito e permissivo) para até 8 nomes | entrada ≤ 1 MiB; 8 resoluções |
| `fuzz_ops_vq` (`fuzz_targets/fuzz_ops_vq.rs:22`) | container HPSI arbitrário | auditoria → resolução VQ → `HpsiVqExecutor::new` → `matvec_rows` | entrada ≤ 1 MiB; 4 tensores; dimensão ≤ 2¹⁶; elementos ≤ 2²⁰ |
| `fuzz_entry_layout` (`fuzz_targets/fuzz_entry_layout.rs:43`) | JSON arbitrário | `ArchitectureFacts::from_json` e `validate_entry_layout` nos contextos `SourceEntry` e `Manifest` | entrada ≤ 256 KiB; shapes com no máximo 4 dimensões, valores ≤ 2²⁰ |

Os caps de resolução e de matvec existem para que o próprio alvo não recrie um custo quadrático nem alocações proporcionais ao shape declarado. Nenhum deles altera o caminho de produção: o alvo simplesmente para de chamar a API após o limite.

Invariantes perseguidos: nenhum panic/abort em entrada arbitrária; nenhuma alocação desproporcional ao limite de entrada; as operações de auditoria, resolução e executor são efetivamente alcançadas (confirmado pela cobertura abaixo).

## 4. Corpus e seeds

O corpus existente não foi tocado: `fuzz/corpus/fuzz_header` (42 arquivos) e `fuzz/corpus/fuzz_model_reader` (627 arquivos, ~11 MB) permanecem como estavam. Como `.gitignore` ignora `/fuzz/corpus/`, os seeds intencionais desta missão foram versionados em `fuzz/regressions/` e copiados para o corpus apenas para execução.

| Target | Seed | Bytes | Exercita |
|---|---|---:|---|
| audit | `seed_valid_provenance.hpsi` | 1.192 | container válido com proveniência consistente |
| audit | `seed_duplicates.hpsi` | 1.264 | nomes repetidos (duas duplicatas) |
| audit | `seed_large_provenance.hpsi` | 33.372 | 2.000 entradas, dentro dos limites |
| audit | `seed_missing_reference.hpsi` | 532 | entrada que referencia tensor inexistente |
| audit | `seed_vq_incomplete.hpsi` | 676 | entrada quantizada sem codebook/índices |
| audit | `seed_truncated_container.bin` | 596 | container truncado no meio |
| audit | `seed_malformed_metadata_json.bin` | 1.192 | metadata corrompida (JSON inválido) |
| audit | `seed_header_zeros.bin` | 128 | header inválido |
| VQ | `seed_vq_pair.hpsi` | 1.496 | par VQ consistente (1 codebook, `[16,32]`) |
| VQ | `seed_vq_missing_codebook.hpsi` | 728 | índices sem codebook |
| VQ | `seed_vq_short_indices.hpsi` | 1.480 | seletores menores que o layout exige |
| VQ | `seed_vq_wide_pair.hpsi` | 2.040 | par com 2 codebooks e `[8,64]` |
| layout | `seed_manifest_valid.json` | 147 | manifesto válido |
| layout | `seed_manifest_bad_format.json` | 43 | manifesto com formato desconhecido |
| layout | `seed_layout_source_entry.json` | 170 | entrada de origem com papel e layout |
| layout | `seed_layout_table.json` | 123 | tabela indexada no eixo 1 |
| layout | `seed_layout_empty.json` | 2 | objeto vazio |

Verificação semântica dos seeds com a sonda do relatório F-01 (abertura + auditoria):

| Seed | `invalid` | Fatos auditados |
|---|---:|---:|
| `seed_valid_provenance` | 0 | 1 |
| `seed_duplicates` | 2 | 2 |
| `seed_missing_reference` | 1 | 1 |
| `seed_vq_incomplete` | 1 | 1 |
| `seed_vq_pair` | 0 | 1 |
| `seed_vq_missing_codebook` | 1 | 0 |
| `seed_vq_short_indices` | 1 | 0 |

Os dois seeds válidos (`provenance` e `vq_pair`) exercitam o caminho de sucesso; os demais garantem que os diagnósticos e rejeições também são alcançados. Nenhum crash precisou ser minimizado.

## 5. Limites de recursos

| Item | Valor |
|---|---|
| Entrada por execução | 1 MiB (containers), 256 KiB (JSON) |
| Resoluções de nome por execução | 8 |
| Tensores VQ por execução | 4 |
| Elementos de matvec | 2²⁰; dimensões ≤ 2¹⁶ |
| `-rss_limit_mb` | 2048 |
| `-timeout` por entrada | 25 s |
| `-runs` por target | 300 (smoke) |
| Maior seed | 33.372 B |
| Pico de RSS observado | 139 MB (`fuzz_ops_audit`) |
| Campanha longa | não executada (sem autorização) |

## 6. Resultados efetivamente obtidos

### 6.1 Compilação

| Comando | Resultado |
|---|---|
| `cargo +nightly fuzz build fuzz_ops_audit` | sucesso |
| `cargo +nightly fuzz build fuzz_ops_vq` | sucesso (após corrigir a chamada de matvec) |
| `cargo +nightly fuzz build fuzz_entry_layout` | sucesso |

O primeiro build (ASAN + `-Zbuild-std`) levou 28 min 12 s; religações posteriores levaram 10–13 s. Os dois alvos existentes continuam compilando.

### 6.2 Smoke tests

Executados com ASAN, 300 execuções por target, corpus contendo os seeds da §4. As linhas de cobertura vêm da saída do libFuzzer; `corp` é o corpus local (ignorado pelo Git), que cresceu com unidades geradas.

| Target | Execuções | Parede | exec/s final | Contadores | Cobertura | Features | Corpus | RSS | Crashes |
|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| `fuzz_ops_audit` | 300 | 6 s | 50 | 9.562 | 1.122 → 1.259 | 2.736 | 8 → 36 (537 KB) | 139 MB | 0 |
| `fuzz_ops_vq` | 300 | 3 s | 300 | 10.420 | 1.167 → 1.391 | 2.467 | 4 → 32 (43 KB) | 80 MB | 0 |
| `fuzz_entry_layout` | 300 | 7 s | 60 | 8.204 | 557 → 751 | 1.488 | 5 → 35 (3,4 KB) | 78 MB | 0 |

Nenhum artefato foi gerado em `fuzz/artifacts/fuzz_ops_*` ou `fuzz/artifacts/fuzz_entry_layout` (0 arquivos). Nenhum timeout, nenhum relatório do AddressSanitizer.

**Observação de ambiente:** `cargo fuzz run` falha localmente com `STATUS_DLL_NOT_FOUND` porque `clang_rt.asan_dynamic-x86_64.dll` não está no `PATH` — isso afeta também o alvo pré-existente `fuzz_header`, então é uma condição da máquina, não dos targets. A runtime existe em `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64`; os binários foram executados diretamente com esse diretório adicionado ao `PATH` (comando na §9). A alternativa `cargo fuzz run -s none` foi tentada e **não linka** no MSVC (`__start___sancov_pcs`/`__stop___sancov_pcs` não resolvidos), portanto não foi usada.

### 6.3 Testes e gates relacionados

| Comando | Resultado |
|---|---|
| `cargo test -p hpsi-ops -p hpsi-format` | **265 passed, 0 failed**, exit 0 (inclui doc-tests) |
| `cargo fmt --manifest-path fuzz/Cargo.toml -- --check` | exit 0 (rustfmt estável; o componente nightly não está instalado) |
| `cargo deny --manifest-path fuzz/Cargo.toml check licenses sources` | exit 0 — `licenses ok, sources ok`; um aviso pré-existente de concessão `Unicode-3.0` não utilizada |

O grafo do fuzz passou de 23 para 24 pacotes: `hpsi-ops` entrou por path e reutiliza `serde`/`serde_json` já presentes. Nenhuma licença ou fonte nova; `fuzz/deny.toml` foi atualizado apenas no comentário de contagem.

## 7. Riscos residuais e lacunas

1. **Smoke, não campanha.** 300 execuções por target não são evidência de cobertura sustentada nem de ausência de bugs. A ausência de crash é ausência de evidência, não prova.
2. **CI não cobre os novos alvos.** `.github/workflows/fuzz.yml` é manual e tem matriz `[fuzz_header, fuzz_model_reader]`; não foi alterado nesta missão. Recomenda-se adicionar os três alvos em missão própria, onde o runner Linux executa ASAN sem o problema de DLL local.
3. **ASAN depende do PATH local.** Sem o diretório da runtime MSVC no `PATH`, os binários não iniciam. O comando de reprodução documenta isso; em outro host o caminho pode diferir.
4. **Caps deliberados.** Resolver no máximo 8 nomes, 4 tensores VQ e 2²⁰ elementos deixa caminhos mais profundos fora do fuzzing; são limites do alvo, não do produto.
5. **`fuzz_entry_layout` sintetiza entradas.** Ele alcança `validate_entry_layout` com combinações que um container talvez não expresse; cobre a tabela de regras contra panics, não a alcançabilidade de cada combinação via metadata.
6. **Corpus gerado é local.** `fuzz/corpus/` continua ignorado; apenas os 17 fixtures intencionais foram versionados. Uma campanha futura parte deles, mas o corpus crescido não é reproduzível por checkout.
7. **Somente Windows/MSVC e nightly.** Não houve execução em Linux/macOS; resultados de cobertura são específicos desta build.
8. **Sem relatório de cobertura persistido.** Os números da §6.2 vêm da saída do libFuzzer; nenhum arquivo de cobertura foi gerado ou commitado.

## 8. Conclusão

Os três novos targets foram compilados, os smoke tests rodaram com ASAN e cobertura ativa, os seeds exercitam caminhos válidos e inválidos, e nenhum crash ou artefato foi produzido. Isso satisfaz o critério de conclusão da missão (targets compilados, smoke executado, resultados documentados), sem alegar campanha longa ou cobertura exaustiva.

## 9. Reprodução

```bash
cd /c/Users/lucas/HPSI
git checkout feat/hpsi-v0.2-p0-2-hpsi-ops-fuzz

# corpus local a partir dos fixtures versionados
mkdir -p fuzz/corpus/fuzz_ops_audit fuzz/corpus/fuzz_ops_vq fuzz/corpus/fuzz_entry_layout
cp fuzz/regressions/fuzz_ops_audit/* fuzz/corpus/fuzz_ops_audit/
cp fuzz/regressions/fuzz_ops_vq/* fuzz/corpus/fuzz_ops_vq/
cp fuzz/regressions/fuzz_entry_layout/* fuzz/corpus/fuzz_entry_layout/

# build
cargo +nightly fuzz build fuzz_ops_audit
cargo +nightly fuzz build fuzz_ops_vq
cargo +nightly fuzz build fuzz_entry_layout

# execução local no Windows (runtime ASAN do Build Tools no PATH)
export PATH="/c/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/Tools/MSVC/14.44.35207/bin/Hostx64/x64:$PATH"
./fuzz/target/x86_64-pc-windows-msvc/release/fuzz_ops_audit.exe \
  -runs=300 -max_len=1048576 -rss_limit_mb=2048 -timeout=25 \
  "C:/Users/lucas/HPSI/fuzz/corpus/fuzz_ops_audit"
# idem para fuzz_ops_vq e fuzz_entry_layout (max_len=262144 neste último)

# gates
cargo test -p hpsi-ops -p hpsi-format
cargo fmt --manifest-path fuzz/Cargo.toml -- --check
cargo deny --manifest-path fuzz/Cargo.toml check licenses sources
```

## 10. Commits e estado final

| Commit | Conteúdo |
|---|---|
| `1b7fc6a` | `feat(fuzz): add hpsi-ops audit, VQ and layout targets` — `fuzz/Cargo.toml`, `fuzz/Cargo.lock`, `fuzz/README.md`, `fuzz/deny.toml` e os três targets |
| `56d0f70` | `test(fuzz): add hpsi-ops seed corpus` — 17 fixtures em `fuzz/regressions/` |
| commit deste documento | `docs: record hpsi-ops fuzzing (P0-2)` |

Staging conferido com `git diff --cached --name-only` antes de cada commit; nunca foi usado `git add -A`. Os dois targets e o corpus existentes permanecem intactos; a branch v0.1, a branch P0-1 e os 41 itens não rastreados originais permanecem preservados.
