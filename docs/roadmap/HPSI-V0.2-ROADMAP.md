# HPSI Toolkit v0.2 — roadmap priorizado

**Data:** 2026-11-10 (America/Sao_Paulo, UTC−03)
**Repositório:** `C:\Users\lucas\HPSI`
**Baseline aprovada:** `feat/hpsi-core-container` em `80913dd72ce3f1681804266edc3cae073426f6ab`
**Branch de planejamento:** `feat/hpsi-v0.2-planning`
**Natureza:** planejamento. Nenhuma alteração de produto, contrato público ou formato foi feita nesta missão.

**Documentos irmãos**

- `docs/roadmap/HPSI-V0.2-SECURITY-PLAN.md` — auditoria de fuzzing e plano de segurança
- `docs/roadmap/HPSI-V0.2-FORMAT-DECODER-PLAN.md` — codecs 2–6 e regras de evolução do formato
- `docs/roadmap/HPSI-V0.2-REAL-MODEL-VALIDATION.md` — protocolo de validação com modelos reais

**Legenda:** **[F]** fato verificado · **[H]** hipótese · **[D]** decisão pendente · **[R]** recomendação.

---

## 1. Sumário executivo

A v0.1 está fechada e auditada: container RAW funcional, leitor com limites, verificador com CRC32C, importador Safetensors, auditoria de orientação, calibração de ativações e uma representação VQ experimental armazenada como dois tensores RAW.

A v0.2 não deve começar por decoders. A ordem que este plano recomenda é:

1. **Fechar o que já existe** — corrigir a complexidade quadrática da auditoria de proveniência e dar cobertura de fuzzing ao importador e aos parsers JSON que hoje não têm nenhuma.
2. **Provar com um modelo real pequeno** que o caminho de importação e verificação funciona ponta a ponta, com métricas e determinismo registrados.
3. **Só então** habilitar decodificação: `ZSTD_FRAME` primeiro (única especificação já escrita), `HPSI_CODEBOOK_V1` depois e de forma condicional.

O motivo é verificável: nenhum código de decodificação existe hoje, nenhuma validação real foi executada, e há uma lacuna de cobertura conhecida em `hpsi-ops`. Implementar decoders antes disso amplia a superfície de ataque sem uma linha de base para comparar.

**Veredito do planejamento:** plano v0.2 pronto para revisão, sem alterações no produto v0.1.

---

## 2. Baseline verificada

| Item | Estado |
|---|---|
| Branch / commit | `feat/hpsi-core-container` / `80913dd72ce3f1681804266edc3cae073426f6ab` |
| Divergência com a referência | 0 à esquerda, 0 à direita |
| Árvore rastreada | limpa; 41 entradas não rastreadas preservadas (scratch, backups, relatórios) |
| CI | `rust`, `vq-benchmark`, `fuzz-smoke`, `security`, `python-capture-tools` |
| Testes unitários em arquivo | ≈133 ocorrências de `#[test]` em `crates/*/src` e `apps/*/src` (contagem por busca textual) |
| Testes de integração | `crates/hpsi-format/tests` (3 arquivos), `crates/hpsi-ops/tests` (8), `apps/hpsi-cli/tests` (2) |
| Fuzzing | 2 alvos (formato), corpus 42 + 627 arquivos, 0 artefatos de crash, sem execução contínua |
| Codecs | 1 (RAW) implementado; 2–6 apenas identificadores |
| Representação VQ | dois tensores RAW; não é codec 3 |
| Exportação HPSI → Safetensors | **[F]** não existe no repositório |
| `mmap` | **[F]** não utilizado; leitura é `read_at`/`seek_read` por offset |

---

## 3. Escopo da v0.2

### 3.1 Dentro do escopo

1. Correções de robustez e cobertura (fuzzing, complexidade, limites declarados).
2. Especificação de payload para os codecs reservados, sem alterar o container.
3. Implementação de **no máximo** `ZSTD_FRAME` e, condicionalmente, `HPSI_CODEBOOK_V1`.
4. Validação com modelos reais nas camadas T0 e T1.
5. Documentação normativa da representação VQ existente.

### 3.2 Fora do escopo

1. `user.tensor_roles` — não será implementado.
2. Alteração de qualquer contrato público da v0.1.
3. Reescrita de histórico, remoção de scratch ou de relatórios.
4. Criptografia, assinatura ou autenticação de artefatos.
5. Runtime de inferência completo (o roadmap trata de formato e importação).
6. `HPSI_LOOKUP_V1` e `HPSI_RESIDUAL_V1` como entrega.

---

## 4. Comparação de alternativas (apenas aspectos verificáveis)

A comparação abaixo descreve propriedades documentadas dos formatos e o estado do repositório. **Nenhum benchmark foi inventado e nenhuma superioridade é afirmada sem medição.** Onde não há evidência, a célula diz "não medido".

### 4.1 Armazenamento de tensores

| Aspecto | HPSI v0.1 | Safetensors | GGUF | Formato de framework (`.pt`, `.npz`) |
|---|---|---|---|---|
| Estrutura | container único com cabeçalho + diretórios + payload | cabeçalho JSON + payload contíguo | cabeçalho + metadados + tensores alinhados | serialização dependente da biblioteca |
| Acesso aleatório | **[F]** sim, `read_at` por bloco | **[F]** sim, por offsets do cabeçalho | **[F]** sim, por offsets | **[H]** depende do formato; `.pt` costuma exigir carregar o objeto |
| Cópia de chaves duplicadas | **[F]** metadados não rejeitam duplicatas (achado F-07) | **[F]** rejeitado pelo importador HPSI via visitor | não verificado | não verificado |
| Dtypes | **[F]** IDs 1–16, incluindo F4/F6 com alinhamento em bits | **[F]** tabela de bits por dtype no importador | não verificado | amplo |
| Interoperabilidade | **[F]** leitor próprio e ferramentas Python independentes de auditoria/paridade | **[F]** ecossistema amplo | **[F]** ecossistema de inferência | **[F]** específico por framework |
| Integridade embutida | **[F]** CRC32C opcional por região | **[F]** não prevê checksum interno | **[F]** não prevê checksum interno | varia |
| Maturidade no repositório | **[F]** implementado e testado | **[F]** apenas leitura (importação) | **[F]** não suportado | **[F]** não suportado |

**Leitura [R]:** HPSI não compete com Safetensors em interoperabilidade e não deve tentar. A vantagem defensável é o acesso aleatório a representações comprimidas por bloco com integridade declarada — algo que Safetensors não oferece. Exportação para Safetensors seria um recurso de interoperação, não um substituto.

### 4.2 Compressão

| Alternativa | Formato de frame | Acesso aleatório por bloco | Licença da biblioteca de referência | Estado no HPSI |
|---|---|---|---|---|
| RAW (atual) | não se aplica | **[F]** sim | — | implementado |
| Zstandard | **[F]** frame padronizado, independente | **[F]** sim, se um frame por bloco | **[F]** MIT/Apache-2.0 (bindings) e MIT (implementação pura) | identificador reservado, sem decoder |
| LZ4 frame | **[F]** frame independente | **[F]** sim | **[F]** BSD-2-Clause (referência) | não previsto |
| gzip/zlib | **[F]** fluxo único, não indexado | **[F]** não, sem índice externo | **[F]** zlib (permissiva) | não previsto |

**Leitura [R]:** Zstandard é o único com especificação já escrita na v0.1 e com formato de frame autoindexado. LZ4 seria mais simples e possivelmente mais rápido, mas trocaria taxa de compressão; **não há medição no repositório** e a decisão não deve ser tomada por intuição. gzip está descartado para acesso aleatório por bloco.

### 4.3 Quantização

| Alternativa | Estado no HPSI | Evidência disponível |
|---|---|---|
| RAW F32 | implementado | referência de compatibilidade |
| VQ aditivo com codebooks (1–4) | **[F]** implementado como dois tensores RAW | **[F]** erro L2 relativo sintético 0,346–0,763 em matriz 256×256; ponderado por ativação 0,132 no teste sintético (`docs/benchmark-vq.md`) |
| INT8 afim / 4-bit de grupo (GPTQ/AWQ) | não implementado | **[F]** não há código nem medição no repositório |
| Baixo rank | identificador reservado | nenhuma medição |

**Leitura [R]:** a evidência existente indica que o VQ atual **não** substitui pesos densos em qualidade — o próprio documento de benchmark diz isso. Comparar com GPTQ/AWQ exigiria medir os dois no mesmo tensor e no mesmo critério; isso não foi feito e não pode ser afirmado.

### 4.4 Importação e exportação

| Aspecto | Estado |
|---|---|
| Entrada suportada | **[F]** Safetensors F32/F16/BF16, rank-2 para VQ, qualquer rank para cópia RAW |
| Preservação | **[F]** `copy_raw_payload` copia bytes sem decodificar, em blocos de até 64 KiB |
| Transposição | **[F]** `Conv1D` suportado por leitor transposto em tiles ≤ 4 MiB |
| Publicação | **[F]** arquivo temporário + `sync_all` + reabertura + `verify_all` + `hard_link` |
| Exportação | **[F]** ausente |
| Outros formatos de entrada | **[F]** ausentes |

**Leitura [R]:** exportação HPSI → Safetensors é a melhoria de interoperação com melhor relação custo/benefício, mas só faz sentido depois de a representação comprimida estar validada; exportar um artefato cuja qualidade não foi medida não agrega.

### 4.5 Integridade

| Alternativa | Cobertura | Custo | Detecta produtor malicioso? |
|---|---|---|---|
| CRC32C por região (atual) | **[F]** opcional, por metadados e por bloco | **[F]** baixo | **[F]** não |
| Hash criptográfico (SHA-256) | não implementado | médio | não, sem assinatura |
| Assinatura (Ed25519) | não implementado | alto | sim, com gestão de chaves |

**Leitura [R]:** nenhuma mudança de integridade é necessária na v0.2. Se houver requisito de autenticidade, ele deve vir com um caso de uso e uma decisão de gestão de chaves; não deve ser adicionado "por precaução".

---

## 5. Roadmap priorizado

Esforços são **estimativas em dias-engenheiro**, não medições. Cada item tem gate de segurança, impacto de compatibilidade e critério de aceitação.

### 5.1 P0 — necessário antes de qualquer decoder

| ID | Item | Depende de | Aceitação | Segurança | Compatibilidade | Esforço |
|---|---|---|---|---|---|---|
| P0-1 | Corrigir a varredura quadrática de proveniência e impor teto de entradas | — | teste com 100k entradas conclui em tempo linear; teto retorna erro tipado | fecha achado F-01 (DoS) | nenhuma mudança de formato; pode rejeitar metadados hoje aceitos | 1–2 d |
| P0-2 | Fuzzing de `hpsi-ops`: Safetensors, calibração, manifesto, auditoria de orientação, executor VQ | P0-1 (para o alvo de auditoria) | 5 alvos compilando e executando em campanha noturna; nenhum crash | fecha lacuna L1/L2 | nenhuma | 8–12 d |
| P0-3 | Validação real T0 com um modelo ≤ 160M | autorização de download | relatório com SHA-256, CRC, determinismo e erro por tensor | nenhuma | nenhuma | 5–8 d |
| P0-4 | Gates de CI: cobertura de fuzz medida e comparada, artefatos publicados | P0-2 | baseline de cobertura registrado no repositório | fecha L5 | nenhuma | 3–5 d |
| P0-5 | Documento normativo do par de tensores VQ em RAW | — | spec publicada, sem alterar `format-v0.1.md` | nenhuma | nenhuma (documenta o que já existe) | 3–4 d |

**P0 total: ≈20–31 dias-engenheiro.**

### 5.2 P1 — habilitar o primeiro decoder e ampliar a validação

| ID | Item | Depende de | Aceitação | Segurança | Compatibilidade | Esforço |
|---|---|---|---|---|---|---|
| P1-1 | Infraestrutura de decoder: trait, teto de saída por bloco, erros tipados, comando de CLI | P0-2, P0-4 | nenhum codec habilitado ainda; limites testados | define o teto contra bombas | aditivo | 4–6 d |
| P1-2 | Decoder `ZSTD_FRAME` | P1-1, decisão de biblioteca | frame válido decodifica; saída exata; inválidos recusados; alvo de fuzz dedicado | fecha bomba de descompressão | container 0.1 inalterado | 9–13 d |
| P1-3 | Validação real T1 (≥ 4 modelos, eixos da §4.2 do plano de validação) | P0-3 | matriz completa com resultados por modelo | nenhuma | nenhuma | 4–6 d |
| P1-4 | Endurecimento de JSON: chaves duplicadas em metadados | decisão de compatibilidade | comportamento documentado e testado | fecha F-07 | **[D]** pode rejeitar artefatos v0.1 | 2–3 d |

**P1 total: ≈19–28 dias-engenheiro.**

### 5.3 P2 — condicional e opcional

| ID | Item | Depende de | Aceitação | Observação |
|---|---|---|---|---|
| P2-1 | `HPSI_CODEBOOK_V1` (spec + decoder) | P1-3 e decisão A/B | paridade bit a bit com o par RAW; fuzz; custo medido | só se a validação real mostrar necessidade |
| P2-2 | `HPSI_LOW_RANK_V1` (spec + decoder) | P2-1 ou caso de uso | reconstrução com tolerância declarada; custo medido | pesquisa aplicada |
| P2-3 | Exportação HPSI → Safetensors | P1-3 | artefato exportado reabre e compara byte a byte quando RAW | interoperação |
| P2-4 | Validação real T2 (escala 0,5B–1,5B) | P1-3 | memória e tempo dentro do orçamento | opcional para v0.2 |
| P2-5 | Pesquisa `HPSI_LOOKUP_V1` / `HPSI_RESIDUAL_V1` | caso de uso aprovado | documento de decisão, sem implementação | provavelmente v0.3 |

**P2 total: não comprometido; ≈15–23 d apenas para P2-1.**

### 5.4 Requisito necessário vs. melhoria opcional

| Necessário para a v0.2 | Opcional |
|---|---|
| P0-1, P0-2, P0-3, P0-4 | P0-5 (documental, mas recomendado) |
| P1-1, P1-2 | P1-4 |
| P1-3 (uma execução real completa) | P2-4 |
| Documentação de compatibilidade | P2-1, P2-2, P2-3, P2-5 |

---

## 6. Sequência recomendada e gates

```text
G0  baseline congelada (esta missão)
 └─ P0-1 ─ P0-2 ─ P0-4
      └─ P0-5
      └─ P0-3 ── G1 (validação real T0 aprovada)
                  └─ P1-1 ─ P1-2 ── G2 (decoder ZSTD aprovado)
                              └─ P1-3 ── G3 (diversidade real aprovada)
                                          └─ P2-1 ── G4 (codec 3 decidido)
```

| Gate | Critério de passagem |
|---|---|
| G1 | T0 executado com `verify` OK, determinismo comprovado e relatório publicado |
| G2 | `ZSTD_FRAME` passa fuzz de release 24 h, limites de saída testados, nenhuma alteração de container |
| G3 | Matriz T1 completa nos eixos obrigatórios, sem regressão de importação |
| G4 | Decisão registrada sobre codec 3 (opção A ou B), com dados de erro e custo |

Nenhum gate é pulado. Se G1 falhar, P1 e P2 não começam.

---

## 7. Riscos

| Risco | Prob. | Impacto | Mitigação |
|---|---|---|---|
| DoS pela auditoria quadrática (F-01) | média | alto | P0-1 imediato |
| Regressão silenciosa no importador sem fuzz | média | alto | P0-2 |
| Decoder Zstandard introduzir bomba de saída | média | alto | teto por bloco antes de habilitar (P1-1) |
| Validação real revelar que o VQ atual é inadequado | alta | médio | decisão de codec 3 já é condicional |
| Escopo crescer para inferência completa | média | alto | não-objetivo explícito na §3.2 |
| Comparações de desempenho sem CPU registrada | alta | médio | exigir ambiente declarado em todo relatório |
| Dependência C quebrar build reprodutível | média | médio | decidir biblioteca com critérios registrados |
| Limiares de qualidade definidos tarde | média | médio | definir após a primeira medição, antes de G3 |

---

## 8. Decisões que exigem aprovação

1. **[D]** Aprovar P0 completo e o orçamento de fuzzing do plano de segurança.
2. **[D]** Autorizar o download e o uso do modelo T0 (e qual).
3. **[D]** Escolher a biblioteca Zstandard (bindings C ou pura Rust).
4. **[D]** Decidir se a v0.2 inclui `HPSI_CODEBOOK_V1` ou apenas `ZSTD_FRAME`.
5. **[D]** Decidir sobre a rejeição de chaves JSON duplicadas em metadados (P1-4).
6. **[D]** Confirmar que exportação, T2 e codecs 5–6 ficam fora da v0.2.

---

## 9. Critérios de conclusão da v0.2

A v0.2 está concluída quando, cumulativamente:

1. P0-1 a P0-4 estão fechados com evidência no repositório.
2. A validação T0 está publicada com determinismo comprovado.
3. Existe pelo menos um decoder habilitado com fuzz de release e teto de saída testado **ou** uma decisão registrada de não habilitar nenhum.
4. A documentação de formato distingue claramente o que é container 0.1, o que é especificação de payload e o que seria uma versão 0.2 de container.
5. Nenhum artefato v0.1 deixou de ser lido por um leitor v0.2.
6. Nenhuma afirmação de qualidade ou desempenho no relatório final carece de medição correspondente.

---

## 10. Limitações deste plano

1. As estimativas de esforço não foram validadas com execução; são ordens de grandeza para priorização.
2. Nenhuma campanha de fuzzing, importação real ou medição de desempenho foi executada nesta missão.
3. As licenças dos modelos candidatos precisam ser reconferidas na revisão fixada antes de qualquer download.
4. A comparação da §4 descreve propriedades documentadas; não substitui medição comparativa.
5. Os limiares de qualidade permanecem indefinidos por decisão explícita: defini-los sem medição seria arbitrário.
