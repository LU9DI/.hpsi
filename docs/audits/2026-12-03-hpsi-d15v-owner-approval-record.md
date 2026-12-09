# D-15V — Registro formal de aprovação do proprietário (R-2 / D1–D7)

- **Data da aprovação:** 2026-12-03 (America/Sao_Paulo)
- **Data do registro:** 2026-12-03
- **Repositório:** `C:\Users\lucas\HPSI`
- **Branch:** `feat/hpsi-v0.2-p0-4-smollm2-t0`
- **HEAD:** `7fefc8408efa9a7a2521c25b37b267f4a35f9936`
- **Status:** `OWNER_DECISIONS_RECORDED_IMPLEMENTATION_NOT_AUTHORIZED`
- **Natureza:** decisão do proprietário, registrada formalmente. **Não** é resultado de auditoria independente, não é aprovação de implementação e não altera artefatos técnicos.
- **Fonte da aprovação:** aprovação explícita do proprietário, em 2026-12-03, das sete recomendações D1–D7 do pacote `docs/audits/2026-12-03-hpsi-d15t-r2-owner-decision-package-revision-01.md` (31495 bytes, 516 linhas, SHA-256 `8e044d99c6f3701a244ec8896e0f6757c199c2ec077989d4dc70c8f1f4d7a44c`).
- **Escopo:** registrar D1–D7, consolidar requisitos, planejar implementação e migração, mapear impactos e definir critérios de aceitação/testes. **Nenhuma** implementação é autorizada; **B3.6 não é liberado**.

---

## 1. Gate de integridade na abertura

| Verificação | Resultado |
|---|---|
| Branch | `feat/hpsi-v0.2-p0-4-smollm2-t0` |
| HEAD | `7fefc8408efa9a7a2521c25b37b267f4a35f9936` |
| Índice (`git diff --cached`) | vazio |
| Arquivos rastreados modificados (`git diff`) | nenhum |
| `git status --porcelain` | 84 entradas, todas `??` |
| Stash | vazio |

Baseline compatível com a expectativa. Nenhum arquivo foi descartado, corrigido ou revertido. [E]

---

## 2. As sete decisões aprovadas

| Decisão | Aprovação | Determinação | Efeito normativo registrado |
|---|---|---|---|
| D1 | **APPROVED** | **A — unicidade cross-entry** | `name` e `alias` pertencem a um namespace único por manifesto; nenhum alias coincide com `name` ou alias de outra entrada, nas duas ordens. |
| D2 | **APPROVED** | **V1-IN** | O v1 entra na correção: colisões cross-entry passam a ser rejeitadas, com quebra de compatibilidade explicitamente documentada. |
| D3 | **APPROVED** | **V3-TARGET** | O v1 segue D2 e mantém a aceitação de self-alias até o alvo futuro; o v2 continua descartando e o v3 continua recusando (N31). Self-alias fica como residual R-2a. |
| D4 | **APPROVED** | **E-REUSE** | v3 reutiliza `v3.schema.duplicate_alias`, sem código novo; v1/v2 usam texto estável nomeando as duas entradas e o nome disputado. |
| D5 | **APPROVED** | **T-FULL** | Matriz completa de testes, cobrindo O1/O2 puros, alias-alias, nome-canônico/alias, self-alias explícito e derivado, `shared`, Rust/Python, v1/v2/v3, mensagens/códigos e paridade. |
| D6 | **APPROVED** | **INV-LOCAL** | Inventário limitado ao escopo local, somente leitura, sem rede e sem alegações de cobertura externa; o universo externo permanece desconhecido. |
| D7 | **APPROVED** | **AUTH-LATER** | A implementação exige autorização futura, separada e específica; esta aprovação não a concede. |

As sete aprovações são decisões do proprietário. Nenhuma foi inferida de auditoria, de código ou de conveniência técnica. [E-D15V]

---

## 3. Registro por decisão

### 3.1 D1 — unicidade cross-entry (A)

Determinação aprovada: **A**, com escopo cross-entry. Nenhum `alias` pode coincidir com o `name` canônico nem com o `alias` de outra entrada do mesmo manifesto, em qualquer ordem de declaração. O self-alias é tratado por D3; o v1 é incluído por D2. A implementação não é autorizada por esta decisão.

### 3.2 D2 — v1 na correção (V1-IN)

Determinação aprovada: **V1-IN**. O v1 passa a rejeitar colisões cross-entry, aceitas antes. A quebra de compatibilidade é parte da decisão, não efeito colateral oculto: deve ser documentada com nota de quebra e orientação de migração. A execução do inventário local (D6) precede a implementação; nenhuma promessa de compatibilidade retroativa é feita.

### 3.3 D3 — self-alias (V3-TARGET)

Determinação aprovada: **V3-TARGET**. O v3 mantém a política restritiva (self-alias recusado; N31 preservado); o v2 mantém o descarte; o v1 mantém a aceitação de self-alias conforme o alvo futuro. Com D2 = V1-IN, o v1 rejeita cross-entry mas continua aceitando self-alias: essa divergência permanece **residual (R-2a)** e não pode ser contada como R-2 fechado.

### 3.4 D4 — forma de erro (E-REUSE)

Determinação aprovada: **E-REUSE**. O v3 reutiliza `v3.schema.duplicate_alias`, sem código novo e sem reabrir o catálogo fechado. v1 e v2 usam texto estável que nomeia as duas entradas e o nome disputado, independentemente da ordem de checagem. A mensagem não elege “primeiro vencedor”.

### 3.5 D5 — matriz de testes (T-FULL)

Determinação aprovada: **T-FULL**, com a cobertura detalhada na seção 5. Nenhum teste é criado nesta etapa; a matriz é requisito para a implementação futura.

### 3.6 D6 — inventário (INV-LOCAL)

Determinação aprovada: **INV-LOCAL**. O inventário, quando executado, limita-se a caminhos locais fornecidos e manifests do repositório; é somente leitura, sem rede, sem upload e sem publicação de nomes ou bytes. O resultado declara o universo coberto e as lacunas; **não** pode afirmar cobertura externa. A execução exige autorização específica.

### 3.7 D7 — autorização de implementação (AUTH-LATER)

Determinação aprovada: **AUTH-LATER**. A implementação de D1–D7 não está autorizada. Uma autorização futura deverá ser específica, nomeando arquivos, comportamentos, testes e migração. Esta aprovação não inicia B3.6, não altera D15J e não cria commits.

---

## 4. D2 — risco obrigatório de compatibilidade v1

Registrado como risco normativo da decisão, não como ressalva opcional:

1. Manifests v1 externos podem depender da aceitação anterior de colisões cross-entry.
2. Não existe inventário externo completo; o universo é desconhecido.
3. A mudança pode rejeitar documentos antes aceitos.
4. A quebra deverá ser documentada, com orientação de migração, antes de a implementação ser autorizada.
5. **Não há promessa de compatibilidade retroativa.**

O inventário local (D6) reduz o desconhecido, mas não o elimina: nenhum resultado local pode ser apresentado como cobertura do universo externo.

---

## 5. D5 — critérios da matriz de testes

A matriz T-FULL deverá cobrir, no mínimo:

- O1 e O2 puros;
- colisões alias-alias;
- colisões nome-canônico/alias nas duas ordens;
- self-alias explícito e derivado;
- o caso `shared`;
- Rust e Python;
- manifests v1, v2 e v3;
- mensagens e códigos de erro;
- paridade entre as implementações.

As categorias **`DECLARED_ALIAS_ALIAS`**, **`EFFECTIVE_ALIAS_ALIAS`** e **`CROSS_LITERAL`** permanecem separadas nos dados e nos relatórios:

| Categoria | Definição | Não pode ser confundida com |
|---|---|---|
| `DECLARED_ALIAS_ALIAS` | interseção das listas `aliases` como escritas | alias derivado de `role_evidence` |
| `EFFECTIVE_ALIAS_ALIAS` | interseção após derivar `aliases` de `role_evidence` quando o campo falta | contagem apenas declarada |
| `CROSS_LITERAL` | nome de uma entrada presente nos `aliases` de outra | colisão alias×alias |

---

## 6. Escopo autorizado e limites

### 6.1 Autorizado

- Registrar formalmente D1–D7.
- Consolidar os requisitos normativos.
- Elaborar o plano de implementação e de migração.
- Identificar impactos em Rust, Python, manifests e documentação.
- Definir critérios de aceitação e testes.

### 6.2 Não autorizado

- Modificar código.
- Alterar fixtures persistentes.
- Mudar contratos ou parsers.
- Iniciar a implementação de D1–D7.
- Iniciar B3.6.
- Criar commits ou realizar operações remotas (push, merge, rebase, tag, release, publicação ou deploy).

D7 é explícita: **AUTH-LATER**. A autorização de implementação será uma decisão futura e separada.

---

## 7. Documentos predecessores

| Documento | Bytes | Linhas | SHA-256 |
|---|---:|---:|---|
| D-15T original | 30779 | 515 | `21137684acd3aa231e72c7cb48adb50ff3f38f1cf2c9c37e8fe16fba8e72ae2c` |
| D-15T revision-01 | 31495 | 516 | `8e044d99c6f3701a244ec8896e0f6757c199c2ec077989d4dc70c8f1f4d7a44c` |
| D-15T revision-02 (esta etapa) | 38025 | 573 | `df336826b4c94baaf12939a396b5d0189dacf3c220601190db4e89fd88fb64cb` |
| D-15U | 17681 | 303 | `2d2dc5e7cc9c952830c49589fa82b0988148be1b049bcebae0dec7b74c3b6add` |
| D-15R revision-01 | 22073 | 309 | `3f58af1d7646dc9a4351d1cd3b87c992d89ff2c90d483cb0f8ae4c08d8ddd127` |
| D-15S | 29157 | 363 | `5beb04bef0350a90139c1d1291fcbe6b20ce8b6654198fed4b315c4801f1a74c` |

---

## 8. Preservação e gate de fechamento

| Verificação | Resultado |
|---|---|
| D-15R revision-01 | inalterado; 22073 / 309 / `3f58af1d...d127` |
| D-15S | inalterado; 29157 / 363 / `5beb04be...a74c` |
| D-15U | inalterado; 17681 / 303 / `2d2dc5e7...6add` |
| D-15T original | inalterado; 30779 / 515 / `21137684...ae2c` |
| D-15T revision-01 | inalterado; 31495 / 516 / `8e044d99...a44c` |
| Código, testes, fixtures, contratos, workflows | nenhuma alteração |
| Commits ou operações remotas | nenhum |

O fechamento mede branch, HEAD, índice, tracked e untracked após a escrita deste registro e da revision-02. O esperado é 86 untracked (84 anteriores + 2 documentos novos), sem qualquer entrada rastreada modificada.

---

## 9. Veredito

**`OWNER_DECISIONS_RECORDED_IMPLEMENTATION_NOT_AUTHORIZED`**

Justificativa:

1. As sete decisões D1–D7 foram registradas como `APPROVED`, com as determinações nomeadas e a data da aprovação (2026-12-03).
2. A aprovação é do proprietário, não resultado de auditoria independente.
3. O escopo autorizado é documental: registro, requisitos, plano, impactos e critérios.
4. A implementação não está autorizada: D7 = AUTH-LATER; B3.6 permanece bloqueado; nenhum código, fixture, contrato ou parser foi alterado.
5. R-2 permanece aberto na implementação, e o self-alias no v1 permanece residual (R-2a).

*Fim do registro D-15V.*
