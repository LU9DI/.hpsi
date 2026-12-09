# HPSI — Relatório da Fase 4.2: papéis de tensores e oráculo por identidade

Data: 2026-11-06 (UTC). Escopo executado: itens A e B da ordem (`tensor_role` +
`index_axis`, oráculo por identidade de tensor). Nenhuma alteração no formato
físico HPSI v0.1. Nenhum commit, push, merge ou deploy.

---

## 1. Estado inicial e final do Git

| | inicial | final |
|---|---|---|
| branch | `feat/hpsi-core-container` | `feat/hpsi-core-container` |
| HEAD | `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` | `68843a93b8cdb51d3d5c905d3d841bfa7d88e34b` |
| `git diff --cached` | vazio | **vazio** (nada staged) |
| `git diff --stat` | 15 arquivos, 1852(+)/156(−) | 15 arquivos, 2067(+)/157(−) |
| untracked | 34 caminhos | 36 caminhos (2 novos módulos + 1 novo arquivo de teste) |

Evidências: `baseline/git-state-phase42-start.txt`, `baseline/git-state-phase42-final.txt`.
Não foram executados `git reset`, `git clean`, `git checkout --` nem qualquer
descarte. Baselines e relatórios anteriores em `.tmp-phase4/baseline/` intactos;
os `.bak`, fixtures sintéticas e containers existentes não foram sobrescritos —
as saídas novas desta fase foram escritas em caminhos novos
(`.tmp-phase4/probes/…`, `audit/functional/parity-identity-oracle.json`).

## 2. Arquivos modificados

| arquivo | natureza |
|---|---|
| `crates/hpsi-ops/src/orientation.rs` | `TensorRole`, `RoleAssurance`, matriz `check_role_layout`, `effective_orientation`, auditoria de papéis, recusa do executor |
| `crates/hpsi-ops/src/model_import.rs` | `role`/`index_axis` no plano; papel derivado de `module_type`; `ModelImportPlan::apply_architecture_roles` |
| `crates/hpsi-ops/src/model_import_writer.rs` | emite `tensor_role`/`index_axis`; recusa plano com papel contradizendo o layout |
| `crates/hpsi-ops/src/lib.rs` | exporta `TensorRole`, `RoleAssurance` |
| `apps/hpsi-cli/src/main.rs` | aplicação de papéis antes de escrever; preflight com conjunto de papéis |
| `apps/hpsi-cli/src/orientation.rs` | renderização de `tensor_role`, `role_assurance`, `index_axis`, `architecture_roles`, contadores e notas |
| `crates/hpsi-ops/examples/audit_reconstruction.rs` | oráculo passa a usar o layout implicado pelos papéis; registros com papel e eixo; novos estados |
| `crates/hpsi-ops/tests/orientation_contract.rs` | patches de adulteração mantêm papel consistente; +18 testes de papel |
| `tools/audit_hpsi_container.py` | matriz de papel independente, `classify_role`, `entailed_orientation`, manifest com papéis, campos e achados novos, markdown/CLI |
| `tools/architecture_manifest_from_calibration.py` | emite `tensor_role` a partir de `module_type` |
| `tools/eval_hpsi_parity.py` | oráculo por identidade; `source_layout` com papel/eixo; recusas explícitas |
| `tests/test_audit_hpsi_container.py` | +48 casos de papel/estado; ajuste de duas mensagens esperadas |
| `docs/format-v0.1.md` | nova §4.2 (papel aditivo) e registro do item pendente |
| `docs/orientation-policy.md` | §3 papéis, renumeração, limites |
| `docs/transformer-activation-capture.md` | papel por classe; embeddings não capturados e por quê |

## 3. Arquivos novos

- `tools/architecture_oracle.py` — oráculo puro (sem torch): `WeightFact`,
  agrupamento por identidade, `source_layout`, resolução canônica.
- `tests/test_architecture_oracle.py` — 24 testes `unittest` (visíveis tanto ao
  pytest quanto ao `unittest discover` da CI, sem dependência de torch).
- `.tmp-phase4/probes/*` — sondas de desenho e evidências (`roles.safetensors`,
  `untied.safetensors`, `gpt2-roles.json`, `gpt2-roles.hpsi`, auditorias). Não
  fazem parte do produto.

## 4. Decisões de contrato

1. **Duas dimensões separadas.** `weight_orientation` = layout de projeção;
   `tensor_role` = função arquitetural. Nenhum substitui o outro, e a confirmação
   de uma não contamina a outra (`RoleAssurance` é independente de
   `OrientationAssurance`).
2. **Matriz única, aplicada em dois lugares.** A mesma função governa a entrada
   do manifest e a provança do container (`check_role_layout` em Rust,
   `role_layout_problem` no auditor Python), de modo que um producer não possa
   emitir o que um definition recusa.
3. **Papel aditivo e opcional.** A chave vive em `user.source_tensors[]`, objeto
   descritivo; `docs/format-v0.1.md:82` já permitia propriedades desconhecidas em
   descritivos e o writer só restringe chaves de topo. Entrada sem `tensor_role`
   é lida **exatamente** como antes.
4. **Tabela indexada não entra no matvec.** `resolve_vq_layout` recusa
   `embedding_table` e `other` sem exceção; `unknown` permanece sujeito ao
   critério ordinário de não-verificado, que a aceitação explícita pode levantar.
5. **`unknown` ≠ `other` ≠ pré-papel.** Os três estados são distinguíveis no
   output (`role_not_declared` / `role_declared_not_confirmed` /
   `role_unknown`) — requisito §2.C cumprido sem recolocar `legacy_default` como
   fallback universal.
6. **Nenhum papel é inferido.** Papéis e eixos só existem porque um producer com
   evidência de classe os escreveu; lookup do manifest é por nome exato.
7. **Calibração de embeddings não foi inventada.** `diagonal_second_moment` é
   recusada em `embedding_table` (achado de contrato, testado nos dois lados).
8. **Item deliberadamente não implementado** (exige decisão de schema público):
   permitir `embedding_table` **sem** token de arrangement. v0.1 exige
   `weight_orientation` para todo rank-2, então a tabela registra o eixo de
   indexação **e** o arrangement usado, e os leitores tratam o token como fato de
   codificação. Detalhe em §9.

## 5. Mudanças no oráculo (entrega A)

`orientation_oracle_from_model` deixou de indexar por caminho de módulo. Agora:

- nomes vêm de `named_parameters(remove_duplicate=False)`;
- papel/layout/eixo vêm das classes dos módulos (`nn.Linear`, `Conv1D`,
  `nn.Embedding`) via `classify_module_weight`;
- os fatos são agrupados por **identidade de objeto** (`id(tensor)`), produzindo
  uma entrada por **cada** alias, com `canonical_name` = primeiro alias em ordem
  lexicográfica (determinístico, independente da ordem de iteração);
- dois objetos com valores idênticos **não** são agrupados: compartilhamento é
  relação de identidade, não de conteúdo;
- conflito de layout, conflito de eixo ou um nome reivindicado por dois objetos →
  entrada registrada como **não resolvida**, com motivo; nada é adivinhado.

Efeito direto sobre o defeito da Fase 4.1: um container que gravou
`transformer.wte.weight` agora encontra evidência sob esse nome, porque o mesmo
objeto também responde por `lm_head.weight`.

## 6. Pesos compartilhados

- **Atrelados (fixture real)**: o bundle já resolvia por identidade; o oráculo
  passou a fazer o mesmo, e o container guarda **um** tensor. Sob o contrato de
  papel, o `wte` amarrado declara o papel com que foi codificado
  (`linear_projection`), enquanto a definição declara os dois
  (`architecture_roles=[embedding_table, linear_projection]`); o audit mostra o
  conjunto. Isto é uma limitação documentada do registro de papel único, não uma
  contradição.
- **Desatrelados (sonda `untied.safetensors`)**: valores idênticos geram codebook
  e índices **byte-idênticos** após o import (512 B + 24 B em cada cópia) —
  portanto não há deriva numérica — mas a informação é armazenada duas vezes
  (1072 B no lugar de 536 B) e nada no container registra o compartilhamento.
- Deduplicação física continua **fora de escopo**: `representation_ref`/
  `auxiliary_ref` não foram preenchidos nem redefinidos; nenhum writer os usa hoje.

## 7. Embeddings

Com evidência de modelo (`--architecture` com papéis), o importador:

- registra `tensor_role=embedding_table` + `index_axis=0` para a tabela sem
  evidência de projeção, e a mantém **fora do caminho VQ** via `preserve_raw`
  (rota já existente), em vez de codificá-la como multiplicação;
- recusa-se a transformar em tabela pura um tensor cuja calibração mediu
  ativações de entrada (o capture o alcança como projeção — contradição a resolver
  na definição, não no encoder);
- recusa-se a representar tabela indexada no eixo 1 sob proveniência sem
  calibração, porque v0.1 só permite esse arrangement com um objeto de calibração
  que uma tabela não pode honestamente carregar.

Prova end-to-end (fixture sintético, container novo
`.tmp-phase4/probes/gpt2-roles.hpsi`):

```
orientation summary: rank2=6 confirmed=6 declared_not_verified=0 square_not_verifiable=0
                     roles_declared=6 roles_confirmed=6 indexed_tables=1 roles_not_declared=0
transformer.wpe.weight disposition=preserve_raw tensor_role=embedding_table index_axis=0 role_assurance=role_confirmed
transformer.wte.weight disposition=quantize_vq tensor_role=linear_projection architecture_roles=[embedding_table,linear_projection]
```

Na Fase 4.1 este mesmo import dava `declared_not_verified=1` e
`square_not_verifiable=1` com 0 confirmações arquiteturais; hoje as seis matrizes
rank-2 — incluindo a quadrada `attn.c_proj` `[16,16]` — estão confirmadas contra a
definição.

## 8. Compatibilidade com legado

- Containers sem `tensor_role` (todos os existentes) são lidos sem mudança: o
  teste `test_end_to_end_a_pre_role_container_is_read_unchanged` verifica
  `role_not_declared` em todos os registros e os mesmos estados de orientação da
  Fase 4; `entries_that_state_no_role_are_read_exactly_as_before` cobre o lado Rust.- Os quatro casos de §2.C são distinguíveis: pré-papel (`roles_not_declared=6`),
  novo sem evidência (`tensor_role=unknown`), papel declarado e confirmado
  (`role_confirmed`), papel conhecido não-projeção (`not_a_projection`).
- A política de `legacy_default` não mudou de significado; apenas deixou de ser
  um rótulo universal para novos imports sem classe conhecida.

## 9. Testes executados e resultados exatos

| comando | resultado |
|---|---|
| `cargo fmt --all -- --check` | exit 0 |
| `cargo clippy --workspace --all-targets -- -D warnings` | exit 0, zero avisos |
| `cargo test --workspace --all-targets --no-fail-fast` | exit 0 — **243** testes |
| `python -m pytest tests -q` | exit 0 — **150** testes |
| `python -m unittest discover -s tests -p "test_*.py"` | exit 0 — **55** testes (os 24 de oráculo são visíveis à descoberta da CI) |
| `python -m compileall -q tools tests` | exit 0 |
| auditoria cruzada Rust↔Python no container com papéis | 0 divergências numéricas; 16/16 tensores concordam em papel, eixo e estado |
| paridade funcional com oráculo de identidade | exit 0; controle de identidade `rel-L2 = 0.000e+00`; nenhum container rejeitado no modo `architecture` |

Paridade medida (`.tmp-phase4/baseline/parity-phase42-identity-oracle.txt`):

| container | política | logits rel-L2 | argmax | ppl |
|---|---|---|---|---|
| `gpt2-calibrated.hpsi` | declared | 0.399611 | 0.8125 | 10.7181 → 10.6324 |
| `gpt2-calibrated.hpsi` | architecture | 0.399611 | 0.8125 | 10.7181 → 10.6324 |
| `probes/gpt2-roles.hpsi` | declared | **0.240770** | **0.9375** | 10.7181 → 10.6485 |
| `probes/gpt2-roles.hpsi` | architecture | **0.240770** | **0.9375** | 10.7181 → 10.6485 |

Dois resultados importam aqui:

1. **A política `architecture` deixou de recusar.** Na Fase 4.1 ela devolvia
   `REJECTED — transformer.wpe.weight: the model definition supplies no
   orientation for this tensor`; hoje resolve cada tensor por identidade de
   parâmetro e por papel, e os dois modos coincidem exatamente — o que é a
   evidência de que o metadata declarado concorda com a definição do modelo.
2. **O import com papéis é numericamente melhor**, não apenas mais honesto:
   preservar `wpe` como tabela indexada em vez de quantizá-la como projeção
   reduziu a distorção dos logits de 0.399611 para 0.240770 e elevou a concordância
   de argmax de 0.8125 para 0.9375. Isto é medida numérica de fixture sintético:
   diz respeito à fidelidade da reconstrução, não à qualidade de um modelo.

Distribuição Rust por alvo: 4 (`hpsi` unit) + 15 (CLI) + 46 (format) + 14 + 3 + 9
+ 78 (ops unit, inclui os 11 de `orient_tests`) + 11 (`direct_vq`) + **47**
(`orientation_contract`, 29→47) + 13 (`reconstruction_regression`) + 3
(`vq_quality`) = 243.

Reconciliação: 225 (fim da Fase 4) + 18 (`orientation_contract`) = 243. Python:
78 → 150 (= +24 do arquivo de oráculo + 48 casos de papel). Dois testes foram
atualizados por mudança de texto de mensagem/`module_type`→papel, sem redução de
asserção: `test_architecture_oracle_refuses_incomplete_manifests` e
`test_architecture_manifest_is_built_from_module_classes_not_names` (agora
também verifica o papel).

## 10. Testes não executados e motivos

- O import `--architecture` com papéis **não** tem teste automatizado no pytest:
  o container com papéis é gerado em `.tmp-phase4/probes/` por script de sonda.
  Evidência de comando existe (`baseline/phase42-roles-e2e.txt`,
  `phase42-roles-audits.txt`, `parity-phase42-identity-oracle.txt`); falta
  promover a sonda a fixture de teste.
- `tools/eval_hpsi_parity.py` foi executado, mas apenas no venv de captura
  (`.venv-capture`: torch 2.15.0+cpu, transformers 5.22.1), porque o módulo
  importa torch no topo. Não há passo de CI que instale torch, logo a paridade
  não é verificada automaticamente em CI — e os testes do oráculo foram
  deliberadamente escritos num módulo sem torch para rodarem lá.
- Validação com checkpoint treinado real: impossível neste ambiente — não há
  modelo treinado em cache (ver §12) e baixar é proibido.
- Testes de gather/row para embeddings: não existem porque o kernel não foi
  implementado (fora de escopo por determinação da ordem).

## 11. Limitações remanescentes

1. Um papel por tensor no container; papéis múltiplos vivem só na definição.
2. Tabela indexada continua obrigada a declarar um token de arrangement (v0.1
   exige), então o contrato "embedding não declara orientação" não está inteiro.
3. Tabela com `index_axis=1` sem evidência de projeção não é importável.
4. Sem kernel de lookup: tabelas preservadas RAW não ganham compressão.
5. Colisões de transposição inalteradas: quadradas sempre, e `16x32 ↔ 32x16`.
6. `representation_ref`/`auxiliary_ref` seguem dormentes; compartilhamento físico
   não expresso.
7. O gerador de manifest só conhece `linear`/`conv1d`; papéis de tabela dependem
   de manifest autoriado a partir da definição do modelo.

## 12. Riscos ainda abertos

- **Schema público pendente**: relaxar "todo rank-2 declara `weight_orientation`"
  para `embedding_table`. Mudança pequena, mas é decisão de contrato — aguarda
  autorização. Sem ela, §2.B da ordem fica parcialmente satisfeito.
- **Publicação parcial quebra o build**: 13 arquivos essenciais não rastreados; a
  relação de dependências está em §14.
- **CI**: o passo pytest adicionado na Fase 4 ainda não está publicado; até ser,
  a suíte Python nova não roda na CI.
- **Leitores antigos vs. containers novos**: um leitor pré-4.2 ignora `tensor_role`
  e continua interpretando corretamente (nada foi removido). O inverso (leitor
  4.2 + container antigo) também é seguro. Risco real só aparece se um producer
  futuro omitir orientação para tabelas — exatamente o item de schema pendente.
- **Validação real**: sem checkpoint treinado, a evidência numérica é de fixture
  sintético e mede fidelidade numérica, não qualidade de modelo.

## 13. Confirmação: formato físico v0.1 inalterado

Nenhum byte do formato mudou. Header, diretório de tensores, blocos, payload,
CRC32C, offsets, codecs, `representation_ref`/`auxiliary_ref` e a semântica de
leitura dos payloads permanecem intactos; nenhuma gravação de container usou
esses campos de referência. `tensor_role` e `index_axis` existem apenas dentro do
objeto descritivo `user.source_tensors[]`, já coberto pela regra de
propriedades desconhecidas em descritivos. Containers escritos antes desta fase
são reanalisados com resultados idênticos (ver teste de preservação).

## 14. Confirmação: sem escrita no Git

Nenhum `git add`, `commit`, `push`, `merge` ou deploy. Índice vazio no início e
no fim. Arquivos essenciais ainda não rastreados, em ordem de publicação coerente:

1. `crates/hpsi-ops/src/orientation.rs`, `crates/hpsi-ops/src/orient_tests.rs`,
   `crates/hpsi-ops/src/lib.rs`, `activation.rs`, `model_import.rs`,
   `model_import_writer.rs`, `safetensors.rs` — juntos, ou o crate não compila
   (`lib.rs` declara `mod orientation;` e `mod orient_tests;`).
2. `crates/hpsi-ops/tests/orientation_contract.rs`,
   `crates/hpsi-ops/tests/reconstruction_regression.rs`,
   `crates/hpsi-ops/examples/audit_reconstruction.rs`.
3. `apps/hpsi-cli/src/orientation.rs` + `apps/hpsi-cli/src/main.rs` +
   `apps/hpsi-cli/tests/cli.rs` (`main.rs:12` declara `mod orientation;`).
4. `tools/architecture_oracle.py`, `tools/audit_hpsi_container.py`,
   `tools/architecture_manifest_from_calibration.py`, `tools/eval_hpsi_parity.py`,
   `tests/test_architecture_oracle.py`, `tests/test_audit_hpsi_container.py`,
   `.github/workflows/ci.yml` (o passo pytest é o que torna as suítes visíveis).
5. `docs/orientation-policy.md` + `docs/format-v0.1.md` +
   `docs/transformer-activation-capture.md`.

## 15. Vereditos

| dimensão | veredicto |
|---|---|
| Integridade física | **PASSA** — 22 registros CRC32C verificados no container com papéis; padding e diretórios íntegros; nenhuma alteração de formato |
| Correção do mapeamento de identidade | **PASSA** — oráculo agrupa por identidade, com aliases, canônico determinístico e casos ambíguos marcados como não resolvidos (24 testes) |
| Correção de `tensor_role` | **PASSA com ressalva** — os cinco papéis e a matriz estão implementados e testados nos dois lados; a regra "tabela não declara orientação" fica pendente de decisão de schema |
| Correção de `index_axis` | **PASSA para eixo 0** — registrado, validado, implica o arrangement e mantém a tabela fora do matvec; eixo 1 não é importável sob v0.1 |
| Compatibilidade com legado | **PASSA** — ausência de papel preserva o comportamento anterior, verificado por teste dedicado em cada implementação |
| Segurança dos consumidores | **PASSA** — writer recusa plano autocontraditório; executor recusa tabela/out; CLI distingue os quatro casos; auditorias concordam |
| Cobertura de testes | **ADEQUADA** — 243 Rust + 150 Python; lacuna: o caminho e2e de importação com papéis só tem evidência de comando, não de teste |
| Prontidão para produção | **NÃO** — 13 arquivos essenciais sem rastreamento, item de schema público pendente, e2e de papel ainda não promovido a teste, e nenhum dos gates publicados. Testes verdes não são aprovação de produção. |
