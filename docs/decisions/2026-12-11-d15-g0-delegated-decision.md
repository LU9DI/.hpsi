# D-15 G0 — decisão delegada (2026-12-11): NÃO APROVADO

Decisão delegada pelo usuário em 2026-12-11: "Se o teste passou nos
resultados você aprova, caso contrário não, mas tem realmente
funcionar, afinal o hpsi é para que possamos rodar modelos pesados
localmente a um custo de gpu e memória muito baixo."
Avaliação rigorosa executada nesta data. **Resultado: G0 não
aprovado** — critério documentado sem evidência e objetivo real
(velocidade/qualidade de modelo) não demonstrado. Nada foi
deletado; modelo fora do Git; sem release/visibilidade/force-push.

## 1. Fixture reconfirmado (passou)

Download novo de `EleutherAI/pythia-70m-deduped` @
`e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`, verificado antes do uso:
**166.029.852 bytes exatos** e SHA-256
`3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`,
idênticos ao registro histórico (D-15BE/D-15AF G0-13).
Manifesto regenerado nesta VM: `real: 94 entradas, 34392 bytes`,
exit 0, byte-idêntico ao versionado (SHA-256 `95bc7e36…`), com os
94 digests por tensor conferidos (`4d482651…`).

## 2. Critérios G0 um a um (D-15AF §3 / D-15BE §7)

| ID | Critério | Evidência | Estado |
|---|---|---|---|
| G0-01 | Rust alias+fuzz 5+22 | D-15BE (Windows, cargo 1.85); sem cargo nesta VM, não reexecutado aqui | PASS_EVIDENCE (histórico) |
| G0-02 | Python alias 8 | D-15BE | PASS_EVIDENCE (histórico) |
| G0-03 | Python corpus 18 | D-15BE | PASS_EVIDENCE (histórico) |
| G0-04 | Rust v2 11/11 | D-15BE; não reexecutado aqui | PASS_EVIDENCE (histórico) |
| G0-05 | Rust v3 13/13 | D-15BE; não reexecutado aqui (sem toolchain) | PASS_EVIDENCE (histórico) |
| G0-06 | Python v3 101/0/0 | D-15BE; nesta VM (Feature 024) 82+2 skip e 24/1 falha CRLF pré-existente, sem pytest instalado | PASS_EVIDENCE (histórico), divergência de ambiente registrada |
| G0-07 | Falhas só por fixture ausente → 0 | D-15BE + fixture presente | RESOLVED |
| G0-08 | Skips por fixture → 0 | D-15BE | RESOLVED |
| G0-09 | T10, T15/T15-C1, T17, T18, exit codes CLI | **Nunca executados** (D-15AD/AF/BE: NOT_EXECUTED) | **NÃO PASSOU** |
| G0-10 | Existência histórica do checkpoint | logs 16/11 | PASS_EVIDENCE |
| G0-11 | Disponibilidade atual | download novo verificado hoje | PASS_EVIDENCE |
| G0-12 | Identidade criptográfica atual | tamanho+SHA-256 medidos hoje | PASS_EVIDENCE |
| G0-13 | Identidade histórica | `3da38833…` | PASS_EVIDENCE |

O próprio D-15BE (§7.1) registra: enquanto G0-09 não for coberto,
G0 não pode ser declarado aprovado. Critério sem evidência = não
passou. **Isso sozinho impede a aprovação.**

## 3. Objetivo real: memória muito baixa, velocidade, qualidade

Medição em peso real do fixture (Feature 024, PR #23, tensor
`layers.3.mlp.dense_4h_to_h` 512×2048, batch 64, matvec
equivalente — **não é inferência completa nem tokens/s**;
ativações held-out gaussianas sintéticas; VM compartilhada):

| Variante | Bits/peso | MSE peso | Rel.L2 | Latência med. | Pico kernel |
|---|---:|---:|---:|---:|---:|
| FP16 | 16,004 | 0 | 0 | 304 ms | 4,33 MB |
| INT2 | 2,127 | 1,2543e-4 | 0,40666 | 199 ms | 9,04 MB |
| Aditivo 2 (HPSI) | 2,065 | 8,3317e-5 | 0,32955 | 287 ms | 0,35 MB |
| INT4 | 4,128 | 1,0411e-5 | 0,11728 | 234 ms | 9,04 MB |
| Aditivo 4 (HPSI) | 4,128 | 8,5352e-6 | 0,10492 | 378 ms | 0,37 MB |

- **Memória: demonstrada muito baixa** no kernel (0,35–0,37 MB,
  denso materializado = 0; artefato 7,75×/3,88× menor que FP16) e
  erro menor que INT na mesma taxa (MSE −33,6% a ~2 bits, −18,0%
  a ~4 bits).
- **Velocidade: regressão inaceitável hoje** — kernel Python HPSI
  mais lento que INT2 (+44%), INT4 (+61%) e FP16 denso a 4 bits
  (+24%); encode 55–138 s/tensor vs ~1 s do INT. Sem kernel
  nativo, rodar modelo pesado local seria mais lento, não viável.
- **Qualidade de modelo: não demonstrada** — sem perplexidade/
  logits, sem ativações reais/calibração, um tensor de modelo
  pequeno; nesta VM não há torch/transformers/tokenizers e o
  encode completo do Pythia-70m (incl. embedding 50304×512) com o
  encoder atual é inviável em tempo razoável. Perplexidade não
  medida = não passou, não presumida.

## 4. Decisão e o que falta para aprovar

**D-15 G0 NÃO APROVADO nesta data** (decisão delegada acima).
Falta, no mínimo: (1) executar e passar G0-09 (T10, T15/T15-C1,
T17, T18, exit codes de CLI) ou removê-lo formalmente do gate por
decisão do dono; (2) kernel nativo (Rust) com velocidade ≥ INT/FP16
na mesma taxa e memória de pico de inferência completa medida;
(3) perplexidade em texto real do modelo completo HPSI vs
FP16/INT4/INT2 sem regressão inaceitável; (4) encode em tempo
prático para modelo inteiro. R2/R2A/R2B/R2C e B3.6 inalterados.
