#!/usr/bin/env python3
"""Contabilidade EXATA dos cenarios "atacar fracos sem enfraquecer fortes".

Extende workspace/hpsi-bits-mistos/alocador.py (intocado) em tres pontos
que a rodada anterior nao contabilizava:
  1. embed e lm_head com (bits, group) INDEPENDENTES (sugestao Gemini
     embed6/lm_head8 entra como cenario e e julgada no papel);
  2. permutacao do act-order armazenada: uint16 por coluna de entrada
     de cada projecao (o kernel precisa dela; nao e gratis);
  3. patch esparso de colunas do down_proj: coluna original fp16 +
     indice uint16 por coluna patcheada, por camada (base int4 mantida).

Formato por componente: codes bitstream ceil(params*bits/8) + scale fp16
+ zero fp16 por grupo (4 B/grupo) => bpw = bits + 32/group, exato nos
shapes do Qwen2.5-14B. Gate congelado: total >= 3,50x; alvo de desenho
>= 3,55x (cenario que nao fecha o alvo NAO roda, salvo referencia).
Regra desta rodada: nos bracos S0-S5, gate_proj/up_proj NUNCA abaixo de
int4 (os "fortes" nao pagam a protecao dos fracos). O int3 no miolo do
B1 vira apenas referencia/comparador de triagem.
"""
import math
from collections import defaultdict

HIDDEN, INTER, KV_OUT, LAYERS, VOCAB = 5120, 13824, 1024, 48, 152064
SHAPES = {"q_proj": (5120, 5120), "k_proj": (1024, 5120),
          "v_proj": (1024, 5120), "o_proj": (5120, 5120),
          "gate_proj": (13824, 5120), "up_proj": (13824, 5120),
          "down_proj": (5120, 13824)}
PROJ = list(SHAPES)
PARAMS_PROJ = sum(o * i for o, i in SHAPES.values()) * LAYERS
PARAMS_EMBED = VOCAB * HIDDEN
PARAMS_OUTROS = LAYERS * (2 * HIDDEN + HIDDEN + 2 * KV_OUT) + HIDDEN
PARAMS_TOTAL = PARAMS_PROJ + 2 * PARAMS_EMBED + PARAMS_OUTROS
BYTES_FP16 = PARAMS_TOTAL * 2
GATE_X, ALVO_X = 3.50, 3.55
BORDAS = [l for l in range(LAYERS) if l < 8 or l >= 40]      # 16 camadas
EXTREMAS = [l for l in range(LAYERS) if l < 4 or l >= 44]    # 8 camadas
MIOLO = [l for l in range(LAYERS) if 8 <= l < 40]            # 32 camadas


def bytes_componente(out, inn, bits, group):
    assert inn % group == 0 and bits in (3, 4, 5, 6, 8), (inn, group, bits)
    return math.ceil(out * inn * bits / 8) + out * (inn // group) * 4


def bytes_permutacao_actorder():
    """uint16 por coluna de entrada, todas as projecoes/camadas."""
    return sum(inn for _, inn in SHAPES.values()) * LAYERS * 2


def bytes_patch_down(colunas_por_camada):
    """Coluna original fp16 (out=5120) + indice uint16, por camada."""
    if colunas_por_camada == 0:
        return 0
    out, inn = SHAPES["down_proj"]
    assert 0 < colunas_por_camada <= inn
    return LAYERS * (out * colunas_por_camada * 2 + colunas_por_camada * 2)


def contabilidade(aloc, embed=(4, 128), lm_head=(4, 128),
                  act_order=True, patch_down_colunas=0):
    """aloc: dict (camada, proj)->(bits,group), 48x7. Retorna tabela
    agregada + total + margens + vereditos. Bytes exatos em arquivo."""
    assert len(aloc) == LAYERS * len(PROJ), len(aloc)
    agg = defaultdict(lambda: [0, 0, 0])
    bytes_proj = 0
    for (camada, proj), (bits, group) in sorted(aloc.items()):
        out, inn = SHAPES[proj]
        b = bytes_componente(out, inn, bits, group)
        bytes_proj += b
        a = agg[(proj, bits, group)]
        a[0] += 1; a[1] += out * inn; a[2] += b
    b_embed = bytes_componente(VOCAB, HIDDEN, *embed)
    b_lm = bytes_componente(VOCAB, HIDDEN, *lm_head)
    b_perm = bytes_permutacao_actorder() if act_order else 0
    b_patch = bytes_patch_down(patch_down_colunas)
    b_outros = PARAMS_OUTROS * 2
    total = bytes_proj + b_embed + b_lm + b_perm + b_patch + b_outros
    x = BYTES_FP16 / total
    return {
        "tabela": [{"componente": p, "bits": b, "group": g, "camadas": v[0],
                    "params": v[1], "bytes": v[2], "bpw": v[2] * 8 / v[1]}
                   for (p, b, g), v in sorted(agg.items())],
        "embed": {"bits": embed[0], "group": embed[1],
                  "params": PARAMS_EMBED, "bytes": b_embed},
        "lm_head": {"bits": lm_head[0], "group": lm_head[1],
                    "params": PARAMS_EMBED, "bytes": b_lm},
        "permutacao_actorder_bytes": b_perm,
        "patch_down": {"colunas_por_camada": patch_down_colunas,
                       "bytes": b_patch},
        "outros_fp16_bytes": b_outros,
        "params_total": PARAMS_TOTAL, "bytes_fp16_total": BYTES_FP16,
        "bytes_quant_total": total, "compressao_total": x,
        "bpw_total_equivalente": total * 8 / PARAMS_TOTAL,
        "margem_bytes_vs_gate": int(BYTES_FP16 / GATE_X) - total,
        "margem_bytes_vs_alvo": int(BYTES_FP16 / ALVO_X) - total,
        "gate_compressao_total": bool(x >= GATE_X),
        "alvo_desenho_ok": bool(x >= ALVO_X),
        "gate_up_min_bits": min(aloc[(l, p)][0] for l in range(LAYERS)
                                for p in ("gate_proj", "up_proj")),
    }


def _base(bits=4, group=128):
    return {(l, p): (bits, group) for l in range(LAYERS) for p in PROJ}


def cenarios():
    """Cenarios pre-registrados. S0-S5 rodaveis (fecham alvo, gate/up
    >= int4); REF_* apenas referencia/julgamento no papel."""
    c = {}

    # S0: so metodo (calibracao 256 + act-order + clip), bits uniformes.
    # Isola a hipotese calibracao: nenhum forte enfraquecido, nenhum
    # fraco com bit extra. Maior margem de todas.
    c["S0_CAL"] = dict(aloc=_base(), embed=(4, 128), lm_head=(4, 128))

    # S1: down int5 em todas + v int5 em todas + q grupo64 extremas.
    a = _base()
    for l in range(LAYERS):
        a[(l, "down_proj")] = (5, 128)
        a[(l, "v_proj")] = (5, 128)
        if l in EXTREMAS:
            a[(l, "q_proj")] = (4, 64)
    c["S1_DOWN5"] = dict(aloc=a, embed=(4, 128), lm_head=(4, 128))

    # S2: bordas fortes (down int6 bordas, o int5 bordas), miolo do
    # down protegido por grupo64 (nao por bit), v int5, q g64 extremas.
    a = _base()
    for l in range(LAYERS):
        a[(l, "down_proj")] = (6, 128) if l in BORDAS else (4, 64)
        a[(l, "v_proj")] = (5, 128)
        if l in BORDAS:
            a[(l, "o_proj")] = (5, 128)
        if l in EXTREMAS:
            a[(l, "q_proj")] = (4, 64)
    c["S2_BORDAS"] = dict(aloc=a, embed=(4, 128), lm_head=(4, 128))

    # S3: versao pagavel do Gemini: embed int5 / lm_head int6 (nao
    # 6/8), down grupo64 em todas, v int6 em todas.
    a = _base()
    for l in range(LAYERS):
        a[(l, "down_proj")] = (4, 64)
        a[(l, "v_proj")] = (6, 128)
    c["S3_EMBED_LM"] = dict(aloc=a, embed=(5, 128), lm_head=(6, 128))

    # S4: grupo64 em tudo (GPT), incluindo embed/lm_head. Protege
    # fracos e fortes por igual; gasta orcamento tambem onde talvez
    # nao precise, mas nao enfraquece ninguem.
    c["S4_GRUPO64"] = dict(aloc=_base(4, 64), embed=(4, 64),
                           lm_head=(4, 64))

    # S5: composto patching: down g64 + patch 64 colunas/camada +
    # o int6 bordas + v int6 + q g64 extremas + embed int5 + lm g64.
    # So entra se as alavancas isoladas mostrarem sinal (PREREG).
    a = _base()
    for l in range(LAYERS):
        a[(l, "down_proj")] = (4, 64)
        a[(l, "v_proj")] = (6, 128)
        if l in BORDAS:
            a[(l, "o_proj")] = (6, 128)
        if l in EXTREMAS:
            a[(l, "q_proj")] = (4, 64)
    c["S5_PATCH"] = dict(aloc=a, embed=(5, 128), lm_head=(4, 64),
                         patch_down_colunas=64)

    # REF_B1: prior da rodada anterior (gate/up int3 no miolo paga a
    # protecao). Referencia de triagem, nao braco principal desta rodada.
    a = _base()
    for l in range(LAYERS):
        a[(l, "down_proj")] = (6, 128)
        a[(l, "v_proj")] = (6, 128)
        if l in BORDAS:
            a[(l, "o_proj")] = (6, 128)
        else:
            a[(l, "gate_proj")] = (3, 128)
            a[(l, "up_proj")] = (3, 128)
        if l in EXTREMAS:
            a[(l, "q_proj")] = (4, 64)
    c["REF_B1"] = dict(aloc=a, embed=(4, 128), lm_head=(4, 128))

    # REF_GEMINI_LITERAL: embed6/lm_head8, resto uniforme int4.
    c["REF_GEMINI_LITERAL"] = dict(aloc=_base(), embed=(6, 128),
                                   lm_head=(8, 128))
    # REF_GEMINI_DOWN5: literal + down int5 (protecao minima do fraco).
    a = _base()
    for l in range(LAYERS):
        a[(l, "down_proj")] = (5, 128)
    c["REF_GEMINI_DOWN5"] = dict(aloc=a, embed=(6, 128), lm_head=(8, 128))
    # REF_GEMINI_FUNDED: literal financiado por gate/up int3 no miolo
    # (fecha o papel sacrificando os fortes: proibido nesta rodada).
    a = _base()
    for l in MIOLO:
        a[(l, "gate_proj")] = (3, 128)
        a[(l, "up_proj")] = (3, 128)
    c["REF_GEMINI_FUNDED"] = dict(aloc=a, embed=(6, 128), lm_head=(8, 128))
    return c


def tabela_cenarios():
    """Resumo de todos os cenarios (act-order ligado em todos, com a
    permutacao contabilizada; REF_B1 tambem sem perm p/ reproduzir o
    numero publicado 3,5568x)."""
    saida = {}
    for nome, kw in cenarios().items():
        saida[nome] = contabilidade(**kw)
    saida["REF_B1_SEM_PERM"] = contabilidade(
        **cenarios()["REF_B1"], act_order=False)
    saida["REF_UNIFORME_SEM_PERM"] = contabilidade(
        aloc=_base(), act_order=False)
    return saida


if __name__ == "__main__":
    for nome, conta in tabela_cenarios().items():
        print(f"{nome:22s} {conta['compressao_total']:.4f}x  "
              f"{conta['bytes_quant_total']:>13,} B  "
              f"margem_gate {conta['margem_bytes_vs_gate']:>13,}  "
              f"margem_alvo {conta['margem_bytes_vs_alvo']:>13,}  "
              f"gate/up_min {conta['gate_up_min_bits']}b  "
              f"alvo_ok={conta['alvo_desenho_ok']}")
