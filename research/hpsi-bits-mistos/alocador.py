#!/usr/bin/env python3
"""Alocador de bits mistos HPSI Qwen2.5-14B — contabilidade EXATA.

Formato por componente (bits, group): codes empacotados em bitstream
ceil(params*bits/8) bytes + scale fp16 + zero fp16 por grupo
(4 bytes/grupo, grupos por linha ao longo da dimensao de entrada).
bpw = bits + 32/group (exato quando params*bits divisivel por 8,
o que vale para todos os shapes do 14B com bits em {3,4,5,6,8}).

Gate congelado: compressao TOTAL >= 3,50x incluindo embed+lm_head
int4 grupo128 e norms/biases fp16. Alvo de desenho: >= 3,55x
(margem p/ overhead nao contabilizado nao furar o gate).
Nunca afrouxar: alocacao que nao fecha o alvo levanta ValueError.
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
GATE_X = 3.50
ALVO_X = 3.55

# Opcoes (bits, group) ordenadas por custo crescente. (3,128) e o piso
# permitido; embed/lm_head ficam FIXOS em (4,128) por decisao do braco.
OPCOES = [(3, 128), (4, 256), (4, 128), (4, 64), (4, 32),
          (5, 128), (6, 128), (8, 128)]


def bytes_componente(out, inn, bits, group):
    """Bytes exatos em arquivo: codes bitstream + scale/zero fp16."""
    assert inn % group == 0, (inn, group)
    assert bits in (3, 4, 5, 6, 8), bits
    return math.ceil(out * inn * bits / 8) + out * (inn // group) * 4


def bpw(bits, group):
    return bits + 32.0 / group


def bytes_embed_lmhead():
    return 2 * bytes_componente(VOCAB, HIDDEN, 4, 128)


def contabilidade(aloc):
    """aloc: dict (camada, proj) -> (bits, group), 48x7 entradas.
    Retorna tabela por componente + total + veredito do gate."""
    assert len(aloc) == LAYERS * len(PROJ), len(aloc)
    agg = defaultdict(lambda: [0, 0, 0])  # camadas, params, bytes
    bytes_proj = 0
    for (camada, proj), (bits, group) in sorted(aloc.items()):
        out, inn = SHAPES[proj]
        b = bytes_componente(out, inn, bits, group)
        bytes_proj += b
        a = agg[(proj, bits, group)]
        a[0] += 1; a[1] += out * inn; a[2] += b
    bytes_total = bytes_proj + bytes_embed_lmhead() + PARAMS_OUTROS * 2
    x = BYTES_FP16 / bytes_total
    return {
        "tabela": [{"componente": p, "bits": b, "group": g,
                    "camadas": v[0], "params": v[1], "bytes": v[2],
                    "bpw": v[2] * 8 / v[1]}
                   for (p, b, g), v in sorted(agg.items())],
        "embed_lm_head": {"bits": 4, "group": 128,
                          "params": 2 * PARAMS_EMBED,
                          "bytes": bytes_embed_lmhead(), "bpw": 4.25},
        "outros_fp16": {"params": PARAMS_OUTROS,
                        "bytes": PARAMS_OUTROS * 2, "bpw": 16.0},
        "params_total": PARAMS_TOTAL, "bytes_fp16_total": BYTES_FP16,
        "bytes_quant_total": bytes_total,
        "compressao_total": x,
        "bpw_total_equivalente": bytes_total * 8 / PARAMS_TOTAL,
        "margem_bytes_vs_gate": int(BYTES_FP16 / GATE_X) - bytes_total,
        "gate_compressao_total": bool(x >= GATE_X),
        "alvo_desenho_ok": bool(x >= ALVO_X),
    }


def alocacao_uniforme(bits=4, group=128):
    return {(l, p): (bits, group) for l in range(LAYERS) for p in PROJ}


def alocacao_prior_b1():
    """Prior pre-registrado B1 (sem dado por camada local; ver PREREG).

    Protege: down_proj int6 em todas (entrada com outliers + Hessiano
    rank-deficiente com cal de 8.192 tokens < in=13.824), v_proj int6
    em todas (barato: 251,7M params), o_proj int6 nas bordas
    (0-7, 40-47), q_proj grupo64 nas bordas extremas (0-3, 44-47).
    Compensa: gate/up int3 grupo128 no miolo (8-39).
    Fecha 3,5568x (margem 134,8 MB sobre o gate) — conferido no
    teste sintetico contra os totais conhecidos do v5.
    """
    aloc = {}
    for l in range(LAYERS):
        borda = l < 8 or l >= 40
        extrema = l < 4 or l >= 44
        aloc[(l, "down_proj")] = (6, 128)
        aloc[(l, "v_proj")] = (6, 128)
        aloc[(l, "o_proj")] = (6, 128) if borda else (4, 128)
        aloc[(l, "q_proj")] = (4, 64) if extrema else (4, 128)
        aloc[(l, "k_proj")] = (4, 128)
        aloc[(l, "gate_proj")] = (4, 128) if borda else (3, 128)
        aloc[(l, "up_proj")] = (4, 128) if borda else (3, 128)
    return aloc


def fator_erro(bits, group):
    """Modelo declarado de erro relativo vs (4,128)=1: cada bit a mais
    corta o MSE por ~4x (2^-2b); grupo metade corta por ~0,7x
    (heuristica (group/128)^0.5). E modelo p/ ordenar upgrades, NAO
    medicao — a sensibilidade real vem da instrumentacao."""
    return 2.0 ** (-2 * (bits - 4)) * (group / 128.0) ** 0.5


def alocar_por_sensibilidade(dano, alvo_x=ALVO_X):
    """Greedy dano/byte sob teto de bytes do alvo.

    dano: dict (camada, proj) -> dano estimado em (4,128) (proxy
    Hessiano ou drift de hidden, >=0). Comeca tudo no piso (3,128) e
    aplica o upgrade de maior reducao de dano modelada por byte extra
    ate o teto. Deterministico (desempate por chave). Levanta se nem
    o piso couber (impossivel no 14B) ou se faltar dano de algum
    componente — sem sensibilidade medida, usar alocacao_prior_b1().
    """
    faltando = [(l, p) for l in range(LAYERS) for p in PROJ
                if (l, p) not in dano]
    if faltando:
        raise ValueError(f"dano ausente p/ {len(faltando)} componentes; "
                         "coletar sensibilidade ou usar prior B1")
    teto = int(BYTES_FP16 / alvo_x)
    fixo = bytes_embed_lmhead() + PARAMS_OUTROS * 2
    idx = {(l, p): 0 for l in range(LAYERS) for p in PROJ}
    gasto = fixo + sum(bytes_componente(*SHAPES[p], *OPCOES[0])
                       for l in range(LAYERS) for p in PROJ)
    if gasto > teto:
        raise ValueError("piso (3,128) ja fura o teto: alvo impossivel")
    while True:
        melhor = None  # (razao, chave, custo)
        for chave, i in idx.items():
            if i + 1 >= len(OPCOES):
                continue
            camada, proj = chave
            custo = (bytes_componente(*SHAPES[proj], *OPCOES[i + 1])
                     - bytes_componente(*SHAPES[proj], *OPCOES[i]))
            if gasto + custo > teto:
                continue
            reducao = dano[chave] * (fator_erro(*OPCOES[i])
                                     - fator_erro(*OPCOES[i + 1]))
            razao = reducao / custo if custo > 0 else float("inf")
            cand = (razao, tuple(-ord(c) for c in str(chave)), chave, custo)
            if melhor is None or cand[:2] > melhor[:2]:
                melhor = cand
        if melhor is None:
            break
        _, _, chave, custo = melhor
        idx[chave] += 1
        gasto += custo
    aloc = {chave: OPCOES[i] for chave, i in idx.items()}
    conta = contabilidade(aloc)
    assert conta["bytes_quant_total"] <= teto, conta
    assert conta["gate_compressao_total"], conta
    return aloc, conta


# --- Triagem pre-registrada: so reprova cedo, NUNCA aprova gate ---
# Limiares fixos ANTES de medir (ver PREREG.md). Referencia: A0 v5
# pooled +33,55%, pior janela +71,61%. Gate: <=+5% cada janela+pooled.
TRIAGEM = {
    # fatia: 1 camada sensivel quantizada, resto fp16, PPL 1 janela
    "fatia_dppl_max_pct": 2.0,        # acima: mata o braco
    # subconjunto: 12 camadas (0-3, 22-25, 44-47) quantizadas
    "subconjunto_dppl_pooled_max_pct": 9.0,   # funil Plano A
    "subconjunto_dppl_pior_janela_max_pct": 22.0,
    # so encosta no completo se:
    "completo_dppl_pooled_max_pct": 5.0,
    "completo_dppl_pior_janela_max_pct": 10.0,
}


def veredito_triagem(etapa, dppl_pooled_pct, dppl_pior_janela_pct=None):
    """Retorna ('MATA'|'SEGUE'|'COMPLETO', motivo). Nenhum retorno
    aprova gate: 'COMPLETO' so autoriza gastar a corrida inteira."""
    if etapa == "fatia":
        if dppl_pooled_pct > TRIAGEM["fatia_dppl_max_pct"]:
            return "MATA", (f"fatia dPPL {dppl_pooled_pct:.2f}% > "
                            f"{TRIAGEM['fatia_dppl_max_pct']}%")
        return "SEGUE", "fatia viva; ir ao subconjunto (nao e gate)"
    if etapa == "subconjunto":
        assert dppl_pior_janela_pct is not None
        if (dppl_pooled_pct > TRIAGEM["subconjunto_dppl_pooled_max_pct"]
                or dppl_pior_janela_pct
                > TRIAGEM["subconjunto_dppl_pior_janela_max_pct"]):
            return "MATA", (f"subconjunto pooled {dppl_pooled_pct:.2f}% / "
                            f"pior {dppl_pior_janela_pct:.2f}% acima do funil")
        if (dppl_pooled_pct <= TRIAGEM["completo_dppl_pooled_max_pct"]
                and dppl_pior_janela_pct
                <= TRIAGEM["completo_dppl_pior_janela_max_pct"]):
            return "COMPLETO", "encostou: autoriza corrida completa"
        return "SEGUE", "vivo mas longe: ajustar alocacao, nao gastar completo"
    raise ValueError(f"etapa desconhecida: {etapa}")
