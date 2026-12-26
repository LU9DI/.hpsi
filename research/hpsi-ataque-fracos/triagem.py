#!/usr/bin/env python3
"""Triagem rapida + kill criteria + orcamento Kaggle (pre-registrado).

Ordem obrigatoria: papel -> fatias isoladas -> subconjunto 12 camadas
-> completo SO encostando no gate. Triagem so mata, nunca aprova.
Gate congelado: compressao total >= 3,50x e dPPL <= +5% em cada uma
das 4 janelas e no pooled. Nenhum limiar abaixo afrouxa isso.

Orcamento: a cota Kaggle e 30 h/semana; este pacote tem teto proprio
de 10 h de GPU somando todas as etapas, com teto por etapa e aborto
por relogio (checkpoint/resume preserva o que ja foi medido). Uma
conta por vez, sem duplicar corrida, sem cobranca.
"""

# Limiares fixos ANTES de medir. Referencia A0 v5: pooled +33,55%,
# janelas +71,61/+62,37/+5,42/+8,30 (janela 1 = pior, e a da fatia).
LIMIARES = {
    "fatia_dppl_max_pct": 2.0,            # 1 camada, resto fp16, janela 1
    "fatia_embed_lm_dppl_max_pct": 2.0,   # so embed/lm quant, janela 1
    "embed_lm_desnecessario_pct": 0.5,    # int4 ja basta: alavanca morta
    "subconjunto_pooled_max_pct": 9.0,    # funil Plano A
    "subconjunto_pior_max_pct": 22.0,
    "completo_pooled_max_pct": 5.0,       # so encosta: pooled <= gate
    "completo_pior_max_pct": 10.0,
    "actorder_melhora_min_pp": 0.2,       # senao perm/kernel nao pagam
    "actorder_proxy_melhora_min": 0.10,   # fracao de reducao do proxy
    "patch_proxy_melhora_min": 0.15,
}
CAMADAS_SUBCONJUNTO = list(range(0, 4)) + list(range(22, 26)) + list(range(44, 48))
TETOS_MINUTOS = {"fatia": 60, "subconjunto": 150, "completo": 420,
                 "pacote_total": 600}  # 10 h de 30 h da cota semanal


def veredito_fatia(dppl_janela1_pct):
    if dppl_janela1_pct > LIMIARES["fatia_dppl_max_pct"]:
        return "MATA", (f"fatia dPPL janela1 {dppl_janela1_pct:.2f}% > "
                        f"{LIMIARES['fatia_dppl_max_pct']}%")
    return "SEGUE", "fatia viva; ir ao subconjunto (nao e gate)"


def veredito_fatia_embed_lm(dppl_int4_pct, dppl_protegido_pct):
    """Isola a alavanca Gemini antes de pagar por ela no orcamento."""
    if dppl_int4_pct <= LIMIARES["embed_lm_desnecessario_pct"]:
        return "ALAVANCA_MORTA", (
            f"embed/lm int4 custa so {dppl_int4_pct:.2f}% na fatia: "
            "proteger embed/lm nao e onde o dano esta")
    if dppl_protegido_pct > LIMIARES["fatia_embed_lm_dppl_max_pct"]:
        return "MATA", (f"embed/lm protegido ainda custa "
                        f"{dppl_protegido_pct:.2f}% > "
                        f"{LIMIARES['fatia_embed_lm_dppl_max_pct']}%")
    return "SEGUE", "embed/lm e parte do dano e a protecao pagavel ajuda"


def veredito_subconjunto(pooled_pct, pior_pct):
    if (pooled_pct > LIMIARES["subconjunto_pooled_max_pct"]
            or pior_pct > LIMIARES["subconjunto_pior_max_pct"]):
        return "MATA", (f"subconjunto pooled {pooled_pct:.2f}% / pior "
                        f"{pior_pct:.2f}% acima do funil")
    if (pooled_pct <= LIMIARES["completo_pooled_max_pct"]
            and pior_pct <= LIMIARES["completo_pior_max_pct"]):
        return "COMPLETO", "encostou no gate: autoriza a corrida completa"
    return "SEGUE", "vivo mas longe: proximo cenario pre-registrado, sem completo"


def veredito_actorder(dppl_com_pct, dppl_sem_pct, proxy_com, proxy_sem):
    melhora_pp = dppl_sem_pct - dppl_com_pct
    melhora_proxy = 1.0 - proxy_com / proxy_sem if proxy_sem > 0 else 0.0
    if (melhora_pp >= LIMIARES["actorder_melhora_min_pp"]
            or melhora_proxy >= LIMIARES["actorder_proxy_melhora_min"]):
        return "MANTER", (f"act-order melhora {melhora_pp:.2f} pp / "
                          f"proxy {100 * melhora_proxy:.1f}%")
    return "DESCARTAR", ("act-order nao paga permutacao+kernel: "
                         f"{melhora_pp:.2f} pp / proxy {100 * melhora_proxy:.1f}%")


def veredito_patch(proxy_sem, proxy_com):
    melhora = 1.0 - proxy_com / proxy_sem if proxy_sem > 0 else 0.0
    if melhora >= LIMIARES["patch_proxy_melhora_min"]:
        return "MANTER", f"patch corta proxy em {100 * melhora:.1f}%"
    return "DESCARTAR", f"patch corta so {100 * melhora:.1f}% do proxy"


def orcamento_ok(etapa, minutos_etapa, minutos_acumulados):
    """Kill por relogio: estourou o teto da etapa ou do pacote, aborta
    e preserva checkpoint; nao 'so mais um pouco' comendo a cota."""
    if minutos_etapa > TETOS_MINUTOS[etapa]:
        return False, (f"{etapa} {minutos_etapa:.0f} min > teto "
                       f"{TETOS_MINUTOS[etapa]} min: abortar, diagnosticar")
    if minutos_acumulados > TETOS_MINUTOS["pacote_total"]:
        return False, (f"pacote {minutos_acumulados:.0f} min > teto "
                       f"{TETOS_MINUTOS['pacote_total']} min (10 h de 30 h)")
    return True, "dentro do orcamento"


def estimativas_flops(n_seq_cal=256, seq=2048):
    """Estimativas declaradas (nao medicao): forward de calibracao,
    acumulacao de Hessiano e eval. Eficiencia assumida da T4 do Kaggle:
    25 TFLOPS efetivos em bf16/fp16 (declarado p/ poder ser refutado
    pelo relogio da fatia antes de gastar o subconjunto)."""
    params = 14_770_033_664
    tokens_cal = n_seq_cal * seq
    fwd_cal = 2 * params * tokens_cal
    # Hessiano por token/camada: 2*sum(inn^2) das 7 projecoes
    inn2 = 6 * 5120 ** 2 + 13824 ** 2
    hess_completo = 2 * inn2 * tokens_cal * 48
    hess_subconjunto = 2 * inn2 * tokens_cal * len(CAMADAS_SUBCONJUNTO)
    eval_4_janelas = 2 * params * (8 * seq)  # 8 sub-janelas de 2048
    tflops = 25e12
    return {
        "tokens_cal": tokens_cal,
        "fwd_cal_pflop": fwd_cal / 1e15,
        "hessiano_completo_pflop": hess_completo / 1e15,
        "hessiano_subconjunto_pflop": hess_subconjunto / 1e15,
        "eval_4_janelas_tflop": eval_4_janelas / 1e12,
        "min_fwd_cal_t4_25tflops": fwd_cal / tflops / 60,
        "min_hessiano_completo_t4": hess_completo / tflops / 60,
        "min_hessiano_subconjunto_t4": hess_subconjunto / tflops / 60,
        "nota": "loops GPTQ/CD em Python e I/O de shards dominam o "
                "relogio real; tetos por etapa sao o kill, nao a estimativa",
    }
