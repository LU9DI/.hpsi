#!/usr/bin/env python3
"""Instrumentacao de sensibilidade por camada/projecao (numpy puro).

Objetivo: a proxima corrida GPU coleta, SEM custo relevante alem do
que ja computa (W, rec, H ja estao na mao por projecao), o que falta
para a autopsia que hoje nao existe localmente:

por (camada, proj): proxy Hessiano (ja gravado no manifesto v5),
rel_mse de peso, erro de saida esperado, estatisticas do Hessiano
(diag max/media = outlier de canal, rank efetivo aproximado),
estatisticas de escala por grupo, e — por camada — drift do hidden
quantizado vs baseline (rel L2 + cosseno) em cal e ev.

Custo: proxy/rel_mse sao os matmuls que proxy_gpu ja faz; diag(H) e
O(inn); drift e 1 reducao sobre o hidden ja materializado por camada.
Nenhum forward extra. Saida: sensibilidade.json (schema v1) que o
alocador consome via dano_de_sensibilidade().
"""
import json
import numpy as np


def metricas_projecao(W, rec, H):
    """W, rec (out, inn) float; H (inn, inn) Hessiano medio (X^T X/n).
    Retorna dict JSON-serializavel. Fail-closed em nao-finito."""
    W = np.asarray(W, dtype=np.float32)
    rec = np.asarray(rec, dtype=np.float32)
    H = np.asarray(H, dtype=np.float32)
    assert W.shape == rec.shape and H.shape == (W.shape[1], W.shape[1])
    for nome, a in (("W", W), ("rec", rec), ("H", H)):
        if not np.isfinite(a).all():
            raise ValueError(f"{nome} nao-finito")
    E = W - rec
    rel_mse = float(np.sum(E.astype(np.float64) ** 2)
                    / np.sum(W.astype(np.float64) ** 2))
    # proxy Hessiano em chunks de linhas (igual erro_proxy_chunks v5)
    num = den = 0.0
    for i in range(0, W.shape[0], 512):
        e = E[i:i + 512]; w = W[i:i + 512]
        num += float(np.sum(e.astype(np.float64)
                            * (e @ H).astype(np.float64)))
        den += float(np.sum(w.astype(np.float64)
                            * (w @ H).astype(np.float64)))
    if den <= 0:
        raise ValueError("proxy: denominador <= 0")
    diag = np.diag(H).astype(np.float64)
    diag_media = float(diag.mean())
    # rank efetivo (participacao): (sum l)^2/sum l^2 via traco de H e H^2
    tr_h2 = float(np.sum(H.astype(np.float64) ** 2))  # = sum l_i^2 (simetrica)
    rank_efetivo = float(diag.sum() ** 2 / tr_h2) if tr_h2 > 0 else 0.0
    return {
        "shape": list(W.shape),
        "proxy_hessiano": num / den,
        "rel_mse_peso": rel_mse,
        "erro_saida_rel": float(np.sqrt(num / den)),
        "h_diag_media": diag_media,
        "h_diag_max_sobre_media": float(diag.max() / diag_media),
        "h_diag_p99_sobre_media": float(np.percentile(diag, 99) / diag_media),
        "h_rank_efetivo": rank_efetivo,
        "h_inn": int(W.shape[1]),
        "w_absmax": float(np.abs(W).max()),
        "w_rms": float(np.sqrt(np.mean(W.astype(np.float64) ** 2))),
    }


def drift_hidden(h_base, h_quant):
    """Drift do hidden pos-camada quantizado vs baseline (mesmos tokens).
    rel_l2 = ||hq-hb||/||hb||; cosseno medio por token."""
    hb = np.asarray(h_base, dtype=np.float32).reshape(-1, h_base.shape[-1])
    hq = np.asarray(h_quant, dtype=np.float32).reshape(-1, h_quant.shape[-1])
    assert hb.shape == hq.shape
    dif = (hq - hb).astype(np.float64)
    rel_l2 = float(np.sqrt(np.sum(dif ** 2)
                           / np.sum(hb.astype(np.float64) ** 2)))
    num = np.sum(hb.astype(np.float64) * hq.astype(np.float64), axis=1)
    den = (np.linalg.norm(hb, axis=1) * np.linalg.norm(hq, axis=1))
    cos = float(np.mean(num / np.maximum(den, 1e-30)))
    return {"rel_l2": rel_l2, "cosseno_medio": cos,
            "absmax_base": float(np.abs(hb).max()),
            "absmax_quant": float(np.abs(hq).max())}


def dano_de_sensibilidade(sens):
    """sens: dict schema v1 -> dano (camada, proj) p/ o alocador.
    Dano = proxy_hessiano (erro de saida relativo ao quadrado, ja
    ponderado pela ativacao). Componente sem proxy: erro explicito."""
    dano = {}
    for camada, reg in sens["camadas"].items():
        for proj, m in reg["projecoes"].items():
            if "proxy_hessiano" not in m:
                raise ValueError(f"L{camada} {proj}: sem proxy_hessiano")
            dano[(int(camada), proj)] = float(m["proxy_hessiano"])
    return dano


def ranking_dano(sens, top=20):
    """Onde o dano concentra: participacao de cada componente no
    proxy total e acumulado do top-k (decide se bits mistos bastam)."""
    itens = []
    for camada, reg in sens["camadas"].items():
        for proj, m in reg["projecoes"].items():
            itens.append((float(m["proxy_hessiano"]), int(camada), proj))
    total = sum(v for v, _, _ in itens)
    itens.sort(reverse=True)
    saida, acum = [], 0.0
    for v, camada, proj in itens[:top]:
        acum += v
        saida.append({"camada": camada, "proj": proj, "proxy": v,
                      "participacao_pct": 100 * v / total,
                      "acumulado_pct": 100 * acum / total})
    return {"proxy_total": total, "top": saida,
            "n_componentes": len(itens)}


def gravar_sensibilidade(path, camadas, meta):
    doc = {"schema": "hpsi-sensibilidade/v1", "meta": meta,
           "camadas": {str(k): v for k, v in sorted(camadas.items())}}
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    return doc
