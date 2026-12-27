#!/usr/bin/env python3
"""Celula da proxima corrida GPU (Kaggle/Colab) — NAO executada aqui.

Fases (env HPSI_FASE):
  alocacao      CPU: imprime/freeza alocacao (prior B1 ou, se existir
                sensibilidade.json, a do alocador) + contabilidade.
                Roda em qualquer lugar, inclusive local p/ conferir.
  sensibilidade GPU: a partir do manifesto_quant.json do v5 (proxies
                ja gravados por projecao) + drift de hidden, gera
                sensibilidade.json e a alocacao B2 congelada.
  triagem|completo
                GPU: quantizacao de bits mistos reusando o streaming
                v5 (hpsi_stream5/celula_kaggle_v5) com (bits, group)
                por projecao vindos de alocacao.json. O loop de
                camadas e o do v5; muda so gptq_cd_gpu -> versao
                generalizada abaixo (niveis=2^bits-1, group variavel)
                e o empacotamento bitstream. Integracao final e
                conferencia na fatia ANTES de gastar a corrida toda.

Ordem obrigatoria (PREREG.md): alocacao -> fatia camada sensivel ->
subconjunto 12 camadas -> completo so se encostar. Triagem so mata.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alocador as al  # noqa: E402
import sensibilidade as sens  # noqa: E402

FASE = os.environ.get("HPSI_FASE", "alocacao")
ROOT = os.environ.get("HPSI_ROOT", "/kaggle/working/hpsi-v5")
SENS_PATH = os.environ.get("HPSI_SENSIBILIDADE",
                           os.path.join(ROOT, "sensibilidade.json"))
ALOC_PATH = os.environ.get("HPSI_ALOCACAO",
                           os.path.join(ROOT, "alocacao.json"))


def congelar_alocacao():
    if os.path.exists(SENS_PATH):
        doc = json.load(open(SENS_PATH))
        dano = sens.dano_de_sensibilidade(doc)
        aloc, conta = al.alocar_por_sensibilidade(dano)
        origem = f"sensibilidade ({SENS_PATH}) -> braco B2"
        print("ranking de dano:", json.dumps(
            sens.ranking_dano(doc, top=10), indent=1))
    else:
        aloc = al.alocacao_prior_b1()
        conta = al.contabilidade(aloc)
        origem = "prior B1 (sem sensibilidade medida)"
    assert conta["gate_compressao_total"], conta
    assert conta["alvo_desenho_ok"], conta
    doc = {"origem": origem, "contabilidade": conta,
           "alocacao": {f"L{l}_{p}": list(v)
                        for (l, p), v in sorted(aloc.items())}}
    os.makedirs(os.path.dirname(ALOC_PATH) or ".", exist_ok=True)
    with open(ALOC_PATH, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"ALOCACAO CONGELADA ({origem}): "
          f"{conta['compressao_total']:.4f}x, "
          f"{conta['bpw_total_equivalente']:.4f} bpw total, "
          f"margem {conta['margem_bytes_vs_gate']} bytes vs gate")
    for linha in conta["tabela"]:
        print(linha)
    return doc


def gptq_cd_gpu_misto(W, H, bits, group, torch, rotulo="proj"):
    """GPTQ+CD em blocos generalizado (torch/CUDA), mesma matematica
    do v5 com niveis=2^bits-1 e group variavel. Referencia CPU
    testada: quant_misto.gptq_cd. Retorna codes uint8, scale, zero."""
    import numpy as np
    import quant_misto as qm
    niveis = 2 ** bits - 1
    W_orig = W.float().clone(); W = W_orig.clone()
    out, inn = W.shape
    assert inn % group == 0
    scale, zero = qm.escalas_grupo(W.cpu().numpy(), bits, group)
    scale_t = torch.from_numpy(scale).cuda()
    zero_t = torch.from_numpy(zero).cuda()
    H = ((H + H.T) * 0.5).float()
    media = H.diag().mean()
    L = None
    for k in range(6):
        Hj = H.clone()
        Hj[range(inn), range(inn)] += (0.01 * media + 1e-12) * (10 ** k)
        C, info = torch.linalg.cholesky_ex(Hj)
        if int(info) == 0:
            Hinv = torch.cholesky_inverse(C)
            L, info2 = torch.linalg.cholesky_ex(
                ((Hinv + Hinv.T) * 0.5).float())
            if int(info2) == 0:
                L = L.T.contiguous(); break
        del Hj
    assert L is not None, "cholesky H falhou (fail-closed)"
    codes = torch.zeros(out, inn, dtype=torch.uint8, device="cuda")
    B = 128
    for i1 in range(0, inn, B):
        i2 = min(i1 + B, inn); cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros(out, cnt, device="cuda")
        for i in range(cnt):
            gi = (i1 + i) // group
            s, z = scale_t[:, gi], zero_t[:, gi]
            c = torch.round(W1[:, i] / s + z).clamp(0, niveis)
            codes[:, i1 + i] = c.to(torch.uint8)
            err = (W1[:, i] - (c - z) * s) / L[i1 + i, i1 + i]
            Err1[:, i] = err
            if i + 1 < cnt:
                W1[:, i + 1:] -= err[:, None] * L[i1 + i, i1 + i + 1:i2][None, :]
        if i2 < inn:
            W[:, i2:] -= Err1 @ L[i1:i2, i2:]
    del W, L
    # CD 2 passes (igual v5, clip generico)
    def dequant(codes_):
        rec = torch.empty(out, inn, device="cuda")
        for gi in range(inn // group):
            sl = slice(gi * group, (gi + 1) * group)
            rec[:, sl] = ((codes_[:, sl].float() - zero_t[:, gi:gi + 1])
                          * scale_t[:, gi:gi + 1])
        return rec
    R = W_orig - dequant(codes)
    diagH = H.diag().clone()
    for _ in range(2):
        G = R @ H
        for i1 in range(0, inn, B):
            i2 = min(i1 + B, inn)
            D = torch.zeros(out, i2 - i1, device="cuda")
            for i in range(i1, i2):
                s = scale_t[:, i // group]
                sinal = torch.where(G[:, i] >= 0, 1.0, -1.0)
                novo = codes[:, i].float() + sinal
                valido = (novo >= 0) & (novo <= niveis)
                d = torch.where(valido, sinal * s, torch.zeros_like(s))
                d = torch.where(-2 * d * G[:, i] + d * d * diagH[i] < 0,
                                d, torch.zeros_like(d))
                codes[:, i] = (codes[:, i].float()
                               + torch.where(d != 0, sinal,
                                             torch.zeros_like(sinal))
                               ).to(torch.uint8)
                R[:, i] -= d; D[:, i - i1] = d
                G[:, i1:i2] -= d[:, None] * H[i, i1:i2][None, :]
            if i2 < inn:
                G[:, i2:] -= D @ H[i1:i2, i2:]
    return codes, scale, zero


if __name__ == "__main__":
    if FASE == "alocacao":
        congelar_alocacao()
    elif FASE in ("sensibilidade", "triagem", "completo"):
        # Exige GPU + pacote v5; nao fingir execucao local.
        try:
            import torch
            assert torch.cuda.is_available()
        except Exception as e:
            raise SystemExit(
                f"FASE={FASE} exige GPU (Kaggle/Colab): {e}. "
                "Rodar HPSI_FASE=alocacao local p/ conferir a tabela; "
                "ordem e comandos exatos no PREREG.md/REPORT.md.")
        congelar_alocacao()
        raise SystemExit(
            "Alocacao congelada. Loop de camadas: reusar "
            "celula_kaggle_v5.py trocando gptq_cd_gpu por "
            "gptq_cd_gpu_misto(W,H,bits,group) de alocacao.json e "
            "salvar_projecao por empacotar(codes,bits)+scale/zero fp16; "
            "gravar metricas_projecao/drift_hidden por camada em "
            "sensibilidade.json. Fatia primeiro (PREREG.md).")
    else:
        raise SystemExit(f"HPSI_FASE desconhecida: {FASE}")
