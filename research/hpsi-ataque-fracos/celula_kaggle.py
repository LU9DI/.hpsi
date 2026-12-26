#!/usr/bin/env python3
"""Celula Kaggle do ataque aos fracos — NAO executada na geracao.

Fases (env HPSI_FASE):
  alocacao   CPU: congela os cenarios S0-S5 + referencias em
             alocacoes_congeladas.json com contabilidade exata.
             Roda em qualquer lugar, inclusive local p/ conferir.
  paridade   CPU: paridade de kernel da referencia (dequant/patch/
             perm/pack) em tensores sinteticos. Sem paridade, sem PPL.
  fatia|subconjunto|completo
             GPU Kaggle, fail-closed: exige CUDA + HPSI_CONFIRMA_COTA=1
             + HPSI_CONFIRMA_DISCO=1 + manifesto de calibracao valido.
             O streaming de camadas reusa o pacote v5
             (proactivity/hpsi-kaggle-v5/celula_kaggle_v5.py) trocando
             o quantizador por gptq_cd_gpu_ataque abaixo e a alocacao
             pela congelada; a integracao se confere NA FATIA antes de
             gastar subconjunto/completo (PREREG.md). Tetos de relogio
             e kill criteria em triagem.py.

Ordem: alocacao -> paridade -> fatia -> subconjunto -> completo so
encostando. Cota Kaggle de 30 h preservada: teto do pacote 10 h.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calibracao as cal  # noqa: E402
import contabilidade as ct  # noqa: E402
import quant_ataque as qa  # noqa: E402
import triagem as tr  # noqa: E402

FASE = os.environ.get("HPSI_FASE", "alocacao")
ROOT = os.environ.get("HPSI_ROOT", "/kaggle/working/hpsi-ataque-fracos")
CENARIO = os.environ.get("HPSI_CENARIO", "S0_CAL")


def congelar_alocacoes(path=None):
    path = path or os.path.join(ROOT, "alocacoes_congeladas.json")
    doc = {"gate": {"compressao_total_min_x": ct.GATE_X,
                    "alvo_desenho_x": ct.ALVO_X, "dppl_max_pct": 5.0},
           "cenarios": {}}
    for nome, kw in ct.cenarios().items():
        conta = ct.contabilidade(**kw)
        doc["cenarios"][nome] = {
            "contabilidade": conta,
            "embed": list(kw["embed"]), "lm_head": list(kw["lm_head"]),
            "patch_down_colunas": kw.get("patch_down_colunas", 0),
            "alocacao": {f"L{l}_{p}": list(v)
                         for (l, p), v in sorted(kw["aloc"].items())},
            "rodavel": bool(nome.startswith("S")
                            and conta["alvo_desenho_ok"]
                            and conta["gate_up_min_bits"] >= 4),
        }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(doc, f, indent=1)
    for nome, reg in doc["cenarios"].items():
        c = reg["contabilidade"]
        print(f"{nome:22s} {c['compressao_total']:.4f}x "
              f"margem_gate {c['margem_bytes_vs_gate']:,} B "
              f"rodavel={reg['rodavel']}")
    print("alocacoes congeladas em", path)
    return doc


def checar_paridade_cpu():
    """Paridade de kernel em sintetico: referencia == kernel-sim bit a
    bit, com act-order, patch e pack/unpack. Aborta se divergir."""
    import numpy as np
    rng = np.random.default_rng(cal.SEED)
    out, inn, n = 128, 512, 4096
    X = rng.standard_normal((n, inn)).astype(np.float32)
    X[:, ::64] *= 8.0
    H = cal.acumular_hessiano(X)
    W = (rng.standard_normal((out, inn)) * 0.02).astype(np.float32)
    codes, scale, zero, perm, rec, _ = qa.gptq_cd_ataque(W, H, 4, 64)
    idx, colunas, _ = qa.selecionar_patch(W, rec, H, 8)
    ref = qa.dequantizar_referencia(codes, scale, zero, 64, perm=perm,
                                    patch=(idx, colunas))
    sim = qa.dequantizar_kernel_sim(codes, scale, zero, 64, perm=perm,
                                    patch=(idx, colunas))
    assert np.array_equal(ref, sim), "PARIDADE FALHOU: kernel != referencia"
    packed = qa.empacotar(codes, 4)
    assert np.array_equal(qa.desempacotar(packed, inn, 4), codes)
    print("PARIDADE OK: dequant/patch/perm/pack bit-iguais a referencia")
    return True


def gptq_cd_gpu_ataque(W, H, bits, group, torch, act_order=True,
                       clip_search=True, damp=0.01):
    """GPTQ+CD torch/CUDA com act-order: mesma matematica da referencia
    CPU (quant_ataque.gptq_cd_ataque). Codes saem na ordem armazenada
    (permutada); perm uint16 vai para o manifesto da projecao.
    Escalas do clip search sao calculadas na referencia numpy sobre W
    permutado e arredondadas fp16 antes do loop (formato congelado)."""
    import numpy as np
    niveis = 2 ** bits - 1
    out, inn = W.shape
    assert inn % group == 0
    perm = (torch.argsort(H.diag(), descending=True)
            if act_order else None)
    if perm is not None:
        W = W[:, perm].contiguous()
        H = H[perm][:, perm].contiguous()
    W_orig = W.float().clone(); W = W_orig.clone()
    if clip_search:
        scale, zero = qa.escalas_clip_search(W.cpu().numpy(), bits, group)
    else:
        scale, zero = qa._escalas_brutas(W.cpu().numpy(), bits, group, 1.0)
    scale_t = torch.from_numpy(scale).cuda()
    zero_t = torch.from_numpy(zero).cuda()
    H = ((H + H.T) * 0.5).float()
    media = H.diag().mean()
    L = None
    for k in range(6):
        Hj = H.clone()
        Hj[range(inn), range(inn)] += (damp * media + 1e-12) * (10 ** k)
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
    perm_np = (perm.cpu().numpy().astype("uint16")
               if perm is not None else None)
    return codes, scale, zero, perm_np


def _exigir_gpu_e_confirmacoes(etapa):
    if os.environ.get("HPSI_CONFIRMA_COTA") != "1":
        raise SystemExit(
            "HPSI_CONFIRMA_COTA != 1: confirmar cota Kaggle resetada, "
            "uma conta por vez, sem cobranca, antes de gastar GPU.")
    if os.environ.get("HPSI_CONFIRMA_DISCO") != "1":
        raise SystemExit(
            "HPSI_CONFIRMA_DISCO != 1: conferir disco p/ shards bf16 "
            "~29,5 GB + hidden de calibracao + checkpoints antes.")
    try:
        import torch
        assert torch.cuda.is_available()
    except Exception as e:
        raise SystemExit(f"FASE={etapa} exige GPU Kaggle: {e}")
    if CENARIO not in ct.cenarios() or not CENARIO.startswith("S"):
        raise SystemExit(f"HPSI_CENARIO={CENARIO} nao e cenario rodavel S0-S5")
    conta = ct.contabilidade(**ct.cenarios()[CENARIO])
    assert conta["alvo_desenho_ok"] and conta["gate_up_min_bits"] >= 4, conta
    print(f"etapa={etapa} cenario={CENARIO} {conta['compressao_total']:.4f}x "
          f"teto {tr.TETOS_MINUTOS[etapa]} min (pacote {tr.TETOS_MINUTOS['pacote_total']} min)")
    print("estimativas:", json.dumps(tr.estimativas_flops()))


if __name__ == "__main__":
    t0 = time.time()
    if FASE == "alocacao":
        congelar_alocacoes()
    elif FASE == "paridade":
        checar_paridade_cpu()
    elif FASE in ("fatia", "subconjunto", "completo"):
        _exigir_gpu_e_confirmacoes(FASE)
        congelar_alocacoes()
        checar_paridade_cpu()
        raise SystemExit(
            "Pre-condicoes ok. Loop de camadas: reusar o streaming de "
            "proactivity/hpsi-kaggle-v5/celula_kaggle_v5.py com "
            "(1) calibracao do manifesto validado (calibracao.py, 256 "
            "seq multi-dominio, split held-out), (2) quantizador "
            "gptq_cd_gpu_ataque(W,H,bits,group) da alocacao congelada, "
            "(3) salvamento bitstream+scale/zero fp16+perm uint16"
            "(+patch no S5), (4) metricas por projecao/drift por camada, "
            "(5) vereditos de triagem.py com teto de relogio da etapa. "
            "Fatia primeiro; completo so encostando (PREREG.md).")
    else:
        raise SystemExit(f"HPSI_FASE desconhecida: {FASE}")
    print(f"fase {FASE} ok em {time.time() - t0:.1f}s (sem GPU)")
