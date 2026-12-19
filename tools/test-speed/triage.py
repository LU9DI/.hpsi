"""Triagem em estagios HPSI 14B — logica pura, sem torch/Kaggle.

Principio: triagem so REPROVA cedo; nunca aprova gate.
Aprovacao exige medicao completa (4 janelas + agregado + hashes +
compressao), exatamente como hoje. Limiares PRE-FIXADOS abaixo;
mudar limiar depois de ver resultado invalida a triagem da rodada.

Gate (inalterado): compressao >=3.50x e delta PPL <=+5% em CADA
janela e no agregado. Janelas: 4 x 8 seqs x 512 (v17/v18);
pior historica = wikitext2_test_w1_replica (v17: +18,14% pior,
+8,79% agregado — a pior janela e a restricao que manda: exige
razao de excesso ln(1,05)/ln(1,1814)=0,293, contra 0,579 do
agregado).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

GATE_MAX_PPL_DELTA_PCT = 5.0
# Orcamento de excesso de NLL medio por token compativel com +5%.
GATE_EXCESS_NLL = math.log1p(GATE_MAX_PPL_DELTA_PCT / 100.0)  # 0.04879

# ---- Limiares pre-fixados de triagem (nao afrouxam o gate) ----
# Checkpoint de encode parcial: abortar so candidato CLARAMENTE fora.
# Projecao = excesso_parcial / fracao_sensibilidade_encodada.
# Margem: so aborta se projetado > gate*1.5 (50%) ou > gate*2 (25%),
# i.e. candidato entre +5% e +7,5% projetado NUNCA e abortado no 50%.
CHECKPOINTS = (
    # (fracao_sensibilidade_minima, projecao_max_pct_para_continuar)
    (0.25, 10.0),
    (0.50, 7.5),
    (0.75, 6.5),
)
# Dentro da pior janela: abortar se o excesso acumulado ja passa de
# K x orcamento TOTAL da janela. Com K=1,15, mesmo se o resto das
# seqs tivesse excesso 0, a janela fecharia acima do gate com margem.
# (K=2 era frouxo: candidato tipo v17 +18% so abortaria no fim.)
# Allowance: admite excesso negativo do resto ate -0.005 NLL/token
# (pressuposto rotulado; sem ele nao ha bound deterministico).
WINDOW_ABORT_BUDGET_MULT = 1.15
WINDOW_NEG_ALLOWANCE_NLL = 0.005
# Canary agregado durante o encode: razao de excesso projetada vs
# versao anterior. Para sair de +8,79% (v17) p/ +5% e preciso
# razao <=0,579 no agregado (0,293 na pior janela). Se na metade da
# sensibilidade a razao projetada >0,75, nao ha caminho plausivel.
CANARY_ABORT_RATIO_AT_HALF = 0.75


@dataclass
class Decision:
    action: str          # "continue" | "abort" | "full_eval"
    reason: str
    projected_pct: float | None = None


def excess_pct(mean_excess_nll: float) -> float:
    """Excesso medio de NLL/token -> delta PPL % equivalente."""
    return 100.0 * math.expm1(mean_excess_nll)


def checkpoint_decision(frac_sensitivity_encoded: float,
                        partial_mean_excess_nll: float) -> Decision:
    """Encode parcial aplicado + pior janela curta (ex.: 2 seqs).

    Pressuposto (rotulado): excesso ~aditivo em log entre camadas,
    ponderado pela sensibilidade (canary), nao pela contagem.
    Falso-negativo possivel se interacoes entre camadas forem
    fortemente subaditivas; a margem 1.5-2x sobre o gate protege
    candidatos perto do gate.
    """
    if not 0.0 < frac_sensitivity_encoded <= 1.0:
        raise ValueError("fracao fora de (0,1]")
    if frac_sensitivity_encoded >= 0.999:
        return Decision("full_eval", "encode completo: medir 4 janelas",
                        excess_pct(partial_mean_excess_nll))
    projected = excess_pct(partial_mean_excess_nll
                           / frac_sensitivity_encoded)
    # Parcial sozinho ja estoura o gate: encodar o resto raramente
    # MELHORA a PPL (risco residual: interacao corretiva improvavel).
    if excess_pct(partial_mean_excess_nll) > GATE_MAX_PPL_DELTA_PCT \
            and frac_sensitivity_encoded >= 0.50:
        return Decision("abort",
                        f"parcial {excess_pct(partial_mean_excess_nll):.2f}%"
                        f" ja > gate com {frac_sensitivity_encoded:.0%} da"
                        " sensibilidade", projected)
    limit = None
    for frac_min, proj_max in CHECKPOINTS:
        if frac_sensitivity_encoded >= frac_min:
            limit = proj_max
    if limit is not None and projected > limit:
        return Decision("abort",
                        f"projecao {projected:.2f}% > limiar {limit:.1f}%"
                        f" em {frac_sensitivity_encoded:.0%} sensibilidade",
                        projected)
    return Decision("continue",
                    f"projecao {projected:.2f}% dentro do limiar",
                    projected)


def window_early_abort(cum_excess_nll_sum: float, tokens_done: int,
                       tokens_total: int) -> Decision:
    """Parada cedo DENTRO da pior janela, seq a seq.

    Aborta se cum > K*orcamento + allowance*(tokens restantes).
    Nao e bound matematico (excesso futuro pode ser negativo);
    e heuristica pre-fixada com allowance explicita.
    """
    if tokens_done >= tokens_total:
        final = excess_pct(cum_excess_nll_sum / tokens_total)
        if final > GATE_MAX_PPL_DELTA_PCT:
            return Decision("abort",
                            f"pior janela fechou {final:.2f}% > gate:"
                            " gate reprovado, nao medir as outras 3"
                            " (modo gate; modo mecanismo mede tudo)",
                            final)
        return Decision("full_eval",
                        f"pior janela {final:.2f}% <= gate: medir as"
                        " outras 3 + agregado", final)
    budget = GATE_EXCESS_NLL * tokens_total
    remaining = tokens_total - tokens_done
    threshold = (WINDOW_ABORT_BUDGET_MULT * budget
                 + WINDOW_NEG_ALLOWANCE_NLL * remaining)
    if cum_excess_nll_sum > threshold:
        floor_pct = excess_pct(
            (cum_excess_nll_sum
             - WINDOW_NEG_ALLOWANCE_NLL * remaining) / tokens_total)
        return Decision("abort",
                        f"excesso acumulado estoura {WINDOW_ABORT_BUDGET_MULT:.2f}x"
                        f" orcamento; piso projetado {floor_pct:.2f}%"
                        " mesmo com resto no allowance negativo",
                        floor_pct)
    return Decision("continue", "dentro do orcamento acumulado")


def canary_decision(frac_sensitivity_encoded: float,
                    projected_excess_ratio_vs_prev: float) -> Decision:
    """Abortar encode pelo canary agregado (erro ponderado held-out).

    So vale com fracao >=0.5 e razao projetada vs versao anterior
    cuja PPL e conhecida. Nao substitui PPL: so corta candidato
    sem caminho ate o gate.
    """
    if frac_sensitivity_encoded >= 0.50 and \
            projected_excess_ratio_vs_prev > CANARY_ABORT_RATIO_AT_HALF:
        return Decision("abort",
                        f"razao excesso projetada"
                        f" {projected_excess_ratio_vs_prev:.3f} >"
                        f" {CANARY_ABORT_RATIO_AT_HALF} na metade do"
                        " encode (precisa <=0,579 agregado / 0,293 pior"
                        " janela p/ sair do v17)")
    return Decision("continue", "canary sem sinal de corte")


# ---- Cache com invalidacao segura por hash de config ----
# Blindagem comum a TODOS os tipos (fail-closed): sem qualquer um
# destes, nao ha cache nem chave. Mudar qualquer um muda a chave.
# - code_config_sha256: hash do codigo+config que produz o valor
# - inputs_sha256: hash de todas as entradas que afetam o valor
# - environment: ambiente de execucao (ex.: GPU/runtime/versoes)
# - dtype: precisao numerica do calculo
CACHE_COMMON_REQUIRED_FIELDS = ("code_config_sha256", "inputs_sha256",
                                "environment", "dtype")

# Campos obrigatorios por tipo de cache (alem dos comuns).
# Faltou um -> nao usar cache.
CACHE_REQUIRED_FIELDS = {
    # Baseline nao depende do codec: reutilizavel entre versoes.
    "baseline_ppl": CACHE_COMMON_REQUIRED_FIELDS + (
        "model_revision", "shard_sha256", "eval_windows",
        "tokenizer_sha256", "seq_len",
        "perplexity_code_sha256", "gpu_arch"),
    "calibration_moments": CACHE_COMMON_REQUIRED_FIELDS + (
        "model_revision", "shard_sha256",
        "cal_domains", "cal_seqs_per_domain",
        "cal_offsets", "seq_len",
        "capture_code_sha256"),
    "eval_tokens": CACHE_COMMON_REQUIRED_FIELDS + (
        "dataset_revision", "eval_windows", "tokenizer_sha256",
        "seq_len"),
    # Encode incremental: tensor so reutiliza se TUDO igual.
    "encoded_tensor": CACHE_COMMON_REQUIRED_FIELDS + (
        "tensor_sha256", "codec_config", "bits",
        "calibration_moments_key", "encode_code_sha256"),
    "canary_diag": CACHE_COMMON_REQUIRED_FIELDS + (
        "tensor_sha256", "codec_config", "bits",
        "calibration_moments_key", "encode_code_sha256"),
    # Gemini 19/12: baseline por janela (independe do codec).
    "fp16_nll_per_window": CACHE_COMMON_REQUIRED_FIELDS + (
        "model_revision", "shard_sha256", "eval_windows",
        "tokenizer_sha256", "seq_len",
        "perplexity_code_sha256", "gpu_arch"),
    # Gemini 19/12: X/H/absmax. activation_kind separa X puro
    # ("raw") de X propagado ("propagated", Qronos) — chaves
    # diferentes, nunca reutilizar um pelo outro.
    "calib_stats": CACHE_COMMON_REQUIRED_FIELDS + (
        "model_revision", "shard_sha256",
        "cal_domains", "cal_seqs_per_domain",
        "cal_offsets", "seq_len",
        "capture_code_sha256", "activation_kind",
        "stats_schema"),
}


def _cache_field_empty(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _missing_cache_fields(kind: str, config: dict) -> tuple:
    req = CACHE_REQUIRED_FIELDS.get(kind)
    if req is None or not isinstance(config, dict):
        return ("<kind/config invalido>",)
    return tuple(f for f in req if _cache_field_empty(config.get(f)))


def cache_usable(kind: str, config: dict) -> bool:
    """True so se tipo conhecido e TODOS os obrigatorios (incl. os
    comuns) presentes e nao-vazios. Qualquer duvida -> False."""
    return not _missing_cache_fields(kind, config)


def cache_key(kind: str, config: dict) -> str:
    """Chave = sha256 de JSON canonico de kind+config completa.

    Fail-closed: tipo desconhecido ou campo obrigatorio (incl.
    code_config_sha256, inputs_sha256, environment, dtype) ausente/
    vazio levanta ValueError — nunca gera chave reutilizavel.
    Mudar qualquer campo, incl. os comuns, muda a chave."""
    missing = _missing_cache_fields(kind, config)
    if missing:
        raise ValueError(
            f"cache {kind!r} fail-closed: campos obrigatorios"
            f" ausentes/vazios: {', '.join(missing)}")
    blob = json.dumps({"kind": kind, "config": config},
                      sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True).encode()
    return f"{kind}:{hashlib.sha256(blob).hexdigest()}"
