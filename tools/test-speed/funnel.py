"""Funil Gemini A/B/C + cache fp16_nll/calib_stats — logica pura.

Estende triage.py (checkpoints de encode + cache fail-closed).
Regra-mae inalterada: triagem so REPROVA cedo, nunca aprova.
Gate inalterado: >=3,50x, PPL <=+5% cada janela + agregado.

Estagio A (segundos, 1 camada): invariantes de layout/kernel.
  dense_bytes_materialized == 0, bpw <= 4,50, alinhamento 64 B,
  erro de reconstrucao dentro do teto pre-fixado.
Estagio B (triagem PPL): 15-20% das janelas incluindo a pior
  historica; aborta se agregado > +9% OU pior > +22% (limiares
  Gemini, pre-fixados; mais frouxos que os checkpoints de encode
  de triage.py — quem manda e o mais estrito aplicavel).
Estagio C: avaliacao completa oficial, so quem passa A+B.
  Unico estagio que pode aprovar gate.

Cache: tipos novos em CACHE_REQUIRED_FIELDS_EXTRA, mesma blindagem
fail-closed de triage.py. Cuidado Qronos: calib_stats guarda
activation_kind ("raw" X puro | "propagated" X-til); chave difere,
nunca reutilizar X puro onde o metodo pede X propagado.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from triage import Decision, GATE_MAX_PPL_DELTA_PCT

# ---- Estagio A: limiares pre-fixados ----
STAGE_A_MAX_BPW = 4.50
STAGE_A_ALIGNMENT_BYTES = 64
# Teto de erro relativo de reconstrucao 1 camada (proxy; v17 global
# rel_RMSE 0,0848 — teto com folga, so mata layout quebrado).
STAGE_A_MAX_REL_RMSE = 0.15

# ---- Estagio B: limiares pre-fixados (Gemini) ----
STAGE_B_MAX_AGG_PCT = 9.0
STAGE_B_MAX_WORST_PCT = 22.0
STAGE_B_MIN_FRACTION = 0.15
STAGE_B_MAX_FRACTION = 0.20


def stage_a_decision(dense_bytes_materialized: int, bpw: float,
                     alignment_bytes: int,
                     rel_rmse: float) -> Decision:
    """Invariantes 1 camada. Qualquer violacao aborta antes de
    gastar encode/eval; passar nao diz nada sobre PPL."""
    if dense_bytes_materialized != 0:
        return Decision("abort",
                        f"A: dense_bytes_materialized="
                        f"{dense_bytes_materialized} != 0")
    if not math.isfinite(bpw) or bpw <= 0 or bpw > STAGE_A_MAX_BPW:
        return Decision("abort",
                        f"A: bpw {bpw} fora de (0, {STAGE_A_MAX_BPW}]")
    if alignment_bytes < STAGE_A_ALIGNMENT_BYTES or \
            alignment_bytes % STAGE_A_ALIGNMENT_BYTES != 0:
        return Decision("abort",
                        f"A: alinhamento {alignment_bytes}B nao e "
                        f"multiplo de {STAGE_A_ALIGNMENT_BYTES}B")
    if not math.isfinite(rel_rmse) or rel_rmse < 0 or \
            rel_rmse > STAGE_A_MAX_REL_RMSE:
        return Decision("abort",
                        f"A: rel_RMSE {rel_rmse} > teto "
                        f"{STAGE_A_MAX_REL_RMSE}")
    return Decision("continue", "A: invariantes ok (nao e PPL)")


def stage_b_decision(agg_pct: float, worst_pct: float,
                     fraction_evaluated: float,
                     includes_worst_historical: bool) -> Decision:
    """Triagem PPL 15-20% incl. pior historica.

    Amostra fora do desenho (fracao errada ou sem pior janela)
    nao decide: retorna abort de protocolo, nao do candidato —
    quem chama deve corrigir a amostra, nao descartar a variante.
    """
    if not includes_worst_historical:
        return Decision("abort",
                        "B: amostra sem pior janela historica — "
                        "protocolo invalido, corrigir amostra")
    if not STAGE_B_MIN_FRACTION <= fraction_evaluated <= \
            STAGE_B_MAX_FRACTION:
        return Decision("abort",
                        f"B: fracao {fraction_evaluated:.2f} fora de "
                        f"[{STAGE_B_MIN_FRACTION}, "
                        f"{STAGE_B_MAX_FRACTION}] — protocolo invalido")
    if not (math.isfinite(agg_pct) and math.isfinite(worst_pct)):
        return Decision("abort", "B: PPL nao-finita")
    if agg_pct > STAGE_B_MAX_AGG_PCT:
        return Decision("abort",
                        f"B: agregado {agg_pct:.2f}% > "
                        f"+{STAGE_B_MAX_AGG_PCT}%", agg_pct)
    if worst_pct > STAGE_B_MAX_WORST_PCT:
        return Decision("abort",
                        f"B: pior janela {worst_pct:.2f}% > "
                        f"+{STAGE_B_MAX_WORST_PCT}%", worst_pct)
    return Decision("full_eval",
                    "B: passou triagem — so compra Estagio C "
                    "completo, nao aprova gate", agg_pct)


# ---- Cache extra (mesma blindagem fail-closed de triage.py) ----
# fp16_nll_per_window: baseline por janela, independe do codec.
# calib_stats: X/H/absmax; activation_kind separa X de X-til.
CACHE_REQUIRED_FIELDS_EXTRA = {
    "fp16_nll_per_window": (
        "model_revision", "shard_sha256", "eval_windows",
        "tokenizer_sha256", "seq_len", "perplexity_code_sha256",
        "gpu_arch"),
    "calib_stats": (
        "model_revision", "shard_sha256", "cal_domains",
        "cal_seqs_per_domain", "cal_offsets", "seq_len",
        "capture_code_sha256", "activation_kind",
        "stats_schema"),
}

VALID_ACTIVATION_KINDS = ("raw", "propagated")


def calib_stats_usable(config: dict, required_kind: str) -> bool:
    """Qronos pede X propagado; cache de X puro nunca serve."""
    if required_kind not in VALID_ACTIVATION_KINDS:
        return False
    return config.get("activation_kind") == required_kind


# ---- Decomposicao de tempo + auditoria do funil ----
TIMING_STAGES = ("t_load", "t_calib", "t_quant", "t_pack_io",
                 "t_eval_ppl", "t_bench_tok_s")


@dataclass
class TimingReport:
    total_s: float
    shares: dict          # estagio -> fracao do total
    missing: tuple        # estagios nao registrados


def timing_report(stage_seconds: dict) -> TimingReport:
    """Shares por estagio; estagio ausente aparece em missing
    (nunca vira zero silencioso)."""
    vals = {}
    for s in TIMING_STAGES:
        v = stage_seconds.get(s)
        if v is not None and math.isfinite(v) and v >= 0:
            vals[s] = float(v)
    total = sum(vals.values())
    shares = {s: (v / total if total > 0 else 0.0)
              for s, v in vals.items()}
    missing = tuple(s for s in TIMING_STAGES if s not in vals)
    return TimingReport(total, shares, missing)


def funnel_audit(records: list) -> dict:
    """records: [{stage_rejected: 'A'|'B'|'C'|None,
    full_agg_pct: float|None}] — full so p/ auditados.
    Falso-negativo = rejeitado em A/B cujo full passaria no gate
    agregado (auditoria periodica, nao toda run)."""
    n = len(records)
    rejected = {s: sum(1 for r in records
                       if r.get("stage_rejected") == s)
                for s in ("A", "B", "C")}
    audited = [r for r in records
               if r.get("stage_rejected") in ("A", "B")
               and r.get("full_agg_pct") is not None]
    false_neg = sum(1 for r in audited
                    if r["full_agg_pct"] <= GATE_MAX_PPL_DELTA_PCT)
    return {
        "n": n,
        "rejected": rejected,
        "rejection_rate": (sum(rejected.values()) / n if n else 0.0),
        "audited_rejected": len(audited),
        "false_negatives": false_neg,
    }
