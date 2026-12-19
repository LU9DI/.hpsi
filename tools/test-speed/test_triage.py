"""Testes da logica de triagem (stdlib, sem torch). Rodar:
python3 -m pytest test_triage.py -q  (ou python3 test_triage.py)"""
import math

from triage import (CACHE_COMMON_REQUIRED_FIELDS, CACHE_REQUIRED_FIELDS,
                    cache_key, cache_usable, canary_decision,
                    checkpoint_decision, excess_pct, window_early_abort)

TOK = 8 * 511  # pior janela: 8 seqs x 511 alvos


def nll(pct):
    return math.log1p(pct / 100.0)


def test_v17_replay_abortaria_cedo():
    # v17 pior janela +18,14%: parcial a 50% sens. ~ metade do excesso
    d = checkpoint_decision(0.50, nll(18.14) / 2)
    assert d.action == "abort", d
    # e dentro da janela: 3/8 seqs no ritmo de +18,14% ja estouram
    # 1,15x o orcamento total (2 seqs ainda nao: piso seria +4,25%)
    cum = nll(18.14) * (3 * 511)
    assert window_early_abort(cum, 3 * 511, TOK).action == "abort"


def test_candidato_perto_do_gate_nunca_abortado():
    # Verdadeiro +6% (reprova gate, mas perto): projecao 6 <= 7,5
    assert checkpoint_decision(0.50, nll(6.0) / 2).action == "continue"
    assert checkpoint_decision(0.25, nll(6.0) / 4).action == "continue"
    # Verdadeiro +4,9% (passaria): continua em todos checkpoints
    for f in (0.25, 0.50, 0.75):
        assert checkpoint_decision(f, nll(4.9) * f).action == "continue"
    # Dentro da janela no ritmo de +6%: nao aborta cedo (so no fim)
    cum = nll(6.0) * (4 * 511)
    assert window_early_abort(cum, 4 * 511, TOK).action == "continue"


def test_pior_janela_fechada_acima_do_gate_corta_resto():
    d = window_early_abort(nll(8.79) * TOK, TOK, TOK)
    assert d.action == "abort"  # gate ja reprovado; sem medir 3 janelas
    d = window_early_abort(nll(4.0) * TOK, TOK, TOK)
    assert d.action == "full_eval"  # triagem NUNCA aprova: mede tudo


def test_canary():
    # MagR tirando 1pp do agregado: razao ~0,89 > 0,75 -> corta no 50%
    assert canary_decision(0.5, 0.89).action == "abort"
    assert canary_decision(0.5, 0.55).action == "continue"
    assert canary_decision(0.3, 0.89).action == "continue"  # cedo demais


def test_cache_invalida_com_qualquer_mudanca():
    base = {"model_revision": "abc", "shard_sha256": ["x"],
            "eval_windows": "w1..w4", "tokenizer_sha256": "t",
            "seq_len": 512, "dtype": "bf16",
            "perplexity_code_sha256": "c", "gpu_arch": "sm75",
            "code_config_sha256": "cc", "inputs_sha256": "in",
            "environment": "gpu-sm75/torch-x"}
    assert cache_usable("baseline_ppl", base)
    assert cache_key("baseline_ppl", base) != cache_key(
        "baseline_ppl", {**base, "seq_len": 1024})
    del base["gpu_arch"]
    assert not cache_usable("baseline_ppl", base)  # fail-closed


def test_cache_blindagem_comum_todos_os_tipos():
    # code_config_sha256, inputs_sha256, environment, dtype sao
    # obrigatorios em TODOS os tipos: ausente/vazio -> inutilizavel
    # e sem chave; mudar qualquer um muda a chave.
    assert set(CACHE_COMMON_REQUIRED_FIELDS) == {
        "code_config_sha256", "inputs_sha256", "environment", "dtype"}
    for kind, req in CACHE_REQUIRED_FIELDS.items():
        assert set(CACHE_COMMON_REQUIRED_FIELDS) <= set(req), kind
        cfg = {f: f"v-{f}" for f in req}
        assert cache_usable(kind, cfg), kind
        key = cache_key(kind, cfg)
        for field in CACHE_COMMON_REQUIRED_FIELDS:
            for bad in (None, "", "   ", [], {}):
                broken = {**cfg, field: bad}
                assert not cache_usable(kind, broken), (kind, field, bad)
                try:
                    cache_key(kind, broken)
                except ValueError:
                    pass
                else:
                    raise AssertionError((kind, field, bad))
            missing = {k: v for k, v in cfg.items() if k != field}
            assert not cache_usable(kind, missing), (kind, field)
            try:
                cache_key(kind, missing)
            except ValueError:
                pass
            else:
                raise AssertionError((kind, field, "missing"))
            changed = {**cfg, field: cfg[field] + "-mudou"}
            assert cache_usable(kind, changed), (kind, field)
            assert cache_key(kind, changed) != key, (kind, field)
    # Tipo desconhecido tambem e fail-closed.
    assert not cache_usable("desconhecido", {})
    try:
        cache_key("desconhecido", {})
    except ValueError:
        pass
    else:
        raise AssertionError("kind desconhecido gerou chave")


def test_excess_pct_roundtrip():
    assert abs(excess_pct(nll(5.0)) - 5.0) < 1e-9


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
