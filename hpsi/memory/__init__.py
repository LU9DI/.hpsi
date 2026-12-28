"""HPSI memory core: block streaming/execution under a byte budget.

Canonical home of the former ``research/hpsi-memory-core`` modules.
Submodules are loaded lazily so ``import hpsi.memory`` stays
stdlib-only: ``execution_core``/``attention_core`` need NumPy (the
``memory`` extra) and the pressure/execution/attention modules need
POSIX ``resource``. Configuration lives in :mod:`hpsi.memory.config`.
Research evidence only; no gate/G0/G1 claim.
"""
from __future__ import annotations

import importlib

_SUBMODULES = (
    "arch_adapters",
    "attention_core",
    "backend",
    "codec_plugin",
    "config",
    "dnm",
    "dnm_pythia",
    "dnm_remote",
    "execution_core",
    "kv_stream",
    "layer_stream",
    "manifest_chain",
    "memory_core",
    "moe_checkpoint",
    "moe_stream",
    "pressure_stream",
    "universal_format",
    "weights_stream",
)

__all__ = list(_SUBMODULES)


def __getattr__(name):
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
