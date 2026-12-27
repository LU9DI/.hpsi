"""Single source of configuration for the HPSI memory-core package.

Every memory-core module reads its defaults from the frozen profiles
below and re-exports them under its historical module-level names
(``GROUP``, ``RSS_BUDGET``, ...), so existing research benchmarks keep
working unchanged. Values are exactly the ones previously hard-coded in
each research module; this file only centralizes them, it does not
retune any experiment. No gate/G0/G1 claim.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UniversalConfig:
    """Persistent universal manifest + INT8 quantized execution."""

    magic: str = "HPSI-UNIVERSAL"
    version: int = 2
    supported_versions: tuple = (1, 2)
    group: int = 64


@dataclass(frozen=True)
class LayerConfig:
    """Complete-layer streaming (quantized universal vs FP16)."""

    tolerance_rms_rel: float = 0.01


@dataclass(frozen=True)
class PressureConfig:
    """Synthetic multi-layer streaming under real memory pressure."""

    layers: int = 8
    blocks_per_layer: int = 16
    block_bytes: int = 512 << 10
    rss_budget: int = 32 << 20
    rlimit_as: int = 160 << 20

    @property
    def resident_budget(self) -> int:
        return 2 * self.block_bytes


@dataclass(frozen=True)
class ExecutionConfig:
    """Multi-layer quantized MLP execution core (synthetic)."""

    layers: int = 12
    hidden: int = 512
    seq: int = 16
    block_rows: int = 128
    # group 64 measured RMS rel. 1.102% (>1%); group 16 = 0.853%
    group: int = 16
    seed: int = 11
    rss_budget: int = 64 << 20


@dataclass(frozen=True)
class AttentionConfig:
    """Multi-layer quantized attention core (synthetic)."""

    layers: int = 4
    hidden: int = 512
    heads: int = 8
    mlp: int = 1024
    seq: int = 64
    block_rows: int = 128
    group: int = 16
    seed: int = 23
    stochastic_seed: int = 20261227
    rss_budget: int = 64 << 20


UNIVERSAL = UniversalConfig()
LAYER = LayerConfig()
PRESSURE = PressureConfig()
EXECUTION = ExecutionConfig()
ATTENTION = AttentionConfig()

__all__ = [
    "ATTENTION",
    "EXECUTION",
    "LAYER",
    "PRESSURE",
    "UNIVERSAL",
    "AttentionConfig",
    "ExecutionConfig",
    "LayerConfig",
    "PressureConfig",
    "UniversalConfig",
]
