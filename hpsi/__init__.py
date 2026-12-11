"""HPSI v0 container reference implementation (Features 001-011).

The container core exported here is Python standard library only.
Binary contract: docs/hpsi_format.md. The NumPy codec reference lives
in hpsi.codec (optional ``bench``/``codec`` extra) and is deliberately
not imported here, so ``import hpsi`` works without NumPy.
"""

from .format import (
    DEFAULT_LIMITS,
    STRICT_LIMITS,
    BlockDescriptor,
    ChecksumError,
    CorruptFileError,
    Header,
    HpsiError,
    InvalidMagicError,
    LimitExceededError,
    Limits,
    TensorDescriptor,
    TruncatedFileError,
    UnsupportedVersionError,
    WriterInputError,
)
from .reader import HpsiReader
from .writer import TensorInput, build_container, write_container

__all__ = [
    "DEFAULT_LIMITS",
    "STRICT_LIMITS",
    "BlockDescriptor",
    "ChecksumError",
    "CorruptFileError",
    "Header",
    "HpsiError",
    "HpsiReader",
    "InvalidMagicError",
    "LimitExceededError",
    "Limits",
    "TensorDescriptor",
    "TensorInput",
    "TruncatedFileError",
    "UnsupportedVersionError",
    "WriterInputError",
    "build_container",
    "write_container",
]
