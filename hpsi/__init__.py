"""HPSI v0 container reference implementation (Feature 001).

Python standard library only. Binary contract: docs/hpsi_format.md.
No quantization or inference lives here yet, by design.
"""

from .format import (
    DEFAULT_LIMITS,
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
