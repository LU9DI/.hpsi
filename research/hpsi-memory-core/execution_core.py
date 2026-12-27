"""Compatibility shim: canonical module is ``hpsi.memory.execution_core``.

Research benchmarks in this directory import the historical bare name;
this shim aliases it to the packaged module (same module object, so
classes/constants are identical). New code should import
``hpsi.memory.execution_core`` directly.
"""
import sys as _sys
from pathlib import Path as _Path

_root = str(_Path(__file__).resolve().parents[2])
if _root not in _sys.path:
    _sys.path.insert(0, _root)

from hpsi.memory import execution_core as _canonical  # noqa: E402

_sys.modules[__name__] = _canonical


if __name__ == "__main__":
    import runpy as _runpy

    _runpy.run_module("hpsi.memory.execution_core", run_name="__main__")
