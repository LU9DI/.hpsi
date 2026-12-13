"""Bridge pytest-style function tests into unittest discovery.

README documents ``python3 -m unittest discover -s tests`` as the suite
command, but 129 tests are plain ``test_*`` functions (Features 181+),
which unittest discovery silently skips: it ran 469 of 598 tests.
This module wraps each such function in a TestCase method so the
documented command runs the whole suite. Under pytest the functions
are collected natively, so no wrappers are defined there (no doubles).
"""
import importlib.util
import pathlib
import sys
import unittest

if "pytest" not in sys.modules:
    _here = pathlib.Path(__file__).parent

    def _load(path):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    class FunctionStyleTests(unittest.TestCase):
        pass

    for _path in sorted(_here.glob("test_*.py")):
        if _path.name == pathlib.Path(__file__).name:
            continue
        _module = _load(_path)
        for _name in dir(_module):
            if _name.startswith("test_") and callable(getattr(_module, _name)):
                _fn = getattr(_module, _name)
                if getattr(_fn, "__module__", None) != _module.__name__:
                    continue
                setattr(
                    FunctionStyleTests,
                    f"test_{_path.stem}__{_name[5:]}",
                    lambda self, fn=_fn: fn(),
                )
