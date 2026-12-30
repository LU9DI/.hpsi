"""Exact prefix cache + deterministic difficulty router (stdlib, CPU)."""

from .cache import (PrefixCache, LookupResult, Segment, FileSliceDep,
                    approx_tokens, deps_for_files, file_segment,
                    slice_deps_for_segments)
from .router import route, Route, SMALL_LOCAL, HEAVY

__all__ = ["PrefixCache", "LookupResult", "Segment", "FileSliceDep",
           "approx_tokens", "deps_for_files", "file_segment",
           "slice_deps_for_segments",
           "route", "Route", "SMALL_LOCAL", "HEAVY"]
