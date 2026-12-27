"""Compute backend interface: CPU always, GPU only when really there.

One small contract (``matvec`` over a flat row-major matrix, plus
``describe``) with two implementations:

- :class:`CpuBackend` -- stdlib, deterministic, always available.
- :class:`TorchCudaBackend` -- PyTorch on CUDA. Construction fails
  closed with :class:`BackendUnavailableError` when torch is missing
  or no CUDA device is visible. It never silently falls back to CPU
  and never reports a GPU that is not there.

``get_backend("auto")`` returns CUDA when genuinely available, else
CPU, and its ``describe()`` states which happened and why. Torch is an
optional extra (``hpsi[gpu]``), imported lazily; importing this module
stays stdlib-only. No gate claim: a GPU result is only claimed by a
run that actually executed on a CUDA device.
"""
from __future__ import annotations

import time


class BackendUnavailableError(RuntimeError):
    """Requested backend cannot run here; raised, never faked."""


class CpuBackend:
    name = "cpu"
    device = "cpu"

    def matvec(self, flat, rows: int, cols: int, vec):
        if len(flat) != rows * cols or len(vec) != cols:
            raise ValueError("shape mismatch")
        return tuple(
            sum(flat[r * cols + c] * vec[c] for c in range(cols))
            for r in range(rows))

    def describe(self):
        return {"backend": self.name, "device": self.device,
                "available": True, "gpu": False}


def _torch_cuda_status():
    """(torch_module_or_None, reason). Reason is '' when CUDA is usable."""
    try:
        import torch
    except ImportError:
        return None, "torch not installed (optional extra: hpsi[gpu])"
    if not torch.cuda.is_available():
        return None, "torch installed but no CUDA device visible"
    return torch, ""


class TorchCudaBackend:
    name = "torch-cuda"

    def __init__(self, device_index: int = 0):
        torch, reason = _torch_cuda_status()
        if torch is None:
            raise BackendUnavailableError(f"GPU backend unavailable: {reason}")
        if not 0 <= device_index < torch.cuda.device_count():
            raise BackendUnavailableError(
                f"CUDA device {device_index} out of range "
                f"({torch.cuda.device_count()} visible)")
        self._torch = torch
        self.device = f"cuda:{device_index}"
        self.device_name = torch.cuda.get_device_name(device_index)

    def matvec(self, flat, rows: int, cols: int, vec):
        if len(flat) != rows * cols or len(vec) != cols:
            raise ValueError("shape mismatch")
        torch = self._torch
        matrix = torch.tensor(list(flat), dtype=torch.float64,
                              device=self.device).reshape(rows, cols)
        vector = torch.tensor(list(vec), dtype=torch.float64,
                              device=self.device)
        result = matrix @ vector
        torch.cuda.synchronize(self.device)
        return tuple(result.cpu().tolist())

    def describe(self):
        return {"backend": self.name, "device": self.device,
                "device_name": self.device_name,
                "available": True, "gpu": True}


def get_backend(kind: str = "auto"):
    """Resolve 'cpu' | 'cuda'/'gpu' | 'auto'. Explicit GPU requests
    raise when unavailable; 'auto' falls back to CPU and says so via
    ``describe()['auto_fallback_reason']``."""
    kind = kind.lower()
    if kind == "cpu":
        return CpuBackend()
    if kind in ("cuda", "gpu", "torch-cuda"):
        return TorchCudaBackend()
    if kind == "auto":
        try:
            return TorchCudaBackend()
        except BackendUnavailableError as exc:
            backend = CpuBackend()
            reason = str(exc)
            describe = backend.describe
            backend.describe = lambda: {**describe(),
                                        "auto_fallback_reason": reason}
            return backend
    raise ValueError(f"unknown backend {kind!r} (cpu|cuda|auto)")


def benchmark_matvec(backend, *, rows=256, cols=256, repeats=20, seed=3):
    """Measured matvec throughput on whichever backend really ran."""
    import random
    rng = random.Random(seed)
    flat = [rng.uniform(-1, 1) for _ in range(rows * cols)]
    vec = [rng.uniform(-1, 1) for _ in range(cols)]
    backend.matvec(flat, rows, cols, vec)  # warm-up, not timed
    t0 = time.perf_counter()
    out = None
    for _ in range(repeats):
        out = backend.matvec(flat, rows, cols, vec)
    wall = time.perf_counter() - t0
    flops = 2 * rows * cols * repeats
    return {**backend.describe(), "rows": rows, "cols": cols,
            "repeats": repeats, "wall_s": round(wall, 6),
            "gflops": round(flops / wall / 1e9, 4) if wall else None,
            "out0": out[0]}
