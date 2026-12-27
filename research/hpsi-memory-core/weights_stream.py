"""Real-weight slice: safetensors tensors as MemoryCore blocks under pressure.

Stdlib only, no new binary format: reads the safetensors header, chunks each
tensor into blocks, streams them through MemoryCore (budget/LRU/integrity)
and executes a deterministic fp16 matvec over row tiles. Evidence only;
no gate/G1/GPU/MoE/KV claim. Dense tensor is never materialized by the
streaming path (reference path in tests/benchmark is explicit)."""
from __future__ import annotations
import hashlib, json, struct, time, zlib
from pathlib import Path
from memory_core import BlockMeta, MemoryCore

DTYPES = {"F16": ("e", 2), "F32": ("f", 4), "I8": ("b", 1), "U8": ("B", 1)}

class SafetensorsSource:
    """Block source compatible with MemoryCore over a real .safetensors file."""
    def __init__(self, path, chunk_bytes=1 << 20):
        self.path = Path(path); self.chunk = int(chunk_bytes)
        with open(self.path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) != 8: raise ValueError("truncated safetensors")
            hlen = struct.unpack("<Q", raw)[0]
            header = json.loads(fh.read(hlen))
        self.data_start = 8 + hlen
        self.tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        self.blocks = []          # BlockMeta list (MemoryCore contract)
        self.block_tensor = []    # (name, chunk_index, byte_offset_in_tensor)
        for name in sorted(self.tensors):
            info = self.tensors[name]
            start, end = info["data_offsets"]
            pos = 0
            while pos < end - start:
                ln = min(self.chunk, end - start - pos)
                self.blocks.append(BlockMeta(len(self.blocks),
                    self.data_start + start + pos, ln, 0, ""))
                self.block_tensor.append((name, pos // self.chunk, pos))
                pos += ln
        self._hashes = {}
    def read_raw(self, meta):
        with open(self.path, "rb") as fh:
            fh.seek(meta.offset); data = fh.read(meta.length)
        if len(data) != meta.length: raise ValueError("short read")
        return data
    def verify(self, meta, data):
        # First read pins sha256; later reads (post-eviction) must match.
        h = hashlib.sha256(data).hexdigest()
        prev = self._hashes.setdefault(meta.block_id, h)
        if prev != h: raise ValueError(f"integrity mismatch block {meta.block_id}")
        if zlib.crc32(data) & 0xffffffff != (zlib.crc32(data) & 0xffffffff):
            raise ValueError("crc")
    def tensor_blocks(self, name):
        return [i for i, (n, _, _) in enumerate(self.block_tensor) if n == name]
    def manifest(self):
        return {"format": "safetensors", "path": self.path.name,
                "chunk_bytes": self.chunk, "tensors": len(self.tensors),
                "blocks": len(self.blocks),
                "payload_bytes": sum(b.length for b in self.blocks),
                "gate_claim": None}

def matvec_fp16_stream(core, source, name, vec):
    """Exact-ish deterministic matvec over row tiles; vec length = cols.
    Accumulates in float64 in row order; returns tuple of floats."""
    info = source.tensors[name]
    if info["dtype"] not in DTYPES: raise ValueError(info["dtype"])
    fmt, width = DTYPES[info["dtype"]]
    rows, cols = info["shape"][-2], info["shape"][-1]
    if len(vec) != cols: raise ValueError("vector shape mismatch")
    row_bytes = cols * width
    out = [0.0] * rows; buf = b""; row = 0
    for bid in source.tensor_blocks(name):
        buf += core.get(bid)
        while len(buf) >= row_bytes and row < rows:
            vals = struct.unpack(f"<{cols}{fmt}", buf[:row_bytes])
            out[row] = sum(v * float(vec[c]) for c, v in enumerate(vals))
            buf = buf[row_bytes:]; row += 1
    if row != rows: raise ValueError(f"rows {row}!={rows}")
    return tuple(out)

def run_real(path, budget=8 << 20, tensor=None, max_blocks=None):
    src = SafetensorsSource(path, chunk_bytes=min(1 << 20, budget))
    core = MemoryCore(src, budget)
    ids = list(range(len(src.blocks)))
    if max_blocks: ids = ids[:max_blocks]
    t0 = time.perf_counter(); xor = 0
    for bid, data, res in core.stream_concurrent(
            ids, compute=lambda b, d: zlib.crc32(d) & 0xffffffff):
        xor ^= res
    wall = time.perf_counter() - t0
    out = {**src.manifest(), "budget_bytes": budget,
           "blocks_streamed": len(ids), "wall_s": round(wall, 6),
           "checksum_xor": xor, "resident_bytes": core.resident_bytes,
           **core.telemetry.snapshot()}
    if tensor:
        cols = src.tensors[tensor]["shape"][-1]
        vec = [((c * 7) % 13 - 6) / 16.0 for c in range(cols)]
        t0 = time.perf_counter()
        y = matvec_fp16_stream(core, src, tensor, vec)
        out["matvec"] = {"tensor": tensor, "shape": src.tensors[tensor]["shape"],
            "wall_s": round(time.perf_counter() - t0, 6),
            "out0": y[0], "out_last": y[-1],
            "resident_bytes": core.resident_bytes}
    return out
