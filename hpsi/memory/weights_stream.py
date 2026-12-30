"""Real-weight slice: safetensors tensors as MemoryCore blocks under pressure.

Stdlib only, no new binary format: reads the safetensors header, chunks each
tensor into blocks, streams them through MemoryCore (budget/LRU/integrity)
and executes a deterministic fp16 matvec over row tiles. Evidence only;
no gate/G1/GPU/MoE/KV claim. Dense tensor is never materialized by the
streaming path (reference path in tests/benchmark is explicit)."""
from __future__ import annotations
import hashlib, json, struct, time, zlib
from pathlib import Path
from .memory_core import BlockMeta, IntegrityError, MemoryCore

DTYPES = {"F16": ("e", 2), "F32": ("f", 4), "I8": ("b", 1), "U8": ("B", 1)}
MAX_HEADER_BYTES=64<<20; MAX_TENSORS=100000; MAX_BLOCKS=1000000
DTYPE_WIDTHS={"F16":2,"BF16":2,"F32":4,"F64":8,"I8":1,"U8":1,"BOOL":1,"I16":2,"U16":2,"I32":4,"U32":4,"I64":8,"U64":8,"F8_E4M3":1,"F8_E5M2":1}

class SafetensorsSource:
    """Block source compatible with MemoryCore over a real .safetensors file."""
    def __init__(self, path, chunk_bytes=1 << 20, expected_hashes=None):
        # expected_hashes: optional {block_id: (crc32, sha256)} from a
        # trusted manifest. Without it, safetensors carries no checksum,
        # so first read can only pin (crc32, sha256) and later reads are
        # verified against the pin; first-read integrity is then NOT
        # proven. Supply expected_hashes to verify from the first read.
        self.path = Path(path); self.chunk = int(chunk_bytes)
        if self.chunk<=0: raise ValueError("chunk_bytes must be positive")
        file_size=self.path.stat().st_size
        with open(self.path, "rb") as fh:
            raw = fh.read(8)
            if len(raw) != 8: raise ValueError("truncated safetensors")
            hlen = struct.unpack("<Q", raw)[0]
            if hlen<=0 or hlen>MAX_HEADER_BYTES or 8+hlen>file_size: raise ValueError("safetensors header size out of bounds")
            header_raw=fh.read(hlen)
            if len(header_raw)!=hlen: raise ValueError("truncated safetensors header")
            header = json.loads(header_raw)
        if not isinstance(header,dict) or len(header)>MAX_TENSORS+1: raise ValueError("safetensors header structure invalid")
        self.data_start = 8 + hlen
        self.tensors = {k: v for k, v in header.items() if k != "__metadata__"}
        self.blocks = []          # BlockMeta list (MemoryCore contract)
        self.block_tensor = []    # (name, chunk_index, byte_offset_in_tensor)
        payload_size=file_size-self.data_start; ranges=[]
        for name in sorted(self.tensors):
            info = self.tensors[name]
            if not isinstance(name,str) or not isinstance(info,dict): raise ValueError("tensor entry invalid")
            dtype=info.get("dtype"); shape=info.get("shape"); offsets=info.get("data_offsets")
            if dtype not in DTYPE_WIDTHS: raise ValueError(f"unsupported dtype {dtype}")
            if not isinstance(shape,list) or len(shape)>16 or any(not isinstance(d,int) or isinstance(d,bool) or d<0 for d in shape): raise ValueError("tensor shape invalid")
            if not isinstance(offsets,list) or len(offsets)!=2 or any(not isinstance(x,int) or isinstance(x,bool) for x in offsets): raise ValueError("tensor offsets invalid")
            start, end = offsets
            elems=1
            for d in shape: elems*=d
            if shape==[]: elems=1
            if start<0 or end<start or end>payload_size or end-start!=elems*DTYPE_WIDTHS[dtype]: raise ValueError("tensor offsets/size mismatch")
            ranges.append((start,end,name))
            pos = 0
            while pos < end - start:
                ln = min(self.chunk, end - start - pos)
                self.blocks.append(BlockMeta(len(self.blocks),
                    self.data_start + start + pos, ln, 0, ""))
                self.block_tensor.append((name, pos // self.chunk, pos))
                if len(self.blocks)>MAX_BLOCKS: raise ValueError("too many blocks")
                pos += ln
        ranges.sort()
        for (s1,e1,n1),(s2,e2,n2) in zip(ranges,ranges[1:]):
            if s2<e1: raise ValueError("tensor ranges overlap")
        self._hashes = {}
        self._expected = {int(k): (int(v[0]), str(v[1]))
                          for k, v in (expected_hashes or {}).items()}
        for bid, (crc, sha) in self._expected.items():
            if 0 <= bid < len(self.blocks):
                b = self.blocks[bid]
                self.blocks[bid] = BlockMeta(bid, b.offset, b.length, crc, sha)
    def read_raw(self, meta):
        with open(self.path, "rb") as fh:
            fh.seek(meta.offset); data = fh.read(meta.length)
        if len(data) != meta.length: raise IntegrityError("short read")
        return data
    def verify(self, meta, data):
        crc = zlib.crc32(data) & 0xffffffff
        sha = hashlib.sha256(data).hexdigest()
        expected = self._expected.get(meta.block_id)
        if expected is not None:
            if (crc, sha) != expected:
                raise IntegrityError(
                    f"integrity mismatch block {meta.block_id} (expected manifest)")
            return
        prev = self._hashes.setdefault(meta.block_id, (crc, sha))
        if prev != (crc, sha):
            raise IntegrityError(f"integrity mismatch block {meta.block_id}")
    def pinned_hashes(self):
        """{block_id: (crc32, sha256)} pinned/expected so far; persist
        these in a trusted manifest to verify first reads next time."""
        return {**self._hashes, **self._expected}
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
