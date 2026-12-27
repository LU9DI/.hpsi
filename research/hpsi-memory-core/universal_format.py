"""HPSI universal persistent manifest + INT8 quantized tensor execution.

Research slice, stdlib only, no gate/G1 claim. A directory holds:
  payload.bin    quantized INT8 codes, split into MemoryCore blocks
  manifest.json  persistent, self-hashed description of every tensor/block

Quantization: symmetric INT8, one fp64 scale per (row, group of columns).
Execution streams blocks through MemoryCore and dequantizes on the fly;
the dense tensor is never materialized by the streaming path.
"""
from __future__ import annotations
import base64, hashlib, json, math, os, struct, time, zlib
from pathlib import Path
from memory_core import BlockMeta, IntegrityError, MemoryCore
from weights_stream import DTYPES, SafetensorsSource, matvec_fp16_stream

MAGIC = "HPSI-UNIVERSAL"
VERSION = 1
GROUP = 128

def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _atomic(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)

def quantize_row(vals, group=GROUP):
    """Return (codes bytes, scales list) for one row of floats."""
    codes = bytearray(); scales = []
    for g in range(0, len(vals), group):
        seg = vals[g:g + group]
        peak = max((abs(v) for v in seg), default=0.0)
        scale = peak / 127.0 if peak > 0 else 1.0
        scales.append(scale)
        for v in seg:
            q = int(round(v / scale))
            codes.append(max(-127, min(127, q)) & 0xff)
    return bytes(codes), scales

def write_universal(safetensors_path, out_dir, tensors=None,
                    chunk_bytes=1 << 20, group=GROUP):
    """Convert safetensors tensors (default: all) to universal directory.

    Streams row by row from the source file; only one row + one block
    buffer are resident in the writer.
    """
    src = SafetensorsSource(safetensors_path, chunk_bytes=chunk_bytes)
    names = list(tensors) if tensors else sorted(src.tensors)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    payload = bytearray(); blocks = []; entries = {}
    pending = bytearray()
    def flush(final=False):
        while pending and (final or len(pending) >= chunk_bytes):
            take = bytes(pending[:chunk_bytes]); del pending[:chunk_bytes]
            blocks.append({
                "block_id": len(blocks), "offset": len(payload),
                "length": len(take),
                "crc32": zlib.crc32(take) & 0xffffffff, "sha256": _sha(take)})
            payload.extend(take)
    with open(src.path, "rb") as fh:
        for name in names:
            info = src.tensors[name]
            if info["dtype"] not in DTYPES:
                raise ValueError(f"unsupported dtype {info['dtype']}")
            fmt, width = DTYPES[info["dtype"]]
            shape = list(info["shape"]) or [1]
            cols = shape[-1]
            rows = 1
            for d in shape[:-1]: rows *= d
            start, end = info["data_offsets"]
            first_block = len(blocks)
            scales_all = []; qbytes = 0
            for r in range(rows):
                fh.seek(src.data_start + start + r * cols * width)
                raw = fh.read(cols * width)
                if len(raw) != cols * width:
                    raise IntegrityError(f"short read {name} row {r}")
                vals = struct.unpack(f"<{cols}{fmt}", raw)
                codes, scales = quantize_row(vals, group)
                scales_all.append(scales); pending.extend(codes)
                qbytes += len(codes); flush()
            flush(final=True)
            entries[name] = {
                "shape": shape, "rows": rows, "cols": cols,
                "source_dtype": info["dtype"], "group": group,
                "scales_b64": base64.b64encode(struct.pack(f"<{sum(len(r) for r in scales_all)}f", *[x for r in scales_all for x in r])).decode(), "quantized_bytes": qbytes,
                "source_bytes": end - start,
                "block_ids": list(range(first_block, len(blocks)))}
    manifest = {
        "magic": MAGIC, "version": VERSION, "gate_claim": None,
        "quantization": "int8-symmetric-row-group",
        "chunk_bytes": chunk_bytes, "payload_bytes": len(payload),
        "payload_sha256": _sha(bytes(payload)),
        "blocks": blocks, "tensors": entries}
    manifest["manifest_sha256"] = _sha(_canon(manifest))
    _atomic(out / "payload.bin", bytes(payload))
    _atomic(out / "manifest.json", _canon(manifest) + b"\n")
    return manifest

class UniversalSource:
    """MemoryCore block source over a universal directory, fail-closed."""
    def __init__(self, directory):
        self.dir = Path(directory)
        raw = (self.dir / "manifest.json").read_bytes()
        m = json.loads(raw)
        if m.get("magic") != MAGIC:
            raise ValueError("bad magic")
        if m.get("version") != VERSION:
            raise ValueError(f"unsupported version {m.get('version')}")
        claimed = m.pop("manifest_sha256", None)
        if claimed != _sha(_canon(m)):
            raise IntegrityError("manifest hash mismatch")
        self.manifest_data = m
        payload = self.dir / "payload.bin"
        if payload.stat().st_size != m["payload_bytes"]:
            raise IntegrityError("payload size mismatch")
        if _sha(payload.read_bytes()) != m["payload_sha256"]:
            raise IntegrityError("payload hash mismatch")
        self.blocks = []; pos = 0
        for b in m["blocks"]:
            if b["offset"] != pos or b["length"] <= 0:
                raise IntegrityError("blocks not contiguous")
            pos += b["length"]
            self.blocks.append(BlockMeta(b["block_id"], b["offset"],
                                         b["length"], b["crc32"], b["sha256"]))
        if pos != m["payload_bytes"]:
            raise IntegrityError("blocks do not cover payload")
        for name, t in m["tensors"].items():
            if any(i < 0 or i >= len(self.blocks) for i in t["block_ids"]):
                raise IntegrityError(f"tensor {name} block ref out of range")
            per_row = -(-t["cols"] // t["group"])
            raw = base64.b64decode(t["scales_b64"], validate=True)
            if len(raw) != 4 * per_row * t["rows"]:
                raise IntegrityError(f"tensor {name} scales size mismatch")
            flat = struct.unpack(f"<{per_row * t['rows']}f", raw)
            if any(not math.isfinite(s) or s <= 0 for s in flat):
                raise IntegrityError(f"tensor {name} bad scale")
            t["scales"] = [flat[i*per_row:(i+1)*per_row]
                           for i in range(t["rows"])]
        self.tensors = m["tensors"]
    def read_raw(self, meta):
        with open(self.dir / "payload.bin", "rb") as fh:
            fh.seek(meta.offset); data = fh.read(meta.length)
        if len(data) != meta.length:
            raise IntegrityError(f"short read block {meta.block_id}")
        return data
    def verify(self, meta, data):
        if (zlib.crc32(data) & 0xffffffff) != meta.crc32 or \
           _sha(data) != meta.sha256:
            raise IntegrityError(f"integrity mismatch block {meta.block_id}")
    def manifest(self):
        m = self.manifest_data
        return {"format": MAGIC, "version": VERSION,
                "tensors": len(m["tensors"]), "blocks": len(m["blocks"]),
                "payload_bytes": m["payload_bytes"],
                "manifest_bytes": (self.dir / "manifest.json").stat().st_size,
                "gate_claim": None}

def matvec_q8_stream(core, source, name, vec):
    """Deterministic quantized matvec; dequantizes group by group."""
    t = source.tensors[name]
    rows, cols, group = t["rows"], t["cols"], t["group"]
    if len(vec) != cols:
        raise ValueError("vector shape mismatch")
    out = [0.0] * rows
    pos = 0  # position inside tensor codes
    total = rows * cols
    for bid in t["block_ids"]:
        data = core.get(bid)
        for byte in data:
            if pos >= total:
                break
            r, c = divmod(pos, cols)
            q = byte - 256 if byte > 127 else byte
            out[r] += q * t["scales"][r][c // group] * float(vec[c])
            pos += 1
    if pos != total:
        raise IntegrityError(f"tensor {name} codes {pos}!={total}")
    return tuple(out)

def run_universal(safetensors_path, out_dir, tensor, budget=8 << 20,
                  chunk_bytes=None):
    chunk = chunk_bytes or min(1 << 20, budget)
    t0 = time.perf_counter()
    write_universal(safetensors_path, out_dir, tensors=[tensor],
                    chunk_bytes=chunk)
    write_s = time.perf_counter() - t0
    src = UniversalSource(out_dir)  # reopen: manifest is the contract
    core = MemoryCore(src, budget)
    t = src.tensors[tensor]; cols = t["cols"]
    vec = [((c * 7) % 13 - 6) / 16.0 for c in range(cols)]
    t0 = time.perf_counter()
    y = matvec_q8_stream(core, src, tensor, vec)
    q8_s = time.perf_counter() - t0
    ref_src = SafetensorsSource(safetensors_path, chunk_bytes=chunk)
    ref_core = MemoryCore(ref_src, budget)
    y_ref = matvec_fp16_stream(ref_core, ref_src, tensor, vec)
    err = max(abs(a - b) for a, b in zip(y, y_ref))
    denom = max((abs(b) for b in y_ref), default=0.0) or 1.0
    total_bytes = src.manifest()["payload_bytes"] + \
        src.manifest()["manifest_bytes"]
    return {**src.manifest(), "tensor": tensor, "shape": t["shape"],
            "budget_bytes": budget, "write_s": round(write_s, 6),
            "matvec_q8_s": round(q8_s, 6), "out0": y[0], "out_last": y[-1],
            "ref_out0": y_ref[0], "max_abs_err": err,
            "max_rel_err": err / denom,
            "source_bytes": t["source_bytes"], "total_bytes": total_bytes,
            "ratio_vs_source": t["source_bytes"] / total_bytes,
            "resident_bytes": core.resident_bytes,
            **core.telemetry.snapshot()}
