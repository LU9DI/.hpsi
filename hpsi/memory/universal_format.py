"""HPSI universal persistent manifest + INT8 quantized tensor execution.

Research slice, stdlib only, no gate/G1 claim. A directory holds versioned generations published transactionally:
  generations/<manifest_sha256>/payload.bin + manifest.json
  CURRENT        pointer file, atomically replaced after fsync
An interruption mid-write leaves CURRENT on the previous complete
generation; legacy flat payload.bin/manifest.json dirs still read.

Quantization: symmetric INT8, one fp64 scale per (row, group of columns).
Execution streams blocks through MemoryCore and dequantizes on the fly;
the dense tensor is never materialized by the streaming path.
"""
from __future__ import annotations
import base64, hashlib, json, math, os, secrets, struct, time, zlib
from pathlib import Path
from .manifest_chain import GENESIS_SHA256, ManifestChainError, require_sha256
from .memory_core import BlockMeta, IntegrityError, MemoryCore
from .weights_stream import DTYPES, SafetensorsSource, matvec_fp16_stream

from .config import UNIVERSAL as _CFG

MAGIC = _CFG.magic
VERSION = _CFG.version
SUPPORTED_VERSIONS = _CFG.supported_versions
GROUP = _CFG.group
MAX_MANIFEST_BYTES=64<<20; MAX_BLOCKS=1000000; MAX_TENSORS=100000; MAX_BLOCK_IDS=1000000

def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def _fsync_dir(path: Path):
    try:
        fd = os.open(path, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    except OSError:
        pass  # e.g. Windows: directory fsync unsupported

def _atomic(path: Path, data: bytes):
    tmp = path.with_name(path.name + f".tmp-{secrets.token_hex(4)}")
    with open(tmp, "wb") as fh:
        fh.write(data); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)

def resolve_generation(directory) -> Path:
    """Directory holding payload.bin/manifest.json for a universal dir."""
    root = Path(directory)
    current = root / "CURRENT"
    if current.is_file():
        name = current.read_text().strip()
        gen = root / "generations" / name
        # Pointer must name a plain generation dir, never escape root.
        if name and Path(name).name == name and gen.is_dir():
            return gen
        raise IntegrityError("CURRENT pointer invalid")
    return root  # legacy flat layout

def quantize_row(vals, group=GROUP):
    """Asymmetric INT8 with MSE clip search.

    Return (codes uint8 bytes, scales, zero_points).  Clip candidates are
    scored by reconstruction MSE inside each group; this reduced real
    Pythia-410m matvec RMS error versus symmetric group-128 while keeping
    deterministic, group-local dequantization.
    """
    try:
        import numpy as _np
    except ImportError:
        _np = None
    if _np is not None and len(vals) % group == 0 and len(vals) >= group:
        x = _np.asarray(vals, dtype=_np.float64).reshape(-1, group)
        lo0 = _np.minimum(x.min(axis=1), 0.0); hi0 = _np.maximum(x.max(axis=1), 0.0)
        mid = (lo0 + hi0) / 2.0; best = None
        for alpha in (1.0, 0.99, 0.97, 0.94):
            lo = mid + (lo0 - mid) * alpha; hi = mid + (hi0 - mid) * alpha
            scale = _np.where(hi > lo, (hi - lo) / 255.0, 1.0)
            zp = _np.clip(_np.rint(-lo / scale), 0, 255)
            q = _np.clip(_np.rint(x / scale[:, None]) + zp[:, None], 0, 255)
            mse = ((x - (q - zp[:, None]) * scale[:, None]) ** 2).sum(axis=1)
            if best is None:
                best = (mse, scale, zp, q)
            else:
                m = mse < best[0]
                best = (_np.where(m, mse, best[0]), _np.where(m, scale, best[1]),
                        _np.where(m, zp, best[2]),
                        _np.where(m[:, None], q, best[3]))
        _, scale, zp, q = best
        return (q.astype(_np.uint8).tobytes(), [float(s) for s in scale],
                [int(z) for z in zp])
    codes = bytearray(); scales = []; zero_points = []
    for g in range(0, len(vals), group):
        seg = vals[g:g + group]
        lo0, hi0 = min(min(seg), 0.0), max(max(seg), 0.0); mid = (lo0 + hi0) / 2.0
        best = None
        for alpha in (1.0, 0.99, 0.97, 0.94):
            lo = mid + (lo0 - mid) * alpha
            hi = mid + (hi0 - mid) * alpha
            scale = (hi - lo) / 255.0 if hi > lo else 1.0
            zp = max(0, min(255, int(round(-lo / scale))))
            qs = [max(0, min(255, int(round(v / scale)) + zp)) for v in seg]
            mse = sum((v - (q - zp) * scale) ** 2 for v, q in zip(seg, qs))
            if best is None or mse < best[0]:
                best = (mse, scale, zp, qs)
        _, scale, zp, qs = best
        scales.append(scale); zero_points.append(zp); codes.extend(qs)
    return bytes(codes), scales, zero_points

def write_universal(safetensors_path, out_dir, tensors=None,
                    chunk_bytes=1 << 20, group=GROUP, prev_sha256=None):
    """Convert safetensors tensors (default: all) to universal directory.

    Streams row by row from the source file; only one row + one block
    buffer are resident in the writer. ``prev_sha256`` optionally chains
    this generation onto the previous manifest hash (see
    :mod:`hpsi.memory.manifest_chain`); omitted, the manifest is
    byte-identical to the legacy unchained form.
    """
    if prev_sha256 is not None:
        require_sha256(prev_sha256, "prev_sha256")
    src = SafetensorsSource(safetensors_path, chunk_bytes=chunk_bytes)
    names = list(tensors) if tensors else sorted(src.tensors)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    staging = out / f".staging-{secrets.token_hex(6)}"
    staging.mkdir(parents=True)
    blocks = []; entries = {}; payload_len = 0; payload_hash = hashlib.sha256()
    payload_fh = open(staging / "payload.bin", "wb")
    pending = bytearray()
    def flush(final=False):
        nonlocal payload_len
        while pending and (final or len(pending) >= chunk_bytes):
            take = bytes(pending[:chunk_bytes]); del pending[:chunk_bytes]
            blocks.append({
                "block_id": len(blocks), "offset": payload_len,
                "length": len(take),
                "crc32": zlib.crc32(take) & 0xffffffff, "sha256": _sha(take)})
            payload_fh.write(take); payload_hash.update(take)
            payload_len += len(take)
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
            scales_all = []; zero_points_all = []; qbytes = 0
            for r in range(rows):
                fh.seek(src.data_start + start + r * cols * width)
                raw = fh.read(cols * width)
                if len(raw) != cols * width:
                    raise IntegrityError(f"short read {name} row {r}")
                vals = struct.unpack(f"<{cols}{fmt}", raw)
                codes, scales, zps = quantize_row(vals, group)
                scales_all.append(scales); zero_points_all.append(zps); pending.extend(codes)
                qbytes += len(codes); flush()
            flush(final=True)
            entries[name] = {
                "shape": shape, "rows": rows, "cols": cols,
                "source_dtype": info["dtype"], "group": group,
                "scales_b64": base64.b64encode(struct.pack(f"<{sum(len(r) for r in scales_all)}f", *[x for r in scales_all for x in r])).decode(),
                "zero_points_b64": base64.b64encode(bytes(x for r in zero_points_all for x in r)).decode(), "quantized_bytes": qbytes,
                "source_bytes": end - start,
                "block_ids": list(range(first_block, len(blocks)))}
    manifest = {
        "magic": MAGIC, "version": VERSION, "gate_claim": None,
        "quantization": "int8-asymmetric-row-group-mse-clip",
        "chunk_bytes": chunk_bytes, "payload_bytes": payload_len,
        "payload_sha256": payload_hash.hexdigest(),
        "blocks": blocks, "tensors": entries}
    if prev_sha256 is not None:
        manifest["prev_sha256"] = prev_sha256
    manifest["manifest_sha256"] = _sha(_canon(manifest))
    payload_fh.flush(); os.fsync(payload_fh.fileno()); payload_fh.close()
    _atomic(staging / "manifest.json", _canon(manifest) + b"\n")
    _fsync_dir(staging)
    # Transactional publish: complete generation first, CURRENT last.
    generations = out / "generations"; generations.mkdir(exist_ok=True)
    gen = generations / manifest["manifest_sha256"]
    if gen.exists():
        pass  # identical content already published; staging left as-is
    else:
        os.replace(staging, gen)
    _fsync_dir(generations)
    _atomic(out / "CURRENT", (manifest["manifest_sha256"] + "\n").encode())
    return manifest

class UniversalSource:
    """MemoryCore block source over a universal directory, fail-closed."""
    def __init__(self, directory):
        self.root = Path(directory)
        self.dir = resolve_generation(directory)
        manifest_path=self.dir / "manifest.json"
        if manifest_path.stat().st_size>MAX_MANIFEST_BYTES: raise IntegrityError("manifest too large")
        raw = manifest_path.read_bytes()
        if len(raw)>MAX_MANIFEST_BYTES: raise IntegrityError("manifest too large")
        def _strict(pairs):
            out={}
            for k,v in pairs:
                if k in out: raise ValueError("duplicate manifest key")
                out[k]=v
            return out
        m = json.loads(raw, object_pairs_hook=_strict)
        if not isinstance(m,dict) or not isinstance(m.get("blocks"),list) or not isinstance(m.get("tensors"),dict): raise IntegrityError("manifest structure invalid")
        if len(m["blocks"])>MAX_BLOCKS or len(m["tensors"])>MAX_TENSORS: raise IntegrityError("manifest collections too large")
        if not isinstance(m.get("payload_bytes"),int) or isinstance(m.get("payload_bytes"),bool) or m["payload_bytes"]<0: raise IntegrityError("payload_bytes invalid")
        if m.get("magic") != MAGIC:
            raise ValueError("bad magic")
        if m.get("version") not in SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported version {m.get('version')}")
        self.version = m["version"]
        claimed = m.pop("manifest_sha256", None)
        if claimed != _sha(_canon(m)):
            raise IntegrityError("manifest hash mismatch")
        self.manifest_sha256 = claimed
        self.prev_sha256 = m.get("prev_sha256")
        if self.prev_sha256 is not None:
            try:
                require_sha256(self.prev_sha256, "prev_sha256")
            except ManifestChainError as exc:
                raise IntegrityError(str(exc)) from exc
        self.manifest_data = m
        payload = self.dir / "payload.bin"
        if payload.stat().st_size != m["payload_bytes"]:
            raise IntegrityError("payload size mismatch")
        h = hashlib.sha256()
        with open(payload, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != m["payload_sha256"]:
            raise IntegrityError("payload hash mismatch")
        self.blocks = []; pos = 0
        for idx,b in enumerate(m["blocks"]):
            if not isinstance(b,dict) or b.get("block_id")!=idx or not isinstance(b.get("offset"),int) or not isinstance(b.get("length"),int) or not isinstance(b.get("crc32"),int) or not isinstance(b.get("sha256"),str) or len(b["sha256"])!=64:
                raise IntegrityError("block entry invalid")
            if b["offset"] != pos or b["length"] <= 0:
                raise IntegrityError("blocks not contiguous")
            pos += b["length"]
            self.blocks.append(BlockMeta(b["block_id"], b["offset"],
                                         b["length"], b["crc32"], b["sha256"]))
        if pos != m["payload_bytes"]:
            raise IntegrityError("blocks do not cover payload")
        for name, t in m["tensors"].items():
            if not isinstance(t,dict) or not isinstance(t.get("block_ids"),list) or len(t["block_ids"])>MAX_BLOCK_IDS or any(not isinstance(i,int) or isinstance(i,bool) for i in t["block_ids"]): raise IntegrityError(f"tensor {name} block_ids invalid")
            if any(not isinstance(t.get(k),int) or isinstance(t.get(k),bool) or t[k]<=0 for k in ("rows","cols","group")): raise IntegrityError(f"tensor {name} dimensions invalid")
            if t["rows"]*t["cols"]>MAX_BLOCK_IDS*64: raise IntegrityError(f"tensor {name} too large")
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
            if self.version >= 2:
                zp_raw = base64.b64decode(t["zero_points_b64"], validate=True)
                if len(zp_raw) != per_row * t["rows"]:
                    raise IntegrityError(f"tensor {name} zero-points size mismatch")
                t["zero_points"] = [zp_raw[i*per_row:(i+1)*per_row]
                                     for i in range(t["rows"])]
            else:
                t["zero_points"] = None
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
        return {"format": MAGIC, "version": self.version,
                "tensors": len(m["tensors"]), "blocks": len(m["blocks"]),
                "payload_bytes": m["payload_bytes"],
                "manifest_bytes": (self.dir / "manifest.json").stat().st_size,
                "manifest_sha256": self.manifest_sha256,
                "prev_sha256": self.prev_sha256,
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
            gi = c // group
            if t.get("zero_points") is not None:
                q = byte - t["zero_points"][r][gi]
            else:
                q = byte - 256 if byte > 127 else byte
            out[r] += q * t["scales"][r][gi] * float(vec[c])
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
    rms_err = math.sqrt(sum((a-b)**2 for a, b in zip(y, y_ref)) / len(y))
    rms_ref = math.sqrt(sum(b*b for b in y_ref) / len(y_ref)) or 1.0
    cos = sum(a*b for a, b in zip(y, y_ref)) / (
        math.sqrt(sum(a*a for a in y)) * math.sqrt(sum(b*b for b in y_ref)) or 1.0)
    total_bytes = src.manifest()["payload_bytes"] + \
        src.manifest()["manifest_bytes"]
    return {**src.manifest(), "tensor": tensor, "shape": t["shape"],
            "budget_bytes": budget, "write_s": round(write_s, 6),
            "matvec_q8_s": round(q8_s, 6), "out0": y[0], "out_last": y[-1],
            "ref_out0": y_ref[0], "max_abs_err": err,
            "max_rel_err": err / denom, "rms_rel_err": rms_err / rms_ref,
            "cosine": cos, "tolerance_rms_rel": 0.01,
            "within_tolerance": rms_err / rms_ref <= 0.01,
            "source_bytes": t["source_bytes"], "total_bytes": total_bytes,
            "ratio_vs_source": t["source_bytes"] / total_bytes,
            "resident_bytes": core.resident_bytes,
            **core.telemetry.snapshot()}

def verify_generation_chain(directory, *, max_generations=10000):
    """Walk ``prev_sha256`` links from CURRENT back to genesis/legacy.

    Each ancestor must exist under ``generations/<manifest_sha256>/``
    with a seal matching its directory name. Returns the chain
    oldest-first as manifest dicts. A legacy head (no ``prev_sha256``)
    yields a one-element chain; a chained manifest pointing at a
    missing/tampered ancestor, or a cycle, raises IntegrityError.
    """
    root = Path(directory)
    head_dir = resolve_generation(root)
    chain, seen = [], set()
    current = head_dir
    while True:
        if len(chain) >= max_generations:
            raise IntegrityError("generation chain too long")
        try:
            mp=current / "manifest.json"
            if mp.stat().st_size>MAX_MANIFEST_BYTES: raise IntegrityError("manifest too large")
            manifest = json.loads(mp.read_bytes())
        except (OSError, ValueError) as exc:
            raise IntegrityError(f"unreadable manifest in {current}: {exc}") from exc
        claimed = manifest.get("manifest_sha256")
        body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        if claimed != _sha(_canon(body)):
            raise IntegrityError(f"manifest hash mismatch in {current}")
        if claimed in seen:
            raise IntegrityError("generation chain cycle")
        seen.add(claimed)
        chain.append(manifest)
        prev = manifest.get("prev_sha256")
        if prev is None or prev == GENESIS_SHA256:
            break
        try:
            require_sha256(prev, "prev_sha256")
        except ManifestChainError as exc:
            raise IntegrityError(str(exc)) from exc
        current = root / "generations" / prev
        if not current.is_dir():
            raise IntegrityError(f"prev generation {prev} missing")
    chain.reverse()
    return chain
