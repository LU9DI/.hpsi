"""Complete GPT-NeoX layer streaming: quantized universal vs FP16 reference.

Stdlib only, research slice, no gate/G1 claim. Weights are never loaded
whole: every matvec/vector streams blocks through MemoryCore under a byte
budget; only activations for a tiny deterministic sequence are resident.
Parallel residual (Pythia config), causal attention, rotary on the first
rotary_dim dims, exact GELU. Predefined PASS criterion for the real layer:
output RMS relative error <= 1% vs FP16, peak resident <= budget.
"""
from __future__ import annotations
import math, struct, time
from .memory_core import MemoryCore
from .universal_format import (UniversalSource, resolve_generation,
                              write_universal)
from .weights_stream import DTYPES, SafetensorsSource

from .config import LAYER as _CFG

TOLERANCE_RMS_REL = _CFG.tolerance_rms_rel

def _vec_fp16(core, src, name):
    info = src.tensors[name]; fmt, width = DTYPES[info["dtype"]]
    out = []
    for bid in src.tensor_blocks(name):
        data = core.get(bid)
        out.extend(struct.unpack(f"<{len(data)//width}{fmt}", data))
    n = 1
    for d in info["shape"]: n *= d
    if len(out) != n: raise ValueError(f"{name} vector {len(out)}!={n}")
    return out

def _matvec_fp16(core, src, name, vec):
    info = src.tensors[name]; fmt, width = DTYPES[info["dtype"]]
    rows, cols = info["shape"][-2], info["shape"][-1]
    if len(vec) != cols: raise ValueError("vector shape mismatch")
    try:
        import numpy as np
    except ImportError:
        np = None
    row_bytes = cols * width; out = [0.0] * rows; buf = b""; row = 0
    v = np.asarray(vec, dtype=np.float64) if np is not None else None
    for bid in src.tensor_blocks(name):
        buf += core.get(bid)
        while len(buf) >= row_bytes and row < rows:
            raw, buf = buf[:row_bytes], buf[row_bytes:]
            if np is not None and fmt == "e":
                out[row] = float(np.frombuffer(raw, dtype="<f2").astype(np.float64) @ v)
            else:
                vals = struct.unpack(f"<{cols}{fmt}", raw)
                out[row] = sum(a * x for a, x in zip(vals, vec))
            row += 1
    if row != rows: raise ValueError(f"{name} rows {row}!={rows}")
    return out

def _codes_q8(core, src, name):
    """Yield dequantized rows (lists) streaming block by block."""
    t = src.tensors[name]; rows, cols, group = t["rows"], t["cols"], t["group"]
    buf = b""; row = 0
    for bid in t["block_ids"]:
        buf += core.get(bid)
        while len(buf) >= cols and row < rows:
            codes, buf = buf[:cols], buf[cols:]
            scales = t["scales"][row]
            zps = t["zero_points"][row] if t.get("zero_points") is not None else None
            vals = [0.0] * cols
            for gi in range(len(scales)):
                a, b = gi * group, min(cols, (gi + 1) * group)
                s = scales[gi]; zp = zps[gi] if zps is not None else 0
                if zps is not None:
                    for c in range(a, b): vals[c] = (codes[c] - zp) * s
                else:
                    for c in range(a, b):
                        q = codes[c] - 256 if codes[c] > 127 else codes[c]
                        vals[c] = q * s
            yield vals; row += 1
    if row != rows: raise ValueError(f"{name} rows {row}!={rows}")

class FP16Backend:
    def __init__(self, path, budget):
        self.src = SafetensorsSource(path, chunk_bytes=min(1 << 20, budget))
        self.core = MemoryCore(self.src, budget)
    def matvec(self, name, vec): return _matvec_fp16(self.core, self.src, name, vec)
    def vector(self, name): return _vec_fp16(self.core, self.src, name)

class Q8Backend:
    def __init__(self, directory, budget):
        self.src = UniversalSource(directory)  # manifest+payload hashes verified
        self.core = MemoryCore(self.src, budget)
    def matvec(self, name, vec):
        t = self.src.tensors[name]
        if len(vec) != t["cols"]:
            raise ValueError("vector shape mismatch")
        try:
            import numpy as np
        except ImportError:
            return [sum(v * x for v, x in zip(row, vec))
                    for row in _codes_q8(self.core, self.src, name)]
        cols, group = t["cols"], t["group"]
        v = np.asarray(vec, dtype=np.float64)
        out = [0.0] * t["rows"]; buf = b""; row = 0
        for bid in t["block_ids"]:
            buf += self.core.get(bid)
            while len(buf) >= cols and row < t["rows"]:
                codes = np.frombuffer(buf[:cols], dtype=np.uint8).astype(np.float64)
                buf = buf[cols:]
                scales = np.repeat(np.asarray(t["scales"][row]), group)[:cols]
                if t.get("zero_points") is not None:
                    zps = np.repeat(np.frombuffer(bytes(t["zero_points"][row]), dtype=np.uint8).astype(np.float64), group)[:cols]
                    vals = (codes - zps) * scales
                else:
                    vals = np.where(codes > 127, codes - 256, codes) * scales
                out[row] = float(vals @ v); row += 1
        if row != t["rows"]: raise ValueError(f"{name} rows {row}!={t['rows']}")
        return out
    def vector(self, name):
        rows = list(_codes_q8(self.core, self.src, name))
        return [v for r in rows for v in r]

def _ln(x, w, b, eps=1e-5):
    mu = sum(x) / len(x)
    var = sum((v - mu) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [(v - mu) * inv * wi + bi for v, wi, bi in zip(x, w, b)]

def _gelu(x): return 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0)))

def _rotary(vec, pos, inv_freq):
    out = list(vec); rd = 2 * len(inv_freq)
    for i, f in enumerate(inv_freq):
        ang = pos * f; cos, sin = math.cos(ang), math.sin(ang)
        a, b = vec[i], vec[i + len(inv_freq)]
        # rotate_half convention: pairs (i, i+rd/2)
        out[i] = a * cos - b * sin
        out[i + len(inv_freq)] = b * cos + a * sin
    return out

def layer_forward(backend, prefix, xs, *, heads=16, rotary_dim=16):
    """One complete GPT-NeoX layer, parallel residual. xs: list of vectors."""
    hidden = len(xs[0]); hd = hidden // heads
    p = prefix
    ln1_w = backend.vector(f"{p}.input_layernorm.weight")
    ln1_b = backend.vector(f"{p}.input_layernorm.bias")
    ln2_w = backend.vector(f"{p}.post_attention_layernorm.weight")
    ln2_b = backend.vector(f"{p}.post_attention_layernorm.bias")
    inv_freq = backend.vector(f"{p}.attention.rotary_emb.inv_freq")
    if len(inv_freq) * 2 != rotary_dim:
        raise ValueError("rotary_dim/inv_freq mismatch")
    qkv_b = backend.vector(f"{p}.attention.query_key_value.bias")
    dense_b = backend.vector(f"{p}.attention.dense.bias")
    h4_b = backend.vector(f"{p}.mlp.dense_h_to_4h.bias")
    h_b = backend.vector(f"{p}.mlp.dense_4h_to_h.bias")
    seq = len(xs); qs, ks, vs = [], [], []
    for t, x in enumerate(xs):
        qkv = backend.matvec(f"{p}.attention.query_key_value.weight",
                             _ln(x, ln1_w, ln1_b))
        qkv = [v + b for v, b in zip(qkv, qkv_b)]
        qh, kh, vh = [], [], []
        for h in range(heads):
            base = h * 3 * hd
            qh.append(_rotary(qkv[base:base + hd], t, inv_freq))
            kh.append(_rotary(qkv[base + hd:base + 2 * hd], t, inv_freq))
            vh.append(qkv[base + 2 * hd:base + 3 * hd])
        qs.append(qh); ks.append(kh); vs.append(vh)
    outs = []
    for t, x in enumerate(xs):
        attn = [0.0] * hidden
        for h in range(heads):
            scores = [sum(a * b for a, b in zip(qs[t][h], ks[s][h])) / math.sqrt(hd)
                      for s in range(t + 1)]
            mx = max(scores); exps = [math.exp(s - mx) for s in scores]
            denom = sum(exps)
            for s in range(t + 1):
                w = exps[s] / denom
                for d in range(hd): attn[h * hd + d] += w * vs[s][h][d]
        attn_out = backend.matvec(f"{p}.attention.dense.weight", attn)
        attn_out = [v + b for v, b in zip(attn_out, dense_b)]
        mlp_h = backend.matvec(f"{p}.mlp.dense_h_to_4h.weight",
                               _ln(x, ln2_w, ln2_b))
        mlp_h = [_gelu(v + b) for v, b in zip(mlp_h, h4_b)]
        mlp_out = backend.matvec(f"{p}.mlp.dense_4h_to_h.weight", mlp_h)
        mlp_out = [v + b for v, b in zip(mlp_out, h_b)]
        outs.append([x[i] + attn_out[i] + mlp_out[i] for i in range(hidden)])
    return outs

def deterministic_input(seq=4, hidden=1024):
    return [[(((t * 131 + c * 17) % 97) - 48) / 64.0 for c in range(hidden)]
            for t in range(seq)]

def run_layer(safetensors_path, out_dir, *, layer=0, budget=256 << 10,
              seq=4, heads=16, rotary_dim=16):
    prefix = f"gpt_neox.layers.{layer}"
    src = SafetensorsSource(safetensors_path, chunk_bytes=budget)
    names = sorted(n for n in src.tensors if n.startswith(prefix + ".")
                   and not n.endswith(("attention.bias", "masked_bias")))
    if len(names) != 13:
        raise ValueError(f"layer tensors {len(names)} != 13: {names}")
    t0 = time.perf_counter()
    manifest = write_universal(safetensors_path, out_dir, tensors=names,
                               chunk_bytes=budget)
    write_s = time.perf_counter() - t0
    xs = deterministic_input(seq, 1024)
    ref = FP16Backend(safetensors_path, budget)
    t0 = time.perf_counter()
    y_ref = layer_forward(ref, prefix, xs, heads=heads, rotary_dim=rotary_dim)
    fp16_s = time.perf_counter() - t0
    q8 = Q8Backend(out_dir, budget)  # hashes verified on reopen
    t0 = time.perf_counter()
    y = layer_forward(q8, prefix, xs, heads=heads, rotary_dim=rotary_dim)
    q8_s = time.perf_counter() - t0
    flat = [v for r in y for v in r]; flat_ref = [v for r in y_ref for v in r]
    rms_err = math.sqrt(sum((a - b) ** 2 for a, b in zip(flat, flat_ref)) / len(flat))
    rms_ref = math.sqrt(sum(b * b for b in flat_ref) / len(flat_ref)) or 1.0
    cos = sum(a * b for a, b in zip(flat, flat_ref)) / (
        math.sqrt(sum(a * a for a in flat)) *
        math.sqrt(sum(b * b for b in flat_ref)) or 1.0)
    source_bytes = sum(src.tensors[n]["data_offsets"][1] -
                       src.tensors[n]["data_offsets"][0] for n in names)
    total = manifest["payload_bytes"] + len(open(
        resolve_generation(out_dir) / "manifest.json", "rb").read())
    q8.core.record_tokens(seq)
    tel = q8.core.telemetry.snapshot()
    return {"layer": layer, "tensors": names, "seq": seq, "hidden": 1024,
            "heads": heads, "rotary_dim": rotary_dim,
            "budget_bytes": budget, "write_s": round(write_s, 6),
            "fp16_layer_s": round(fp16_s, 6), "q8_layer_s": round(q8_s, 6),
            "rms_rel_err": rms_err / rms_ref,
            "max_abs_err": max(abs(a - b) for a, b in zip(flat, flat_ref)),
            "cosine": cos, "tolerance_rms_rel": TOLERANCE_RMS_REL,
            "within_tolerance": rms_err / rms_ref <= TOLERANCE_RMS_REL,
            "source_bytes": source_bytes, "total_bytes": total,
            "ratio_vs_source": source_bytes / total,
            "payload_sha256": manifest["payload_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "gate_claim": None, **tel,
            "fp16_peak_resident_bytes":
                ref.core.telemetry.snapshot()["peak_resident_bytes"]}

def _rms_rel(y, y_ref):
    flat=[v for r in y for v in r]; ref=[v for r in y_ref for v in r]
    rms=math.sqrt(sum((a-b)**2 for a,b in zip(flat,ref))/len(flat))
    rr=math.sqrt(sum(b*b for b in ref)/len(ref)) or 1.0
    cos=sum(a*b for a,b in zip(flat,ref))/((math.sqrt(sum(a*a for a in flat))*math.sqrt(sum(b*b for b in ref))) or 1.0)
    return rms/rr, max(abs(a-b) for a,b in zip(flat,ref)), cos

def run_layers(items, *, budget=256<<10, seq=4, heads=16, rotary_dim=16, hidden=1024):
    """Chain multiple complete layers. items: [(safetensors_path, out_dir, layer)].
    Each backend feeds its own output to next layer (error accumulation measured).
    PASS predefined: final RMS rel <=1% and peak resident <=budget both backends."""
    xs_ref=deterministic_input(seq,hidden); xs_q=deterministic_input(seq,hidden)
    per=[]; tel_q=None; tel_ref=None; hashes=[]
    for path,out_dir,layer in items:
        prefix=f"gpt_neox.layers.{layer}"
        src=SafetensorsSource(path,chunk_bytes=budget)
        names=sorted(n for n in src.tensors if n.startswith(prefix+".") and not n.endswith(("attention.bias","masked_bias")))
        if len(names)!=13: raise ValueError(f"layer {layer} tensors {len(names)}!=13")
        t0=time.perf_counter(); manifest=write_universal(path,out_dir,tensors=names,chunk_bytes=budget); write_s=time.perf_counter()-t0
        ref=FP16Backend(path,budget); t0=time.perf_counter()
        xs_ref=layer_forward(ref,prefix,xs_ref,heads=heads,rotary_dim=rotary_dim); fp_s=time.perf_counter()-t0
        q8=Q8Backend(out_dir,budget); t0=time.perf_counter()
        xs_q=layer_forward(q8,prefix,xs_q,heads=heads,rotary_dim=rotary_dim); q_s=time.perf_counter()-t0
        rms,mx,cos=_rms_rel(xs_q,xs_ref)
        tel_q=q8.core.telemetry.snapshot(); tel_ref=ref.core.telemetry.snapshot()
        hashes.append({"layer":layer,"payload_sha256":manifest["payload_sha256"],"manifest_sha256":manifest["manifest_sha256"]})
        per.append({"layer":layer,"rms_rel_err":rms,"max_abs_err":mx,"cosine":cos,
                    "write_s":round(write_s,6),"fp16_s":round(fp_s,6),"q8_s":round(q_s,6),
                    "peak_resident_bytes":tel_q["peak_resident_bytes"],
                    "fp16_peak_resident_bytes":tel_ref["peak_resident_bytes"],
                    "evictions":tel_q["evictions"],"bytes_read":tel_q["bytes_read"],
                    "latency_p50_s":tel_q["latency_p50_s"],
                    "latency_p95_s":tel_q["latency_p95_s"],
                    "latency_p99_s":tel_q["latency_p99_s"],
                    "bytes_per_token":round(tel_q["bytes_read"]/seq,3) if seq else None})
    rms,mx,cos=_rms_rel(xs_q,xs_ref)
    return {"layers":[i[2] for i in items],"seq":seq,"hidden":hidden,"budget_bytes":budget,
            "per_layer":per,"final_rms_rel_err":rms,"final_max_abs_err":mx,"final_cosine":cos,
            "tolerance_rms_rel":TOLERANCE_RMS_REL,
            "within_tolerance":rms<=TOLERANCE_RMS_REL and all(p["peak_resident_bytes"]<=budget and p["fp16_peak_resident_bytes"]<=budget for p in per),
            "hashes":hashes,"gate_claim":None,
            "rss_max_bytes":tel_q["rss_max_bytes"],"page_faults_minor":tel_q["page_faults_minor"],
            "page_faults_major":tel_q["page_faults_major"],"io_blocked_s":tel_q["io_blocked_s"],
            "latency_p50_s":tel_q["latency_p50_s"],"latency_p95_s":tel_q["latency_p95_s"],
            "latency_p99_s":tel_q["latency_p99_s"],
            "latency_p99_s_max_layer":max((p["latency_p99_s"] for p in per),default=0.0),
            "bytes_read_total":sum(p["bytes_read"] for p in per),
            "tokens_processed":seq,
            "bytes_per_token":round(sum(p["bytes_read"] for p in per)/seq,3) if seq else None,
            "note":"chained complete Pythia layers, each backend feeds own output; predefined final RMS<=1%"}
