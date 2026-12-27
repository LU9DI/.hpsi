"""Execution Core multicamada sintetico quantizado com streaming.

Stdlib+numpy, local/sintetico, sem claim de gate. 12 camadas MLP residuais
(LN -> W1 -> GELU -> W2 -> residual), pesos INT8 simetricos por linha/grupo
em arquivo local; streaming com double buffering: produtor carrega bloco
(preadv), verifica SHA256 (fail-closed) e dequantiza enquanto o consumidor
executa o bloco anterior. Baseline sem streaming: pesos quantizados
residentes, dequantizacao+compute seriais no mesmo processo/thread.
Referencia FP: pesos FP32 integrais em memoria, mesma matematica.
Ordem de blocos validada (sem perda/duplicacao/reordenacao): indice
sequencial esperado, offsets contiguos, tamanho exato do payload.
"""
from __future__ import annotations
import argparse, hashlib, json, os, queue, resource, threading, time
import numpy as np
from .pressure_stream import RssSampler, malloc_trim, rss_bytes

from .config import EXECUTION as _CFG

LAYERS, HIDDEN, SEQ = _CFG.layers, _CFG.hidden, _CFG.seq
BLOCK_ROWS, GROUP, SEED = _CFG.block_rows, _CFG.group, _CFG.seed
RSS_BUDGET = _CFG.rss_budget
# 2 slots x (raw int8+scales + float32 dequantizado)
BLOCK_RAW = BLOCK_ROWS * HIDDEN + BLOCK_ROWS * (HIDDEN // GROUP) * 4
RESIDENT_BUDGET = 2 * (BLOCK_RAW + BLOCK_ROWS * HIDDEN * 4)

def gen_fp(layers=LAYERS, hidden=HIDDEN, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(layers):
        out.append({
            "ln_w": (1 + 0.05 * rng.standard_normal(hidden)).astype(np.float32),
            "ln_b": (0.02 * rng.standard_normal(hidden)).astype(np.float32),
            "w1": (0.7 / np.sqrt(hidden) * rng.standard_normal((hidden, hidden))).astype(np.float32),
            "b1": (0.01 * rng.standard_normal(hidden)).astype(np.float32),
            "w2": (0.7 / np.sqrt(hidden) * rng.standard_normal((hidden, hidden))).astype(np.float32),
            "b2": (0.01 * rng.standard_normal(hidden)).astype(np.float32)})
    return out

def gen_input(seq=SEQ, hidden=HIDDEN, seed=SEED):
    rng = np.random.default_rng(seed + 999)
    return (0.5 * rng.standard_normal((seq, hidden))).astype(np.float32)

def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))

def _ln(x, w, b, eps=1e-5):
    mu = x.mean(axis=1, keepdims=True)
    var = x.var(axis=1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b

def fp_reference(layers_w, x0):
    x = x0.copy()
    for L in layers_w:
        h = _gelu(_ln(x, L["ln_w"], L["ln_b"]) @ L["w1"].T + L["b1"])
        x = x + h @ L["w2"].T + L["b2"]
    return x

def write_dataset(directory, layers=LAYERS, hidden=HIDDEN, block_rows=BLOCK_ROWS,
                  group=GROUP, seed=SEED):
    os.makedirs(directory, exist_ok=True)
    fp = gen_fp(layers, hidden, seed)
    blocks, payload, small = [], bytearray(), []
    for li, L in enumerate(fp):
        small.append({k: L[k].tolist() for k in ("ln_w", "ln_b", "b1", "b2")})
        for tensor in ("w1", "w2"):
            W = L[tensor]
            for row0 in range(0, hidden, block_rows):
                rows = min(block_rows, hidden - row0)
                g = W[row0:row0 + rows].reshape(rows, hidden // group, group)
                scales = (np.abs(g).max(axis=2) / 127.0).astype(np.float32)
                scales[scales == 0] = 1.0
                codes = np.clip(np.rint(g / scales[:, :, None]), -127, 127).astype(np.int8)
                raw = codes.tobytes() + scales.tobytes()
                blocks.append({"idx": len(blocks), "layer": li, "tensor": tensor,
                               "row0": row0, "rows": rows, "cols": hidden,
                               "offset": len(payload), "bytes": len(raw),
                               "sha256": hashlib.sha256(raw).hexdigest()})
                payload += raw
    manifest = {"config": {"layers": layers, "hidden": hidden, "block_rows": block_rows,
                           "group": group, "seed": seed},
                "payload_bytes": len(payload), "blocks": blocks, "small": small}
    with open(os.path.join(directory, "payload.bin"), "wb") as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    with open(os.path.join(directory, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    return manifest

def load_manifest(directory):
    m = json.load(open(os.path.join(directory, "manifest.json")))
    c = m["config"]; hidden, br = c["hidden"], c["block_rows"]
    expect, offset = [], 0
    for li in range(c["layers"]):
        for tensor in ("w1", "w2"):
            for row0 in range(0, hidden, br):
                expect.append((li, tensor, row0, min(br, hidden - row0)))
    if len(m["blocks"]) != len(expect):
        raise ValueError(f"block count {len(m['blocks'])} != {len(expect)}")
    for i, (b, (li, tensor, row0, rows)) in enumerate(zip(m["blocks"], expect)):
        nbytes = rows * hidden + rows * (hidden // c["group"]) * 4
        if (b["idx"], b["layer"], b["tensor"], b["row0"], b["rows"], b["cols"]) != \
           (i, li, tensor, row0, rows, hidden):
            raise ValueError(f"block order/shape mismatch at {i}")
        if b["offset"] != offset or b["bytes"] != nbytes:
            raise ValueError(f"block offset/size mismatch at {i}")
        offset += nbytes
    if offset != m["payload_bytes"]:
        raise ValueError("payload_bytes mismatch")
    size = os.path.getsize(os.path.join(directory, "payload.bin"))
    if size != m["payload_bytes"]:
        raise ValueError(f"payload size {size} != {m['payload_bytes']}")
    if len(m["small"]) != c["layers"]:
        raise ValueError("small vectors count mismatch")
    m["small"] = [{k: np.asarray(v, dtype=np.float32) for k, v in s.items()}
                  for s in m["small"]]
    return m

def _dequant(raw_view, rows, cols, group, out):
    codes = np.frombuffer(raw_view, dtype=np.int8, count=rows * cols).reshape(rows, cols)
    scales = np.frombuffer(raw_view, dtype=np.float32, count=rows * (cols // group),
                           offset=rows * cols)
    w = out[:rows, :cols]
    np.copyto(w, codes)
    w.reshape(rows, cols // group, group).__imul__(scales.reshape(rows, cols // group, 1))
    return w

class _State:
    """Maquina de estados por camada, compartilhada stream/baseline."""
    def __init__(self, manifest, x0, layer_ids):
        self.m, self.x, self.layer_ids = manifest, x0.copy(), list(layer_ids)
        self.pos = 0; self.h = None; self.y = None; self.ln_x = None
        self.consumed = 0
    def consume(self, block, W):
        li = self.layer_ids[self.pos]
        if block["layer"] != li:
            raise ValueError(f"layer order: got {block['layer']} want {li}")
        s = self.m["small"][li]; r0, r1 = block["row0"], block["row0"] + block["rows"]
        if block["tensor"] == "w1":
            if r0 == 0:
                self.ln_x = _ln(self.x, s["ln_w"], s["ln_b"])
                self.h = np.empty_like(self.x)
            self.h[:, r0:r1] = _gelu(self.ln_x @ W.T + s["b1"][r0:r1])
        else:
            if r0 == 0:
                self.y = self.x + s["b2"]
            self.y[:, r0:r1] += self.h @ W.T
            if r1 == self.m["config"]["hidden"]:
                self.x, self.h, self.y, self.ln_x = self.y, None, None, None
                self.pos += 1
        self.consumed += 1
    def finish(self, expected_blocks):
        if self.pos != len(self.layer_ids) or self.consumed != expected_blocks:
            raise ValueError(f"incomplete: layers {self.pos}/{len(self.layer_ids)} "
                             f"blocks {self.consumed}/{expected_blocks}")
        return self.x

class StreamingExecutor:
    def __init__(self, directory):
        self.dir = directory; self.m = load_manifest(directory)
        self.fd = os.open(os.path.join(directory, "payload.bin"), os.O_RDONLY)
        c = self.m["config"]
        self.raw_bytes = c["block_rows"] * c["hidden"] + \
            c["block_rows"] * (c["hidden"] // c["group"]) * 4
        self.wait_s = self.compute_s = self.load_s = 0.0
        self.peak_slots = 0
    def close(self): os.close(self.fd)
    def run(self, x0, layer_ids=None):
        c = self.m["config"]
        layer_ids = list(range(c["layers"])) if layer_ids is None else list(layer_ids)
        blocks = [b for b in self.m["blocks"] if b["layer"] in set(layer_ids)]
        blocks.sort(key=lambda b: (layer_ids.index(b["layer"]), b["idx"]))
        free, ready, stop = queue.Queue(), queue.Queue(maxsize=1), threading.Event()
        for _ in range(2):
            free.put({"raw": bytearray(self.raw_bytes),
                      "w": np.empty((c["block_rows"], c["hidden"]), dtype=np.float32)})
            self.peak_slots = max(self.peak_slots, 2)
        def producer():
            try:
                for seq_i, b in enumerate(blocks):
                    slot = None
                    while slot is None and not stop.is_set():
                        try: slot = free.get(timeout=0.05)
                        except queue.Empty: pass
                    if slot is None: return
                    t0 = time.perf_counter()
                    view = memoryview(slot["raw"])[:b["bytes"]]
                    n = os.preadv(self.fd, [view], b["offset"])
                    if n != b["bytes"]:
                        raise IOError(f"short read block {b['idx']}: {n}")
                    if hashlib.sha256(view).hexdigest() != b["sha256"]:
                        raise ValueError(f"integrity mismatch block {b['idx']}")
                    W = _dequant(view, b["rows"], b["cols"], c["group"], slot["w"])
                    self.load_s += time.perf_counter() - t0
                    ready.put((seq_i, b, slot, W))
                ready.put((len(blocks), None, None, None))
            except BaseException as e:
                ready.put((-1, e, None, None))
        th = threading.Thread(target=producer, daemon=True); th.start()
        st = _State(self.m, x0, layer_ids)
        try:
            for expect in range(len(blocks) + 1):
                t0 = time.perf_counter(); seq_i, b, slot, W = ready.get()
                self.wait_s += time.perf_counter() - t0
                if seq_i == -1: raise b
                if seq_i != expect:
                    raise ValueError(f"block sequence {seq_i} != expected {expect}")
                if b is None:
                    if expect != len(blocks): raise IOError("stream ended early")
                    break
                t0 = time.perf_counter(); st.consume(b, W)
                self.compute_s += time.perf_counter() - t0
                free.put(slot)
            return st.finish(len(blocks))
        finally:
            stop.set(); th.join(timeout=5)

class ResidentExecutor:
    """Baseline sem streaming: payload quantizado integral residente."""
    def __init__(self, directory):
        self.m = load_manifest(directory)
        self.payload = open(os.path.join(directory, "payload.bin"), "rb").read()
        for b in self.m["blocks"]:
            raw = self.payload[b["offset"]:b["offset"] + b["bytes"]]
            if hashlib.sha256(raw).hexdigest() != b["sha256"]:
                raise ValueError(f"integrity mismatch block {b['idx']}")
        c = self.m["config"]
        self.w = np.empty((c["block_rows"], c["hidden"]), dtype=np.float32)
        self.compute_s = 0.0
    def run(self, x0, layer_ids=None):
        c = self.m["config"]
        layer_ids = list(range(c["layers"])) if layer_ids is None else list(layer_ids)
        blocks = [b for b in self.m["blocks"] if b["layer"] in set(layer_ids)]
        blocks.sort(key=lambda b: (layer_ids.index(b["layer"]), b["idx"]))
        st = _State(self.m, x0, layer_ids)
        for b in blocks:
            t0 = time.perf_counter()
            raw = memoryview(self.payload)[b["offset"]:b["offset"] + b["bytes"]]
            W = _dequant(raw, b["rows"], b["cols"], c["group"], self.w)
            st.consume(b, W)
            self.compute_s += time.perf_counter() - t0
        return st.finish(len(blocks))

def _child(mode, directory, out_path, passes):
    c = load_manifest(directory)["config"]
    x0 = gen_input(SEQ, c["hidden"], c["seed"])
    if mode == "leak":
        ex = StreamingExecutor(directory); ex.run(x0, [0]); ex.close(); malloc_trim()
        rss, hashes = [], []
        for i in range(100):
            ex = StreamingExecutor(directory)
            y = ex.run(x0, [i % c["layers"]]); ex.close()
            hashes.append(hashlib.sha256(y.tobytes()).hexdigest())
            del y; malloc_trim(); rss.append(rss_bytes())
        med = lambda xs: sorted(xs)[len(xs) // 2]
        early, late = med(rss[10:20]), med(rss[-10:])
        n = len(rss); mx = (n - 1) / 2; my = sum(rss) / n
        slope = sum((i - mx) * (r - my) for i, r in enumerate(rss)) / \
            sum((i - mx) ** 2 for i in range(n))
        return {"mode": mode, "cycles": 100, "rss_early_median_bytes": early,
                "rss_late_median_bytes": late, "rss_max_bytes": max(rss),
                "growth_bytes": late - early, "slope_bytes_per_cycle": round(slope, 1),
                "distinct_output_hashes": len(set(hashes))}
    ex = StreamingExecutor(directory) if mode == "stream" else ResidentExecutor(directory)
    ex.run(x0)  # warmup: page cache / alocadores, fora do tempo
    malloc_trim(); base_rss = rss_bytes()
    ex.wait_s = ex.compute_s = ex.load_s = 0.0 if mode == "stream" else ex.compute_s
    if mode == "baseline": ex.compute_s = 0.0
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    sampler = RssSampler(); sampler.start()
    y, lat = None, []
    t0 = time.perf_counter()
    for _ in range(passes):
        tp = time.perf_counter(); y = ex.run(x0); lat.append(time.perf_counter() - tp)
    wall = time.perf_counter() - t0
    peak_rss, mean_rss = sampler.finish()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    if out_path: y.tofile(out_path)
    result = {"mode": mode, "passes": passes, "wall_s": round(wall, 4),
              "tokens_per_s": round(passes * SEQ / wall, 1),
              "weights_mib_s": round(passes * load_manifest(directory)["payload_bytes"]
                                     / wall / 2**20, 2),
              "payload_bytes_per_token": round(
                  load_manifest(directory)["payload_bytes"] / SEQ, 3),
              "pass_latency_p50_s": round(sorted(lat)[len(lat) // 2], 5),
              "pass_latency_p95_s": round(sorted(lat)[int(0.95 * (len(lat) - 1) + 0.5)], 5),
              "pass_latency_p99_s": round(sorted(lat)[int(0.99 * (len(lat) - 1) + 0.5)], 5),
              "pass_latency_max_s": round(max(lat, default=0.0), 5),
              "pass_latency_samples": len(lat),
              "base_rss_bytes": base_rss, "peak_rss_bytes": peak_rss,
              "mean_rss_bytes": int(mean_rss), "ru_maxrss_bytes": ru1.ru_maxrss * 1024,
              "page_faults_minor": ru1.ru_minflt - ru0.ru_minflt,
              "page_faults_major": ru1.ru_majflt - ru0.ru_majflt,
              "compute_s": round(ex.compute_s, 4),
              "output_hash": hashlib.sha256(y.tobytes()).hexdigest(),
              "rss_budget_bytes": RSS_BUDGET, "resident_budget_bytes": RESIDENT_BUDGET}
    if mode == "stream":
        result.update({"io_wait_s": round(ex.wait_s, 4), "load_dequant_s": round(ex.load_s, 4),
                       "peak_slots": ex.peak_slots,
                       "peak_resident_bytes": ex.peak_slots * (ex.raw_bytes +
                           c["block_rows"] * c["hidden"] * 4)})
        ex.close()
    return result

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stream", "baseline", "leak"])
    ap.add_argument("directory"); ap.add_argument("--out", default="")
    ap.add_argument("--passes", type=int, default=20)
    a = ap.parse_args()
    print(json.dumps(_child(a.mode, a.directory, a.out, a.passes)))
