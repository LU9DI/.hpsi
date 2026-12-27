"""Synthetic multi-layer streaming under real memory pressure.

Stdlib only, local/synthetic evidence, no gate claim. Dataset (64MiB)
is 64x the resident payload budget (1MiB = 2 double buffers) and 2x
the total-process RSS budget (32MiB); child runs under RLIMIT_AS.
Baseline: sequential single buffer, consumer waits for every load.
Double buffering: producer thread (async I/O) fills the alternate
buffer while the consumer computes; buffer ownership via free queue,
so at most 2 blocks are ever resident. Load = preadv + SHA256 verify
(fail-closed); compute = CRC32 + exact integer sum over the block.
Steady-state regime (page cache warm, as in per-token weight reuse);
cold-cache numbers are reported separately by the benchmark.
"""
from __future__ import annotations
import argparse, ctypes, gc, hashlib, json, os, queue, random
import resource, struct, threading, time, zlib

from .config import PRESSURE as _CFG

LAYERS = _CFG.layers
BLOCKS_PER_LAYER = _CFG.blocks_per_layer
BLOCK_BYTES = _CFG.block_bytes
RSS_BUDGET = _CFG.rss_budget
RESIDENT_BUDGET = _CFG.resident_budget
RLIMIT_AS = _CFG.rlimit_as

def rss_bytes():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

def malloc_trim():
    gc.collect()
    try: ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception: pass

def gen_dataset(path, layers=LAYERS, blocks=BLOCKS_PER_LAYER, size=BLOCK_BYTES, seed=7):
    rng, hashes = random.Random(seed), []
    with open(path, "wb") as f:
        for _ in range(layers * blocks):
            d = rng.randbytes(size)
            hashes.append(hashlib.sha256(d).hexdigest()); f.write(d)
        f.flush(); os.fsync(f.fileno())
    return hashes

class RssSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.samples = []; self.stop_flag = False
    def run(self):
        while not self.stop_flag:
            self.samples.append(rss_bytes()); time.sleep(0.001)
    def finish(self):
        self.stop_flag = True; self.join(timeout=2)
        s = self.samples or [rss_bytes()]
        return max(s), sum(s) / len(s)

class Streamer:
    def __init__(self, path, hashes, size=BLOCK_BYTES):
        self.fd = os.open(path, os.O_RDONLY); self.hashes = hashes; self.size = size
        self.wait_s = 0.0; self.load_s = 0.0; self.compute_s = 0.0
        self.in_use = 0; self.peak_in_use = 0; self._lock = threading.Lock()
    def close(self): os.close(self.fd)
    def _load(self, idx, buf):
        t0 = time.perf_counter()
        n = os.preadv(self.fd, [buf], idx * self.size)
        if n != self.size: raise IOError(f"short read block {idx}: {n}")
        if hashlib.sha256(buf).hexdigest() != self.hashes[idx]:
            raise ValueError(f"integrity mismatch block {idx}")
        with self._lock: self.load_s += time.perf_counter() - t0
    @staticmethod
    def _compute(buf): return zlib.crc32(buf), sum(buf)
    def _track(self, delta):
        with self._lock:
            self.in_use += delta
            self.peak_in_use = max(self.peak_in_use, self.in_use)
    def run_pass(self, mode, layers=LAYERS, blocks=BLOCKS_PER_LAYER, offset=0):
        """One pass over `layers` layers; returns (out_hash, layer_latencies)."""
        total = layers * blocks; out = hashlib.sha256(); lat = []
        if mode == "seq":
            buf = bytearray(self.size); self._track(1)
            for layer in range(layers):
                t_layer = time.perf_counter()
                for b in range(blocks):
                    idx = offset + layer * blocks + b
                    t0 = time.perf_counter(); self._load(idx, buf)
                    self.wait_s += time.perf_counter() - t0
                    t0 = time.perf_counter(); crc, s = self._compute(buf)
                    self.compute_s += time.perf_counter() - t0
                    out.update(struct.pack("<qQ", crc, s))
                lat.append(time.perf_counter() - t_layer)
            self._track(-1); del buf
        elif mode == "double":
            free, ready = queue.Queue(), queue.Queue(maxsize=1)
            for _ in range(2): free.put(bytearray(self.size)); self._track(1)
            err = []
            def producer():
                try:
                    for i in range(total):
                        buf = free.get(); self._load(offset + i, buf)
                        ready.put((i, buf))
                except BaseException as e: err.append(e)
                ready.put(None)
            th = threading.Thread(target=producer, daemon=True); th.start()
            try:
                for layer in range(layers):
                    t_layer = time.perf_counter()
                    for _ in range(blocks):
                        t0 = time.perf_counter(); item = ready.get()
                        self.wait_s += time.perf_counter() - t0
                        if item is None: raise err[0] if err else IOError("stream ended early")
                        _, buf = item
                        t0 = time.perf_counter(); crc, s = self._compute(buf)
                        self.compute_s += time.perf_counter() - t0
                        out.update(struct.pack("<qQ", crc, s)); free.put(buf)
                    lat.append(time.perf_counter() - t_layer)
                if ready.get() is not None: raise IOError("extra blocks")
                if err: raise err[0]
            finally:
                th.join(timeout=5)
                while not free.empty(): free.get(); self._track(-1)
        else: raise ValueError(mode)
        return out.hexdigest(), lat

def _pct(xs, q):
    ys = sorted(xs); return ys[min(len(ys) - 1, int(q * (len(ys) - 1) + 0.5))]

def run_child(mode, path, hashes, passes=6, cold=False, tokens_per_pass=None):
    if tokens_per_pass is not None and tokens_per_pass <= 0:
        raise ValueError("tokens_per_pass must be > 0")
    resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS, RLIMIT_AS))
    idle_rss = rss_bytes(); st = Streamer(path, hashes)
    if cold: os.posix_fadvise(st.fd, 0, 0, os.POSIX_FADV_DONTNEED)
    else: st.run_pass(mode, layers=1)  # warm page cache, untimed
    malloc_trim(); base_rss = rss_bytes()
    st.wait_s = st.load_s = st.compute_s = 0.0; st.peak_in_use = 0
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    sampler = RssSampler(); sampler.start()
    hashes_out, lat = [], []; boundary_rss = []
    t0 = time.perf_counter()
    for _ in range(passes):
        h, l = st.run_pass(mode); hashes_out.append(h); lat += l
        malloc_trim(); boundary_rss.append(rss_bytes())
    wall = time.perf_counter() - t0
    peak_rss, mean_rss = sampler.finish()
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    st.close(); malloc_trim()
    nbytes = passes * LAYERS * BLOCKS_PER_LAYER * BLOCK_BYTES
    return {"mode": mode, "cold": cold, "passes": passes,
            "dataset_bytes": LAYERS * BLOCKS_PER_LAYER * BLOCK_BYTES,
            "resident_budget_bytes": RESIDENT_BUDGET, "rss_budget_bytes": RSS_BUDGET,
            "peak_resident_bytes": st.peak_in_use * BLOCK_BYTES,
            "idle_rss_bytes": idle_rss, "base_rss_bytes": base_rss,
            "peak_rss_bytes": peak_rss, "mean_rss_bytes": int(mean_rss),
            "ru_maxrss_bytes": ru1.ru_maxrss * 1024,
            "boundary_rss_bytes": boundary_rss, "released_rss_bytes": rss_bytes(),
            "page_faults_minor": ru1.ru_minflt - ru0.ru_minflt,
            "page_faults_major": ru1.ru_majflt - ru0.ru_majflt,
            "cpu_s": round((ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime), 4),
            "wall_s": round(wall, 4), "throughput_mib_s": round(nbytes / wall / 2**20, 2),
            "io_wait_s": round(st.wait_s, 4), "load_s": round(st.load_s, 4),
            "compute_s": round(st.compute_s, 4),
            "layer_latency_samples": len(lat),
            "layer_latency_p50_s": round(_pct(lat, .50), 5),
            "layer_latency_p95_s": round(_pct(lat, .95), 5),
            "layer_latency_p99_s": round(_pct(lat, .99), 5),
            "layer_latency_max_s": round(max(lat, default=0.0), 5),
            # Synthetic passes have no inherent token count: only
            # report bytes/token when the caller states tokens/pass.
            "tokens_processed": (passes * tokens_per_pass
                                 if tokens_per_pass else None),
            "bytes_per_token": (round(nbytes / (passes * tokens_per_pass), 3)
                                if tokens_per_pass else None),
            "output_hash": hashlib.sha256("".join(hashes_out).encode()).hexdigest()}

def run_leak(path, hashes, cycles=100):
    """100 layer cycles, fresh double-buffer pool each cycle, released+trimmed."""
    resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_AS, RLIMIT_AS))
    st = Streamer(path, hashes); st.run_pass("double", layers=1)  # warm
    rss = []; out = []
    for c in range(cycles):
        layer = c % LAYERS
        h, _ = st.run_pass("double", layers=1, offset=layer * BLOCKS_PER_LAYER)
        out.append(h); malloc_trim(); rss.append(rss_bytes())
    st.close()
    def med(xs): return sorted(xs)[len(xs) // 2]
    early, late = med(rss[10:20]), med(rss[-10:])
    n = len(rss); mx = (n - 1) / 2; my = sum(rss) / n
    slope = sum((i - mx) * (r - my) for i, r in enumerate(rss)) / sum((i - mx) ** 2 for i in range(n))
    return {"cycles": cycles, "rss_first_bytes": rss[0], "rss_early_median_bytes": early,
            "rss_late_median_bytes": late, "rss_max_bytes": max(rss),
            "growth_bytes": late - early, "slope_bytes_per_cycle": round(slope, 1),
            "distinct_output_hashes": len(set(out))}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["seq", "double", "leak"])
    ap.add_argument("path"); ap.add_argument("manifest")
    ap.add_argument("--passes", type=int, default=6); ap.add_argument("--cold", action="store_true")
    ap.add_argument("--tokens-per-pass", type=int, default=None)
    a = ap.parse_args(); hashes = json.load(open(a.manifest))
    r = run_leak(a.path, hashes) if a.mode == "leak" else run_child(a.mode, a.path, hashes, a.passes, a.cold, a.tokens_per_pass)
    print(json.dumps(r))
