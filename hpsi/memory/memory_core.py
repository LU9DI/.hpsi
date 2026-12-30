"""HPSI Memory Core research slice: pressure, concurrent streaming, execution.

Stdlib only. No gate/G1 claim: CPU/file evidence only, no GPU/MoE/KV.
Blocks are opaque bytes in a file with CRC32 integrity in the manifest.
"""
from __future__ import annotations
import hashlib, os, queue, sys, threading, time, zlib
try:
    import resource  # POSIX only; absent on native Windows
except ImportError:  # pragma: no cover - exercised on Windows
    resource = None
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

def _rusage():
    """(rss_max_bytes, minor_faults, major_faults), best effort per OS."""
    if resource is not None:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        # ru_maxrss is KiB on Linux, bytes on macOS.
        rss = int(ru.ru_maxrss) * (1 if sys.platform == "darwin" else 1024)
        return rss, int(ru.ru_minflt), int(ru.ru_majflt)
    if os.name == "nt":  # pragma: no cover - Windows only
        try:
            import ctypes
            from ctypes import wintypes
            class _Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD),
                            ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            counters = _Counters()
            counters.cb = ctypes.sizeof(counters)
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.windll.kernel32.GetCurrentProcess(),
                ctypes.byref(counters), counters.cb)
            if ok:
                return (int(counters.PeakWorkingSetSize),
                        int(counters.PageFaultCount), 0)
        except Exception:
            pass
    return 0, 0, 0

class IntegrityError(RuntimeError): pass
class AdmissionError(RuntimeError): pass

def _pct(xs, q):
    if not xs: return 0.0
    ys = sorted(xs); return ys[min(len(ys)-1, int(q*(len(ys)-1)+0.5))]

def bytes_per_token(bytes_read, tokens):
    """Measured traffic per token; None when no token count was recorded.

    Never fabricate a denominator: synthetic passes without a known
    token count report None, not a guessed bytes/token.
    """
    if tokens is None or int(tokens) == 0: return None
    if int(tokens) < 0 or int(bytes_read) < 0:
        raise ValueError("bytes_read and tokens must be >= 0")
    return round(int(bytes_read) / int(tokens), 3)

@dataclass
class Telemetry:
    bytes_read: int = 0
    tokens_processed: int = 0
    io_blocked_s: float = 0.0
    compute_s: float = 0.0
    overlap_s: float = 0.0
    latencies_s: list = field(default_factory=list)
    hits: int = 0; misses: int = 0; evictions: int = 0
    admissions_rejected: int = 0; recoveries: int = 0; bypasses: int = 0
    peak_resident_bytes: int = 0
    def record_tokens(self, tokens: int):
        if int(tokens) != tokens or int(tokens) <= 0:
            raise ValueError("tokens must be a positive integer")
        self.tokens_processed += int(tokens)
    def snapshot(self):
        rss_max, minflt, majflt = _rusage()
        return {
            # Peak RSS of the whole process: neither cache resident
            # bytes nor metadata. See MemoryCore.memory_snapshot().
            "rss_max_bytes": rss_max,
            "process_rss_max_bytes": rss_max,
            "page_faults_minor": minflt,
            "page_faults_major": majflt,
            "bytes_read": self.bytes_read,
            "tokens_processed": self.tokens_processed,
            "bytes_per_token": bytes_per_token(
                self.bytes_read, self.tokens_processed),
            "io_blocked_s": round(self.io_blocked_s, 6),
            "compute_s": round(self.compute_s, 6),
            "overlap_s": round(self.overlap_s, 6),
            "latency_samples": len(self.latencies_s),
            "latency_p50_s": round(_pct(self.latencies_s, .50), 6),
            "latency_p95_s": round(_pct(self.latencies_s, .95), 6),
            "latency_p99_s": round(_pct(self.latencies_s, .99), 6),
            "latency_max_s": round(max(self.latencies_s, default=0.0), 6),
            "hits": self.hits, "misses": self.misses,
            "evictions": self.evictions, "bypasses": self.bypasses,
            "admissions_rejected": self.admissions_rejected,
            "recoveries": self.recoveries,
            "peak_resident_bytes": self.peak_resident_bytes,
            "peak_cache_resident_bytes": self.peak_resident_bytes,
        }

@dataclass(frozen=True)
class BlockMeta:
    block_id: int; offset: int; length: int; crc32: int; sha256: str

class FileBlockSource:
    """Append-only block file; manifest kept in memory for this slice."""
    def __init__(self, path):
        self.path = Path(path); self.blocks = []
        self._fh = open(self.path, "w+b")
    def add_block(self, data: bytes) -> int:
        if not isinstance(data, (bytes, bytearray)) or not data:
            raise ValueError("block must be non-empty bytes")
        off = self._fh.seek(0, os.SEEK_END); self._fh.write(data); self._fh.flush()
        meta = BlockMeta(len(self.blocks), off, len(data),
                         zlib.crc32(data) & 0xffffffff,
                         hashlib.sha256(data).hexdigest())
        self.blocks.append(meta); return meta.block_id
    def read_raw(self, meta: BlockMeta) -> bytes:
        # Independent handle: safe for concurrent prefetch threads.
        with open(self.path, "rb") as fh:
            fh.seek(meta.offset); data = fh.read(meta.length)
        if len(data) != meta.length:
            raise IntegrityError(f"short read block {meta.block_id}")
        return data
    def verify(self, meta: BlockMeta, data: bytes):
        if (zlib.crc32(data) & 0xffffffff) != meta.crc32 or \
           hashlib.sha256(data).hexdigest() != meta.sha256:
            raise IntegrityError(f"integrity mismatch block {meta.block_id}")
    def close(self): self._fh.close()
    def __enter__(self): return self
    def __exit__(self, *exc): self.close()

@dataclass
class _Flight:
    """One in-progress load; followers share the leader's outcome."""
    done: threading.Event = field(default_factory=threading.Event)
    data: bytes | None = None
    error: BaseException | None = None

class MemoryCore:
    """Byte-budgeted LRU with admission control, pinning and recovery.

    Pressure model: resident bytes never exceed budget; pinned blocks are
    never evicted; admission fails closed when only pinned blocks remain;
    oversized blocks bypass only if explicitly allowed. RSS guard evicts
    unpinned blocks when current RSS exceeds rss_limit_bytes.
    """
    def __init__(self, source: FileBlockSource, budget_bytes: int, *,
                 rss_limit_bytes: int | None = None,
                 allow_oversized_bypass: bool = False):
        if budget_bytes <= 0: raise ValueError("budget_bytes must be > 0")
        self.source = source; self.budget = int(budget_bytes)
        self.rss_limit = rss_limit_bytes
        self.allow_bypass = allow_oversized_bypass
        self._cache = OrderedDict(); self._pinned = set()
        self._resident = 0; self.telemetry = Telemetry()
        self._lock = threading.Lock()
        self._inflight = {}  # block_id -> _Flight (single-flight loads)
    @property
    def resident_bytes(self):
        """Cache payload bytes only (compat name).

        This is NOT process RSS and does NOT include metadata
        (manifest/cache structures); see memory_snapshot() for the
        three quantities measured separately.
        """
        with self._lock: return self._resident
    @property
    def cache_resident_bytes(self):
        """Explicit name for resident_bytes: cached payload only."""
        with self._lock: return self._resident
    @property
    def metadata_bytes(self):
        """Measured size of in-memory metadata structures.

        sys.getsizeof over the block manifest (list + BlockMeta +
        sha256 strings) and the cache/pinned/inflight containers
        and cache keys. Cached payload bytes are excluded (they
        are cache_resident_bytes); interpreter/process overhead is
        excluded (that is process RSS). A lower-bound measurement,
        not an allocator-exact figure.
        """
        with self._lock:
            total = (sys.getsizeof(self._cache)
                     + sys.getsizeof(self._pinned)
                     + sys.getsizeof(self._inflight)
                     + sum(sys.getsizeof(k) for k in self._cache))
            blocks = getattr(self.source, "blocks", None)
            if blocks is not None:
                total += sys.getsizeof(blocks)
                for meta in blocks:
                    total += sys.getsizeof(meta)
                    sha = getattr(meta, "sha256", None)
                    if isinstance(sha, str):
                        total += sys.getsizeof(sha)
            return int(total)
    def process_rss_bytes(self):
        """Current RSS of the whole process (not just this cache)."""
        return self._rss()
    def memory_snapshot(self):
        """Cache vs metadata vs process RSS, measured separately.

        cache_resident_bytes is bounded by budget_bytes;
        metadata_bytes grows with the manifest, not the budget;
        process_rss_bytes/_max_bytes cover the entire interpreter
        and must never be reported as cache resident bytes.
        """
        return {
            "cache_resident_bytes": self.cache_resident_bytes,
            "peak_cache_resident_bytes":
                self.telemetry.peak_resident_bytes,
            "metadata_bytes": self.metadata_bytes,
            "process_rss_bytes": self.process_rss_bytes(),
            "process_rss_max_bytes": _rusage()[0],
            "budget_bytes": self.budget,
        }
    def telemetry_snapshot(self):
        """Telemetry merged with the separated memory measurements."""
        snap = self.telemetry.snapshot()
        snap.update(self.memory_snapshot())
        return snap
    def record_tokens(self, tokens: int):
        """Account tokens actually processed (bytes/token denominator)."""
        with self._lock: self.telemetry.record_tokens(tokens)
    def pin(self, block_id):
        with self._lock: self._pinned.add(block_id)
    def unpin(self, block_id):
        with self._lock: self._pinned.discard(block_id)
    def _rss(self):
        try:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
        except Exception: pass
        return _rusage()[0]
    def _evict_one(self):
        # Caller must hold self._lock.
        for bid in list(self._cache):
            if bid in self._pinned: continue
            data = self._cache.pop(bid); self._resident -= len(data)
            self.telemetry.evictions += 1; return True
        return False
    def relieve_pressure(self):
        """Evict unpinned blocks until RSS guard satisfied or cache empty."""
        evicted = 0
        while self.rss_limit and self._rss() > self.rss_limit:
            with self._lock:
                if not self._evict_one(): break
            evicted += 1
        return evicted
    def get(self, block_id: int) -> bytes:
        """Single-flight: concurrent misses on one block load it once.

        Followers wait for the leader and share its data or its error;
        resident bytes are accounted exactly once per cached block.
        """
        meta = self.source.blocks[block_id]
        while True:
            with self._lock:
                hit = self._cache.get(block_id)
                if hit is not None:
                    self._cache.move_to_end(block_id)
                    self.telemetry.hits += 1
                    return hit
                flight = self._inflight.get(block_id)
                if flight is None:
                    flight = _Flight()
                    self._inflight[block_id] = flight
                    self.telemetry.misses += 1
                    break  # leader
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            if flight.data is not None:
                with self._lock:
                    self.telemetry.hits += 1
                return flight.data
            # Leader finished without data/error (defensive): retry.
        try:
            data = self._load(block_id, meta)
            flight.data = data
            return data
        except BaseException as e:
            flight.error = e
            raise
        finally:
            with self._lock:
                self._inflight.pop(block_id, None)
            flight.done.set()
    def _load(self, block_id: int, meta) -> bytes:
        t0 = time.perf_counter()
        try:
            data = self.source.read_raw(meta); self.source.verify(meta, data)
        except IntegrityError:
            # Recovery: one re-read; persistent corruption fails closed.
            data = self.source.read_raw(meta); self.source.verify(meta, data)
            with self._lock:
                self.telemetry.recoveries += 1
        dt = time.perf_counter() - t0
        with self._lock:
            self.telemetry.io_blocked_s += dt
            self.telemetry.latencies_s.append(dt)
            self.telemetry.bytes_read += len(data)
        if len(data) > self.budget:
            if not self.allow_bypass:
                with self._lock:
                    self.telemetry.admissions_rejected += 1
                raise AdmissionError(
                    f"block {block_id} {len(data)}B > budget {self.budget}B")
            with self._lock:
                self.telemetry.bypasses += 1
            return data
        with self._lock:
            existing = self._cache.get(block_id)
            if existing is not None:
                # Belt and braces: never account one key twice.
                self._cache.move_to_end(block_id)
                return existing
            while self._resident + len(data) > self.budget:
                if not self._evict_one():
                    self.telemetry.admissions_rejected += 1
                    raise AdmissionError("budget held by pinned blocks")
            self._cache[block_id] = data; self._resident += len(data)
            self.telemetry.peak_resident_bytes = max(
                self.telemetry.peak_resident_bytes, self._resident)
        self.relieve_pressure()
        return data
    def stream(self, block_ids):
        for bid in block_ids: yield bid, self.get(bid)
    def stream_concurrent(self, block_ids, *, prefetch=2, workers=2,
                          compute=None):
        """Double-buffered prefetch; yields (id, data, compute_result).

        ``block_ids`` may be any iterable, including a generator:
        it is consumed lazily and never materialised. At most
        ``window = prefetch + workers`` loads are submitted ahead,
        plus ``prefetch`` items in the bounded queue and one item
        held by the producer, so ids pulled from the iterator stay
        within ``delivered + window + prefetch + 1`` regardless of
        stream length (prefetch/workers are clamped to >= 1).
        Producer threads load ahead while the caller computes on
        the current block; overlap is measured as producer busy
        time that ran concurrently with consumer compute. An
        exception raised by the id iterator is delivered in
        order, after the ids already pulled before it.
        """
        prefetch = max(1, int(prefetch)); workers = max(1, int(workers))
        q = queue.Queue(maxsize=prefetch)
        stop = threading.Event(); busy = [0.0]; lock = threading.Lock()
        def load(bid):
            t0 = time.perf_counter()
            try: return bid, self.get(bid), None
            except BaseException as e: return bid, None, e
            finally:
                with lock: busy[0] += time.perf_counter() - t0
        def producer():
            ex = ThreadPoolExecutor(max_workers=workers)
            # Bounded submission window over a lazy iterator:
            # submitting all loads eagerly (or listing all ids)
            # materializes the whole stream (RSS blow-up measured
            # on real weights: 928MiB at 8MiB budget).
            window = prefetch + workers
            futs = deque(); exhausted = False; pending_error = None
            ids_iter = iter(block_ids)
            try:
                while not stop.is_set():
                    while (not exhausted and pending_error is None
                           and len(futs) < window
                           and not stop.is_set()):
                        try:
                            bid = next(ids_iter)
                        except StopIteration:
                            exhausted = True; break
                        except BaseException as e:
                            pending_error = e; break
                        futs.append(ex.submit(load, bid))
                    if futs:
                        item = None
                        while not stop.is_set():
                            try:
                                item = futs[0].result(timeout=.05)
                                break
                            except TimeoutError:
                                continue
                        futs.popleft()
                        if item is None: break  # stopped while waiting
                        while not stop.is_set():
                            try: q.put(item, timeout=.05); break
                            except queue.Full: continue
                        continue
                    if pending_error is not None:
                        while not stop.is_set():
                            try:
                                q.put((None, None, pending_error),
                                      timeout=.05); break
                            except queue.Full: continue
                    break
            finally:
                # Never block forever on a full queue / dead consumer:
                # sentinel and shutdown both honour `stop`.
                for f in futs:
                    f.cancel()
                ex.shutdown(wait=False, cancel_futures=True)
                while not stop.is_set():
                    try: q.put(None, timeout=.05); break
                    except queue.Full: continue
        th = threading.Thread(target=producer, daemon=True,
                              name="hpsi-stream-producer")
        th.start()
        wall0 = time.perf_counter(); compute_total = 0.0
        try:
            while True:
                t0 = time.perf_counter(); item = q.get()
                if item is None: break
                bid, data, err = item
                if err is not None: raise err
                result = None
                if compute is not None:
                    c0 = time.perf_counter(); result = compute(bid, data)
                    compute_total += time.perf_counter() - c0
                yield bid, data, result
        finally:
            # Consumer break/exception/close: signal first, then drain
            # so a producer blocked on the bounded queue can exit.
            stop.set()
            while th.is_alive():
                try: q.get(timeout=.05)
                except queue.Empty: pass
                th.join(timeout=.05)
            wall = time.perf_counter() - wall0
            self.telemetry.compute_s += compute_total
            # Overlap: producer+compute work beyond wall clock, capped.
            self.telemetry.overlap_s += max(
                0.0, min(busy[0], busy[0] + compute_total - wall))


class ExecutionCore:
    """Deterministic integer execution over streamed blocks. Exact, no float."""
    @staticmethod
    def checksum(data: bytes) -> int:
        return (zlib.crc32(data) & 0xffffffff) | (len(data) << 32)
    @staticmethod
    def sum_squares_i8(data: bytes) -> int:
        return sum((b - 256 if b > 127 else b) ** 2 for b in data)
    @staticmethod
    def matvec_i8(data: bytes, rows: int, cols: int, vec) -> tuple:
        if len(data) != rows * cols: raise ValueError("tile shape mismatch")
        if len(vec) != cols: raise ValueError("vector shape mismatch")
        out = []
        for r in range(rows):
            acc = 0
            base = r * cols
            for c in range(cols):
                w = data[base + c]; w = w - 256 if w > 127 else w
                acc += w * int(vec[c])
            out.append(acc)
        return tuple(out)
    @classmethod
    def run_stream(cls, core: MemoryCore, block_ids, *, concurrent=True):
        results = []
        if concurrent:
            for bid, data, res in core.stream_concurrent(
                    block_ids, compute=lambda b, d: cls.checksum(d)):
                results.append((bid, res))
        else:
            for bid, data in core.stream(block_ids):
                t0 = time.perf_counter()
                results.append((bid, cls.checksum(data)))
                core.telemetry.compute_s += time.perf_counter() - t0
        return results

def apply_rlimit_as(limit_bytes: int):
    """Hard address-space cap for subprocess pressure tests (POSIX)."""
    if resource is None:
        raise RuntimeError("RLIMIT_AS unavailable on this platform")
    resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
