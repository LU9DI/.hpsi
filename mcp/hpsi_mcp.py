#!/usr/bin/env python3
"""HPSI local MCP server v2 (stdio, stdlib-only).

Thin layer over a clean public MemoriaSessao (covered_ranges +
content_hash + generation, append-only semantics): tools
hpsi_index / hpsi_query / hpsi_read / hpsi_symbol / hpsi_status.

v2 additions (all local, US$0, no external calls):
- read JIT (retain + expand): hpsi_read with `focus` returns only
  matching lines +/- context and says what was omitted; a later read
  of the same range without focus expands exactly the omitted lines.
  Only lines actually delivered are marked covered (also when the
  max_chars cap truncates a slice).
- superseded: when a file's content_hash changes, the new read marks
  the previous generation as superseded (append-only: history is
  never rewritten, the superseding message is a new one).
- symbols: light SQLite (in-memory) table built with linear regexes;
  hpsi_symbol answers "where is X defined?" as path:line without a
  full read. Rebuilt lazily when file fingerprints change.
- LRU cap: MemoriaSessao keeps at most 512 covered slices by
  default; least-recently-used files are evicted first.
- redaction: expanded secret patterns; false-negative rate measured
  on a synthetic adversarial corpus in fnr_redaction.py.

Local-first: files, index and secrets stay on the user's machine.
Query/index delegate to the real v1/hpsi_cli.py when present in the
target repo; otherwise a bounded ranked grep fallback is used and
labelled as such (never silently presented as the real engine).
suggested_action is a neutral deterministic heuristic (same rule for
every caller/arm): "answer_now" only when the top hit contains all
query terms, else "read_more".
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

MAX_CHARS_DEFAULT = 4000
MAX_FILE_BYTES = 2_000_000
MAX_PREV_BYTES = 512_000  # bound for delta copies (4 GB RAM / HDD)
MAX_SLICES_DEFAULT = 512  # LRU cap on covered slices per session
SKIP_DIRS = {".git", "__pycache__", ".hpsi-v1", ".venv", "venv",
             "node_modules", ".pytest_cache", "dist", "build"}

# ---------------------------------------------------------------------
# Redaction. Order matters: structured blocks / headers / URLs / known
# token shapes first, then sensitive assignments (key-aware, so benign
# names like token_count / secretary / passwordless are left alone).
# FNR is measured in fnr_redaction.py on synthetic secrets only.
# ---------------------------------------------------------------------
_KNOWN_TOKEN = re.compile(
    r"(?i)\b(?:"
    r"sk-ant-[A-Za-z0-9_\-]{8,}|sk-proj-[A-Za-z0-9_\-]{8,}"
    r"|sk[_-](?:live|test)_[A-Za-z0-9]{8,}|rk_live_[A-Za-z0-9]{8,}"
    r"|whsec_[A-Za-z0-9]{8,}|sk-[A-Za-z0-9_\-]{16,}"
    r"|ghp_[A-Za-z0-9]{8,}|gho_[A-Za-z0-9]{8,}|ghu_[A-Za-z0-9]{8,}"
    r"|github_pat_[A-Za-z0-9_]{8,}|glpat-[A-Za-z0-9_\-]{8,}"
    r"|xox[baprs]-[A-Za-z0-9\-]{8,}|akia[0-9a-z]{12,}|asia[0-9a-z]{12,}"
    r"|aiza[0-9a-z_\-]{10,}|sg\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"
    r"|npm_[A-Za-z0-9]{8,}|pypi-[A-Za-z0-9_\-]{8,}|hf_[A-Za-z0-9]{8,}"
    r"|dop_v1_[A-Za-z0-9]{8,}|shpat_[A-Za-z0-9]{8,}|gsk_[A-Za-z0-9]{8,}"
    r"|pplx-[A-Za-z0-9]{8,}|xai-[A-Za-z0-9]{8,}"
    r"|wk-[A-Za-z0-9]{8,}|ws-[A-Za-z0-9]{8,}"
    r"|canary-fake-secret-\d+"
    r"|[A-Za-z0-9_\-]{24,28}\.[A-Za-z0-9_\-]{6}\.[A-Za-z0-9_\-]{27,}"
    r"|\d{8,10}:[A-Za-z0-9_\-]{35}"
    r")\b"
)
_PEM = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.S)
_JWT = re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")
_URL_CRED = re.compile(
    r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp|https?)://"
    r"[^:/@\s]+:)[^@\s]+(@)")
_HEADER = re.compile(
    r"(?im)^(\s*(?:x-api-key|api-key|authorization|proxy-authorization|"
    r"cookie|set-cookie)\s*:\s*).+$")
_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._\-+/=]{8,}")
_CLI_FLAG = re.compile(
    r"(?i)(--(?:password|passwd|token|api[-_]?key|secret|access[-_]?key)"
    r"(?:\s+|=))[^\s\"']+")
_ASSIGN = re.compile(
    r"(?i)(?<![A-Za-z0-9_-])[\"']?([A-Za-z][A-Za-z0-9_-]{1,60})[\"']?"
    r"([ \t]*[:=][ \t]*)(\"[^\"]*\"|'[^']*'|[^\s,;\]}]+)")
_SENSITIVE_COMPONENTS = {"password", "passwd", "secret", "token",
                         "credential", "credentials", "dsn", "auth",
                         "apikey", "accountkey"}
_SENSITIVE_PHRASES = {("api", "key"), ("access", "key"), ("private", "key"),
                      ("database", "url"), ("connection", "string"),
                      ("secret", "key"), ("client", "secret")}
_BENIGN_SUFFIX = {"count", "length", "size", "type", "name", "id", "limit",
                  "window", "usage", "total", "policy", "required"}


def _sensitive_key(key: str) -> bool:
    parts = [p for p in re.split(r"[_-]", key.lower()) if p]
    if not parts:
        return False
    if parts[-1] in _BENIGN_SUFFIX:
        return False
    if any(p in _SENSITIVE_COMPONENTS for p in parts):
        return True
    return any(tuple(parts[i:i + 2]) in _SENSITIVE_PHRASES
               for i in range(len(parts) - 1))


def _assign_sub(m: re.Match) -> str:
    key, sep, value = m.group(1), m.group(2), m.group(3)
    raw = value.strip("\"'")
    if not _sensitive_key(key) or not raw:
        return m.group(0)
    if raw.lower() in {"none", "null", "true", "false", "[redacted]",
                       "***", "xxx", "changeme", "example"}:
        return m.group(0)
    if raw.startswith(("${", "$(", "<", "os.environ", "process.env",
                       "getenv", "environ")):
        return m.group(0)
    quote = value[0] if value[:1] in "\"'" else ""
    return f"{key}{sep}{quote}[REDACTED]{quote}"


def redact(text: str) -> str:
    text = _PEM.sub("[REDACTED-PRIVATE-KEY]", text)
    text = _HEADER.sub(r"\1[REDACTED]", text)
    text = _URL_CRED.sub(r"\1[REDACTED]\2", text)
    text = _JWT.sub("[REDACTED]", text)
    text = _BEARER.sub(r"\1 [REDACTED]", text)
    text = _CLI_FLAG.sub(r"\1[REDACTED]", text)
    text = _KNOWN_TOKEN.sub("[REDACTED]", text)
    return _ASSIGN.sub(_assign_sub, text)


# ---------------------------------------------------------------------
# Session memory: covered_ranges + content_hash + generation,
# superseded generations, JIT retain/expand, LRU cap on slices.
# ---------------------------------------------------------------------
class MemoriaSessao:
    """Per-session covered-range memory (clean public version).

    Semantics mirrored from the private Patch22 spec, plus v2:
    JIT retain/expand, superseded marking and an LRU slice cap.
    An edit (even same size/mtime, since the hash is over content)
    invalidates covered ranges and supersedes the old generation;
    sessions are isolated per process/task.
    """

    def __init__(self, max_slices: int = MAX_SLICES_DEFAULT) -> None:
        self.max_slices = max(1, int(max_slices))
        self._covered: OrderedDict[str, dict] = OrderedDict()
        self.superseded: list[dict] = []
        self.stub_hits = 0
        self.reads = 0
        self.delta_hits = 0
        self.jit_hits = 0
        self.expanded_hits = 0
        self.superseded_hits = 0
        self.evicted_slices = 0
        self.evicted_files = 0

    @staticmethod
    def _hash(lines: list[str]) -> str:
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _merge(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        for s, e in sorted(ranges):
            if s > e:
                continue
            if out and s <= out[-1][1] + 1:
                out[-1] = (out[-1][0], max(out[-1][1], e))
            else:
                out.append((s, e))
        return out

    @classmethod
    def _subtract(cls, ranges, covered):
        """ranges minus covered -> list of (s, e)."""
        out = []
        for s, e in ranges:
            cur = s
            for cs, ce in sorted(covered):
                if ce < cur or cs > e:
                    continue
                if cs > cur:
                    out.append((cur, min(cs - 1, e)))
                cur = max(cur, ce + 1)
                if cur > e:
                    break
            if cur <= e:
                out.append((cur, e))
        return cls._merge(out)

    def _slices(self) -> int:
        return sum(len(e["ranges"]) for e in self._covered.values())

    def _enforce_lru(self, keep_rel: str) -> None:
        while self._slices() > self.max_slices:
            victim = next((r for r in self._covered if r != keep_rel), None)
            if victim is None:
                entry = self._covered[keep_rel]
                excess = self._slices() - self.max_slices
                dropped = entry["ranges"][:excess]
                entry["ranges"] = entry["ranges"][excess:]
                self.evicted_slices += len(dropped)
                break
            gone = self._covered.pop(victim)
            self.evicted_slices += len(gone["ranges"])
            self.evicted_files += 1

    def _build(self, rel, lines, ranges, max_chars):
        """Render ranges as path:line lines within max_chars.

        Returns (content, delivered_ranges, truncated). Only delivered
        lines may be marked covered.
        """
        parts: list[str] = []
        delivered: list[tuple[int, int]] = []
        used = 0
        truncated = False
        prev_end = None
        for s, e in ranges:
            if prev_end is not None and s > prev_end + 1:
                gap = f"[gap] {rel}:{prev_end + 1}-{s - 1} already covered/omitted"
                if used + len(gap) + 1 <= max_chars:
                    parts.append(gap)
                    used += len(gap) + 1
            for i in range(s, e + 1):
                row = f"{rel}:{i}: {lines[i - 1]}"
                if used + len(row) + 1 > max_chars:
                    truncated = True
                    break
                parts.append(row)
                used += len(row) + 1
                delivered.append((i, i))
            if truncated:
                break
            prev_end = e
        if not parts and ranges:  # single line longer than the cap
            s = ranges[0][0]
            parts.append(f"{rel}:{s}: {lines[s - 1]}"[:max_chars])
            delivered.append((s, s))
            truncated = True
        return redact("\n".join(parts)), self._merge(delivered), truncated

    def read(self, rel: str, lines: list[str], start: int, end: int,
             max_chars: int, focus_terms: list[str] | None = None,
             context_lines: int = 2) -> dict:
        self.reads += 1
        h = self._hash(lines)
        entry = self._covered.get(rel)
        if entry is not None:
            self._covered.move_to_end(rel)
            if entry["hash"] != h:
                return self._read_edited(rel, lines, start, end, max_chars, h, entry)
            covered = entry["ranges"]
            generation = entry["generation"]
        else:
            covered, generation = [], 1
            entry = {"hash": h, "ranges": [], "generation": generation,
                     "prev_lines": lines if _bytes(lines) <= MAX_PREV_BYTES else None}
            self._covered[rel] = entry

        if focus_terms:
            return self._read_jit(rel, lines, start, end, max_chars, h,
                                  generation, entry, covered,
                                  focus_terms, context_lines)

        uncovered = self._subtract([(start, end)], covered)
        if not uncovered:
            self.stub_hits += 1
            return {"path": rel, "status": "covered", "content_hash": h,
                    "generation": generation,
                    "content": f"[covered] {rel}:{start}-{end} hash={h} "
                               f"gen={generation}; already delivered this session."}
        content, delivered, truncated = self._build(rel, lines, uncovered, max_chars)
        entry["ranges"] = self._merge(covered + delivered)
        self._enforce_lru(rel)
        partial = bool(self._subtract([(start, end)], uncovered))
        if partial:
            self.expanded_hits += 1
        return {"path": rel, "status": "expanded" if partial else "ok",
                "content_hash": h, "generation": generation,
                "delivered_ranges": delivered, "truncated": truncated,
                "content": content}

    def _read_jit(self, rel, lines, start, end, max_chars, h, generation,
                  entry, covered, focus_terms, context_lines) -> dict:
        terms = [t.lower() for t in focus_terms if t.strip()]
        ctx = max(0, min(int(context_lines), 5))
        retained_idx: set[int] = set()
        for i in range(start, end + 1):
            low = lines[i - 1].lower()
            if any(t in low for t in terms):
                retained_idx.update(range(max(start, i - ctx),
                                          min(end, i + ctx) + 1))
        retained = self._merge([(i, i) for i in sorted(retained_idx)])
        omitted = self._subtract([(start, end)], retained + covered)
        omitted_lines = sum(e - s + 1 for s, e in omitted)
        new = self._subtract(retained, covered)
        base = {"path": rel, "content_hash": h, "generation": generation,
                "focus": terms, "retained_ranges": retained,
                "omitted_ranges": omitted, "omitted_lines": omitted_lines,
                "expandable": omitted_lines > 0,
                "expand_hint": (f"hpsi_read {rel} {start}-{end} without focus "
                                "returns the omitted lines")}
        if not retained:
            self.jit_hits += 1
            return {**base, "status": "jit", "delivered_ranges": [],
                    "truncated": False,
                    "content": f"[jit] no focus match in {rel}:{start}-{end}; "
                               f"{omitted_lines} lines omitted, expandable."}
        if not new:
            self.stub_hits += 1
            note = (f"[covered] retained lines of {rel}:{start}-{end} already "
                    f"delivered; {omitted_lines} lines omitted by JIT, expandable.")
            return {**base, "status": "covered", "content": note}
        content, delivered, truncated = self._build(rel, lines, new, max_chars)
        entry["ranges"] = self._merge(covered + delivered)
        self._enforce_lru(rel)
        self.jit_hits += 1
        marker = (f"[jit] retained {sum(e - s + 1 for s, e in delivered)} lines, "
                  f"omitted {omitted_lines} lines in {rel}:{start}-{end}; "
                  "expand without focus to recover.")
        return {**base, "status": "jit", "delivered_ranges": delivered,
                "truncated": truncated, "content": marker + "\n" + content}

    def _read_edited(self, rel, lines, start, end, max_chars, h, entry) -> dict:
        prev, old_hash = entry.get("prev_lines"), entry["hash"]
        old_gen, old_ranges = entry["generation"], list(entry["ranges"])
        generation = old_gen + 1
        record = {"path": rel, "superseded_generation": old_gen,
                  "superseded_hash": old_hash,
                  "superseded_ranges": old_ranges,
                  "superseded_by_generation": generation,
                  "superseded_by_hash": h}
        self.superseded.append(record)
        del self.superseded[:-MAX_SLICES_DEFAULT]  # bounded history
        self.superseded_hits += 1
        self._covered[rel] = {
            "hash": h, "ranges": [], "generation": generation,
            "prev_lines": lines if _bytes(lines) <= MAX_PREV_BYTES else None}
        marker = (f"[superseded] {rel} gen={old_gen} hash={old_hash} "
                  f"superseded by gen={generation} hash={h}; "
                  "do not use the earlier slice.")
        if prev is not None:
            diff = "\n".join(difflib.unified_diff(
                prev, lines, fromfile=f"{rel} (prev)", tofile=f"{rel} (now)",
                lineterm="", n=2))
            if diff:
                self.delta_hits += 1
                body = marker + "\n" + diff
                truncated = len(body) > max_chars
                if not truncated:
                    self._covered[rel]["ranges"] = [(start, end)]
                    self._enforce_lru(rel)
                return {"path": rel, "status": "delta", "content_hash": h,
                        "generation": generation, "superseded": record,
                        "truncated": truncated,
                        "content": redact(body[:max_chars])}
        content, delivered, truncated = self._build(
            rel, lines, [(start, end)], max_chars)
        self._covered[rel]["ranges"] = delivered
        self._enforce_lru(rel)
        return {"path": rel, "status": "ok", "content_hash": h,
                "generation": generation, "superseded": record,
                "delivered_ranges": delivered, "truncated": truncated,
                "content": marker + "\n" + content}

    def status(self) -> dict:
        return {"reads": self.reads, "stub_hits": self.stub_hits,
                "delta_hits": self.delta_hits, "jit_hits": self.jit_hits,
                "expanded_hits": self.expanded_hits,
                "superseded_hits": self.superseded_hits,
                "superseded_recent": self.superseded[-5:],
                "covered_files": len(self._covered),
                "slices": self._slices(), "lru_cap": self.max_slices,
                "evicted_slices": self.evicted_slices,
                "evicted_files": self.evicted_files,
                "re_read_rate": (self.stub_hits / self.reads) if self.reads else 0.0}


def _bytes(lines: list[str]) -> int:
    return sum(len(l) + 1 for l in lines)


# ---------------------------------------------------------------------
# Symbols: light SQLite table, linear regexes only.
# ---------------------------------------------------------------------
_SYMBOL_EXTS = {".py", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java",
                ".cs", ".rb", ".php", ".c", ".h", ".cpp", ".hpp", ".cc"}
_SYMBOL_RES = [
    ("function", re.compile(r"^\s*(?:async\s+def|def)\s+([A-Za-z_]\w*)\s*\(")),
    ("class", re.compile(r"^\s*class\s+([A-Za-z_]\w*)")),
    ("module", re.compile(r"^\s*module\s+([A-Za-z_]\w*)")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(")),
    ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>")),
    ("interface", re.compile(r"^\s*(?:export\s+)?(?:interface|enum|trait)\s+([A-Za-z_]\w*)")),
    ("function", re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(")),
    ("type", re.compile(r"^\s*type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b")),
    ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)\s*[(<]")),
    ("type", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z_]\w*)")),
]


class SymbolIndex:
    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.execute(
            "CREATE TABLE symbols (name TEXT, kind TEXT, path TEXT, "
            "line INTEGER, signature TEXT)")
        self.db.execute("CREATE INDEX idx_symbols_name ON symbols(name)")
        self.fingerprint: str | None = None
        self.count = 0

    def build(self, files: list[tuple[Path, str]]) -> int:
        self.db.execute("DELETE FROM symbols")
        rows = []
        for path, rel in files:
            try:
                lines = path.read_text(encoding="utf-8",
                                       errors="ignore").splitlines()
            except OSError:
                continue
            for i, line in enumerate(lines, 1):
                for kind, rx in _SYMBOL_RES:
                    m = rx.match(line)
                    if m:
                        rows.append((m.group(1), kind, rel, i,
                                     redact(line.strip()[:200])))
                        break
        self.db.executemany("INSERT INTO symbols VALUES (?,?,?,?,?)", rows)
        self.db.commit()
        self.count = len(rows)
        return self.count

    def lookup(self, name: str, limit: int = 20) -> list[dict]:
        limit = max(1, min(int(limit), 50))
        out: list[dict] = []
        seen: set[tuple] = set()
        for sql, arg in (
                ("SELECT name,kind,path,line,signature FROM symbols "
                 "WHERE name=? ORDER BY path,line LIMIT ?", name),
                ("SELECT name,kind,path,line,signature FROM symbols "
                 "WHERE name LIKE ? ORDER BY path,line LIMIT ?", name + "%"),
                ("SELECT name,kind,path,line,signature FROM symbols "
                 "WHERE name LIKE ? ORDER BY path,line LIMIT ?", "%" + name + "%")):
            for n, kind, path, line, sig in self.db.execute(sql, (arg, limit)):
                key = (n, path, line)
                if key in seen:
                    continue
                seen.add(key)
                out.append({"name": n, "kind": kind, "path": path,
                            "line": line, "line_start": line,
                            "citation": f"{path}:{line}", "signature": sig})
                if len(out) >= limit:
                    return out
            if out:
                break
        return out


class HpsiMcp:
    def __init__(self, repo: str | None = None,
                 max_slices: int = MAX_SLICES_DEFAULT) -> None:
        self.repo = Path(repo).resolve() if repo else Path.cwd().resolve()
        self.mem = MemoriaSessao(max_slices=max_slices)
        self.symbols = SymbolIndex()
        self.indexed = False
        self.engine = "unindexed"

    # -- helpers -----------------------------------------------------
    def _cli(self) -> Path | None:
        p = self.repo / "v1" / "hpsi_cli.py"
        return p if p.is_file() else None

    def _set_repo(self, repo: str | None) -> None:
        if repo:
            resolved = Path(repo).expanduser().resolve()
            if resolved != self.repo:
                self.repo = resolved
                self.symbols.fingerprint = None

    def _safe_path(self, rel: str) -> Path:
        p = (self.repo / rel).resolve()
        if self.repo not in p.parents and p != self.repo:
            raise ValueError("path escapes repo root")
        return p

    def _walk(self):
        for root, dirs, files in os.walk(self.repo):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                p = Path(root) / f
                try:
                    if p.stat().st_size <= MAX_FILE_BYTES:
                        yield p
                except OSError:
                    continue

    def _symbol_files(self) -> list[tuple[Path, str]]:
        return [(p, p.relative_to(self.repo).as_posix())
                for p in self._walk() if p.suffix.lower() in _SYMBOL_EXTS]

    def _ensure_symbols(self) -> int:
        files = self._symbol_files()
        fp = hashlib.sha256()
        for p, rel in sorted(files, key=lambda t: t[1]):
            try:
                st = p.stat()
                fp.update(f"{rel}:{st.st_mtime_ns}:{st.st_size}\n".encode())
            except OSError:
                continue
        digest = fp.hexdigest()
        if digest != self.symbols.fingerprint:
            self.symbols.build(files)
            self.symbols.fingerprint = digest
        return self.symbols.count

    # -- tools -------------------------------------------------------
    def tool_index(self, args: dict) -> dict:
        self._set_repo(args.get("repo"))
        cli = self._cli()
        if cli:
            r = subprocess.run([sys.executable, str(cli), "index", str(self.repo)],
                               capture_output=True, text=True, timeout=600)
            self.indexed = r.returncode == 0
            self.engine = "v1/hpsi_cli.py"
            result = {"engine": self.engine, "ok": self.indexed,
                      "detail": redact((r.stdout or r.stderr).strip()[:1000])}
        else:
            n = sum(1 for _ in self._walk())
            self.indexed = True
            self.engine = "grep-fallback (v1/hpsi_cli.py not found)"
            result = {"engine": self.engine, "ok": True, "files": n}
        if args.get("symbols", True):
            result["symbols"] = self._ensure_symbols()
        return result

    def tool_query(self, args: dict) -> dict:
        self._set_repo(args.get("repo"))
        query = str(args.get("query", "")).strip()
        top_k = max(1, min(int(args.get("top_k", 5)), 20))
        max_chars = max(500, min(int(args.get("max_chars", MAX_CHARS_DEFAULT)), 20000))
        if not query:
            raise ValueError("query is required")
        cli = self._cli()
        if cli:
            r = subprocess.run(
                [sys.executable, str(cli), "query", str(self.repo), query,
                 "--top-k", str(top_k)],
                capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise RuntimeError(f"hpsi_cli query failed: {r.stderr.strip()[:500]}")
            hits = [self._normalize_hit(h) for h in json.loads(r.stdout)]
            engine = "v1/hpsi_cli.py"
        else:
            hits = self._grep(query, top_k)
            engine = "grep-fallback (v1/hpsi_cli.py not found)"
        hits = self._symbol_boost(query, hits, top_k)
        terms = [t.lower() for t in re.findall(r"\w+", query)]
        top_text = json.dumps(hits[0]).lower() if hits else ""
        suggested = ("answer_now" if hits and all(t in top_text for t in terms)
                     else "read_more")
        out = {"engine": engine, "query": query, "hits": hits,
               "suggested_action": suggested}
        text = redact(json.dumps(out, ensure_ascii=False))
        if len(text) > max_chars:
            while hits and len(text) > max_chars:
                hits.pop()
                out["hits"] = hits
                out["truncated"] = True
                text = redact(json.dumps(out, ensure_ascii=False))
        return json.loads(text)

    def _symbol_boost(self, query: str, hits: list[dict],
                      top_k: int) -> list[dict]:
        """Exact symbol-definition hits weigh most; per-file cap keeps
        one big file from swallowing the top-k. Uses the symbols table
        only when already built (tool_index), never a surprise walk."""
        if self.symbols.fingerprint is None or not self.symbols.count:
            return self._cap_per_file(hits, top_k)
        idents = [t for t in re.findall(
            r"[A-Za-z_][A-Za-z0-9_]*", query)
            if "_" in t or any(c.isupper() for c in t[1:])]
        symbol_paths = {}
        for ident in dict.fromkeys(idents):
            for hit in self.symbols.lookup(ident, limit=5):
                if hit["name"] == ident:
                    symbol_paths.setdefault(hit["path"], hit)
        if symbol_paths:
            top_score = max((float(h.get("score", 0)) for h in hits),
                            default=0.0)
            seen = {(h.get("path"), h.get("line")) for h in hits}
            for h in hits:
                if h.get("path") in symbol_paths:
                    h["score"] = float(h.get("score", 0)) + 8.0
                    h["symbol_hit"] = True
            for path, sym in symbol_paths.items():
                if (path, sym["line"]) not in seen and not any(
                        h.get("path") == path for h in hits):
                    hits.append({
                        "path": path, "line": sym["line"],
                        "line_start": sym["line"], "line_end": sym["line"],
                        "citation": sym["citation"],
                        "citation_range": f"{path}:{sym['line']}-{sym['line']}",
                        "score": top_score, "snippet": sym["signature"],
                        "symbol_hit": True})
            hits.sort(key=lambda h: (-float(h.get("score", 0)),
                                     str(h.get("path", "")),
                                     int(h.get("line") or 0)))
        return self._cap_per_file(hits, top_k)

    @staticmethod
    def _cap_per_file(hits: list[dict], top_k: int) -> list[dict]:
        """Round-robin by file: every candidate file shows its best hit
        before any file shows a second one."""
        by_file: dict[str, list[dict]] = {}
        order: list[str] = []
        for h in hits:
            path = str(h.get("path", ""))
            if path not in by_file:
                by_file[path] = []
                order.append(path)
            by_file[path].append(h)
        out: list[dict] = []
        depth = 0
        while len(out) < top_k:
            progressed = False
            for path in order:
                if depth < len(by_file[path]) and len(out) < top_k:
                    out.append(by_file[path][depth])
                    progressed = True
            if not progressed:
                break
            depth += 1
        return out

    @staticmethod
    def _normalize_hit(hit: dict) -> dict:
        """Guarantee path:line even from an older CLI (line=None bug)."""
        line = hit.get("line") or hit.get("line_start")
        if isinstance(line, int) and line >= 1 and hit.get("path"):
            hit["line"] = line
            hit.setdefault("line_start", line)
            hit.setdefault("line_end", line)
            hit["citation"] = f"{hit['path']}:{line}"
        return hit

    def _grep(self, query: str, top_k: int) -> list[dict]:
        terms = [t.lower() for t in re.findall(r"\w+", query)]
        scored = []
        for p in self._walk():
            try:
                lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            except OSError:
                continue
            rel = p.relative_to(self.repo).as_posix()
            for i, line in enumerate(lines, 1):
                low = line.lower()
                score = sum(low.count(t) for t in terms)
                if score:
                    scored.append((-score, rel, i, line.strip()[:200]))
        scored.sort()
        hits = [{"path": rel, "line": i, "line_start": i, "line_end": i,
                 "citation": f"{rel}:{i}",
                 "citation_range": f"{rel}:{i}-{i}",
                 "score": -s, "snippet": sn}
                for s, rel, i, sn in scored]
        return self._cap_per_file(hits, top_k)

    def tool_read(self, args: dict) -> dict:
        self._set_repo(args.get("repo"))
        rel = str(args.get("path", "")).replace("\\", "/").lstrip("./")
        if not rel:
            raise ValueError("path is required")
        p = self._safe_path(rel)
        if not p.is_file():
            raise ValueError(f"not found: {rel}")
        if p.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("file too large for bounded read")
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        start = max(1, int(args.get("start_line", 1)))
        end = min(len(lines), int(args.get("end_line", start + 179)), start + 399)
        max_chars = max(500, min(int(args.get("max_chars", MAX_CHARS_DEFAULT)), 20000))
        focus = args.get("focus", args.get("focus_terms"))
        if isinstance(focus, str):
            focus_terms = [t for t in re.split(r"[\s,]+", focus) if t]
        elif isinstance(focus, list):
            focus_terms = [str(t) for t in focus]
        else:
            focus_terms = None
        return self.mem.read(rel, lines, start, end, max_chars,
                             focus_terms=focus_terms or None,
                             context_lines=int(args.get("context_lines", 2)))

    def tool_symbol(self, args: dict) -> dict:
        self._set_repo(args.get("repo"))
        name = str(args.get("name", args.get("symbol", ""))).strip()
        if not name:
            raise ValueError("name is required")
        total = self._ensure_symbols()
        hits = self.symbols.lookup(name, int(args.get("limit", 20)))
        return {"engine": "symbols-sqlite (linear regex)",
                "name": name, "symbols_indexed": total, "hits": hits}

    def tool_status(self, args: dict) -> dict:
        return {"repo": str(self.repo), "indexed": self.indexed,
                "engine": self.engine, "symbols_indexed": self.symbols.count,
                "session": self.mem.status()}

    # -- MCP / JSON-RPC ----------------------------------------------
    TOOLS = [
        {"name": "hpsi_index", "description": "Index the local repo (real v1 CLI when present) and build the symbols table.",
         "inputSchema": {"type": "object", "properties": {
             "repo": {"type": "string"}, "symbols": {"type": "boolean"}}}},
        {"name": "hpsi_query", "description": "Query local index; returns bounded redacted hits with path:line.",
         "inputSchema": {"type": "object", "required": ["query"], "properties": {
             "repo": {"type": "string"}, "query": {"type": "string"},
             "top_k": {"type": "integer"}, "max_chars": {"type": "integer"}}}},
        {"name": "hpsi_read", "description": "Read a slice; focus=JIT retain matching lines +/- context (omitted lines expandable by reading without focus); [covered] stub if already delivered; difflib delta + [superseded] marker if edited.",
         "inputSchema": {"type": "object", "required": ["path"], "properties": {
             "repo": {"type": "string"}, "path": {"type": "string"},
             "start_line": {"type": "integer"}, "end_line": {"type": "integer"},
             "max_chars": {"type": "integer"},
             "focus": {"type": ["string", "array"]},
             "context_lines": {"type": "integer"}}}},
        {"name": "hpsi_symbol", "description": "Where is a symbol defined? SQLite symbols table (linear regex), returns path:line citations.",
         "inputSchema": {"type": "object", "required": ["name"], "properties": {
             "repo": {"type": "string"}, "name": {"type": "string"},
             "limit": {"type": "integer"}}}},
        {"name": "hpsi_status", "description": "Session status: reads, stub/jit/expanded/superseded hits, slices vs LRU cap, re_read_rate, engine, symbols.",
         "inputSchema": {"type": "object", "properties": {}}},
    ]

    def handle(self, msg: dict) -> dict | None:
        method = msg.get("method", "")
        mid = msg.get("id")
        if method.startswith("notifications/"):
            return None
        try:
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05",
                          "capabilities": {"tools": {}},
                          "serverInfo": {"name": "hpsi-mcp", "version": "0.2.0"}}
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.TOOLS}
            elif method == "tools/call":
                params = msg.get("params") or {}
                name, args = params.get("name"), params.get("arguments") or {}
                fn = {"hpsi_index": self.tool_index, "hpsi_query": self.tool_query,
                      "hpsi_read": self.tool_read, "hpsi_symbol": self.tool_symbol,
                      "hpsi_status": self.tool_status}.get(name)
                if fn is None:
                    raise ValueError(f"unknown tool: {name}")
                payload = fn(args)
                result = {"content": [{"type": "text",
                                       "text": json.dumps(payload, ensure_ascii=False)}],
                          "isError": False}
            else:
                return {"jsonrpc": "2.0", "id": mid,
                        "error": {"code": -32601, "message": f"method not found: {method}"}}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": f"error: {exc}"}],
                      "isError": True}
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def serve(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            resp = self.handle(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    repo = None
    if "--repo" in argv:
        i = argv.index("--repo")
        repo = argv[i + 1] if i + 1 < len(argv) else None
    HpsiMcp(repo).serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
