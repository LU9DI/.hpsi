#!/usr/bin/env python3
"""HPSI v1 local CLI: index/query/redact/proxy.

Standard library only. Indexing and querying are local; the only network
traffic is the proxy upstream explicitly configured by the user.

P0 indexing properties:
- incremental: unchanged files (mtime_ns + size, confirmed by SHA-256 when
  stat data changes) are reused instead of rebuilding the whole index;
- SQLite FTS5 candidate retrieval with a bounded candidate set;
- .gitignore rules are respected;
- symlinks are never indexed and files are opened with O_NOFOLLOW
  where available;
- secrets are redacted before text is persisted in SQLite/FTS5/WAL;
  pre-v2 indexes are purged once (secure_delete + checkpoint + VACUUM);
- files above a configurable size limit are skipped;
- query candidates are freshness-checked, so edited/deleted source is not
  served as current.
"""
import argparse
import errno
import fnmatch
import hashlib
import json
import os
import re
import sqlite3
import stat as stat_mod
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath

MAX_BODY = 1 << 20
MAX_RESPONSE = 4 << 20
PROXY_TIMEOUT = 30
MAX_FILE_BYTES = 1 << 20
MAX_TOP_K = 50
CHUNK_LINES = 40
EXTENSIONS = {".py", ".md", ".txt", ".js", ".ts", ".json", ".toml"}
SKIP_DIRS = {".git", ".hpsi-v1", "__pycache__", "node_modules", ".venv", "venv"}

_SENSITIVE = re.compile(
    r"(?i)(api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|"
    r"(?:^|[_-])token(?:$|[_-])|secret|password|passwd|authorization|"
    r"credential|cookie|jwt|session|bearer|dsn|connection[_-]?string|"
    r"(?:^|[_-])auth(?:$|[_-]))"
)
_CAMEL_SENSITIVE = re.compile(r"[a-z](?:Key|Token)$")

# Cheap lowercase substring pre-filter: every secret pattern contains at least
# one of these markers, avoiding regex scans on clean text.
_SECRET_MARKERS = (
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "auth",
    "credential",
    "cookie",
    "jwt",
    "session",
    "bearer",
    "dsn",
    "connection",
    "eyj",
    "sk-",
    "akia",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "xox",
    "private key",
)

_COOKIE_RE = re.compile(r"(?im)^(\s*(?:set-)?cookie\s*:\s*).+$")
_BEARER_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])Bearer\s+\S+")
_JWT_RE = re.compile(
    r"\beyJ[A-Za-z0-9_-]{1,512}\.[A-Za-z0-9_-]{1,512}\.[A-Za-z0-9_-]{1,512}\b"
)
_TOKEN_SPACE_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])(token\s+)\S+")

# Bounded, non-duplicated keyword pattern with identifier lookbehinds so
# technical names like per_token or monkey stay intact while secret assignments
# are redacted fail-closed in linear time.
_KEYWORD = (
    r"(?:api[_-]?key|access[_-]?key|private[_-]?key|client[_-]?secret|"
    r"(?<![A-Za-z0-9_])(?:(?:access|refresh|auth|api|id|session|bearer|client|csrf|oauth)[_-])?token(?![A-Za-z0-9_])|"
    r"(?-i:(?<=[a-z])Token(?![A-Za-z0-9_]))|"
    r"secret|password|passwd|authorization|credential|cookie|jwt|session|bearer|"
    r"(?<![A-Za-z0-9_])[A-Za-z0-9_-]{1,64}_key(?![A-Za-z0-9_])|"
    r"(?-i:(?<![A-Za-z0-9_])[A-Za-z0-9]{1,64}Key(?![A-Za-z0-9_]))|"
    r"dsn|connection[_-]?string|"
    r"(?<![A-Za-z0-9_])auth(?![A-Za-z0-9_]))"
)
_SECRET = re.compile(
    r"(?i)([\"']?" + _KEYWORD + r"[\"']?[ \t]*[:=][ \t]*)"
    r"(?:\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,;}\]]+)"
)


def _sensitive_key(key):
    text = str(key)
    return bool(
        _SENSITIVE.search(text)
        or text.lower().endswith("_key")
        or _CAMEL_SENSITIVE.search(text)
    )


def _redact_text(text):
    if not text:
        return text
    low = text.lower()
    if not any(marker in low for marker in _SECRET_MARKERS):
        return text
    text = re.sub(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
        "[REDACTED]", text, flags=re.DOTALL)
    text = re.sub(
        r"\b(?:sk-(?:proj-)?[A-Za-z0-9_-]{8,}|AKIA[0-9A-Z]{16}|"
        r"gh[pousr]_[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})\b",
        "[REDACTED]", text)
    text = _COOKIE_RE.sub(r"\1[REDACTED]", text)
    text = _BEARER_RE.sub("Bearer [REDACTED]", text)
    text = _JWT_RE.sub("[REDACTED]", text)
    text = _TOKEN_SPACE_RE.sub(r"\1[REDACTED]", text)
    return _SECRET.sub(lambda match: match.group(1) + '"[REDACTED]"', text)


def _redact_obj(obj):
    if isinstance(obj, dict):
        return {
            key: ("[REDACTED]" if _sensitive_key(key) else _redact_obj(value))
            for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_obj(value) for value in obj]
    if isinstance(obj, str):
        return _redact_text(obj)
    return obj


def _looks_like_json(text):
    stripped = text.strip()
    return len(stripped) >= 2 and (
        (stripped[0] == "{" and stripped[-1] == "}")
        or (stripped[0] == "[" and stripped[-1] == "]")
    )


def redact(text):
    if _looks_like_json(text):
        try:
            return json.dumps(_redact_obj(json.loads(text)), ensure_ascii=False)
        except (ValueError, TypeError):
            pass
    return _redact_text(text)


def _read_chunked(rfile, limit=MAX_BODY):
    """Decode a bounded chunked request body; fail closed on bad framing."""
    body = bytearray()
    while True:
        line = rfile.readline(8192)
        if not line or (len(line) >= 8192 and not line.endswith(b"\n")):
            raise ValueError("bad chunk size line")
        try:
            size = int(line.strip().split(b";", 1)[0], 16)
        except ValueError:
            raise ValueError("bad chunk size") from None
        if size < 0:
            raise ValueError("bad chunk size")
        if size == 0:
            for _ in range(100):
                trailer = rfile.readline(8192)
                if trailer in (b"\r\n", b"\n", b""):
                    break
            else:
                raise ValueError("too many trailers")
            return bytes(body)
        if len(body) + size > limit:
            raise OverflowError("body too large")
        chunk = rfile.read(size)
        if len(chunk) != size:
            raise ValueError("short chunk")
        body += chunk
        if rfile.read(2) != b"\r\n":
            raise ValueError("bad chunk terminator")


# --------------------------------------------------------------------------
# .gitignore (practical subset: comments, negation, dir-only, anchored,
# basename and ** patterns; later rules win)
# --------------------------------------------------------------------------

def _load_gitignore(directory, base_rel):
    rules = []
    try:
        lines = (directory / ".gitignore").read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines()
    except OSError:
        return rules
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        dir_only = line.endswith("/")
        pattern = line.strip("/")
        if not pattern:
            continue
        anchored = "/" in pattern or line.startswith("/")
        rules.append((base_rel, pattern, negated, dir_only, anchored))
    return rules


def _rule_matches(rule, rel, is_dir):
    base, pattern, _negated, dir_only, anchored = rule
    if base:
        if rel == base:
            return False
        if not rel.startswith(base + "/"):
            return False
        sub = rel[len(base) + 1:]
    else:
        sub = rel
    parts = sub.split("/")
    if dir_only and not is_dir and len(parts) < 2:
        return False
    if anchored:
        if fnmatch.fnmatchcase(sub, pattern):
            return True
        # A matched directory ignores everything below it.
        return any(
            fnmatch.fnmatchcase("/".join(parts[:i]), pattern)
            for i in range(1, len(parts))
        )
    # Basename pattern: matches any path segment (a matched directory
    # segment ignores the subtree below it).
    return any(fnmatch.fnmatchcase(part, pattern) for part in parts)


def _ignored(rules, rel, is_dir):
    ignored = False
    for rule in rules:
        if _rule_matches(rule, rel, is_dir):
            ignored = not rule[2]
    return ignored


# --------------------------------------------------------------------------
# Index storage
# --------------------------------------------------------------------------

def _connect(repo):
    root = Path(repo).expanduser().resolve()
    directory = root / ".hpsi-v1"
    directory.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(directory / "index.db", timeout=30.0)
    # Conservative PRAGMAs tuned for 4 GB RAM + HDD hosts.
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA secure_delete=ON")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-8192")
    conn.execute("PRAGMA mmap_size=0")
    columns = [row[1] for row in conn.execute("PRAGMA table_info(chunks)")]
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    schema_ok = columns == ["id", "path", "line_start", "line_end", "text", "hash"]
    if columns and (not schema_ok or version < 2):
        # Pre-v2 indexes may persist unredacted secrets in chunks/FTS/WAL.
        # Purge once, fail-closed; the next index() rebuilds redacted text.
        conn.executescript(
            "DROP TABLE IF EXISTS chunks_fts;"
            "DROP TABLE IF EXISTS chunks;"
            "DROP TABLE IF EXISTS files;"
        )
        columns = []
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS files(
            path TEXT PRIMARY KEY,
            mtime_ns INTEGER NOT NULL,
            size INTEGER NOT NULL,
            sha256 TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks(
            id INTEGER PRIMARY KEY,
            path TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            text TEXT NOT NULL,
            hash TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, path);
        """
    )
    if version < 2:
        conn.execute("PRAGMA user_version=2")
        conn.commit()
        # Reclaim pages that held pre-v2 text; best-effort on WAL files.
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.execute("VACUUM")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except sqlite3.Error:
            pass
    return root, conn


def db(repo):
    """Backward-compatible helper returning the SQLite connection."""
    return _connect(repo)[1]


def _inside(root, path):
    try:
        path.resolve().relative_to(root)
        return True
    except (OSError, ValueError):
        return False


def _open_nofollow(root, path):
    """Open a regular file inside root without following symlinks."""
    if not _inside(root, path):
        raise OSError(errno.ELOOP, "path escapes repository root", str(path))
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if nofollow:
        fd = os.open(path, flags | nofollow)
        try:
            st = os.fstat(fd)
            if not stat_mod.S_ISREG(st.st_mode):
                raise OSError(errno.EINVAL, "not a regular file", str(path))
            return os.fdopen(fd, "rb")
        except BaseException:
            os.close(fd)
            raise
    # Safe fallback when O_NOFOLLOW is unavailable (e.g. Windows).
    if path.is_symlink():
        raise OSError(errno.ELOOP, "symlink rejected", str(path))
    resolved = path.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError:
        raise OSError(errno.ELOOP, "path escapes repository root", str(path)) from None
    st = os.lstat(path)
    if not stat_mod.S_ISREG(st.st_mode):
        raise OSError(errno.EINVAL, "not a regular file", str(path))
    return open(resolved, "rb")


def _remove_file(conn, rel):
    ids = [row[0] for row in conn.execute(
        "SELECT id FROM chunks WHERE path=?", (rel,)
    )]
    conn.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in ids])
    conn.execute("DELETE FROM chunks WHERE path=?", (rel,))
    conn.execute("DELETE FROM files WHERE path=?", (rel,))
    return bool(ids)



def _index_one(conn, root, rel, path, stat, max_file_bytes):
    """Index one file. Returns 'reused', 'updated', 'skipped_large' or
    'skipped_binary'."""
    if stat.st_size > max_file_bytes:
        _remove_file(conn, rel)
        return "skipped_large"
    existing = conn.execute(
        "SELECT mtime_ns,size,sha256 FROM files WHERE path=?", (rel,)
    ).fetchone()
    if existing and existing[0] == stat.st_mtime_ns and existing[1] == stat.st_size:
        return "reused"
    try:
        with _open_nofollow(root, path) as handle:
            raw = handle.read(max_file_bytes + 1)
    except OSError as exc:
        _remove_file(conn, rel)
        if exc.errno == errno.ELOOP:
            return "skipped_symlink"
        return "skipped_binary"
    if len(raw) > max_file_bytes:
        _remove_file(conn, rel)
        return "skipped_large"
    if b"\x00" in raw[:8192]:
        _remove_file(conn, rel)
        return "skipped_binary"
    digest = hashlib.sha256(raw).hexdigest()
    if existing and existing[2] == digest:
        conn.execute(
            "UPDATE files SET mtime_ns=?,size=? WHERE path=?",
            (stat.st_mtime_ns, stat.st_size, rel),
        )
        return "reused"
    _remove_file(conn, rel)
    decoded = raw.decode("utf-8", errors="replace")
    lines = decoded.splitlines()
    # Redact before persistence: chunks, FTS5 and WAL only ever see the
    # redacted copy. Keep line alignment; fall back to per-line redaction
    # if a multi-line pattern would change the line count.
    redacted = _redact_text(decoded).splitlines()
    if len(redacted) != len(lines):
        redacted = [_redact_text(line) for line in lines]
    lines = redacted
    for start in range(0, len(lines), CHUNK_LINES):
        end = min(start + CHUNK_LINES, len(lines))
        text = redact("\n".join(lines[start:end]))
        cursor = conn.execute(
            "INSERT INTO chunks(path,line_start,line_end,text,hash) VALUES(?,?,?,?,?)",
            (rel, start + 1, end, text, hashlib.sha256(text.encode()).hexdigest()),
        )
        conn.execute(
            "INSERT INTO chunks_fts(rowid,text,path) VALUES(?,?,?)",
            (cursor.lastrowid, text, rel),
        )
    conn.execute(
        "INSERT OR REPLACE INTO files(path,mtime_ns,size,sha256) VALUES(?,?,?,?)",
        (rel, stat.st_mtime_ns, stat.st_size, digest),
    )
    return "updated"


def index(repo, max_file_bytes=MAX_FILE_BYTES):
    root, conn = _connect(repo)
    if not root.is_dir():
        raise ValueError(f"repo does not exist: {root}")
    max_file_bytes = max(1, int(max_file_bytes))
    seen = set()
    stats = {
        "reused_files": 0,
        "updated_files": 0,
        "removed_files": 0,
        "skipped_large": 0,
        "skipped_binary": 0,
        "skipped_symlink": 0,
        "ignored": 0,
    }
    # Stack of (directory, rel, inherited gitignore rules).
    stack = [(root, "", _load_gitignore(root, ""))]
    with conn:
        while stack:
            directory, rel_dir, rules = stack.pop()
            try:
                entries = sorted(os.scandir(directory), key=lambda e: e.name)
            except OSError:
                continue
            subdirs = []
            for entry in entries:
                rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
                try:
                    is_symlink = entry.is_symlink()
                    is_dir = entry.is_dir(follow_symlinks=False)
                except OSError:
                    continue
                if is_dir or (is_symlink and entry.is_dir(follow_symlinks=True)):
                    if entry.name in SKIP_DIRS:
                        continue
                    if is_symlink and not _inside(root, Path(entry.path)):
                        stats["skipped_symlink"] += 1
                        continue
                    if _ignored(rules, rel, True):
                        stats["ignored"] += 1
                        continue
                    # Never follow directory symlinks: avoids cycles and
                    # keeps the indexed tree inside the repository.
                    if is_symlink:
                        stats["skipped_symlink"] += 1
                        continue
                    subdirs.append((Path(entry.path), rel, rules))
                    continue
                if Path(entry.name).suffix.lower() not in EXTENSIONS:
                    continue
                if _ignored(rules, rel, False):
                    stats["ignored"] += 1
                    continue
                path = Path(entry.path)
                if is_symlink:
                    stats["skipped_symlink"] += 1
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                seen.add(rel)
                result = _index_one(conn, root, rel, path, stat, max_file_bytes)
                if result == "reused":
                    stats["reused_files"] += 1
                elif result == "updated":
                    stats["updated_files"] += 1
                else:
                    stats[result] += 1
            for subdir, rel, inherited in reversed(subdirs):
                stack.append((subdir, rel, inherited + _load_gitignore(subdir, rel)))
        known = {row[0] for row in conn.execute("SELECT path FROM files")}
        for rel in sorted(known - seen):
            _remove_file(conn, rel)
            stats["removed_files"] += 1
    total = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    files = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
    conn.close()
    out = {"indexed_chunks": total, "indexed_files": files, "repo": str(root)}
    out.update(stats)
    print(json.dumps(out, ensure_ascii=False))
    return out


# --------------------------------------------------------------------------
# Query
# --------------------------------------------------------------------------

_QUERY_STOP = {
    "the", "and", "for", "with", "this", "that", "from", "when", "then",
    "into", "are", "was", "were", "has", "have", "not", "but", "all",
    "any", "can", "should", "would", "could", "error", "issue", "using",
    "use", "used", "via", "per", "get", "set", "new", "add", "fix",
    "bug", "code", "file", "files", "line", "lines", "value", "values",
    "return", "returns", "function", "class", "method", "object",
    "objects", "tmp", "test", "tests",
}
_DEF_RE = re.compile(
    r"^\s*(?:async\s+def|def|class|function|func|fn|interface|enum|"
    r"trait|struct|type|module|const|let|var)\s+([A-Za-z_$][\w$]*)")


def _split_identifier(token):
    """camelCase / snake_case / dot.notation / kebab-case -> subterms."""
    parts = []
    for piece in re.split(r"[._\-/]+", token):
        if not piece:
            continue
        parts.extend(
            p for p in re.findall(
                r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", piece)
            if p)
    return parts


def _is_noise(token):
    """Traceback noise: separators, hash/tmp fragments, version tags."""
    low = token.lower()
    if set(token) <= {"_", "-", "."}:
        return True
    if re.fullmatch(r"(?:tmp|temp)[._\-].*", low):
        return True
    # Mixed-case + digit fragment that is not a plain identifier shape
    # (e.g. Fm6yiwvARV from a temp dir) almost never names source code.
    if (len(token) >= 6 and "_" not in token
            and re.search(r"\d[a-z]+[A-Z]{2,}", token)):
        return True
    return False


def _query_terms(q):
    """Weighted query terms: exact identifier > subterm > plain word.

    Returns {term_lower: weight}. FTS matching stays OR (never a rigid
    AND that zeroes the search when one word is absent from the file);
    the weights only steer re-ranking, exact hits weighing most.
    """
    weights = {}

    def add(term, weight):
        term = term.lower()
        if len(term) < 3 or term in _QUERY_STOP:
            return
        if weights.get(term, 0) < weight:
            weights[term] = weight

    for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*(?:[.\-][A-Za-z_][A-Za-z0-9_]*)*", q):
        if _is_noise(token):
            continue
        exact = token.lower()
        is_ident = ("_" in token or "." in token or "-" in token
                    or any(c.isupper() for c in token[1:]))
        add(exact, 4.0 if is_ident else 1.5)
        for part in _split_identifier(token):
            if part.lower() != exact:
                add(part, 1.0)
    # Keep the strongest terms; subterms of rare identifiers survive
    # because their exact form already claimed a high weight slot.
    ranked = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    return dict(ranked[:32])


def _path_terms(path):
    terms = set()
    for segment in path.lower().split("/"):
        stem = segment.rsplit(".", 1)[0]
        terms.add(stem)
        terms.update(p.lower() for p in _split_identifier(stem))
    return terms


def _best_match_line(text, chunk_start, weights):
    """Exact line with the strongest weighted term coverage in a chunk."""
    best_index, best_score = 0, -1.0
    lines = text.splitlines() or [""]
    for i, line in enumerate(lines):
        low = line.lower()
        score = sum(w for term, w in weights.items() if term in low)
        if _DEF_RE.match(line):
            score *= 1.5
        if score > best_score:
            best_index, best_score = i, score
    return chunk_start + best_index, best_index, lines


def _snippet(text, terms, limit=320):
    """Match line +- 1 context line: many candidates fit a small
    max_chars budget instead of one 40-line block eating it. Context on
    both sides, so a redacted secret just above the match stays visible
    as [REDACTED] instead of silently vanishing from the snippet."""
    weights = terms if isinstance(terms, dict) else {t: 1.0 for t in terms}
    _line, index, lines = _best_match_line(text, 1, weights)
    snippet = "\n".join(lines[max(0, index - 1):index + 2])
    return redact(snippet[:limit])


def _candidate_fresh(conn, root, rel, max_file_bytes=MAX_FILE_BYTES):
    """Return True when the indexed copy still matches the file on disk.

    Edited/deleted/ignored-now files are refreshed or removed and reported
    stale, so the caller re-queries instead of serving old text.
    """
    row = conn.execute(
        "SELECT mtime_ns,size,sha256 FROM files WHERE path=?", (rel,)
    ).fetchone()
    if row is None:
        return False
    path = root / PurePosixPath(rel)
    if path.is_symlink() or not _inside(root, path) or not path.is_file():
        with conn:
            _remove_file(conn, rel)
        return False
    try:
        stat = path.stat()
    except OSError:
        with conn:
            _remove_file(conn, rel)
        return False
    if stat.st_mtime_ns == row[0] and stat.st_size == row[1]:
        return True
    with conn:
        result = _index_one(conn, root, rel, path, stat, max_file_bytes)
    # 'reused' means only stat metadata changed and SHA-256 confirmed the
    # content; anything else means the candidate text may be stale.
    return result == "reused"


def query(repo, q, top=5):
    root, conn = _connect(repo)
    top = max(1, min(int(top), MAX_TOP_K))
    weights = _query_terms(q)
    if not weights:
        print("[]")
        conn.close()
        return []
    terms = list(weights)
    # OR, never AND: one absent word must not zero the whole search.
    match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
    candidate_limit = min(max(top * 40, 200), 1000)
    wants_test = bool(re.search(r"\btests?\b", q.lower()))
    wants_docs = bool(re.search(r"\b(docs?|documentation|readme)\b", q.lower()))
    results = []
    for _attempt in range(2):
        rows = conn.execute(
            """
            SELECT c.path,c.line_start,c.line_end,c.text,bm25(chunks_fts)
            FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts) ASC, c.path ASC, c.line_start ASC
            LIMIT ?
            """,
            (match, candidate_limit),
        ).fetchall()
        fresh_rows = []
        stale_paths = set()
        checked = {}
        for path, line, line_end, text, rank in rows:
            # Never emit a hit without real 1-indexed line numbers:
            # consumers cite path:line, and line=None blinds the model.
            try:
                line = int(line)
                line_end = int(line_end)
            except (TypeError, ValueError):
                continue
            if line < 1 or line_end < line:
                continue
            if path not in checked:
                checked[path] = _candidate_fresh(conn, root, path)
            if checked[path]:
                fresh_rows.append((path, line, line_end, text, rank))
            else:
                stale_paths.add(path)
        if stale_paths and _attempt == 0:
            continue  # refreshed/removed above; re-query once
        # Re-rank per file, not per loose chunk: BM25 over 40-line
        # chunks dilutes the right file, so aggregate chunk scores,
        # distinct-term coverage, path/filename and symbol-definition
        # hits at file level (stdlib only, no embeddings).
        per_file = {}
        for path, line, line_end, text, rank in fresh_rows:
            low = text.lower()
            covered = {t for t in terms if t in low}
            coverage = sum(weights[t] for t in covered)
            path_terms = _path_terms(path)
            basename = path.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
            path_bonus = sum(
                (6.0 if t == basename else 3.0)
                for t in terms if t in path_terms)
            symbol_bonus = 0.0
            for chunk_line in text.splitlines():
                m = _DEF_RE.match(chunk_line)
                if m and m.group(1).lower() in weights:
                    symbol_bonus = max(
                        symbol_bonus, 8.0 * weights[m.group(1).lower()] / 4.0)
            penalty = 0.0
            suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
            if suffix in ("md", "txt") and not wants_docs:
                penalty += 4.0
            segments = path.lower().split("/")
            if not wants_test and any(
                    s in ("test", "tests", "testing", "conftest.py")
                    or s.startswith("test_") for s in segments):
                penalty += 4.0
            chunk_score = (float(-rank) + 2.0 * coverage + path_bonus
                           + symbol_bonus - penalty)
            entry = per_file.setdefault(
                path, {"chunks": [], "covered": set(), "path_bonus": path_bonus,
                       "symbol_bonus": symbol_bonus, "penalty": penalty})
            entry["chunks"].append((chunk_score, line, line_end, text))
            entry["covered"] |= covered
        files = []
        for path, entry in per_file.items():
            chunks = sorted(entry["chunks"], key=lambda c: (-c[0], c[1]))
            file_coverage = sum(weights[t] for t in entry["covered"])
            file_score = (chunks[0][0]
                          + 0.3 * sum(c[0] for c in chunks[1:3])
                          + 2.0 * file_coverage)
            files.append((file_score, path, chunks))
        files.sort(key=lambda item: (-item[0], item[1]))
        # Per-file cap: best chunk of every candidate file first, then
        # second chunks, etc. One big file cannot swallow the top-k.
        selected = []
        depth = 0
        while len(selected) < top:
            progressed = False
            for file_score, path, chunks in files:
                if depth < len(chunks) and len(selected) < top:
                    selected.append((file_score, path, chunks[depth]))
                    progressed = True
            if not progressed:
                break
            depth += 1
        results = []
        for file_score, path, (_chunk_score, line, line_end, text) in selected:
            match_line, index, lines = _best_match_line(text, line, weights)
            snippet_start = max(line, match_line - 1)
            snippet_end = min(line_end, match_line + 1)
            snippet = redact(
                "\n".join(lines[max(0, index - 1):index + 2])[:320])
            results.append({
                "path": path,
                "line": match_line,
                "line_start": match_line,
                "line_end": snippet_end,
                "chunk_line_start": line,
                "chunk_line_end": line_end,
                "citation": f"{path}:{match_line}",
                "citation_range": f"{path}:{snippet_start}-{snippet_end}",
                "score": round(file_score, 6),
                "snippet": snippet,
            })
        break
    conn.close()
    print(json.dumps(results, ensure_ascii=False))
    return results


# --------------------------------------------------------------------------
# Proxy (P1: threaded server, streamed upstream response so the
# first token reaches the client without waiting for the full body)
# --------------------------------------------------------------------------

def _forward_auth_headers(headers):
    out = {}
    for name in ("Authorization", "X-Api-Key"):
        value = headers.get(name)
        if value and len(value) <= 8192 and not any(
            ord(char) < 32 or ord(char) == 127 for char in value
        ):
            out[name] = value
    return out


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse 3xx: never forward Authorization/X-Api-Key to a redirect
    target chosen by the upstream response."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def proxy(port, upstream, serve=True):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def _send_json(self, status, data):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _reject(self, status, data):
            self._send_json(status, data)
            try:
                self.connection.shutdown(1)
                self.connection.settimeout(0.3)
                while self.connection.recv(4096):
                    pass
            except OSError:
                pass

        def do_POST(self):
            if "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                if self.headers.get("Content-Length") is not None:
                    self._reject(400, b'{"error":"ambiguous body framing"}')
                    return
                try:
                    raw = _read_chunked(self.rfile)
                except OverflowError:
                    self._reject(413, b'{"error":"body too large"}')
                    return
                except Exception:
                    self._reject(400, b'{"error":"bad chunked body"}')
                    return
            else:
                try:
                    length = int(self.headers.get("Content-Length", 0))
                except ValueError:
                    length = -1
                if length < 0 or length > MAX_BODY:
                    self._reject(413, b'{"error":"body too large"}')
                    return
                raw = self.rfile.read(length)
            body = redact(raw.decode(errors="ignore")).encode()
            headers = {"Content-Type": "application/json"}
            headers.update(_forward_auth_headers(self.headers))
            request = urllib.request.Request(
                upstream + self.path, data=body, headers=headers
            )
            try:
                response = _OPENER.open(request, timeout=PROXY_TIMEOUT)
            except Exception as exc:
                # Includes refused 3xx redirects (HTTPError): auth
                # headers are never replayed to a redirect target.
                self._send_json(
                    502, json.dumps({"error": str(exc)}).encode())
                self.close_connection = True
                return
            with response:
                declared = response.headers.get("Content-Length")
                try:
                    declared = int(declared) if declared else None
                except ValueError:
                    declared = None
                if declared is not None and declared > MAX_RESPONSE:
                    self._send_json(
                        502, b'{"error":"upstream response too large"}')
                    self.close_connection = True
                    return
                # Stream chunked, flushing every chunk: TTFT is the
                # upstream's first chunk, not its full body.
                self.send_response(response.status)
                ctype = response.headers.get("Content-Type")
                if ctype and not any(ord(c) < 32 or ord(c) == 127
                                     for c in ctype):
                    self.send_header("Content-Type", ctype)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                sent = 0
                try:
                    while True:
                        chunk = response.read1(65536) \
                            if hasattr(response, "read1") \
                            else response.read(65536)
                        if not chunk:
                            break
                        sent += len(chunk)
                        if sent > MAX_RESPONSE:
                            # Cap busted mid-stream: status already
                            # sent, so abort instead of truncating
                            # silently into a valid-looking body.
                            self.close_connection = True
                            return
                        self.wfile.write(
                            f"{len(chunk):x}\r\n".encode()
                            + chunk + b"\r\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                except (OSError, ValueError):
                    self.close_connection = True
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True  # a slow upstream never blocks others
    print(f"HPSI proxy localhost:{server.server_port} -> {upstream} (redaction on)")
    if serve:
        server.serve_forever()
    return server


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError, OSError):
        pass
    parser = argparse.ArgumentParser(prog="hpsi")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("index")
    p.add_argument("repo")
    p.add_argument("--max-file-bytes", type=int, default=MAX_FILE_BYTES)
    p = sub.add_parser("query")
    p.add_argument("repo")
    p.add_argument("q")
    p.add_argument("--top-k", type=int, default=5)
    p = sub.add_parser("redact")
    p.add_argument("text")
    p = sub.add_parser("proxy")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--upstream", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "index":
        index(args.repo, args.max_file_bytes)
    elif args.cmd == "query":
        query(args.repo, args.q, args.top_k)
    elif args.cmd == "redact":
        print(redact(args.text))
    else:
        proxy(args.port, args.upstream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
