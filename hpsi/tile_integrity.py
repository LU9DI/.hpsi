"""Streaming tile-integrity verifier with a Merkle root (HPSI, opt-in).

LOCAL STAGING SLICE (night24) -- not wired into any default path.

Why: HPSI containers are meant to be installed straight from a remote
host (e.g. GitHub) and used without decompressing everything.  Before
trusting such a container the runtime must be able to verify it
*without* loading it into RAM, and -- when one tile is corrupt or a
download was truncated -- re-fetch only that tile instead of the whole
multi-GB container.  No queued/merged slice covers integrity
verification (encode checkpoint/container assembly build the container;
nothing verifies it on the receiving side).

Design, all fail-closed and bounded:
  * Opt-in: every entry point raises unless ``enabled=True``.
  * Payloads are hashed chunk by chunk; any single chunk larger than
    ``max_chunk_bytes`` is rejected, so a caller cannot accidentally
    hand over a dense in-RAM tile.  Peak payload memory is one chunk.
  * Leaf hash binds tile id + length + payload digest (domain
    separated), so tiles cannot be swapped, truncated or renamed
    without changing the root.
  * The Merkle tree is built incrementally with an O(log n) stack of
    hashes (odd nodes promoted unchanged); ``inclusion_proof`` lets a
    receiver check one re-downloaded tile against the root alone.
  * Verification collects corrupt/missing tile ids (or raises on the
    first mismatch with ``fail_fast=True``) and ``redownload_plan``
    turns that into the exact byte count to re-fetch.
  * Manifest (de)serialization re-derives the root from the records
    and rejects any mismatch: a tampered manifest fails closed.

Stdlib only.  Exact SHA-256; no quality/latency/model claim.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional, Sequence, Tuple

__all__ = [
    "IntegrityError",
    "TileRecord",
    "Manifest",
    "VerifyReport",
    "ManifestBuilder",
    "verify_tiles",
    "inclusion_proof",
    "verify_proof",
    "redownload_plan",
    "manifest_to_dict",
    "manifest_from_dict",
    "manifest_to_canonical_json",
]

_LEAF_DOMAIN = b"HPSI-LEAF-v1\x00"
_NODE_DOMAIN = b"HPSI-NODE-v1\x00"
_EMPTY_DOMAIN = b"HPSI-EMPTY-v1\x00"
_VERSION = 1
_MAX_TILE_ID_LEN = 512


class IntegrityError(ValueError):
    """Raised on any integrity/validation failure (fail-closed)."""


def _require_enabled(enabled: bool) -> None:
    if enabled is not True:
        raise IntegrityError("tile integrity is opt-in: pass enabled=True")


def _check_tile_id(tile_id: object) -> str:
    if not isinstance(tile_id, str) or not tile_id:
        raise IntegrityError("tile_id must be a non-empty str")
    if len(tile_id) > _MAX_TILE_ID_LEN or "\x00" in tile_id:
        raise IntegrityError("tile_id too long or contains NUL")
    return tile_id


def _check_hex64(value: object, what: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise IntegrityError(f"{what} must be 64 lowercase hex chars")
    return value


def _check_positive_int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise IntegrityError(f"{what} must be a positive int")
    return value


@dataclass(frozen=True)
class TileRecord:
    tile_id: str
    length: int
    sha256: str  # hex digest of the raw payload

    def __post_init__(self) -> None:
        _check_tile_id(self.tile_id)
        if isinstance(self.length, bool) or not isinstance(self.length, int) or self.length < 0:
            raise IntegrityError("length must be a non-negative int")
        _check_hex64(self.sha256, "sha256")


@dataclass(frozen=True)
class Manifest:
    records: Tuple[TileRecord, ...]
    merkle_root: str
    total_bytes: int

    def __post_init__(self) -> None:
        _check_hex64(self.merkle_root, "merkle_root")
        ids = [r.tile_id for r in self.records]
        if len(set(ids)) != len(ids):
            raise IntegrityError("duplicate tile_id in manifest")
        if self.total_bytes != sum(r.length for r in self.records):
            raise IntegrityError("total_bytes does not match records")
        if _root_from_records(self.records) != self.merkle_root:
            raise IntegrityError("merkle_root does not match records")


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    checked_tiles: int
    corrupt_ids: Tuple[str, ...]
    missing_ids: Tuple[str, ...]
    extra_ids: Tuple[str, ...]


def _leaf_hash(record: TileRecord) -> bytes:
    h = hashlib.sha256()
    h.update(_LEAF_DOMAIN)
    h.update(record.tile_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(record.length.to_bytes(8, "little"))
    h.update(bytes.fromhex(record.sha256))
    return h.digest()


def _node_hash(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(_NODE_DOMAIN + left + right).digest()


def _empty_root() -> str:
    return hashlib.sha256(_EMPTY_DOMAIN).hexdigest()


def _root_from_records(records: Sequence[TileRecord]) -> str:
    if not records:
        return _empty_root()
    level = [_leaf_hash(r) for r in records]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level) - 1, 2):
            nxt.append(_node_hash(level[i], level[i + 1]))
        if len(level) % 2:
            nxt.append(level[-1])  # odd node promoted unchanged
        level = nxt
    return level[0].hex()


def _hash_chunks(
    chunks: Iterable[bytes],
    max_chunk_bytes: int,
    max_tile_bytes: Optional[int],
) -> Tuple[int, str]:
    """Stream-hash one tile; never joins chunks. Returns (length, hex)."""
    h = hashlib.sha256()
    total = 0
    for chunk in chunks:
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise IntegrityError("chunks must be bytes-like")
        n = len(chunk)
        if n > max_chunk_bytes:
            raise IntegrityError(
                f"chunk of {n} B exceeds max_chunk_bytes={max_chunk_bytes}; "
                "stream the tile instead of handing over a dense buffer"
            )
        total += n
        if max_tile_bytes is not None and total > max_tile_bytes:
            raise IntegrityError("tile exceeds max_tile_bytes")
        h.update(chunk)
    return total, h.hexdigest()


class ManifestBuilder:
    """Incrementally build a Manifest, O(log n) hashes of tree state.

    Records are retained by default (small metadata, needed to localize
    corruption); pass ``retain_records=False`` for a root-only builder
    whose ``finalize`` returns ``(merkle_root, tile_count, total_bytes)``
    via :meth:`finalize_root`.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        max_chunk_bytes: int = 1 << 20,
        max_tiles: int = 1_000_000,
        max_tile_bytes: Optional[int] = None,
        retain_records: bool = True,
    ) -> None:
        _require_enabled(enabled)
        self._max_chunk = _check_positive_int(max_chunk_bytes, "max_chunk_bytes")
        self._max_tiles = _check_positive_int(max_tiles, "max_tiles")
        if max_tile_bytes is not None:
            _check_positive_int(max_tile_bytes, "max_tile_bytes")
        self._max_tile_bytes = max_tile_bytes
        self._retain = bool(retain_records)
        self._records: list = []
        self._seen: set = set()
        self._stack: list = []  # [(height, hash_bytes)], strictly decreasing heights
        self._count = 0
        self._total = 0
        self._finalized = False

    @property
    def tile_count(self) -> int:
        return self._count

    @property
    def stack_depth(self) -> int:
        return len(self._stack)

    def add_tile(self, tile_id: str, chunks: Iterable[bytes]) -> TileRecord:
        """Hash and append one tile. On any failure nothing mutates."""
        if self._finalized:
            raise IntegrityError("builder already finalized")
        _check_tile_id(tile_id)
        if tile_id in self._seen:
            raise IntegrityError(f"duplicate tile_id: {tile_id!r}")
        if self._count >= self._max_tiles:
            raise IntegrityError("max_tiles exceeded")
        # Hash first; only mutate state after the whole tile succeeds.
        length, digest = _hash_chunks(chunks, self._max_chunk, self._max_tile_bytes)
        record = TileRecord(tile_id=tile_id, length=length, sha256=digest)
        carry, height = _leaf_hash(record), 0
        while self._stack and self._stack[-1][0] == height:
            _, left = self._stack.pop()
            carry = _node_hash(left, carry)
            height += 1
        self._stack.append((height, carry))
        self._seen.add(tile_id)
        if self._retain:
            self._records.append(record)
        self._count += 1
        self._total += length
        return record

    def _root(self) -> str:
        if self._count == 0:
            return _empty_root()
        result = self._stack[-1][1]
        for _, left in reversed(self._stack[:-1]):
            result = _node_hash(left, result)
        return result.hex()

    def finalize(self) -> Manifest:
        if not self._retain:
            raise IntegrityError("retain_records=False: use finalize_root()")
        self._finalized = True
        return Manifest(
            records=tuple(self._records),
            merkle_root=self._root(),
            total_bytes=self._total,
        )

    def finalize_root(self) -> Tuple[str, int, int]:
        self._finalized = True
        return self._root(), self._count, self._total


def verify_tiles(
    manifest: Manifest,
    source: "Mapping[str, Iterable[bytes]] | Callable[[str], Optional[Iterable[bytes]]]",
    *,
    enabled: bool = False,
    max_chunk_bytes: int = 1 << 20,
    fail_fast: bool = False,
) -> VerifyReport:
    """Stream-verify every manifest tile against ``source``.

    ``source`` is a mapping tile_id -> chunks, or a callable returning
    chunks (or None if absent).  Corrupt = present but length/digest
    mismatch.  Extra ids are only detectable for mapping sources.
    """
    _require_enabled(enabled)
    if not isinstance(manifest, Manifest):
        raise IntegrityError("manifest must be a Manifest")
    _check_positive_int(max_chunk_bytes, "max_chunk_bytes")
    get = source.get if isinstance(source, Mapping) else source
    if not callable(get):
        raise IntegrityError("source must be a mapping or callable")
    corrupt, missing = [], []
    for record in manifest.records:
        chunks = get(record.tile_id)
        if chunks is None:
            if fail_fast:
                raise IntegrityError(f"missing tile: {record.tile_id!r}")
            missing.append(record.tile_id)
            continue
        length, digest = _hash_chunks(chunks, max_chunk_bytes, None)
        if length != record.length or digest != record.sha256:
            if fail_fast:
                raise IntegrityError(f"corrupt tile: {record.tile_id!r}")
            corrupt.append(record.tile_id)
    extra: Tuple[str, ...] = ()
    if isinstance(source, Mapping):
        known = {r.tile_id for r in manifest.records}
        extra = tuple(sorted(k for k in source if k not in known))
    return VerifyReport(
        ok=not corrupt and not missing and not extra,
        checked_tiles=len(manifest.records),
        corrupt_ids=tuple(corrupt),
        missing_ids=tuple(missing),
        extra_ids=extra,
    )


# A proof step is ("L", hex) sibling on the left, ("R", hex) sibling on
# the right, or ("P", None) this node was promoted (odd, no sibling).
ProofStep = Tuple[str, Optional[str]]


def inclusion_proof(
    manifest: Manifest, tile_id: str, *, enabled: bool = False
) -> Tuple[ProofStep, ...]:
    """Proof that ``tile_id`` is in ``manifest`` (metadata only, O(n)
    hashes, zero payload bytes read)."""
    _require_enabled(enabled)
    index = next((i for i, r in enumerate(manifest.records) if r.tile_id == tile_id), None)
    if index is None:
        raise IntegrityError(f"tile_id not in manifest: {tile_id!r}")
    level = [_leaf_hash(r) for r in manifest.records]
    steps = []
    idx = index
    while len(level) > 1:
        if idx == len(level) - 1 and len(level) % 2:
            steps.append(("P", None))
        elif idx % 2 == 0:
            steps.append(("R", level[idx + 1].hex()))
        else:
            steps.append(("L", level[idx - 1].hex()))
        nxt = [
            _node_hash(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)
        ]
        if len(level) % 2:
            nxt.append(level[-1])
        level, idx = nxt, idx // 2
    return tuple(steps)


def verify_proof(
    merkle_root: str,
    record: TileRecord,
    proof: Sequence[ProofStep],
    *,
    enabled: bool = False,
) -> bool:
    """Check one tile record against a root alone. False on any mismatch
    (including malformed proof steps); never raises for bad proofs."""
    _require_enabled(enabled)
    _check_hex64(merkle_root, "merkle_root")
    if not isinstance(record, TileRecord):
        raise IntegrityError("record must be a TileRecord")
    node = _leaf_hash(record)
    for step in proof:
        if not (isinstance(step, tuple) and len(step) == 2):
            return False
        side, sibling = step
        if side == "P" and sibling is None:
            continue
        if side not in ("L", "R"):
            return False
        try:
            _check_hex64(sibling, "proof sibling")
        except IntegrityError:
            return False
        sib = bytes.fromhex(sibling)  # type: ignore[arg-type]
        node = _node_hash(sib, node) if side == "L" else _node_hash(node, sib)
    return node.hex() == merkle_root


def redownload_plan(manifest: Manifest, report: VerifyReport) -> dict:
    """Exact re-fetch set/bytes for corrupt+missing tiles."""
    wanted = set(report.corrupt_ids) | set(report.missing_ids)
    tiles = [r for r in manifest.records if r.tile_id in wanted]
    refetch = sum(r.length for r in tiles)
    return {
        "tile_ids": [r.tile_id for r in tiles],
        "refetch_bytes": refetch,
        "total_bytes": manifest.total_bytes,
        "saved_bytes": manifest.total_bytes - refetch,
    }


def manifest_to_dict(manifest: Manifest) -> dict:
    return {
        "version": _VERSION,
        "merkle_root": manifest.merkle_root,
        "total_bytes": manifest.total_bytes,
        "records": [
            {"tile_id": r.tile_id, "length": r.length, "sha256": r.sha256}
            for r in manifest.records
        ],
    }


def manifest_from_dict(data: object, *, enabled: bool = False) -> Manifest:
    """Strict load: unknown/missing keys, bad types or a root that does
    not re-derive from the records all fail closed."""
    _require_enabled(enabled)
    if not isinstance(data, dict) or set(data) != {
        "version", "merkle_root", "total_bytes", "records",
    }:
        raise IntegrityError("manifest dict has wrong keys")
    if data["version"] != _VERSION:
        raise IntegrityError("unsupported manifest version")
    if not isinstance(data["records"], list):
        raise IntegrityError("records must be a list")
    records = []
    for item in data["records"]:
        if not isinstance(item, dict) or set(item) != {"tile_id", "length", "sha256"}:
            raise IntegrityError("record dict has wrong keys")
        records.append(TileRecord(item["tile_id"], item["length"], item["sha256"]))
    if isinstance(data["total_bytes"], bool) or not isinstance(data["total_bytes"], int):
        raise IntegrityError("total_bytes must be an int")
    # Manifest.__post_init__ re-derives root/total and rejects tampering.
    return Manifest(tuple(records), data["merkle_root"], data["total_bytes"])


def manifest_to_canonical_json(manifest: Manifest) -> bytes:
    return json.dumps(
        manifest_to_dict(manifest), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
