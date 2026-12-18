"""Resumable per-tensor encode checkpoint: survive session limits.

The shard-a-shard encode driver (#170) bounds dense residency, but a
real Qwen2.5-7B encode on a free cloud session (the Kaggle path) will
not finish inside one session limit.  Without a checkpoint an
interrupted run restarts from tensor zero and re-encodes everything,
so total progress across sessions is zero.  This module is the opt-in
staging layer between the encode driver and any container writer:

- each encoded tensor payload (``bytes`` from the caller's encoder) is
  written atomically (tmp file + ``os.replace`` + fsync) to a staging
  directory under a hashed filename (tensor names never become paths);
- a JSON manifest (schema ``hpsi-encode-checkpoint/1``) records, per
  tensor, payload SHA-256 and byte count, rewritten atomically after
  every tensor, so a kill at any point loses at most the tensor in
  flight;
- ``run_resumable`` verifies already-recorded payloads by digest
  before skipping them: a resumed run encodes only the remaining
  tensors and the final manifest is byte-identical to an
  uninterrupted run's (deterministic: sorted names, no timestamps).

Fail-closed: corrupt/foreign manifest, manifest names outside the
requested set, missing payload, or digest mismatch all raise by
default (``on_corrupt="reencode"`` opts into re-encoding only the
damaged tensor).  Empty/non-bytes payloads are rejected.  Nothing is
downloaded or published; payloads stay in the caller's staging dir.
Real-model quality/latency gates stay unmeasured.  FINAL_GO BLOCKED.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "hpsi-encode-checkpoint/1"
MANIFEST_NAME = "checkpoint-manifest.json"


class CheckpointError(RuntimeError):
    """Staging state is corrupt or inconsistent; refusing to guess."""


def _payload_filename(name: str) -> str:
    return hashlib.sha256(name.encode("utf-8")).hexdigest() + ".bin"


def _validate_names(names) -> list:
    names = list(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("names must be non-empty and unique")
    for n in names:
        if not isinstance(n, str) or not n or any(ord(c) < 32 for c in n):
            raise ValueError(f"invalid tensor name: {n!r}")
    return names


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


@dataclass
class CheckpointStats:
    encoded: int = 0
    skipped_verified: int = 0
    reencoded_corrupt: int = 0
    bytes_written: int = 0
    order: list = field(default_factory=list)


class EncodeCheckpoint:
    """Staging directory + manifest for one encode job's tensor set."""

    def __init__(self, staging_dir, names):
        self.dir = Path(staging_dir)
        self.names = _validate_names(names)
        self._name_set = set(self.names)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._records = self._load_manifest()

    # -- manifest -----------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.dir / MANIFEST_NAME

    def _load_manifest(self) -> dict:
        if not self.manifest_path.exists():
            return {}
        try:
            doc = json.loads(self.manifest_path.read_text("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CheckpointError(f"unreadable manifest: {exc}") from exc
        if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
            raise CheckpointError("manifest schema mismatch; refusing")
        tensors = doc.get("tensors")
        if not isinstance(tensors, dict):
            raise CheckpointError("manifest tensors must be an object")
        extra = set(tensors) - self._name_set
        if extra:
            raise CheckpointError(
                f"manifest has tensors outside this job: {sorted(extra)}")
        for name, rec in tensors.items():
            if (not isinstance(rec, dict)
                    or not isinstance(rec.get("sha256"), str)
                    or len(rec["sha256"]) != 64
                    or not isinstance(rec.get("bytes"), int)
                    or rec["bytes"] <= 0
                    or rec.get("file") != _payload_filename(name)):
                raise CheckpointError(f"manifest record invalid: {name}")
        return dict(tensors)

    def _write_manifest(self) -> None:
        doc = {"schema": SCHEMA,
               "tensors": {n: self._records[n]
                           for n in sorted(self._records)}}
        _atomic_write(self.manifest_path,
                      (json.dumps(doc, indent=1, sort_keys=True)
                       + "\n").encode("utf-8"))

    # -- payloads -----------------------------------------------------
    def verify(self, name: str) -> bool:
        """True iff ``name`` is recorded and its payload digest matches."""
        rec = self._records.get(name)
        if rec is None:
            return False
        path = self.dir / rec["file"]
        if not path.is_file():
            raise CheckpointError(f"payload missing for {name}")
        data = path.read_bytes()
        if (len(data) != rec["bytes"]
                or hashlib.sha256(data).hexdigest() != rec["sha256"]):
            raise CheckpointError(f"payload digest mismatch for {name}")
        return True

    def remaining(self) -> list:
        """Requested tensors not yet recorded (order preserved)."""
        return [n for n in self.names if n not in self._records]

    def is_complete(self) -> bool:
        return len(self._records) == len(self.names)

    def record(self, name: str, payload) -> None:
        if name not in self._name_set:
            raise ValueError(f"tensor not in this job: {name}")
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            raise ValueError("payload must be non-empty bytes")
        payload = bytes(payload)
        _atomic_write(self.dir / _payload_filename(name), payload)
        self._records[name] = {
            "file": _payload_filename(name),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
        }
        self._write_manifest()

    def payload_path(self, name: str) -> Path:
        if name not in self._records:
            raise CheckpointError(f"tensor not recorded: {name}")
        return self.dir / self._records[name]["file"]


def run_resumable(checkpoint: EncodeCheckpoint, encode_one, *,
                  on_corrupt: str = "raise") -> CheckpointStats:
    """Encode every not-yet-verified tensor; safe to re-run after a kill.

    ``encode_one(name) -> bytes`` is called only for tensors whose
    recorded payload is absent (or, with ``on_corrupt="reencode"``,
    damaged).  If it raises (session limit, OOM, kill), tensors
    already recorded stay recorded and the next call resumes.
    """
    if on_corrupt not in ("raise", "reencode"):
        raise ValueError(f"on_corrupt must be raise|reencode: {on_corrupt}")
    if not callable(encode_one):
        raise TypeError("encode_one must be callable")
    stats = CheckpointStats()
    for name in checkpoint.names:
        try:
            done = checkpoint.verify(name)
        except CheckpointError:
            if on_corrupt == "raise":
                raise
            done = False
            stats.reencoded_corrupt += 1
        if done:
            stats.skipped_verified += 1
            continue
        payload = encode_one(name)
        checkpoint.record(name, payload)
        stats.encoded += 1
        stats.bytes_written += len(payload)
        stats.order.append(name)
    if not checkpoint.is_complete():
        raise CheckpointError("encode finished but checkpoint incomplete")
    return stats
