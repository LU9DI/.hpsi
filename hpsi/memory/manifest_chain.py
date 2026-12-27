"""Hash-chained manifests: ``prev_sha256`` linkage, fail-closed.

Stdlib only, decoupled from any container layout. A manifest is a plain
JSON-able dict. Sealing adds two fields:

- ``prev_sha256``: ``manifest_sha256`` of the previous generation, or
  :data:`GENESIS_SHA256` for the first one. Legacy manifests without the
  field are *not* silently upgraded: verification treats a missing field
  as unchained and only accepts it when the caller allows legacy.
- ``manifest_sha256``: SHA-256 of the canonical JSON of every other
  field (including ``prev_sha256``), so tampering with content *or* with
  the linkage breaks the seal.

This proves ordering/integrity of the chain as presented; it is not a
signature and proves nothing about who wrote a generation.
"""
from __future__ import annotations

import hashlib
import json
import re

GENESIS_SHA256 = "0" * 64
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ManifestChainError(ValueError):
    pass


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def is_sha256(value) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.match(value))


def require_sha256(value, field="sha256") -> str:
    if not is_sha256(value):
        raise ManifestChainError(f"{field} must be 64 lowercase hex chars")
    return value


def manifest_sha256(manifest: dict) -> str:
    """Hash of the manifest without its own ``manifest_sha256`` field."""
    if not isinstance(manifest, dict):
        raise ManifestChainError("manifest must be a dict")
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    return hashlib.sha256(canonical_json(body)).hexdigest()


def seal_manifest(manifest: dict, prev_sha256: str = GENESIS_SHA256) -> dict:
    """Return a copy sealed onto ``prev_sha256`` (input untouched)."""
    require_sha256(prev_sha256, "prev_sha256")
    sealed = {k: v for k, v in manifest.items()
              if k not in ("manifest_sha256", "prev_sha256")}
    sealed["prev_sha256"] = prev_sha256
    sealed["manifest_sha256"] = manifest_sha256(sealed)
    return sealed


def verify_manifest(manifest: dict, *, expected_prev_sha256=None,
                    allow_legacy: bool = False) -> str:
    """Verify one seal; return its ``manifest_sha256``.

    ``expected_prev_sha256`` pins the linkage. A manifest with no
    ``prev_sha256`` (legacy) is rejected unless ``allow_legacy`` and no
    expectation was pinned.
    """
    if not isinstance(manifest, dict):
        raise ManifestChainError("manifest must be a dict")
    claimed = manifest.get("manifest_sha256")
    require_sha256(claimed, "manifest_sha256")
    if claimed != manifest_sha256(manifest):
        raise ManifestChainError("manifest hash mismatch")
    if "prev_sha256" not in manifest:
        if allow_legacy and expected_prev_sha256 is None:
            return claimed
        raise ManifestChainError("manifest has no prev_sha256 (unchained)")
    prev = require_sha256(manifest["prev_sha256"], "prev_sha256")
    if expected_prev_sha256 is not None:
        require_sha256(expected_prev_sha256, "expected_prev_sha256")
        if prev != expected_prev_sha256:
            raise ManifestChainError(
                f"prev_sha256 {prev} != expected {expected_prev_sha256}")
    return claimed


def verify_chain(manifests, *, genesis: str = GENESIS_SHA256) -> str:
    """Verify an oldest-first chain; return the head ``manifest_sha256``.

    Empty chain returns ``genesis``. Any gap, reorder, duplicate head or
    tampered link raises :class:`ManifestChainError`.
    """
    require_sha256(genesis, "genesis")
    prev = genesis
    seen = set()
    for manifest in manifests:
        head = verify_manifest(manifest, expected_prev_sha256=prev)
        if head in seen:
            raise ManifestChainError(f"duplicate manifest {head} in chain")
        seen.add(head)
        prev = head
    return prev
