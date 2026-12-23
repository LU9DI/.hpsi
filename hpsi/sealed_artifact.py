"""Opt-in hybrid X25519+ML-KEM-768 sealing for .hpsi artifacts.

``hpsi.provenance`` already gives hybrid Ed25519+ML-DSA authenticity
for containers. This module is the complementary half: hybrid
*confidentiality* for a container/checkpoint byte string in transit
or at rest, addressed to a pinned recipient. The content key is
HKDF-SHA512 over BOTH shared secrets (ephemeral X25519 and
ML-KEM-768, FIPS 203); the artifact bytes are AES-256-GCM encrypted
with the sealed-format header as associated data. Cryptography comes
from the ``cryptography`` library only -- no home-grown algorithm --
and feature detection is fail-closed: if the library or its ML-KEM
support is absent, sealing/opening raise
:class:`SealedArtifactUnavailableError` instead of silently
downgrading to classical-only. This module is not imported by
``hpsi/__init__``; the container core stays stdlib-only and the
default (unsealed) format/loading are byte-identical.

Honest scope: sealing proves nothing about who sealed the artifact
(anyone with the recipient public keys can seal), and it is not a
substitute for a provenance signature -- pair the two when both
confidentiality and authenticity are required. Sealed overhead
(header + ML-KEM ciphertext + GCM tag, roughly 1.9 KB measured) is real bytes
on disk/in transit and must never be counted inside, or hidden from,
any compression measurement: unseal first, then measure the artifact
itself. This does not approve any gate (G0/G9/FINAL_GO untouched).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Any

MAGIC = b"HPSI-SEALED-V1\n"
ALGORITHM = "x25519+mlkem768+hkdf-sha512+aes256gcm"
_KIND = "hpsi-sealed-artifact-v1"
_DOMAIN = b"HPSI-SEALED-ARTIFACT-V1\x00"
_MAX_HEADER_BYTES = 16 << 10
_MAX_LABEL_CHARS = 64
_HEADER_FIELDS = {
    "kind", "algorithm", "label", "recipient_fingerprint",
    "ephemeral_x25519_public", "mlkem768_ciphertext", "nonce",
}
# Exact component sizes: X25519 public 32, ML-KEM-768 public 1184 /
# ciphertext 1088 (FIPS 203), AES-GCM nonce 12.
_PUBLIC_SIZES = {"x25519": 32, "mlkem768": 1184}


class SealedArtifactError(ValueError):
    """Malformed, downgraded, tampered or mis-addressed sealed blob."""


class SealedArtifactUnavailableError(SealedArtifactError):
    """cryptography with ML-KEM support is absent; fail closed."""


def _load_crypto():
    try:
        from cryptography.hazmat.primitives.asymmetric import (
            mlkem, x25519)
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.hashes import SHA512
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF
        # Probe the exact classes: older cryptography lacks ML-KEM.
        mlkem.MLKEM768PrivateKey
        mlkem.MLKEM768PublicKey
    except (ImportError, AttributeError) as exc:
        raise SealedArtifactUnavailableError(
            "sealed artifacts require cryptography with ML-KEM "
            "support (install hpsi[provenance]); refusing to "
            "downgrade to classical-only") from exc
    return x25519, mlkem, AESGCM, SHA512, HKDF


def sealed_artifact_available() -> bool:
    try:
        _load_crypto()
    except SealedArtifactUnavailableError:
        return False
    return True


@dataclass(frozen=True)
class SealingKeyPair:
    """Raw private material (X25519 32 B, ML-KEM-768 seed 64 B).

    Caller owns custody; this module never writes it anywhere.
    """

    x25519_private: bytes
    mlkem768_private: bytes

    def public_keys(self) -> dict[str, str]:
        x25519, mlkem, *_ = _load_crypto()
        x_pub = x25519.X25519PrivateKey.from_private_bytes(
            self.x25519_private).public_key().public_bytes_raw()
        ml_pub = mlkem.MLKEM768PrivateKey.from_seed_bytes(
            self.mlkem768_private).public_key().public_bytes_raw()
        return {"x25519": _b64(x_pub), "mlkem768": _b64(ml_pub)}


def generate_sealing_keypair() -> SealingKeyPair:
    x25519, mlkem, *_ = _load_crypto()
    return SealingKeyPair(
        x25519_private=x25519.X25519PrivateKey.generate(
        ).private_bytes_raw(),
        mlkem768_private=mlkem.MLKEM768PrivateKey.generate(
        ).private_bytes_raw())


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _unb64(value: Any, field: str, size: int) -> bytes:
    if not isinstance(value, str):
        raise SealedArtifactError(f"{field} must be base64 text")
    try:
        raw = base64.b64decode(value, validate=True)
    except Exception as exc:
        raise SealedArtifactError(
            f"{field} is not valid base64") from exc
    if len(raw) != size:
        raise SealedArtifactError(f"{field} must be {size} bytes")
    return raw


def _checked_public_keys(public_keys: Any) -> dict[str, bytes]:
    if (not isinstance(public_keys, dict)
            or set(public_keys) != set(_PUBLIC_SIZES)):
        raise SealedArtifactError(
            "recipient public keys must contain exactly x25519 and "
            "mlkem768 (hybrid; single-component is a downgrade)")
    return {name: _unb64(public_keys[name], name, size)
            for name, size in _PUBLIC_SIZES.items()}


def recipient_fingerprint(public_keys: dict[str, str]) -> str:
    raw = _checked_public_keys(public_keys)
    digest = hashlib.sha512(_DOMAIN)
    for name in ("x25519", "mlkem768"):
        digest.update(name.encode("ascii") + b"\x00" + raw[name])
    return digest.hexdigest()


def _checked_label(label: Any) -> str:
    if (not isinstance(label, str) or not label
            or len(label) > _MAX_LABEL_CHARS):
        raise SealedArtifactError(
            f"label must be 1..{_MAX_LABEL_CHARS} characters")
    return label


def _content_key(shared_secrets: tuple[bytes, bytes],
                 framed_header: bytes) -> bytes:
    _, _, _, SHA512, HKDF = _load_crypto()
    if any(len(secret) != 32 for secret in shared_secrets):
        raise SealedArtifactError("shared secret has unexpected length")
    if shared_secrets[0] == b"\x00" * 32:
        raise SealedArtifactError("degenerate X25519 shared secret")
    return HKDF(
        algorithm=SHA512(), length=32,
        salt=hashlib.sha512(framed_header).digest(),
        info=_DOMAIN + b"content-key",
    ).derive(shared_secrets[0] + shared_secrets[1])


def _frame(header: dict[str, Any]) -> bytes:
    header_bytes = json.dumps(
        header, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode("utf-8")
    return MAGIC + len(header_bytes).to_bytes(4, "big") + header_bytes


def seal_artifact(data: bytes, recipient_public_keys: dict[str, str],
                  *, label: str) -> bytes:
    """Seal artifact bytes (container/checkpoint) to the recipient."""
    x25519, mlkem, AESGCM, *_ = _load_crypto()
    if not isinstance(data, (bytes, bytearray)):
        raise SealedArtifactError("artifact data must be bytes")
    label = _checked_label(label)
    raw_public = _checked_public_keys(recipient_public_keys)
    ephemeral = x25519.X25519PrivateKey.generate()
    x_shared = ephemeral.exchange(
        x25519.X25519PublicKey.from_public_bytes(raw_public["x25519"]))
    ml_shared, ml_ciphertext = mlkem.MLKEM768PublicKey.from_public_bytes(
        raw_public["mlkem768"]).encapsulate()
    header = {
        "kind": _KIND,
        "algorithm": ALGORITHM,
        "label": label,
        "recipient_fingerprint": recipient_fingerprint(
            recipient_public_keys),
        "ephemeral_x25519_public": _b64(
            ephemeral.public_key().public_bytes_raw()),
        "mlkem768_ciphertext": _b64(ml_ciphertext),
        "nonce": _b64(os.urandom(12)),
    }
    framed = _frame(header)
    key = _content_key((x_shared, ml_shared), framed)
    ciphertext = AESGCM(key).encrypt(
        _unb64(header["nonce"], "nonce", 12), bytes(data), framed)
    return framed + ciphertext


def open_sealed_artifact(blob: bytes, recipient: SealingKeyPair, *,
                         expected_label: str | None = None) -> bytes:
    """Open a sealed blob; raises SealedArtifactError on any failure.

    Downgraded (missing component / swapped algorithm), tampered,
    truncated, wrong-recipient and wrong-label blobs are rejected;
    there is no classical-only fallback path.
    """
    x25519, mlkem, AESGCM, *_ = _load_crypto()
    if not isinstance(blob, (bytes, bytearray)):
        raise SealedArtifactError("sealed blob must be bytes")
    blob = bytes(blob)
    prefix = len(MAGIC) + 4
    if len(blob) < prefix + 16 or not blob.startswith(MAGIC):
        raise SealedArtifactError("not a sealed artifact (bad magic)")
    header_len = int.from_bytes(blob[len(MAGIC):prefix], "big")
    if header_len > _MAX_HEADER_BYTES or prefix + header_len > len(blob):
        raise SealedArtifactError("sealed header length out of bounds")
    framed = blob[:prefix + header_len]
    try:
        header = json.loads(blob[prefix:prefix + header_len].decode(
            "utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise SealedArtifactError(
            "sealed header is not UTF-8 JSON") from exc
    if not isinstance(header, dict) or set(header) != _HEADER_FIELDS:
        raise SealedArtifactError("sealed header fields are not the "
                                  "hybrid set")
    # Canonical-form check: the header is authenticated as framed, so
    # a re-serialised header must not open under a different framing.
    if _frame(header) != framed:
        raise SealedArtifactError("sealed header is not canonical")
    if header["kind"] != _KIND or header["algorithm"] != ALGORITHM:
        raise SealedArtifactError(
            "downgrade rejected: not a hybrid sealed artifact")
    _checked_label(header["label"])
    if expected_label is not None and header["label"] != _checked_label(
            expected_label):
        raise SealedArtifactError("label mismatch")
    if header["recipient_fingerprint"] != recipient_fingerprint(
            recipient.public_keys()):
        raise SealedArtifactError(
            "sealed artifact is addressed to another recipient")
    ephemeral_public = _unb64(
        header["ephemeral_x25519_public"], "ephemeral_x25519_public", 32)
    ml_ciphertext = _unb64(
        header["mlkem768_ciphertext"], "mlkem768_ciphertext", 1088)
    nonce = _unb64(header["nonce"], "nonce", 12)
    try:
        x_shared = x25519.X25519PrivateKey.from_private_bytes(
            recipient.x25519_private).exchange(
                x25519.X25519PublicKey.from_public_bytes(ephemeral_public))
        ml_shared = mlkem.MLKEM768PrivateKey.from_seed_bytes(
            recipient.mlkem768_private).decapsulate(ml_ciphertext)
    except SealedArtifactError:
        raise
    except Exception as exc:
        raise SealedArtifactError("key agreement failed") from exc
    key = _content_key((x_shared, ml_shared), framed)
    try:
        return AESGCM(key).decrypt(
            nonce, blob[prefix + header_len:], framed)
    except Exception as exc:
        raise SealedArtifactError(
            "decryption failed: tampered or wrong key") from exc
