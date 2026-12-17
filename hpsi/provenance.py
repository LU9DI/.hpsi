"""Opt-in artifact provenance signatures (hybrid Ed25519 + ML-DSA).

Provenance/integrity for ``.hpsi`` containers: a signed manifest
binding every tensor (name, shape, dtype, codec, length and SHA-512
of its logical bytes, folded into one root digest) is stored as an
extra ``hpsi.provenance.envelope`` tensor. Signing is opt-in; the
unsigned container format and defaults are unchanged, and this
module is not imported by ``hpsi/__init__`` (the container core
stays stdlib-only).

Cryptography comes from the ``cryptography`` library only -- no
home-grown algorithm. Feature detection is fail-closed: if the
library or its ML-DSA support is absent, signing/verifying raise
:class:`ProvenanceUnavailableError` instead of silently downgrading
to a classical-only signature.

Hybrid means both signatures over the same domain-separated
manifest bytes, with the algorithm string itself inside the signed
bytes: stripping the ML-DSA signature (or the Ed25519 one) and
relabelling the envelope invalidates the remaining signature, and a
hybrid policy additionally rejects single-algorithm envelopes
outright. Public keys are never trusted from the artifact: the
envelope carries only key fingerprints, and verification requires
caller-pinned trusted public keys matching those fingerprints, so
re-signing with an attacker's own key does not verify.

This proves *who signed these exact bytes* under the pinned keys.
It does not prove the model is safe, correct, or honestly trained.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .format import (
    BLOCK_STRUCT,
    CODEC_RAW,
    DEFAULT_LIMITS,
    DTYPE_IDS,
    FORMAT_MAJOR,
    FORMAT_MINOR,
    HEADER_SIZE,
    TENSOR_FIXED_STRUCT,
    TENSOR_TAIL_STRUCT,
    HpsiError,
    is_valid_tensor_name,
    shape_logical_bytes,
)
from . import identity
from .reader import HpsiReader
from .writer import TensorInput, write_container

PROVENANCE_TENSOR_NAME = identity.PROVENANCE_ENVELOPE_NAME
# Reserved names refused as signable input tensors: every reserved
# name except the experimental manifest, which is a legitimate
# internal tensor of an unsigned pipeline container and must be
# bound by the signed manifest. Explicit set difference (issue
# #134): reordering RESERVED_NAMES cannot change this set.
_SIGNING_REFUSED_RESERVED_NAMES = (
    frozenset(identity.RESERVED_NAMES)
    - {identity.EXPERIMENTAL_MANIFEST_NAME})
ENVELOPE_KIND = "hpsi-provenance-envelope"
MANIFEST_KIND = "hpsi-container-provenance-v1"
_DOMAIN = b"HPSI-PROVENANCE-V1\x00"
_ROOT_DOMAIN = b"HPSI-TENSOR-ROOT-V1\x00"

# Exact signature lengths per algorithm (FIPS 204 for ML-DSA).
_SIGNATURE_BYTES = {
    "ed25519": 64,
    "mldsa44": 2420,
    "mldsa65": 3309,
    "mldsa87": 4627,
}
_MLDSA_LEVELS = (44, 65, 87)
DEFAULT_ALGORITHM = "ed25519+mldsa65"

# A legitimate envelope is a fixed-size manifest (tensor root digest,
# no per-tensor entries) plus at most two signatures and producer
# claims: a few KiB. Cap it well above that so verification never
# materialises a hostile envelope tensor (reader limits alone allow
# 8 GiB) into RAM before any signature is checked, and signing never
# produces an envelope verification would refuse. Same class as the
# CLI key-file and inspect --json caps.
MAX_ENVELOPE_BYTES = 1024 * 1024


class ProvenanceError(HpsiError):
    """Provenance envelope missing, malformed, or does not verify."""


class ProvenanceUnavailableError(ProvenanceError):
    """``cryptography`` with ML-DSA support is not available.

    Raised instead of falling back to a weaker signature scheme.
    """


def _load_crypto():
    """Import the crypto backend, fail-closed (no silent downgrade)."""
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import (
            ed25519,
            mldsa,
        )
    except Exception as exc:  # ImportError or broken backend
        raise ProvenanceUnavailableError(
            "cryptography with ML-DSA support is required for "
            "provenance signing/verification; refusing to downgrade"
        ) from exc
    for level in _MLDSA_LEVELS:
        if not hasattr(mldsa, f"MLDSA{level}PrivateKey") or not hasattr(
                mldsa, f"MLDSA{level}PublicKey"):
            raise ProvenanceUnavailableError(
                f"cryptography build lacks ML-DSA-{level}; "
                "refusing to downgrade")
    return ed25519, mldsa, serialization, InvalidSignature


def _algorithm_components(algorithm) -> tuple:
    """Validate an algorithm string; return its component tuple."""
    # Exact type (round 36): a str-subclass allowed_algorithms entry
    # with shifting __eq__ validated as ed25519+mldsa65 yet matched
    # ed25519+mldsa44 in check()'s membership test -- the weaker
    # hybrid the policy never configured passed (downgrade). A
    # forged split() likewise must not invent components. Envelope
    # algorithms from JSON are already exact str.
    if type(algorithm) is not str or not algorithm:
        raise ProvenanceError(f"invalid algorithm {algorithm!r}")
    parts = tuple(algorithm.split("+"))
    if len(parts) > 2 or len(set(parts)) != len(parts):
        raise ProvenanceError(f"invalid algorithm {algorithm!r}")
    for part in parts:
        if part not in _SIGNATURE_BYTES:
            raise ProvenanceError(f"unknown algorithm {part!r}")
    if len(parts) == 2 and parts[0] != "ed25519":
        raise ProvenanceError(
            "hybrid algorithm must be 'ed25519+mldsa<level>'")
    if len(parts) == 2 and not parts[1].startswith("mldsa"):
        raise ProvenanceError(
            "hybrid algorithm must be 'ed25519+mldsa<level>'")
    return parts


@dataclass(frozen=True)
class ProvenancePolicy:
    """What a verifier accepts. Default: hybrid Ed25519+ML-DSA-65 only.

    ``allowed_algorithms`` is an exact allow-list (no negotiation);
    ``require_hybrid`` additionally rejects any single-algorithm
    envelope even if listed, so a downgrade cannot be configured
    away by accident.
    """

    allowed_algorithms: tuple = (DEFAULT_ALGORITHM,)
    require_hybrid: bool = True

    def __post_init__(self):
        # Truthiness is not consent: require_hybrid=0/None/"" (e.g.
        # a config value that was never a bool) used to switch the
        # hybrid requirement off, configuring the downgrade away by
        # accident -- exactly what this policy promises cannot
        # happen. A bare string allowed_algorithms likewise iterated
        # per-character instead of naming one algorithm.
        if not isinstance(self.require_hybrid, bool):
            raise ValueError("require_hybrid must be a bool")
        # Exact container type (round 38): a list subclass with
        # shifting __iter__ validated as ed25519+mldsa65 in the loop
        # below, then tuple(...) stored ed25519+mldsa44 -- the weaker
        # hybrid never configured passed check() (downgrade).
        if type(self.allowed_algorithms) not in (tuple, list) \
                or not self.allowed_algorithms:
            raise ValueError(
                "allowed_algorithms must be a non-empty tuple/list")
        for algorithm in self.allowed_algorithms:
            parts = _algorithm_components(algorithm)
            if self.require_hybrid and len(parts) != 2:
                raise ValueError(
                    "require_hybrid policy cannot allow "
                    f"single-algorithm {algorithm!r}")
        # Copy to a tuple: the frozen dataclass only blocks rebinding,
        # so a caller-held list stayed aliased -- mutating it after
        # construction rewrote the exact allow-list (e.g. swapping
        # ed25519+mldsa65 for the weaker ed25519+mldsa44, which then
        # passed check() while the configured algorithm was rejected)
        # and made the policy unhashable.
        object.__setattr__(self, "allowed_algorithms",
                           tuple(self.allowed_algorithms))

    def check(self, algorithm: str) -> tuple:
        parts = _algorithm_components(algorithm)
        if algorithm not in self.allowed_algorithms:
            raise ProvenanceError(
                f"algorithm {algorithm!r} not allowed by policy "
                f"{self.allowed_algorithms!r} (downgrade rejected)")
        if self.require_hybrid and len(parts) != 2:
            raise ProvenanceError(
                f"single-algorithm envelope {algorithm!r} rejected "
                "under hybrid policy (downgrade rejected)")
        return parts


def _checked_policy(policy) -> ProvenancePolicy:
    """None -> default policy; anything else must be a real policy.

    A duck-typed object with a permissive check() bypassed the
    allow-list/hybrid rules entirely, and policy=False/"strict"
    leaked AttributeError instead of failing closed (mirror of the
    Limits isinstance gate in reader/writer).
    """
    if policy is None:
        return ProvenancePolicy()
    # Exact type, not isinstance (round 33): a ProvenancePolicy
    # subclass overriding check() to return ("ed25519",) passed the
    # isinstance gate and configured the hybrid downgrade away --
    # the same bypass the duck-typed refusal above exists to stop.
    if type(policy) is not ProvenancePolicy:
        raise ProvenanceError(
            "policy must be a ProvenancePolicy instance or None")
    return policy


def _checked_key_collection(keys, label) -> tuple:
    """A key collection must be an iterable of keys, nothing else.

    None/int leaked raw TypeError from tuple()/iteration, and a
    bare string/dict iterated per-character/per-key into the key
    identity gate (mirror of the round-26/27 container refusals).
    Generators keep working: they are materialised once here.
    """
    if keys is None or isinstance(keys, (str, bytes, bytearray, dict)):
        raise ProvenanceError(f"{label} must be a tuple/list of keys")
    try:
        return tuple(keys)
    except TypeError as exc:
        raise ProvenanceError(
            f"{label} must be a tuple/list of keys") from exc


def _checked_reader(reader) -> HpsiReader:
    """Duck-typed readers leaked AttributeError, not fail-closed.

    Exact type, not isinstance (round 33): an HpsiReader subclass
    overriding tensors/read_tensor fabricates the payload the
    manifest is recomputed from, so verification would attest
    bytes no file ever contained -- mirror of the policy gate.
    """
    if type(reader) is not HpsiReader:
        raise ProvenanceError("reader must be an HpsiReader instance")
    return reader


def _key_algorithm(key, kind=None) -> str:
    """Algorithm of a real backend key; *kind* is private/public.

    Identity is isinstance against the backend classes, never the
    class name: a spoof class named ``Ed25519PublicKey`` with a
    no-op ``verify()`` and attacker-chosen ``public_bytes()`` used
    to pass as a pinned trusted key and verify a forged envelope,
    and a spoof ``Ed25519PrivateKey`` could mint one (mirror of
    the round-27 duck-typed policy refusal). Private/public are
    also distinguished: a public key handed to signing (or a
    private key to verification/export) leaked AttributeError
    instead of failing closed.
    """
    ed25519, mldsa, _, _ = _load_crypto()
    classes = {
        "ed25519": (ed25519.Ed25519PrivateKey,
                    ed25519.Ed25519PublicKey),
    }
    for level in _MLDSA_LEVELS:
        classes[f"mldsa{level}"] = (
            getattr(mldsa, f"MLDSA{level}PrivateKey"),
            getattr(mldsa, f"MLDSA{level}PublicKey"))
    for algorithm, (private_cls, public_cls) in classes.items():
        if kind != "public" and isinstance(key, private_cls):
            return algorithm
        if kind != "private" and isinstance(key, public_cls):
            return algorithm
    label = f"{kind} " if kind else ""
    raise ProvenanceError(
        f"unsupported {label}key type {type(key).__name__!r}")


def _public_raw_bytes(public_key) -> bytes:
    _, _, serialization, _ = _load_crypto()
    return public_key.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def key_fingerprint(public_key) -> str:
    """SHA-256 fingerprint (hex) of a public key's raw encoding."""
    _key_algorithm(public_key, "public")
    return hashlib.sha256(_public_raw_bytes(public_key)).hexdigest()


def generate_signing_keys(algorithm: str = DEFAULT_ALGORITHM) -> tuple:
    """Generate fresh private keys for *algorithm* (hybrid by default)."""
    # Validate before loading crypto: a malformed algorithm must be
    # refused as such even where the backend is absent, not masked
    # by ProvenanceUnavailableError (round 30).
    parts = _algorithm_components(algorithm)
    ed25519, mldsa, _, _ = _load_crypto()
    keys = []
    for part in parts:
        if part == "ed25519":
            keys.append(ed25519.Ed25519PrivateKey.generate())
        else:
            level = part[len("mldsa"):]
            keys.append(getattr(mldsa, f"MLDSA{level}PrivateKey").generate())
    return tuple(keys)


def public_keys(private_keys) -> tuple:
    keys = _checked_key_collection(private_keys, "private_keys")
    # Empty silently returned () (round 32), unlike sign/export
    # which refuse it; a caller pinning that empty tuple only
    # failed later at verify. Refuse here, before crypto load.
    if not keys:
        raise ProvenanceError("keys must be non-empty, one per algorithm")
    for key in keys:
        _key_algorithm(key, "private")
    return tuple(key.public_key() for key in keys)


# Key-file format (CLI keygen/sign/verify-provenance). Private keys
# are 32-byte raw seeds for both Ed25519 and ML-DSA (FIPS 204 seed);
# public keys are the raw encodings. Loading is strict/fail-closed:
# exact schema, algorithm consistent with entries, exact lengths,
# base64 validated, public fingerprints recomputed and matched.
PRIVATE_KEY_FILE_KIND = "hpsi-provenance-private-keys"
PUBLIC_KEY_FILE_KIND = "hpsi-provenance-public-keys"
_PRIVATE_KEY_BYTES = {"ed25519": 32, "mldsa44": 32, "mldsa65": 32,
                      "mldsa87": 32}
_PUBLIC_KEY_BYTES = {"ed25519": 32, "mldsa44": 1312, "mldsa65": 1952,
                     "mldsa87": 2592}


def _ordered_keys(keys, kind):
    algorithms = [_key_algorithm(key, kind) for key in keys]
    if not algorithms or len(set(algorithms)) != len(algorithms):
        raise ProvenanceError("keys must be non-empty, one per algorithm")
    ordered = sorted(zip(algorithms, keys),
                     key=lambda pair: pair[0] != "ed25519")
    algorithm = "+".join(part for part, _ in ordered)
    _algorithm_components(algorithm)
    return algorithm, ordered


def export_private_keys(private_keys) -> dict:
    """Serialise private keys to the key-file dict (contains secrets).

    The caller owns protecting the result (CLI writes it 0600,
    refusing to overwrite). Never embed this in an artifact.
    """
    keys = _checked_key_collection(private_keys, "private_keys")
    # Empty collection refused before crypto load, like
    # export_public_keys; backend absence must not mask it.
    algorithm, ordered = _ordered_keys(keys, "private")
    _, _, serialization, _ = _load_crypto()
    return {
        "kind": PRIVATE_KEY_FILE_KIND, "version": 1,
        "algorithm": algorithm,
        "keys": [{
            "algorithm": part,
            "private_key": base64.b64encode(key.private_bytes(
                serialization.Encoding.Raw,
                serialization.PrivateFormat.Raw,
                serialization.NoEncryption())).decode("ascii"),
            "key_fingerprint": key_fingerprint(key.public_key()),
        } for part, key in ordered],
    }


def export_public_keys(public) -> dict:
    """Serialise trusted public keys to the key-file dict."""
    algorithm, ordered = _ordered_keys(
        _checked_key_collection(public, "public_keys"), "public")
    return {
        "kind": PUBLIC_KEY_FILE_KIND, "version": 1,
        "algorithm": algorithm,
        "keys": [{
            "algorithm": part,
            "public_key": base64.b64encode(
                _public_raw_bytes(key)).decode("ascii"),
            "key_fingerprint": key_fingerprint(key),
        } for part, key in ordered],
    }


def _load_key_file(data, kind, field, lengths):
    if not isinstance(data, dict) or set(data) != {
            "kind", "version", "algorithm", "keys"}:
        raise ProvenanceError("malformed key file")
    # type() is int, not ==: True == 1 and 1.0 == 1 in Python, so a
    # bool/float "version" would pass an equality check (round 25).
    if data["kind"] != kind or type(data["version"]) is not int \
            or data["version"] != 1:
        raise ProvenanceError("unknown key file kind/version")
    parts = _algorithm_components(data["algorithm"])
    entries = data["keys"]
    if not isinstance(entries, list) or len(entries) != len(parts):
        raise ProvenanceError("key file entries do not match algorithm")
    decoded = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
                "algorithm", field, "key_fingerprint"}:
            raise ProvenanceError("malformed key file entry")
        part = entry["algorithm"]
        if part not in parts or part in decoded:
            raise ProvenanceError(
                "key file entries do not match algorithm")
        try:
            raw = base64.b64decode(entry[field], validate=True)
        except Exception as exc:
            raise ProvenanceError(
                "key material is not valid base64") from exc
        if len(raw) != lengths[part]:
            raise ProvenanceError(
                f"{part} key length {len(raw)} != {lengths[part]}")
        decoded[part] = (raw, entry["key_fingerprint"])
    return parts, decoded


def load_private_keys(data) -> tuple:
    """Load private keys from an :func:`export_private_keys` dict.

    Fingerprints are recomputed from the derived public keys and
    must match the file, so a corrupted/mixed key file fails here
    rather than producing an unverifiable signature.
    """
    parts, decoded = _load_key_file(
        data, PRIVATE_KEY_FILE_KIND, "private_key", _PRIVATE_KEY_BYTES)
    ed25519, mldsa, _, _ = _load_crypto()
    keys = []
    for part in parts:
        raw, fingerprint = decoded[part]
        try:
            if part == "ed25519":
                key = ed25519.Ed25519PrivateKey.from_private_bytes(raw)
            else:
                level = part[len("mldsa"):]
                key = getattr(mldsa, f"MLDSA{level}PrivateKey"
                              ).from_seed_bytes(raw)
        except Exception as exc:
            raise ProvenanceError(
                f"{part} private key material is invalid") from exc
        if key_fingerprint(key.public_key()) != fingerprint:
            raise ProvenanceError(
                f"{part} private key fingerprint mismatch")
        keys.append(key)
    return tuple(keys)


def load_public_keys(data) -> tuple:
    """Load trusted public keys from an :func:`export_public_keys` dict."""
    parts, decoded = _load_key_file(
        data, PUBLIC_KEY_FILE_KIND, "public_key", _PUBLIC_KEY_BYTES)
    ed25519, mldsa, _, _ = _load_crypto()
    keys = []
    for part in parts:
        raw, fingerprint = decoded[part]
        try:
            if part == "ed25519":
                key = ed25519.Ed25519PublicKey.from_public_bytes(raw)
            else:
                level = part[len("mldsa"):]
                key = getattr(mldsa, f"MLDSA{level}PublicKey"
                              ).from_public_bytes(raw)
        except Exception as exc:
            raise ProvenanceError(
                f"{part} public key material is invalid") from exc
        if key_fingerprint(key) != fingerprint:
            raise ProvenanceError(f"{part} public key fingerprint mismatch")
        keys.append(key)
    return tuple(keys)


def _canonical_json(value) -> bytes:
    # allow_nan=False: NaN/Infinity are not JSON (RFC 8259); the
    # default emitted bare NaN/Infinity tokens strict parsers
    # reject, and a NaN claim could never verify (NaN != NaN in
    # the manifest match), so signing minted unverifiable
    # envelopes. ValueError here is wrapped as ProvenanceError by
    # every caller.
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def _signed_bytes(algorithm: str, manifest: dict) -> bytes:
    # Algorithm inside the signed bytes: relabelling a hybrid
    # envelope as single-algorithm invalidates the kept signature.
    return (_DOMAIN + algorithm.encode("ascii") + b"\x00"
            + _canonical_json(manifest))


def sign_manifest(manifest: dict, private_keys) -> dict:
    """Sign *manifest* with every key in *private_keys*; return envelope."""
    if not isinstance(manifest, dict):
        raise ProvenanceError("manifest must be a dict")
    private_keys = _checked_key_collection(private_keys, "private_keys")
    # Validate before loading crypto (round 30/31): a malformed
    # manifest or empty key set must be refused as such, not masked
    # by ProvenanceUnavailableError where the backend is absent.
    # Round-trip check: only plain JSON values may be signed, so the
    # verifier recomputes byte-identical canonical form; a manifest
    # the round trip rewrites (int keys -> strings, tuples -> lists)
    # would sign a different manifest than the caller passed.
    try:
        round_tripped = json.loads(_canonical_json(manifest))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ProvenanceError(f"manifest is not JSON data: {exc}") from exc
    if round_tripped != manifest:
        raise ProvenanceError(
            "manifest is not plain JSON data (round trip rewrites it)")
    manifest = round_tripped
    if not private_keys:
        raise ProvenanceError("at least one signing key is required")
    _load_crypto()
    algorithms = [_key_algorithm(key, "private")
                  for key in private_keys]
    if len(set(algorithms)) != len(algorithms):
        raise ProvenanceError("duplicate signing algorithm")
    ordered = sorted(zip(algorithms, private_keys),
                     key=lambda pair: pair[0] != "ed25519")
    algorithm = "+".join(part for part, _ in ordered)
    _algorithm_components(algorithm)
    message = _signed_bytes(algorithm, manifest)
    signatures = [{
        "algorithm": part,
        "key_fingerprint": key_fingerprint(key.public_key()),
        "signature": base64.b64encode(key.sign(message)).decode("ascii"),
    } for part, key in ordered]
    return {
        "kind": ENVELOPE_KIND,
        "version": 1,
        "algorithm": algorithm,
        "manifest": manifest,
        "signatures": signatures,
    }


def verify_envelope(envelope, trusted_public_keys,
                    policy: ProvenancePolicy | None = None) -> dict:
    """Verify *envelope* against pinned *trusted_public_keys*.

    Fail-closed on every deviation: malformed schema, unknown or
    policy-disallowed algorithm, missing/extra signature component,
    unpinned fingerprint, wrong key, or invalid signature. Returns
    the verified manifest.
    """
    policy = _checked_policy(policy)
    trusted_keys = () if trusted_public_keys is None else \
        _checked_key_collection(trusted_public_keys,
                                "trusted_public_keys")
    if not isinstance(envelope, dict) or set(envelope) != {
            "kind", "version", "algorithm", "manifest", "signatures"}:
        raise ProvenanceError("malformed provenance envelope")
    if envelope["kind"] != ENVELOPE_KIND \
            or type(envelope["version"]) is not int \
            or envelope["version"] != 1:
        raise ProvenanceError("unknown provenance envelope kind/version")
    algorithm = envelope["algorithm"]
    parts = policy.check(algorithm)
    manifest = envelope["manifest"]
    if not isinstance(manifest, dict):
        raise ProvenanceError("envelope manifest must be an object")
    signatures = envelope["signatures"]
    if not isinstance(signatures, list) or len(signatures) != len(parts):
        raise ProvenanceError(
            "signature components do not match envelope algorithm")
    # Schema/policy refused above before crypto load, so malformed
    # envelopes fail as malformed even without the backend (r30).
    _, _, _, invalid_signature = _load_crypto()
    trusted = {}
    for key in trusted_keys:
        trusted[(_key_algorithm(key, "public"),
                 key_fingerprint(key))] = key
    if not trusted:
        raise ProvenanceError(
            "no trusted public keys pinned; refusing to verify "
            "against artifact-supplied keys")
    try:
        message = _signed_bytes(algorithm, manifest)
    except (TypeError, ValueError, RecursionError) as exc:
        # Programmatically built manifest that is not plain JSON
        # (bytes/set values, circular refs, nesting past the
        # interpreter limit): canonical encoding raises raw
        # TypeError/ValueError/RecursionError, none of which is a
        # ProvenanceError, so it escaped fail-closed handling as a
        # traceback. Mirror sign_manifest's refusal. (A parsed
        # envelope cannot carry non-JSON values, and round 22
        # already bounds its nesting at parse time.)
        raise ProvenanceError(
            f"envelope manifest is not JSON data: {exc}") from exc
    seen = set()
    for entry in signatures:
        if not isinstance(entry, dict) or set(entry) != {
                "algorithm", "key_fingerprint", "signature"}:
            raise ProvenanceError("malformed signature entry")
        part = entry["algorithm"]
        if part not in parts or part in seen:
            raise ProvenanceError(
                "signature components do not match envelope algorithm")
        seen.add(part)
        fingerprint = entry["key_fingerprint"]
        if not isinstance(fingerprint, str):
            # A hostile parsed envelope can carry []/{} here; using
            # it as a dict key raised raw TypeError (unhashable),
            # escaping the CLI's error handling as a traceback.
            raise ProvenanceError("malformed signature entry")
        key = trusted.get((part, fingerprint))
        if key is None:
            raise ProvenanceError(
                f"signing key {part}/{fingerprint} is not pinned "
                "as trusted")
        try:
            signature = base64.b64decode(entry["signature"],
                                         validate=True)
        except Exception as exc:
            raise ProvenanceError("signature is not valid base64") from exc
        if len(signature) != _SIGNATURE_BYTES[part]:
            raise ProvenanceError(
                f"{part} signature length {len(signature)} != "
                f"{_SIGNATURE_BYTES[part]}")
        try:
            key.verify(signature, message)
        except invalid_signature as exc:
            raise ProvenanceError(
                f"{part} signature does not verify") from exc
    if seen != set(parts):
        raise ProvenanceError(
            "signature components do not match envelope algorithm")
    return manifest


def _tensor_entry(name, shape, dtype, codec, logical_bytes, digest):
    return {
        "name": name,
        "shape": [int(dim) for dim in shape],
        "dtype": dtype,
        "codec": int(codec),
        "logical_bytes": int(logical_bytes),
        "sha512": digest,
    }


def _root_digest(entries) -> str:
    hasher = hashlib.sha512(_ROOT_DOMAIN)
    for entry in sorted(entries, key=lambda e: e["name"]):
        hasher.update(_canonical_json(entry))
        hasher.update(b"\x00")
    return hasher.hexdigest()


def _manifest_from_entries(entries, claims) -> dict:
    return {
        "kind": MANIFEST_KIND,
        "format": {"major": FORMAT_MAJOR, "minor": FORMAT_MINOR},
        "tensor_count": len(entries),
        "total_logical_bytes": sum(e["logical_bytes"] for e in entries),
        "tensors_root_sha512": _root_digest(entries),
        "claims": claims if claims is not None else {},
    }


def _checked_claims(claims) -> None:
    """Claims must be None/dict, finite JSON, within envelope cap."""
    if claims is not None and not isinstance(claims, dict):
        raise ProvenanceError("claims must be a dict or None")
    try:
        claims_bytes = len(_canonical_json(
            claims if claims is not None else {}))
    except RecursionError as exc:
        raise ProvenanceError(
            "provenance claims are nested too deeply to encode"
        ) from exc
    except ValueError as exc:
        # Non-finite/circular claims: canonical encoding refuses
        # (allow_nan=False / circular reference). A NaN claim
        # previously signed into an envelope that could never
        # verify (NaN != NaN manifest match) and was not even
        # valid JSON for strict parsers.
        raise ProvenanceError(
            f"provenance claims are not JSON data: {exc}") from exc
    except TypeError:
        claims_bytes = 0  # sign_manifest keeps its error path
    if claims_bytes > MAX_ENVELOPE_BYTES:
        raise ProvenanceError(
            f"provenance claims are {claims_bytes} bytes, over the "
            f"{MAX_ENVELOPE_BYTES}-byte envelope cap")


def sign_container_tensors(tensors, private_keys, claims=None) -> list:
    """Return *tensors* plus a signed provenance envelope tensor.

    The signed manifest binds every other tensor by name, shape,
    dtype, codec, length and SHA-512 root digest, plus optional
    producer *claims* (plain JSON; signed, therefore attributable,
    but still only as true as the signer). Input list is not mutated.
    """
    # Duck-typed tensors leaked AttributeError on t.name (and a
    # duck with name/shape/dtype/data would be hashed/signed before
    # the writer's TensorInput gate refused it); mirror that gate.
    # Exact type (round 34, mirror round 33): a TensorInput subclass
    # with a data property returning 4 bytes at validation and 8 at
    # hashing signed a manifest with logical_bytes=4 over the 8-byte
    # hash -- inconsistent, never verifiable.
    # Exact container type (round 38): a list subclass with shifting
    # __iter__ showed a valid TensorInput to the any() gate, then
    # list(...) materialised a TensorInput subclass the exact-type
    # gate exists to refuse.
    if type(tensors) not in (list, tuple) or any(
            type(t) is not TensorInput for t in tensors):
        raise ProvenanceError(
            "tensors must be a list/tuple of TensorInput")
    tensors = list(tensors)
    private_keys = _checked_key_collection(private_keys, "private_keys")
    # R-2c closure: duplicate names rejected at this public entry
    # point, exact duplicate-name whole message, not only later at
    # the writer. Checked before the pre-existing-envelope check so
    # duplicate envelope tensors also get the exact duplicate-name
    # message (R-2 audit restriction 1); a single envelope still
    # fails with "container already carries provenance" below.
    # Exact-str name first (round 37): identity gate now refuses
    # str subclasses as malformed; keep the round-35 invalid-name
    # message for this entry point.
    for t in tensors:
        if type(t.name) is not str:
            raise ProvenanceError(f"invalid tensor name {t.name!r}")
    try:
        identity.check_unique_names([t.name for t in tensors])
    except identity.IdentityError as exc:
        raise ProvenanceError(str(exc)) from exc
    if any(t.name == PROVENANCE_TENSOR_NAME for t in tensors):
        raise ProvenanceError("container already carries provenance")
    # Mirror the writer's TensorInput gate before hashing/crypto:
    # malformed fields leaked raw TypeError/ValueError (data="x"/
    # None/int, shape="x"), and an invalid name/dtype/shape or a
    # reserved manifest name would be signed into a manifest for a
    # container the writer itself refuses to write.
    actuals = []
    for t in tensors:
        # The experimental manifest is a legitimate internal tensor
        # of an unsigned pipeline container and must be bound by the
        # signed provenance manifest. The provenance envelope itself
        # was refused above; duplicates were refused earlier.
        if t.name in _SIGNING_REFUSED_RESERVED_NAMES:
            raise ProvenanceError(identity.reserved_name_message(t.name))
        if not is_valid_tensor_name(t.name):
            raise ProvenanceError(f"invalid tensor name {t.name!r}")
        # Exact type (round 35): a str-subclass dtype with shifting
        # __eq__ passed the membership gate then leaked raw KeyError
        # (or could select a different dtype id) at directory build.
        if type(t.dtype) is not str or t.dtype not in DTYPE_IDS:
            raise ProvenanceError(f"unknown dtype {t.dtype!r}")
        if not isinstance(t.data, (bytes, bytearray, memoryview)):
            raise ProvenanceError(
                f"tensor {t.name!r}: data must be bytes-like, "
                f"got {type(t.data).__name__}")
        try:
            expected = shape_logical_bytes(t.shape, t.dtype,
                                           DEFAULT_LIMITS)
        except Exception as exc:
            raise ProvenanceError(str(exc)) from exc
        try:
            # True buffer length (round 36): len() on a bytes/
            # bytearray subclass dispatches to its __len__, so a
            # subclass claiming 2 over 8 real bytes passed this gate
            # and would sign logical_bytes=2 over the 8-byte hash
            # (bytes(t.data) below) -- inconsistent, never
            # verifiable, mirror of round 34. memoryview().nbytes
            # reads the buffer, not the override (writer already
            # plans from a view).
            actual = memoryview(t.data).nbytes
        except ValueError as exc:
            # Released memoryview: nbytes raises raw ValueError.
            raise ProvenanceError(
                f"tensor {t.name!r}: data is a released memoryview"
            ) from exc
        if actual != expected:
            raise ProvenanceError(
                f"tensor {t.name!r}: data length {actual} "
                f"!= logical bytes {expected} for shape {t.shape} "
                f"{t.dtype}")
        actuals.append(actual)
    # claims=[]/0/False used to be silently dropped by `claims or {}`
    # (signer believes claims were signed; envelope carries {}), and
    # claims="x" signed a non-object claims field. None or dict only.
    _checked_claims(claims)
    if not private_keys:
        raise ProvenanceError("at least one signing key is required")
    # logical_bytes is actuals (nbytes), not len(t.data): a cast
    # memoryview's len() is its element count (2 for two i32s),
    # so the signed manifest understated logical/total bytes vs
    # the reader's 8 and the signed container could never verify
    # (round 32). Hash the same bytes the writer stores.
    try:
        entries = [
            _tensor_entry(t.name, t.shape, t.dtype, CODEC_RAW, actual,
                          hashlib.sha512(bytes(t.data)).hexdigest())
            for t, actual in zip(tensors, actuals)
        ]
    except ValueError as exc:
        raise ProvenanceError(
            "tensor data is a released memoryview") from exc
    envelope = sign_manifest(_manifest_from_entries(entries, claims),
                             private_keys)
    encoded = _canonical_json(envelope)
    if len(encoded) > MAX_ENVELOPE_BYTES:
        raise ProvenanceError(
            f"provenance envelope is {len(encoded)} bytes, over the "
            f"{MAX_ENVELOPE_BYTES}-byte cap verification enforces")
    return tensors + [TensorInput(PROVENANCE_TENSOR_NAME,
                                  (len(encoded),), "u8", encoded)]


def _reader_entries(reader: HpsiReader):
    entries = []
    for tensor in reader.tensors:
        if tensor.name == PROVENANCE_TENSOR_NAME:
            continue
        hasher = hashlib.sha512()
        for block in reader.iter_tensor_blocks(tensor.name):
            hasher.update(block)
        entries.append(_tensor_entry(
            tensor.name, tensor.shape, tensor.dtype, tensor.codec,
            tensor.logical_bytes, hasher.hexdigest()))
    return entries


def verify_container_reader(reader: HpsiReader, trusted_public_keys,
                            policy: ProvenancePolicy | None = None) -> dict:
    """Verify a container's provenance envelope; return its manifest.

    Recomputes the tensor root digest from the actual payload bytes
    (CRC-verified per block by the reader) and requires an exact
    manifest match plus policy-conformant signatures from pinned
    keys. Any tampering with a tensor, the manifest, or a signature
    is rejected.
    """
    policy = _checked_policy(policy)
    reader = _checked_reader(reader)
    names = [t.name for t in reader.tensors]
    if names.count(PROVENANCE_TENSOR_NAME) != 1:
        raise ProvenanceError(
            "container has no provenance envelope (unsigned artifact "
            "rejected under provenance policy)")
    # Refuse by descriptor size before reading: read_tensor would
    # otherwise materialise up to the reader's 8 GiB tensor limit
    # from a hostile artifact before any signature check.
    envelope_bytes = reader.tensor(PROVENANCE_TENSOR_NAME).logical_bytes
    if envelope_bytes > MAX_ENVELOPE_BYTES:
        raise ProvenanceError(
            f"provenance envelope is {envelope_bytes} bytes, over "
            f"the {MAX_ENVELOPE_BYTES}-byte cap; refusing to load it")
    raw = reader.read_tensor(PROVENANCE_TENSOR_NAME)
    try:
        envelope = identity.strict_json_loads(raw)
    except identity.IdentityError as exc:
        raise ProvenanceError(str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise ProvenanceError("provenance envelope is not JSON") from exc
    manifest = verify_envelope(envelope, trusted_public_keys, policy)
    expected = _manifest_from_entries(_reader_entries(reader),
                                      manifest.get("claims"))
    # Canonical-bytes match, not ==: Python equality is type-blind
    # (True == 1 == 1.0), so a signed manifest carrying
    # "tensor_count": true or "major": 1.0 would match the recomputed
    # ints. The signer only ever emits exact types; require them.
    if _canonical_json(manifest) != _canonical_json(expected):
        raise ProvenanceError(
            "container tensors do not match signed provenance "
            "manifest (tampered artifact rejected)")
    return manifest


def sign_container_file(in_path, out_path, private_keys, claims=None,
                        *, no_clobber: bool = False):
    """Copy a container to *out_path* with a provenance envelope added.

    With *no_clobber* the output must not exist -- at publish time,
    not just when checked -- so signing never overwrites a file
    created while the input was being read and hashed.
    """
    # Truthiness is not consent (round 26): refuse a non-bool flag
    # before reading/hashing/signing, not only at the writer.
    if not isinstance(no_clobber, bool):
        raise TypeError("no_clobber must be a bool")
    private_keys = _checked_key_collection(private_keys, "private_keys")
    # Validate before file access (round 32): empty keys / bad
    # claims were masked by FileNotFoundError on a missing input
    # (and wasted a full read+CRC verify on a present one).
    if not private_keys:
        raise ProvenanceError("at least one signing key is required")
    _checked_claims(claims)
    with HpsiReader.open(in_path) as reader:
        reader.verify()
        tensors = [
            TensorInput(t.name, t.shape, t.dtype,
                        reader.read_tensor(t.name))
            for t in reader.tensors
        ]
    return write_container(
        out_path, sign_container_tensors(tensors, private_keys, claims),
        allow_reserved_names=True, no_clobber=no_clobber)


def verify_container_file(path, trusted_public_keys,
                          policy: ProvenancePolicy | None = None) -> dict:
    """Open, CRC-verify and provenance-verify a container file."""
    policy = _checked_policy(policy)
    if trusted_public_keys is not None:
        trusted_public_keys = _checked_key_collection(
            trusted_public_keys, "trusted_public_keys")
    with HpsiReader.open(path) as reader:
        reader.verify()
        return verify_container_reader(reader, trusted_public_keys, policy)


def provenance_overhead_bytes(reader: HpsiReader) -> int:
    """Exact file-size delta the envelope tensor adds to this container.

    Recomputes the deterministic writer layout with and without the
    provenance tensor (directories, block entries and alignment
    padding included), so payload accounting stays honest.
    """
    descriptors = list(_checked_reader(reader).tensors)
    if PROVENANCE_TENSOR_NAME not in {t.name for t in descriptors}:
        return 0

    def layout(items) -> int:
        tensor_dir = 4 + sum(
            TENSOR_FIXED_STRUCT.size + len(t.name.encode("ascii"))
            + len(t.shape) * 8 + TENSOR_TAIL_STRUCT.size for t in items)
        blocks = sum(t.block_count for t in items)
        block_dir = 4 + blocks * BLOCK_STRUCT.size
        directories_end = HEADER_SIZE + tensor_dir + block_dir
        payload_offset = ((directories_end + 7) // 8 * 8
                          if items else directories_end)
        return payload_offset + sum(t.logical_bytes for t in items)

    unsigned = [t for t in descriptors
                if t.name != PROVENANCE_TENSOR_NAME]
    return layout(descriptors) - layout(unsigned)


def envelope_tensor_bytes(envelope: dict) -> int:
    """Stored size of an envelope as a container tensor (logical bytes)."""
    if not isinstance(envelope, dict):
        raise ProvenanceError("envelope must be a dict")
    try:
        return len(_canonical_json(envelope))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ProvenanceError(
            f"envelope is not JSON data: {exc}") from exc
