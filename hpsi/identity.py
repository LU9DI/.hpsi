"""R-2 identity admission (D-15AC adopted with changes, 2026-12-15).

One name belongs to one parameter. Admission boundary per D1-A,
extended 2026-12-15 under the G9 closure plan
(docs/decisions/2026-12-15-g9-owner-decision-package.md): R-2a
reserved names cannot be claimed silently through the public
writer, R-2b intra duplicates are rejected, R-2c documented public
entry points validate identity at call time. Closure evidence is
pending independent audit; R-2 is not declared closed here.
Diagnostics are whole messages (OD-01), values encoded with
canonical JSON strings ``q(x) = json.dumps(x, ensure_ascii=False)``;
no trim, case folding or Unicode normalization anywhere.
"""
from __future__ import annotations

import json
import math


def q(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def cross_message(alias: str, alias_entry: str, canonical_entry: str) -> str:
    """Exact D4 template, whole message, no prefix."""
    return (f"alias {q(alias)} of {q(alias_entry)} names the canonical "
            f"tensor {q(canonical_entry)}; one name belongs to one parameter")


def duplicate_name_message(name: str) -> str:
    return (f"duplicate tensor name {q(name)}; "
            "one name belongs to one parameter")


EXPERIMENTAL_MANIFEST_NAME = "hpsi.experimental.manifest"
PROVENANCE_ENVELOPE_NAME = "hpsi.provenance.envelope"
RESERVED_NAMES = (EXPERIMENTAL_MANIFEST_NAME,
                  PROVENANCE_ENVELOPE_NAME)


def reserved_name_message(name: str) -> str:
    return (f"reserved tensor name {q(name)}; "
            "one name belongs to one parameter")


def duplicate_key_message(key: str) -> str:
    return (f"duplicate JSON key {q(key)}; "
            "one name belongs to one parameter")


class IdentityError(ValueError):
    """Identity collision at an admission boundary."""


def _reject_surrogates(value):
    if isinstance(value, str):
        if any(0xD800 <= ord(c) <= 0xDFFF for c in value):
            raise IdentityError("lone surrogate in JSON string; "
                                "rejected before identity checks")
    elif isinstance(value, dict):
        for k, v in value.items():
            _reject_surrogates(k)
            _reject_surrogates(v)
    elif isinstance(value, list):
        for v in value:
            _reject_surrogates(v)
    return value


def strict_json_loads(raw):
    """json.loads that rejects duplicate keys at any depth (never
    last-wins), lone surrogates and non-finite numbers: Python's
    parser otherwise accepts the non-JSON tokens NaN/Infinity/
    -Infinity and overflow literals like 1e999 (-> inf), which
    canonical re-encoding cannot represent as JSON and which
    poison equality checks (NaN != NaN). Raises
    IdentityError/ValueError."""
    if not isinstance(raw, (str, bytes, bytearray)):
        raise IdentityError(
            "JSON input must be str/bytes; "
            "rejected before identity checks")
    def hook(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise IdentityError(duplicate_key_message(key))
            obj[key] = value
        return obj
    # A size cap alone does not bound nesting: 64 KiB of "[[[[..."
    # (key file) or 400 KiB inside the 1 MiB envelope cap recurses
    # past the interpreter limit, and RecursionError is not a
    # ValueError, so it escaped every caller's error handling as a
    # traceback. Fail closed with the same whole-message class as
    # duplicate keys / lone surrogates.
    def reject_constant(token):
        raise IdentityError(f"non-finite JSON number {token}; "
                            "rejected before identity checks")

    def finite_float(text):
        value = float(text)
        if not math.isfinite(value):
            raise IdentityError(
                f"non-finite JSON number {text}; "
                "rejected before identity checks")
        return value

    try:
        return _reject_surrogates(
            json.loads(raw, object_pairs_hook=hook,
                       parse_constant=reject_constant,
                       parse_float=finite_float))
    except RecursionError as exc:
        raise IdentityError("JSON nesting too deep; "
                            "rejected before identity checks") from exc


def check_unique_names(names) -> None:
    """Reject duplicate names (intra duplicates included, R-2b) with
    the exact duplicate-name whole message; sorted scan, so the
    message is order-invariant. Malformed input (not a list/tuple of
    strings -- e.g. a bare string, mixed types, null entries) fails
    closed with a whole message, never a bare TypeError or a
    per-character scan (R-2 audit restriction 2)."""
    # Exact types, not isinstance (round 37): a str subclass with a
    # lying __hash__ made two identical names distinct set members
    # (duplicate admitted, R-2b bypass), and a list subclass with
    # shifting __iter__ showed ["a"] to validation, ["a", "a"] to
    # the scan. JSON/internal callers already pass exact types.
    if type(names) not in (list, tuple) or \
            any(type(name) is not str for name in names):
        raise IdentityError("malformed tensor name list; "
                            "one name belongs to one parameter")
    _reject_surrogates(list(names))
    seen = set()
    for name in sorted(names):
        if name in seen:
            raise IdentityError(duplicate_name_message(name))
        seen.add(name)


def check_identity_claims(claims) -> None:
    """claims: iterable of (name, entry_label). A name claimed by two
    distinct entries is rejected with the D4 message. Deterministic
    and document-order invariant: claims are sorted before checking,
    so inverted documents yield the identical message."""
    # Malformed claims fail closed whole-message, never a bare
    # TypeError/ValueError from unpacking/sorting (round 30); a bare
    # string/dict would otherwise iterate per-character/per-key.
    # Exact types (round 37, mirror above): lying-__hash__ name
    # subclasses made one name claimed by two entries look like two
    # names (cross-claim admitted); shifting-__iter__ containers
    # could likewise change claims between validation and scan.
    if type(claims) not in (list, tuple) or any(
            type(claim) not in (list, tuple) or len(claim) != 2
            or not all(type(part) is str for part in claim)
            for claim in claims):
        raise IdentityError("malformed identity claim list; "
                            "one name belongs to one parameter")
    _reject_surrogates([part for claim in claims for part in claim])
    seen = {}
    for name, entry in sorted(claims):
        owner = seen.setdefault(name, entry)
        if owner != entry:
            raise IdentityError(cross_message(name, entry, owner))
