"""R-2 identity admission (D-15AC adopted with changes, 2026-12-15).

One name belongs to one parameter, at the parser/admission boundary
only (D1-A): constructing objects directly through public APIs is
R-2c, still open, and is not claimed protected here. Diagnostics are
whole messages (OD-01), values encoded with canonical JSON strings
``q(x) = json.dumps(x, ensure_ascii=False)``; no trim, case folding
or Unicode normalization anywhere in comparison or message.
"""
from __future__ import annotations

import json


def q(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def cross_message(alias: str, alias_entry: str, canonical_entry: str) -> str:
    """Exact D4 template, whole message, no prefix."""
    return (f"alias {q(alias)} of {q(alias_entry)} names the canonical "
            f"tensor {q(canonical_entry)}; one name belongs to one parameter")


def duplicate_name_message(name: str) -> str:
    return (f"duplicate tensor name {q(name)}; "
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
    last-wins) and lone surrogates. Raises IdentityError/ValueError."""
    def hook(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise IdentityError(duplicate_key_message(key))
            obj[key] = value
        return obj
    return _reject_surrogates(json.loads(raw, object_pairs_hook=hook))


def check_identity_claims(claims) -> None:
    """claims: iterable of (name, entry_label). A name claimed by two
    distinct entries is rejected with the D4 message. Deterministic
    and document-order invariant: claims are sorted before checking,
    so inverted documents yield the identical message."""
    seen = {}
    for name, entry in sorted(claims):
        owner = seen.setdefault(name, entry)
        if owner != entry:
            raise IdentityError(cross_message(name, entry, owner))
