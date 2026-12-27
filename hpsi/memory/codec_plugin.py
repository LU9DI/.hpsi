"""Optional, decoupled codec plugins for HPSI memory blocks.

Stdlib only. Nothing in the core imports a concrete codec: callers opt
in by name through a :class:`CodecRegistry`. Built-ins are ``identity``
(the no-op default; absence of a plugin never changes bytes) and
``zlib``. Third parties register either programmatically or via the
``hpsi.codecs`` entry-point group, discovered lazily and only when
:meth:`CodecRegistry.load_entry_points` is called explicitly -- import
of this module loads no plugin code.

Fail-closed: unknown names, duplicate registration, malformed plugins
and decode output whose SHA-256 differs from the envelope all raise
:class:`CodecPluginError`; there is no silent fallback to identity.
"""
from __future__ import annotations

import base64
import hashlib
import re
import zlib
from typing import Protocol, runtime_checkable

ENTRY_POINT_GROUP = "hpsi.codecs"
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


class CodecPluginError(ValueError):
    pass


@runtime_checkable
class CodecPlugin(Protocol):
    """Structural contract: ``name``/``version`` attrs + bytes round-trip."""

    name: str
    version: str

    def encode(self, data: bytes) -> bytes: ...
    def decode(self, data: bytes) -> bytes: ...


class IdentityCodec:
    name = "identity"
    version = "1"

    def encode(self, data: bytes) -> bytes:
        return bytes(data)

    def decode(self, data: bytes) -> bytes:
        return bytes(data)


class ZlibCodec:
    name = "zlib"
    version = "1"

    def encode(self, data: bytes) -> bytes:
        return zlib.compress(bytes(data), level=6)

    def decode(self, data: bytes) -> bytes:
        try:
            return zlib.decompress(bytes(data))
        except zlib.error as exc:
            raise CodecPluginError(f"zlib decode failed: {exc}") from exc


def _validate(plugin) -> None:
    name = getattr(plugin, "name", None)
    version = getattr(plugin, "version", None)
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise CodecPluginError(f"invalid codec name {name!r}")
    if not isinstance(version, str) or not version:
        raise CodecPluginError(f"codec {name}: version must be non-empty str")
    for method in ("encode", "decode"):
        if not callable(getattr(plugin, method, None)):
            raise CodecPluginError(f"codec {name}: missing {method}()")


class CodecRegistry:
    """Name -> plugin map. Fresh registries hold only the built-ins."""

    def __init__(self, *, builtins: bool = True):
        self._plugins = {}
        if builtins:
            for plugin in (IdentityCodec(), ZlibCodec()):
                self._plugins[plugin.name] = plugin

    def register(self, plugin, *, replace: bool = False):
        _validate(plugin)
        if plugin.name in self._plugins and not replace:
            raise CodecPluginError(f"codec {plugin.name!r} already registered")
        self._plugins[plugin.name] = plugin
        return plugin

    def get(self, name: str):
        try:
            return self._plugins[name]
        except KeyError:
            raise CodecPluginError(
                f"unknown codec {name!r}; registered: {self.names()}") from None

    def names(self) -> list:
        return sorted(self._plugins)

    def load_entry_points(self, group: str = ENTRY_POINT_GROUP) -> list:
        """Explicitly load ``hpsi.codecs`` entry points; return new names.

        An entry point may resolve to a plugin instance or to a factory
        (class/callable returning one). Load failures propagate wrapped,
        never swallowed.
        """
        from importlib import metadata

        loaded = []
        for entry in metadata.entry_points(group=group):
            try:
                obj = entry.load()
                plugin = obj() if isinstance(obj, type) else obj
                if not hasattr(plugin, "encode") and callable(plugin):
                    plugin = plugin()
            except Exception as exc:
                raise CodecPluginError(
                    f"entry point {entry.name!r} failed to load: {exc}") from exc
            self.register(plugin)
            loaded.append(plugin.name)
        return loaded

    def encode_block(self, name: str, data: bytes) -> dict:
        """Encode into a JSON-able envelope pinning the plaintext hash."""
        plugin = self.get(name)
        raw = bytes(data)
        encoded = plugin.encode(raw)
        if not isinstance(encoded, (bytes, bytearray)):
            raise CodecPluginError(f"codec {name}: encode() must return bytes")
        return {
            "codec": plugin.name,
            "codec_version": plugin.version,
            "plain_bytes": len(raw),
            "plain_sha256": hashlib.sha256(raw).hexdigest(),
            "encoded_b64": base64.b64encode(bytes(encoded)).decode(),
        }

    def decode_block(self, envelope: dict) -> bytes:
        """Decode an envelope, verifying length + SHA-256 fail-closed."""
        if not isinstance(envelope, dict):
            raise CodecPluginError("envelope must be a dict")
        plugin = self.get(envelope.get("codec"))
        if envelope.get("codec_version") != plugin.version:
            raise CodecPluginError(
                f"codec {plugin.name}: envelope version "
                f"{envelope.get('codec_version')!r} != {plugin.version!r}")
        try:
            encoded = base64.b64decode(envelope["encoded_b64"], validate=True)
        except Exception as exc:
            raise CodecPluginError(f"encoded_b64 invalid: {exc}") from exc
        raw = plugin.decode(encoded)
        if not isinstance(raw, (bytes, bytearray)):
            raise CodecPluginError(f"codec {plugin.name}: decode() must return bytes")
        raw = bytes(raw)
        if len(raw) != envelope.get("plain_bytes"):
            raise CodecPluginError("decoded length mismatch")
        if hashlib.sha256(raw).hexdigest() != envelope.get("plain_sha256"):
            raise CodecPluginError("decoded sha256 mismatch")
        return raw


def default_registry() -> CodecRegistry:
    """Built-ins only; entry points are never auto-loaded."""
    return CodecRegistry()
