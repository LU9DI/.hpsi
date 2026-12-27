"""Optional decoupled codec plugins: registry, envelope, fail-closed."""
import unittest
from unittest import mock

from hpsi.memory.codec_plugin import (
    CodecPluginError, CodecRegistry, default_registry)


class _Reverse:
    name = "reverse-test"
    version = "1"

    def encode(self, data):
        return bytes(data)[::-1]

    def decode(self, data):
        return bytes(data)[::-1]


class CodecPluginTest(unittest.TestCase):
    def test_builtins_roundtrip_and_identity_is_noop(self):
        reg = default_registry()
        self.assertEqual(reg.names(), ["identity", "zlib"])
        data = b"hpsi-block" * 100
        for name in reg.names():
            env = reg.encode_block(name, data)
            self.assertEqual(env["codec"], name)
            self.assertEqual(reg.decode_block(env), data)
        import base64
        env = reg.encode_block("identity", data)
        self.assertEqual(base64.b64decode(env["encoded_b64"]), data)
        self.assertLess(len(reg.encode_block("zlib", data)["encoded_b64"]),
                        len(data))

    def test_custom_plugin_register_and_duplicate_rejected(self):
        reg = CodecRegistry()
        reg.register(_Reverse())
        env = reg.encode_block("reverse-test", b"abc")
        self.assertEqual(reg.decode_block(env), b"abc")
        with self.assertRaises(CodecPluginError):
            reg.register(_Reverse())
        reg.register(_Reverse(), replace=True)

    def test_unknown_and_malformed_fail_closed(self):
        reg = default_registry()
        with self.assertRaises(CodecPluginError):  # no identity fallback
            reg.encode_block("nope", b"x")
        with self.assertRaises(CodecPluginError):
            reg.decode_block({"codec": "nope", "codec_version": "1",
                              "plain_bytes": 1, "plain_sha256": "0" * 64,
                              "encoded_b64": "eA=="})
        with self.assertRaises(CodecPluginError):
            reg.register(object())
        bad = _Reverse()
        bad.name = "Bad Name!"
        with self.assertRaises(CodecPluginError):
            reg.register(bad)

    def test_tampered_envelope_rejected(self):
        reg = default_registry()
        env = reg.encode_block("zlib", b"payload" * 10)
        for mutation in ({"plain_sha256": "0" * 64},
                         {"plain_bytes": 1},
                         {"codec_version": "99"},
                         {"encoded_b64": "!!!"}):
            with self.assertRaises(CodecPluginError, msg=str(mutation)):
                reg.decode_block({**env, **mutation})

    def test_entry_points_only_on_explicit_load(self):
        reg = CodecRegistry()
        self.assertNotIn("reverse-test", reg.names())

        class FakeEntry:
            name = "reverse-test"

            def load(self):
                return _Reverse

        with mock.patch("importlib.metadata.entry_points",
                        return_value=[FakeEntry()]):
            self.assertEqual(reg.load_entry_points(), ["reverse-test"])
        self.assertIn("reverse-test", reg.names())

        class BrokenEntry:
            name = "broken"

            def load(self):
                raise ImportError("boom")

        with mock.patch("importlib.metadata.entry_points",
                        return_value=[BrokenEntry()]):
            with self.assertRaises(CodecPluginError):
                CodecRegistry().load_entry_points()


if __name__ == "__main__":
    unittest.main()
