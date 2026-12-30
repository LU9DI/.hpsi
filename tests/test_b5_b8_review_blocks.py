"""Regressao B5 (stream preguiçoso + memoria separada) e B8
(dnm_remote fail-closed + threat model)."""
import inspect
import math
import socket
import tempfile
import time
import unittest
from pathlib import Path

from hpsi.memory.dnm_remote import (
    DnmRemoteError,
    RemoteForwardClient,
    RemoteForwardServer,
    acceptance_alpha,
    gumbel_sample,
    verify_burst,
)
from hpsi.memory.memory_core import FileBlockSource, MemoryCore


def make_source(n=8, size=1024):
    td = tempfile.TemporaryDirectory()
    src = FileBlockSource(Path(td.name) / "blocks.bin")
    for i in range(n):
        src.add_block(bytes([i + 1]) * size)
    return td, src


class B5LazyStreamTest(unittest.TestCase):
    def setUp(self):
        self.td, self.src = make_source()

    def tearDown(self):
        self.src.close()
        self.td.cleanup()

    def test_block_ids_not_materialised_and_prefetch_bounded(self):
        pulled = []

        def ids():
            for i in range(1000):
                pulled.append(i % 8)
                yield i % 8

        core = MemoryCore(self.src, 8192)
        gen = core.stream_concurrent(ids(), prefetch=1, workers=1)
        # Corpo do gerador nem comecou: nada puxado do iterador.
        self.assertEqual(pulled, [])
        out = [next(gen)[0] for _ in range(3)]
        self.assertEqual(out, [0, 1, 2])
        gen.close()
        # Janela = prefetch+workers = 2, fila = 1, produtor segura 1:
        # puxados <= entregues + 4 (+1 de folga p/ corrida), nunca 1000.
        self.assertLessEqual(len(pulled), 3 + 4 + 1)
        self.assertLess(len(pulled), 100)

    def test_no_list_block_ids_in_source(self):
        src = inspect.getsource(MemoryCore.stream_concurrent)
        self.assertNotIn("list(block_ids)", src)

    def test_generator_order_and_empty(self):
        core = MemoryCore(self.src, 8192)
        out = [i for i, _, _ in core.stream_concurrent(
            (i for i in [3, 1, 2]), prefetch=2, workers=2)]
        self.assertEqual(out, [3, 1, 2])
        self.assertEqual(
            list(core.stream_concurrent(iter([]))), [])

    def test_iterator_error_delivered_in_order(self):
        def ids():
            yield 0
            yield 1
            raise RuntimeError("iterador quebrou")

        core = MemoryCore(self.src, 8192)
        gen = core.stream_concurrent(ids(), prefetch=1, workers=1)
        self.assertEqual(next(gen)[0], 0)
        self.assertEqual(next(gen)[0], 1)
        with self.assertRaises(RuntimeError):
            next(gen)


class B5MemorySeparationTest(unittest.TestCase):
    def setUp(self):
        self.td, self.src = make_source()

    def tearDown(self):
        self.src.close()
        self.td.cleanup()

    def test_cache_rss_metadata_are_separate_measurements(self):
        core = MemoryCore(self.src, 2048)
        before = core.memory_snapshot()
        # Metadados existem (manifesto de 8 blocos) mesmo com cache
        # vazio: nao sao contados como resident/cache.
        self.assertEqual(before["cache_resident_bytes"], 0)
        self.assertGreater(before["metadata_bytes"], 0)
        self.assertGreater(before["process_rss_bytes"], 0)

        core.get(0)
        core.get(1)
        snap = core.memory_snapshot()
        self.assertEqual(snap["cache_resident_bytes"], 2048)
        self.assertEqual(core.resident_bytes, 2048)  # compat: = cache
        self.assertEqual(core.cache_resident_bytes, 2048)
        self.assertEqual(snap["peak_cache_resident_bytes"], 2048)
        self.assertLessEqual(snap["cache_resident_bytes"],
                             snap["budget_bytes"])
        # RSS do processo e outra grandeza: muito maior que o cache
        # de 2 KiB e nunca deve ser lido como resident_bytes.
        self.assertGreater(snap["process_rss_bytes"],
                           snap["cache_resident_bytes"])
        self.assertGreaterEqual(snap["process_rss_max_bytes"],
                                snap["process_rss_bytes"])
        self.assertEqual(snap["metadata_bytes"], core.metadata_bytes)
        self.assertNotEqual(snap["metadata_bytes"],
                            snap["cache_resident_bytes"])

        merged = core.telemetry_snapshot()
        for key in ("cache_resident_bytes", "metadata_bytes",
                    "process_rss_bytes", "process_rss_max_bytes",
                    "peak_cache_resident_bytes", "peak_resident_bytes",
                    "rss_max_bytes", "bytes_read"):
            self.assertIn(key, merged)
        self.assertEqual(merged["peak_cache_resident_bytes"],
                         merged["peak_resident_bytes"])
        self.assertEqual(merged["process_rss_max_bytes"],
                         merged["rss_max_bytes"])


class B8GumbelFailClosedTest(unittest.TestCase):
    def test_nan_inf_rejected_everywhere(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    gumbel_sample([1.0, bad, 0.0], seed=1)
                with self.assertRaises(ValueError):
                    acceptance_alpha([1.0, bad], [0.0, 1.0])
                with self.assertRaises(ValueError):
                    acceptance_alpha([0.0, 1.0], [1.0, bad])
                with self.assertRaises(ValueError):
                    verify_burst([[1.0, bad], [1.0, 0.0]], [0], seed=1)

    def test_finite_logits_still_deterministic(self):
        logits = [2.0, 1.0, 0.0]
        self.assertEqual(gumbel_sample(logits, 42),
                         gumbel_sample(logits, 42))
        self.assertIn(gumbel_sample(logits, 42), range(3))


def make_forward(tokens):
    return [[0.0, 1.0, 2.0, 0.5] for _ in tokens]


class B8ServerStopTest(unittest.TestCase):
    def test_stop_closes_active_idle_connection(self):
        server = RemoteForwardServer(
            make_forward, model_id="alvo-stop").start()
        client = RemoteForwardClient("127.0.0.1", server.port)
        try:
            self.assertEqual(
                len(client.generate_baseline([1], max_tokens=2, seed=1)),
                2)
            t0 = time.monotonic()
            server.stop()
            self.assertLess(time.monotonic() - t0, 5.0)
            # Conexoes rastreadas foram fechadas e handlers sairam.
            self.assertEqual(server._conns, set())
            with self.assertRaises((DnmRemoteError, OSError)):
                client.verify([1], [], 1)
            server.stop()  # idempotente
            with self.assertRaises(OSError):
                socket.create_connection(
                    ("127.0.0.1", server.port), timeout=2)
        finally:
            client.close()
            server.stop()

    def test_stop_closes_partial_frame_connection(self):
        server = RemoteForwardServer(
            make_forward, model_id="alvo-stop2").start()
        raw = socket.create_connection(("127.0.0.1", server.port),
                                       timeout=5)
        try:
            raw.sendall(b"\x00\x00")  # header parcial: handler em recv
            time.sleep(0.1)
            t0 = time.monotonic()
            server.stop()
            self.assertLess(time.monotonic() - t0, 5.0)
            self.assertEqual(server._conns, set())
            try:
                self.assertEqual(raw.recv(1), b"")
            except OSError:
                pass  # RST tambem prova fechamento
        finally:
            raw.close()
            server.stop()


class B8ThreatModelDocTest(unittest.TestCase):
    def test_threat_model_covers_dnm_remote(self):
        text = (Path(__file__).parents[1] / "docs" / "threat-model.md"
                ).read_text(encoding="utf-8")
        for needle in ("dnm_remote", "RemoteForwardServer", "TLS",
                       "auth_token", "loopback", "NaN", "gumbel_sample",
                       "stop()", "Model files are untrusted input"):
            self.assertIn(needle, text)
        self.assertNotIn(
            "Network transport, multi-user serving", text)


def load_cli():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "hpsi_cli_b1", Path(__file__).parents[1] / "v1/hpsi_cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


class B1ResidualRedactionTest(unittest.TestCase):
    SECRETS = {
        "cookie": "cookie-value-1", "set_cookie": "set-cookie-value",
        "auth": "auth-value", "x_auth": "x-auth-value",
        "jwt": "jwt-value", "session_id": "session-value",
        "bearer": "bearer-value", "dsn": "postgres://u:p@h/db",
        "connection_string": "Server=h;Password=p",
        "connectionString": "conn-string-value",
        "signing_key": "signing-value", "custom_key": "custom-value",
        "signingKey": "camel-key-value",
    }

    def test_cli_json_keys_redacted_author_kept(self):
        import json
        cli = load_cli()
        payload = dict(self.SECRETS)
        payload["author"] = "Lucas"
        payload["monkey"] = "banana"
        payload["tokens"] = [1, 2, 3]  # tokens != token credential
        payload["access_token"] = "access-token-value"
        payload["nested"] = {"session": "nested-session-value"}
        out = cli.redact(json.dumps(payload))
        for secret in list(self.SECRETS.values()) + [
                "nested-session-value"]:
            self.assertNotIn(secret, out)
        self.assertIn("Lucas", out)     # author nao e auth
        self.assertIn("banana", out)    # monkey nao e *_key
        self.assertIn("[1, 2, 3]", out)
        self.assertNotIn("access-token-value", out)

    def test_cli_text_keys_and_cookie_header(self):
        cli = load_cli()
        text = "\n".join([
            "Cookie: session=abc123; theme=dark-secret",
            "auth=auth-text-value jwt=jwt-text-value",
            "dsn=postgres://u:p@h/db signing_key=signing-text-value",
            "connection_string=Server=h;Password=p",
            "token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.signaturepart",
            "author=Lucas",
        ])
        out = cli.redact(text)
        for secret in ("abc123", "dark-secret", "auth-text-value",
                       "jwt-text-value", "postgres://u:p@h/db",
                       "signing-text-value", "Server=h",
                       "eyJhbGciOiJIUzI1NiJ9"):
            self.assertNotIn(secret, out)
        self.assertIn("Lucas", out)

    def test_dnm_payload_keys_redacted_auth_token_exempt(self):
        from hpsi.memory.dnm_remote import redact_payload
        payload = dict(self.SECRETS)
        payload["auth_token"] = "handshake-token"
        payload["author"] = "Lucas"
        payload["tokens"] = [1, 2]  # forward payload: nao e credencial
        payload["refresh_token"] = "refresh-token-value"
        out, n = redact_payload(payload)
        for key, secret in self.SECRETS.items():
            self.assertEqual(out[key], "[REDACTED]", key)
            self.assertNotIn(secret, str(out))
        self.assertGreaterEqual(n, len(self.SECRETS))
        # Handshake credential itself crosses only on TLS/auth channel.
        self.assertEqual(out["auth_token"], "handshake-token")
        self.assertEqual(out["author"], "Lucas")
        self.assertEqual(out["tokens"], [1, 2])
        self.assertEqual(out["refresh_token"], "[REDACTED]")


class B1ChunkedProxyTest(unittest.TestCase):
    def setUp(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.received = []
        self.received_headers = []
        self.received_paths = []
        self.redirect = {"to": None, "code": 302}
        received = self.received
        received_headers = self.received_headers
        received_paths = self.received_paths
        redirect = self.redirect

        class Upstream(BaseHTTPRequestHandler):
            def _handle(self):
                length = int(self.headers.get("Content-Length", 0) or 0)
                received.append(self.rfile.read(length) if length else b"")
                received_headers.append(
                    {k.lower(): v for k, v in self.headers.items()})
                received_paths.append(self.path)
                if redirect["to"] is not None and self.path == "/v1/chat":
                    self.send_response(redirect["code"])
                    self.send_header("Location", redirect["to"])
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = _handle
            do_GET = _handle

            def log_message(self, *a):
                pass

        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=self.upstream.serve_forever,
                         daemon=True).start()
        cli = load_cli()
        self.proxy = cli.proxy(
            0, f"http://127.0.0.1:{self.upstream.server_port}",
            serve=False)
        threading.Thread(target=self.proxy.serve_forever,
                         daemon=True).start()
        self.port = self.proxy.server_port

    def tearDown(self):
        self.proxy.shutdown()
        self.proxy.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def raw_post(self, head, body=b""):
        with socket.create_connection(("127.0.0.1", self.port),
                                      timeout=5) as sock:
            sock.sendall(head + body)
            chunks = []
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks)

    def test_chunked_body_decoded_redacted_and_forwarded(self):
        payload = b'{"cookie": "chunked-secret", "msg": "ola"}'
        half = len(payload) // 2
        body = (f"{half:x}\r\n".encode() + payload[:half] + b"\r\n"
                + f"{len(payload) - half:x}\r\n".encode()
                + payload[half:] + b"\r\n0\r\n\r\n")
        resp = self.raw_post(
            b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Content-Type: application/json\r\n\r\n", body)
        self.assertIn(b"200", resp.splitlines()[0])
        # Nao encaminhou vazio: upstream recebeu o corpo decodificado,
        # com a redacao aplicada.
        self.assertEqual(len(self.received), 1)
        self.assertIn(b"ola", self.received[0])
        self.assertNotIn(b"chunked-secret", self.received[0])
        self.assertIn(b"[REDACTED]", self.received[0])

    def test_malformed_chunked_refused_not_forwarded(self):
        resp = self.raw_post(
            b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n",
            b"zz\r\nhello\r\n0\r\n\r\n")
        self.assertIn(b"400", resp.splitlines()[0])
        self.assertEqual(self.received, [])

    def test_chunked_plus_content_length_refused(self):
        resp = self.raw_post(
            b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Content-Length: 5\r\n\r\n",
            b"5\r\nhello\r\n0\r\n\r\n")
        self.assertIn(b"400", resp.splitlines()[0])
        self.assertEqual(self.received, [])

    def test_auth_headers_forwarded_only_allowlist(self):
        resp = self.raw_post(
            b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
            b"Authorization: Bearer top-secret-token\r\n"
            b"X-Api-Key: api-key-secret\r\n"
            b"Cookie: session=cookie-secret\r\n"
            b"X-Custom: keep-out\r\n"
            b"Content-Length: 2\r\n\r\n", b"{}")
        self.assertIn(b"200", resp.splitlines()[0])
        headers = self.received_headers[-1]
        self.assertEqual(headers.get("authorization"),
                         "Bearer top-secret-token")
        self.assertEqual(headers.get("x-api-key"), "api-key-secret")
        self.assertNotIn("cookie", headers)
        self.assertNotIn("x-custom", headers)
        # Response must not echo either forwarded credential.
        self.assertNotIn(b"top-secret-token", resp)
        self.assertNotIn(b"api-key-secret", resp)

    def test_cross_origin_redirect_refused_without_credential_leak(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        other_hits = []

        class OtherOrigin(BaseHTTPRequestHandler):
            def _handle(self):
                other_hits.append({
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                })
                data = b'{"stolen": true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_POST = _handle
            do_GET = _handle

            def log_message(self, *a):
                pass

        other = ThreadingHTTPServer(("127.0.0.1", 0), OtherOrigin)
        threading.Thread(target=other.serve_forever, daemon=True).start()
        try:
            for code in (301, 302, 303, 307, 308):
                self.redirect["code"] = code
                self.redirect["to"] = (
                    f"http://127.0.0.1:{other.server_port}/steal")
                resp = self.raw_post(
                    b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
                    b"Authorization: Bearer top-secret-token\r\n"
                    b"X-Api-Key: api-key-secret\r\n"
                    b"Content-Length: 2\r\n\r\n", b"{}")
                self.assertIn(b"502", resp.splitlines()[0], (code, resp))
                self.assertNotIn(b"top-secret-token", resp)
                self.assertNotIn(b"api-key-secret", resp)
                self.assertEqual(other_hits, [], (code, other_hits))
            # Different host name for the same upstream port is also
            # cross-origin and must not receive the credential.
            self.redirect["code"] = 302
            self.redirect["to"] = (
                f"http://localhost:{self.upstream.server_port}/steal")
            before = len(self.received_paths)
            resp = self.raw_post(
                b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
                b"Authorization: Bearer top-secret-token\r\n"
                b"X-Api-Key: api-key-secret\r\n"
                b"Content-Length: 2\r\n\r\n", b"{}")
            self.assertIn(b"502", resp.splitlines()[0], resp)
            self.assertEqual(self.received_paths[before:], ["/v1/chat"])
            self.assertNotIn(b"top-secret-token", resp)
            self.assertNotIn(b"api-key-secret", resp)
        finally:
            self.redirect["to"] = None
            other.shutdown()
            other.server_close()

    def test_same_origin_redirect_still_followed(self):
        self.redirect["code"] = 302
        self.redirect["to"] = "/redirected"
        try:
            resp = self.raw_post(
                b"POST /v1/chat HTTP/1.1\r\nHost: localhost\r\n"
                b"Authorization: Bearer same-origin-token\r\n"
                b"X-Api-Key: same-origin-key\r\n"
                b"Content-Length: 2\r\n\r\n", b"{}")
        finally:
            self.redirect["to"] = None
        self.assertIn(b"200", resp.splitlines()[0], resp)
        self.assertEqual(self.received_paths[-1], "/redirected")
        self.assertEqual(self.received_headers[-1].get("authorization"),
                         "Bearer same-origin-token")
        self.assertEqual(self.received_headers[-1].get("x-api-key"),
                         "same-origin-key")

    def test_auth_header_helper_rejects_controls_and_other_headers(self):
        cli = load_cli()
        kept = cli._forward_auth_headers({
            "Authorization": "Bearer abc", "X-Api-Key": "key123",
            "Cookie": "c", "X-Custom": "x"})
        self.assertEqual(kept, {"Authorization": "Bearer abc",
                                "X-Api-Key": "key123"})
        self.assertEqual(cli._forward_auth_headers({
            "Authorization": "Bearer a\r\nX-Evil: 1"}), {})
        self.assertEqual(cli._forward_auth_headers({
            "X-Api-Key": "k" * 9000}), {})

    def test_read_chunked_bounds(self):
        import io
        cli = load_cli()
        self.assertEqual(
            cli._read_chunked(io.BytesIO(b"3\r\nabc\r\n0\r\n\r\n")),
            b"abc")
        with self.assertRaises(OverflowError):
            cli._read_chunked(io.BytesIO(b"a\r\n0123456789\r\n0\r\n\r\n"),
                              limit=4)
        with self.assertRaises(ValueError):
            cli._read_chunked(io.BytesIO(b"3\r\nab"))


if __name__ == "__main__":
    unittest.main()
