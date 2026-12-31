"""P1: prefix-router values/max_bytes/bounded freshness + proxy
streaming/threading (TTFT) and redirect refusal."""
import hashlib
import importlib.util
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "prefix-router"))

from prefix_router import PrefixCache  # noqa: E402
from prefix_router.cache import FileSliceDep  # noqa: E402

B = 512


def pad(s, n):
    return (s * (n // len(s) + 1))[:n]


def load_cli():
    spec = importlib.util.spec_from_file_location(
        "hpsi_cli_p1", ROOT / "v1/hpsi_cli.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    return cli


class TestLookupValues(unittest.TestCase):
    def test_values_returned_in_block_order(self):
        c = PrefixCache()
        p = pad("abcdefgh", 3 * B)
        c.insert(p, values=["kv0", "kv1", "kv2"])
        r = c.lookup(p)
        self.assertEqual(r.hit_blocks, 3)
        self.assertEqual(r.values, ("kv0", "kv1", "kv2"))

    def test_partial_hit_values_and_miss_empty(self):
        c = PrefixCache()
        c.insert(pad("A", 2 * B), values=[1, 2])
        r = c.lookup(pad("A", B) + pad("Z", B))
        self.assertEqual((r.hit_blocks, r.values), (1, (1,)))
        self.assertEqual(c.lookup(pad("Z", B)).values, ())

    def test_no_values_yields_none_per_block(self):
        c = PrefixCache()
        c.insert(pad("A", 2 * B))
        self.assertEqual(c.lookup(pad("A", 2 * B)).values, (None, None))


class TestMaxBytes(unittest.TestCase):
    def test_byte_cap_evicts_lru(self):
        # Each entry: 512 block bytes + value bytes.
        c = PrefixCache(max_blocks=100, max_bytes=1600)
        c.insert(pad("A", B), values=[b"x" * 200])   # ~712
        c.insert(pad("C", B), values=[b"y" * 200])   # ~712, total 1424
        c.insert(pad("E", B), values=[b"z" * 200])   # busts -> evict A
        self.assertLessEqual(c.current_bytes, 1600)
        self.assertEqual(c.lookup(pad("A", B)).hit_blocks, 0)
        self.assertEqual(c.lookup(pad("E", B)).values, (b"z" * 200,))

    def test_oversize_entry_skipped_not_stored(self):
        c = PrefixCache(max_bytes=600)
        stored = c.insert(pad("A", B), values=[b"x" * 500])
        self.assertEqual(stored, 0)
        self.assertEqual(len(c), 0)
        self.assertEqual(c.stats["oversize_skipped"], 1)

    def test_max_bytes_none_count_cap_only(self):
        c = PrefixCache(max_blocks=2, max_bytes=None)
        for ch in "ACE":
            c.insert(pad(ch, B), values=[b"x" * 10000])
        self.assertEqual(len(c), 2)

    def test_invalid_max_bytes(self):
        with self.assertRaises(ValueError):
            PrefixCache(max_bytes=0)


class TestBoundedFreshness(unittest.TestCase):
    def _dep(self, path, text, start, end):
        return FileSliceDep(
            path=path, start=start, end=end,
            sha256=hashlib.sha256(
                text[start:end].encode()).hexdigest())

    def test_slice_near_start_of_huge_file(self):
        head = "prefixo-intacto " * 10
        text = head + "z" * 5_000_000
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "big.md")
            Path(path).write_text(text, encoding="utf-8")
            dep = self._dep(path, text, 0, len(head))
            self.assertTrue(dep.is_fresh())
            # Edit far beyond the slice: still fresh.
            with open(path, "r+b") as fh:
                fh.seek(4_000_000)
                fh.write(b"EDITADO")
            self.assertTrue(dep.is_fresh())
            # Edit inside the slice: stale.
            with open(path, "r+b") as fh:
                fh.seek(0)
                fh.write(b"X")
            self.assertFalse(dep.is_fresh())

    def test_multibyte_slice_and_truncation(self):
        text = "ação-çãõ-" * 100 + "fim"
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "u.md")
            Path(path).write_text(text, encoding="utf-8")
            self.assertTrue(self._dep(path, text, 10, 500).is_fresh())
            dep = self._dep(path, text, 0, len(text) + 10)
            self.assertFalse(dep.is_fresh())  # beyond EOF
            cache = {}
            self.assertTrue(self._dep(path, text, 0, 50).is_fresh(cache))
            # Larger slice reuses cache safely (re-reads bigger bound).
            self.assertTrue(
                self._dep(path, text, 0, len(text)).is_fresh(cache))


class TestProxyStreaming(unittest.TestCase):
    def setUp(self):
        self.redirect_hits = []
        redirect_hits = self.redirect_hits
        self.release = threading.Event()
        release = self.release

        class Upstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                self.rfile.read(length)
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", "/target")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if self.path == "/target":
                    redirect_hits.append(self.headers.get("Authorization"))
                # First chunk now, rest only after release: proves the
                # proxy streams instead of buffering the whole body.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                first = b"data: first\n\n"
                self.wfile.write(b"%x\r\n%s\r\n" % (len(first), first))
                self.wfile.flush()
                release.wait(timeout=10)
                last = b"data: last\n\n"
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n"
                                 % (len(last), last))
                self.wfile.flush()

            def log_message(self, *a):
                pass

        self.upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        self.upstream.daemon_threads = True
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
        self.release.set()
        self.proxy.shutdown()
        self.proxy.server_close()
        self.upstream.shutdown()
        self.upstream.server_close()

    def _post(self, path, extra=b""):
        sock = socket.create_connection(("127.0.0.1", self.port),
                                        timeout=5)
        sock.sendall(b"POST " + path + b" HTTP/1.1\r\nHost: x\r\n"
                     + extra + b"Content-Length: 2\r\n\r\n{}")
        return sock

    def test_first_chunk_arrives_before_upstream_finishes(self):
        with self._post(b"/stream") as sock:
            sock.settimeout(5)
            data = b""
            start = time.time()
            while b"data: first" not in data:
                chunk = sock.recv(4096)
                self.assertTrue(chunk, "proxy closed before first chunk")
                data += chunk
            self.assertLess(time.time() - start, 5)
            self.assertIn(b"200", data.splitlines()[0])
            self.assertIn(b"text/event-stream", data)
            self.release.set()
            while b"data: last" not in data:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
            self.assertIn(b"data: last", data)

    def test_concurrent_request_not_blocked_by_slow_upstream(self):
        slow = self._post(b"/stream")
        try:
            # Slow request is in flight (upstream holding); a second
            # request must still be served by another thread.
            with self._post(b"/stream") as sock:
                sock.settimeout(5)
                data = b""
                while b"data: first" not in data:
                    chunk = sock.recv(4096)
                    self.assertTrue(chunk)
                    data += chunk
        finally:
            self.release.set()
            slow.close()

    def test_redirect_refused_auth_not_replayed(self):
        with self._post(b"/redirect",
                        b"Authorization: Bearer secret-token\r\n") as sock:
            sock.settimeout(5)
            data = b""
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                data += chunk
        self.assertIn(b"502", data.splitlines()[0])
        self.assertEqual(self.redirect_hits, [])
        self.assertNotIn(b"secret-token", data)


if __name__ == "__main__":
    unittest.main()
