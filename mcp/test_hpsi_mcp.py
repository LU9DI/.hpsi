#!/usr/bin/env python3
"""Offline tests for hpsi_mcp v2 (stdlib unittest, US$0).

Covers v1 contract plus: read JIT retain+expand, superseded,
symbols (SQLite), LRU 512 cap, redaction FNR corpus, path:line.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fnr_redaction import measure  # noqa: E402
from hpsi_mcp import HpsiMcp, MemoriaSessao, MAX_SLICES_DEFAULT  # noqa: E402


class TestMcp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        (self.repo / "writer.py").write_text(
            "def header():\n    return crc32(b'x')\n", encoding="utf-8")
        self.mcp = HpsiMcp(str(self.repo))

    def tearDown(self):
        self.tmp.cleanup()

    def call(self, name, args):
        r = self.mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": name, "arguments": args}})
        return json.loads(r["result"]["content"][0]["text"])

    # -- v1 contract -------------------------------------------------
    def test_initialize_and_tools(self):
        r = self.mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
        self.assertEqual(r["result"]["serverInfo"]["name"], "hpsi-mcp")
        self.assertEqual(r["result"]["serverInfo"]["version"], "0.2.0")
        r = self.mcp.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        names = [t["name"] for t in r["result"]["tools"]]
        self.assertEqual(names, ["hpsi_index", "hpsi_query", "hpsi_read",
                                 "hpsi_symbol", "hpsi_status"])

    def test_query_fallback_labelled_with_citation(self):
        out = self.call("hpsi_query", {"query": "writer header crc32", "top_k": 5})
        self.assertIn("grep-fallback", out["engine"])
        self.assertTrue(out["hits"])
        for hit in out["hits"]:
            self.assertIsInstance(hit["line"], int)
            self.assertGreaterEqual(hit["line"], 1)
            self.assertEqual(hit["citation"], f"{hit['path']}:{hit['line']}")
            self.assertNotIn("None", hit["citation"])
        self.assertIn(out["suggested_action"], ("answer_now", "read_more"))

    def test_read_covered_stub(self):
        a = self.call("hpsi_read", {"path": "writer.py", "start_line": 1, "end_line": 2})
        b = self.call("hpsi_read", {"path": "writer.py", "start_line": 1, "end_line": 2})
        self.assertEqual(a["status"], "ok")
        self.assertEqual(b["status"], "covered")
        self.assertIn("[covered]", b["content"])
        st = self.call("hpsi_status", {})
        self.assertEqual(st["session"]["stub_hits"], 1)

    def test_path_escape_blocked_and_redaction(self):
        (self.repo / "s.txt").write_text("token = abcdefgh12345678\n", encoding="utf-8")
        out = self.call("hpsi_read", {"path": "s.txt"})
        self.assertNotIn("abcdefgh12345678", out["content"])
        r = self.mcp.handle({"jsonrpc": "2.0", "id": 9, "method": "tools/call",
                             "params": {"name": "hpsi_read",
                                        "arguments": {"path": "../etc/passwd"}}})
        self.assertTrue(r["result"]["isError"])

    # -- superseded --------------------------------------------------
    def test_superseded_after_edit_same_size(self):
        self.call("hpsi_read", {"path": "writer.py", "start_line": 1, "end_line": 2})
        (self.repo / "writer.py").write_text(
            "def header():\n    return crc64(b'x')\n", encoding="utf-8")
        out = self.call("hpsi_read", {"path": "writer.py", "start_line": 1, "end_line": 2})
        self.assertEqual(out["status"], "delta")
        self.assertIn("crc64", out["content"])
        self.assertIn("[superseded]", out["content"])
        self.assertEqual(out["generation"], 2)
        self.assertEqual(out["superseded"]["superseded_generation"], 1)
        self.assertEqual(out["superseded"]["superseded_by_generation"], 2)
        self.assertNotEqual(out["superseded"]["superseded_hash"],
                            out["superseded"]["superseded_by_hash"])
        st = self.call("hpsi_status", {})
        self.assertEqual(st["session"]["superseded_hits"], 1)
        self.assertEqual(len(st["session"]["superseded_recent"]), 1)

    # -- read JIT retain + expand ------------------------------------
    def test_jit_retain_then_expand(self):
        lines = [f"noise line {i}" for i in range(1, 101)]
        lines[49] = "needle crc32 header here"  # line 50
        (self.repo / "big.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
        jit = self.call("hpsi_read", {"path": "big.py", "start_line": 1,
                                      "end_line": 100, "focus": "needle"})
        self.assertEqual(jit["status"], "jit")
        self.assertIn("big.py:50:", jit["content"])
        self.assertIn("big.py:48:", jit["content"])   # context retained
        self.assertNotIn("noise line 10", jit["content"])  # noise filtered
        self.assertGreater(jit["omitted_lines"], 90)
        self.assertTrue(jit["expandable"])
        # Expand: same range without focus returns only the omitted lines.
        exp = self.call("hpsi_read", {"path": "big.py", "start_line": 1,
                                      "end_line": 100, "max_chars": 20000})
        self.assertEqual(exp["status"], "expanded")
        self.assertIn("noise line 10", exp["content"])
        self.assertNotIn("needle crc32", exp["content"])  # no duplication
        # Now fully covered.
        again = self.call("hpsi_read", {"path": "big.py", "start_line": 1,
                                        "end_line": 100})
        self.assertEqual(again["status"], "covered")
        st = self.call("hpsi_status", {})
        self.assertEqual(st["session"]["jit_hits"], 1)
        self.assertEqual(st["session"]["expanded_hits"], 1)

    def test_jit_no_match_omits_all_expandable(self):
        jit = self.call("hpsi_read", {"path": "writer.py", "start_line": 1,
                                      "end_line": 2, "focus": "zzz_absent"})
        self.assertEqual(jit["status"], "jit")
        self.assertEqual(jit["omitted_lines"], 2)
        exp = self.call("hpsi_read", {"path": "writer.py", "start_line": 1,
                                      "end_line": 2})
        self.assertIn("crc32", exp["content"])

    def test_truncated_slice_not_marked_covered(self):
        lines = [f"line {i} " + "x" * 90 for i in range(1, 101)]
        (self.repo / "long.py").write_text("\n".join(lines) + "\n", encoding="utf-8")
        a = self.call("hpsi_read", {"path": "long.py", "start_line": 1,
                                    "end_line": 100, "max_chars": 1000})
        self.assertTrue(a["truncated"])
        b = self.call("hpsi_read", {"path": "long.py", "start_line": 1,
                                    "end_line": 100, "max_chars": 1000})
        self.assertNotEqual(b["status"], "covered")  # next chunk, not stub
        self.assertNotEqual(a["content"], b["content"])

    # -- symbols -----------------------------------------------------
    def test_symbols_exact_prefix_and_rebuild(self):
        (self.repo / "mod.py").write_text(
            "class Writer:\n    pass\n\ndef build_container():\n    pass\n",
            encoding="utf-8")
        (self.repo / "app.js").write_text(
            "export function renderPage() {}\nconst helperFn = () => 1;\n",
            encoding="utf-8")
        out = self.call("hpsi_symbol", {"name": "build_container"})
        self.assertEqual(out["hits"][0]["citation"], "mod.py:4")
        self.assertEqual(out["hits"][0]["kind"], "function")
        out = self.call("hpsi_symbol", {"name": "Writer"})
        self.assertEqual(out["hits"][0]["citation"], "mod.py:1")
        self.assertEqual(out["hits"][0]["kind"], "class")
        out = self.call("hpsi_symbol", {"name": "render"})
        self.assertEqual(out["hits"][0]["citation"], "app.js:1")
        out = self.call("hpsi_symbol", {"name": "helperFn"})
        self.assertEqual(out["hits"][0]["citation"], "app.js:2")
        # Edit -> fingerprint changes -> table rebuilt lazily.
        (self.repo / "mod.py").write_text(
            "\n\n\ndef build_container():\n    pass\n", encoding="utf-8")
        out = self.call("hpsi_symbol", {"name": "build_container"})
        self.assertEqual(out["hits"][0]["citation"], "mod.py:4")
        (self.repo / "mod.py").write_text(
            "def build_container():\n    pass\n", encoding="utf-8")
        out = self.call("hpsi_symbol", {"name": "build_container"})
        self.assertEqual(out["hits"][0]["citation"], "mod.py:1")

    def test_index_builds_symbols(self):
        out = self.call("hpsi_index", {})
        self.assertTrue(out["ok"])
        self.assertGreaterEqual(out["symbols"], 1)  # header() in writer.py

    # -- LRU cap -----------------------------------------------------
    def test_lru_default_512_and_eviction(self):
        self.assertEqual(MAX_SLICES_DEFAULT, 512)
        self.assertEqual(MemoriaSessao().max_slices, 512)
        mem = MemoriaSessao(max_slices=3)
        for i in range(6):
            mem.read(f"f{i}.py", [f"content {i}"], 1, 1, 4000)
        st = mem.status()
        self.assertLessEqual(st["slices"], 3)
        self.assertGreater(st["evicted_slices"], 0)
        self.assertEqual(st["lru_cap"], 3)
        # Most recent still covered; evicted oldest is re-delivered.
        self.assertEqual(mem.read("f5.py", ["content 5"], 1, 1, 4000)["status"],
                         "covered")
        self.assertEqual(mem.read("f0.py", ["content 0"], 1, 1, 4000)["status"],
                         "ok")

    def test_lru_touch_protects_recent(self):
        mem = MemoriaSessao(max_slices=2)
        mem.read("a.py", ["a"], 1, 1, 4000)
        mem.read("b.py", ["b"], 1, 1, 4000)
        mem.read("a.py", ["a"], 1, 1, 4000)  # touch a -> b is LRU
        mem.read("c.py", ["c"], 1, 1, 4000)  # evicts b, not a
        self.assertEqual(mem.read("a.py", ["a"], 1, 1, 4000)["status"], "covered")
        self.assertEqual(mem.read("b.py", ["b"], 1, 1, 4000)["status"], "ok")

    # -- redaction FNR -----------------------------------------------
    def test_redaction_fnr_zero_on_corpus(self):
        result = measure()
        self.assertEqual(result["leaked"], [], result)
        self.assertEqual(result["fnr"], 0.0)
        self.assertEqual(result["false_positives"], [])
        self.assertGreaterEqual(result["cases"], 40)


if __name__ == "__main__":
    unittest.main()
