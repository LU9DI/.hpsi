import contextlib
import importlib.util
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "hpsi_cli_p0", Path(__file__).parents[1] / "v1" / "hpsi_cli.py"
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


class V1CliP0Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "repo"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, rel, text):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_incremental_reuse_update_and_delete(self):
        self.write("a.py", "alpha retry limit\n")
        self.write("b.md", "beta guide\n")
        first = quiet(cli.index, self.root)
        self.assertEqual(first["updated_files"], 2)
        second = quiet(cli.index, self.root)
        self.assertEqual(second["reused_files"], 2)
        self.assertEqual(second["updated_files"], 0)
        self.write("a.py", "alpha retry ceiling changed\n")
        third = quiet(cli.index, self.root)
        self.assertEqual(third["updated_files"], 1)
        self.assertEqual(third["reused_files"], 1)
        (self.root / "b.md").unlink()
        fourth = quiet(cli.index, self.root)
        self.assertEqual(fourth["removed_files"], 1)
        self.assertEqual(quiet(cli.query, self.root, "beta"), [])

    def test_gitignore_size_and_binary_limits(self):
        self.write(".gitignore", "ignored/\n*.gen.py\n!important.gen.py\n")
        self.write("ignored/secret.py", "needle ignored\n")
        self.write("x.gen.py", "needle generated\n")
        self.write("important.gen.py", "needle important\n")
        self.write("big.py", "needle " + "x" * 200)
        stats = quiet(cli.index, self.root, max_file_bytes=100)
        self.assertGreaterEqual(stats["ignored"], 2)
        self.assertEqual(stats["skipped_large"], 1)
        results = quiet(cli.query, self.root, "needle")
        self.assertEqual([r["path"] for r in results], ["important.gen.py"])

    def test_external_symlink_blocked(self):
        outside = Path(self.tmp.name) / "outside.py"
        outside.write_text("needle outside\n", encoding="utf-8")
        try:
            os.symlink(outside, self.root / "linked.py")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        self.write("inside.py", "needle inside\n")
        stats = quiet(cli.index, self.root)
        self.assertEqual(stats["skipped_symlink"], 1)
        results = quiet(cli.query, self.root, "needle")
        self.assertEqual([r["path"] for r in results], ["inside.py"])

    def test_fts_snippet_is_centered_not_blind_prefix(self):
        filler = "\n".join(f"filler line {i}" for i in range(39))
        self.write("doc.md", filler + "\nneedle at the end\n")
        quiet(cli.index, self.root)
        results = quiet(cli.query, self.root, "needle")
        self.assertEqual(len(results), 1)
        self.assertIn("needle at the end", results[0]["snippet"])

    def test_query_never_serves_stale_candidate(self):
        path = self.write("a.py", "needle old value\n")
        quiet(cli.index, self.root)
        path.write_text("replacement current value\n", encoding="utf-8")
        self.assertEqual(quiet(cli.query, self.root, "needle"), [])
        results = quiet(cli.query, self.root, "replacement")
        self.assertEqual([r["path"] for r in results], ["a.py"])
        path.unlink()
        self.assertEqual(quiet(cli.query, self.root, "replacement"), [])

    def test_old_schema_migrates(self):
        directory = self.root / ".hpsi-v1"
        directory.mkdir()
        conn = sqlite3.connect(directory / "index.db")
        conn.execute("CREATE TABLE chunks(path TEXT,line INT,text TEXT,hash TEXT)")
        conn.execute("INSERT INTO chunks VALUES('old.py',1,'needle old','x')")
        conn.commit()
        conn.close()
        self.write("new.py", "needle new\n")
        quiet(cli.index, self.root)
        results = quiet(cli.query, self.root, "needle")
        self.assertEqual([r["path"] for r in results], ["new.py"])

    def test_secret_redacted_before_sqlite_fts_wal(self):
        canary = "CANARY-FAKE-SECRET-0001"
        self.write("a.py", f'api_key="{canary}"\nneedle\n')
        quiet(cli.index, self.root)
        directory = self.root / ".hpsi-v1"
        for name in ("index.db", "index.db-wal", "index.db-shm"):
            path = directory / name
            if path.exists():
                self.assertNotIn(canary.encode(), path.read_bytes(), name)
        results = quiet(cli.query, self.root, "needle")
        self.assertIn("[REDACTED]", results[0]["snippet"])
        self.assertNotIn(canary, results[0]["snippet"])

    def test_pre_v2_index_purged_on_connect(self):
        canary = "CANARY-FAKE-SECRET-0002"
        self.write("a.py", f'api_key="{canary}"\nneedle\n')
        quiet(cli.index, self.root)
        directory = self.root / ".hpsi-v1"
        conn = sqlite3.connect(directory / "index.db")
        conn.execute("PRAGMA user_version=0")
        conn.execute("UPDATE chunks SET text=?", (f'api_key="{canary}" needle',))
        conn.commit(); conn.close()
        quiet(cli.index, self.root)
        for path in directory.iterdir():
            self.assertNotIn(canary.encode(), path.read_bytes(), path.name)
        conn = sqlite3.connect(directory / "index.db")
        self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 2)
        self.assertEqual(conn.execute("PRAGMA secure_delete").fetchone()[0], 1)
        conn.close()

    def test_internal_symlink_also_blocked(self):
        self.write("real.py", "needle real\n")
        try:
            os.symlink(self.root / "real.py", self.root / "linked.py")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        stats = quiet(cli.index, self.root)
        self.assertEqual(stats["skipped_symlink"], 1)

    def test_redact_regex_boundaries_and_bare_prefixes(self):
        self.assertEqual(cli.redact("per_token = 5"), "per_token = 5")
        self.assertNotIn("CANARY", cli.redact('api_token="CANARY-FAKE-0003"'))
        self.assertNotIn("CANARY", cli.redact("sk-CANARYFAKE0004"))
        self.assertNotIn("CANARY", cli.redact("AKIACANARYFAKE000500"))


if __name__ == "__main__":
    unittest.main()
