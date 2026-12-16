"""Fail-closed tests for the G9 evidence manifest verifier.

Missing, tampered, hash-divergent, or GO-claiming evidence must be
refused. No GO is declared here; temp copies only, no network.
"""
import copy
import hashlib
import importlib.util
import json
import pathlib
import shutil
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "g9_evidence", ROOT / "tools" / "g9_evidence.py")
g9_evidence = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g9_evidence)
MANIFEST = ROOT / "docs/gates/g9-evidence-manifest.json"


def load():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


class TestG9Evidence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmp.name)
        for path, _kind in g9_evidence.REQUIRED.values():
            dest = self.root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, dest)

    def tearDown(self):
        self.tmp.cleanup()

    def refresh(self, manifest, entry_id):
        """Re-pin one entry to the temp file (isolates semantic checks)."""
        entry = next(e for e in manifest["entries"]
                     if e["id"] == entry_id)
        data = (self.root / entry["path"]).read_bytes()
        entry["size_bytes"] = len(data)
        entry["sha256"] = hashlib.sha256(data).hexdigest()

    def test_recorded_manifest_validates_no_go(self):
        data = g9_evidence.validate(load(), root=ROOT)
        self.assertIs(data["final_go"], False)
        self.assertEqual(data["ci_status"], "not_green")
        states = {c["claim"]: c["state"]
                  for c in data["claim_ledger"]}
        self.assertEqual(states["g9-final-go"], "NO-GO")
        self.assertEqual(states["ci-green"], "NO-GO")
        self.assertEqual(states["evidence-integrity"], "GO-LOCAL")
        self.assertNotIn("GO-VERIFICADO", states.values())
        g9_evidence.validate(load(), root=self.root)

    def test_manifest_mutations_fail_closed(self):
        mutations = [
            lambda d: d.update(final_go=True),
            lambda d: d.update(final_go="false"),
            lambda d: d.update(ci_status="green"),
            lambda d: d.update(gate="GO"),
            lambda d: d.update(extra=True),
            lambda d: d.pop("entries"),
            lambda d: d["entries"].pop(),                 # missing
            lambda d: d["entries"].append(                # extra
                dict(d["entries"][0], id="zzz-extra")),
            lambda d: d["entries"].append(                # duplicate
                dict(d["entries"][0])),
            lambda d: d["entries"].reverse(),             # reordered
            lambda d: d["entries"][0].update(sha256="0" * 64),
            lambda d: d["entries"][0].update(sha256="XYZ"),
            lambda d: d["entries"][0].update(size_bytes=1),
            lambda d: d["entries"][0].update(size_bytes=True),
            lambda d: d["entries"][0].update(path="../escape"),
            lambda d: d["entries"][0].update(kind="synthetic"),
            lambda d: d["entries"][0].update(extra=1),
            lambda d: d["entries"][0].pop("sha256"),
            # Claim-ledger drift: undue GO in any form fails closed.
            lambda d: d["claim_ledger"][3].update(
                state="GO-VERIFICADO"),
            lambda d: d["claim_ledger"][3].update(state="GO-LOCAL"),
            lambda d: d["claim_ledger"][1].update(
                state="GO-VERIFICADO"),
            lambda d: d["claim_ledger"][1].update(state="GO-LOCAL"),
            lambda d: d["claim_ledger"][2].update(scope="external"),
            lambda d: d["claim_ledger"][2].update(state="GO"),
            lambda d: d["claim_ledger"].pop(),
            lambda d: d["claim_ledger"].append(
                dict(d["claim_ledger"][0])),
            lambda d: d["claim_ledger"][0].update(
                evidence=["no-such-entry"]),
            lambda d: d["claim_ledger"][0].update(evidence=[]),
            lambda d: d.pop("claim_ledger"),
        ]
        for mutate in mutations:
            data = copy.deepcopy(load())
            mutate(data)
            with self.assertRaises(g9_evidence.EvidenceError):
                g9_evidence.validate(data, root=self.root)

    def test_missing_and_tampered_evidence_fail_closed(self):
        status = self.root / "docs/gates/g9-go-status.json"
        status.unlink()
        with self.assertRaises(g9_evidence.EvidenceError):
            g9_evidence.validate(load(), root=self.root)
        shutil.copyfile(ROOT / "docs/gates/g9-go-status.json", status)
        record = self.root / g9_evidence.REQUIRED["decision-record"][0]
        record.write_bytes(record.read_bytes() + b"\ntampered\n")
        with self.assertRaises(g9_evidence.EvidenceError):
            g9_evidence.validate(load(), root=self.root)

    def test_same_size_tamper_caught_by_hash(self):
        target = self.root / "docs/ci/tests.yml"
        data = bytearray(target.read_bytes())
        data[0] ^= 1
        target.write_bytes(bytes(data))
        with self.assertRaises(g9_evidence.EvidenceError):
            g9_evidence.validate(load(), root=self.root)

    def test_repinned_go_claim_still_refused(self):
        # Even with manifest hashes refreshed to match, an affirmative
        # GO / green-CI / verified-fixture status must fail closed.
        for mutate in (
                lambda s: s.update(final_go=True),
                lambda s: s["g9"].update(status="approved",
                                         approved=True),
                lambda s: s["ci"].update(status="green"),
                lambda s: s["canonical_fixture"].update(
                    presence_verified=True),
                lambda s: s["canonical_fixture"].update(
                    synthetic_is_evidence=True)):
            status_path = self.root / "docs/gates/g9-go-status.json"
            status = json.loads(
                (ROOT / "docs/gates/g9-go-status.json")
                .read_text(encoding="utf-8"))
            mutate(status)
            status_path.write_text(json.dumps(status), encoding="utf-8")
            manifest = load()
            self.refresh(manifest, "g9-go-status")
            with self.assertRaises(g9_evidence.EvidenceError):
                g9_evidence.validate(manifest, root=self.root)

    def test_symlinked_evidence_refused(self):
        target = self.root / "docs/ci/tests.yml"
        real = self.root / "real-tests.yml"
        target.rename(real)
        try:
            target.symlink_to(real)
        except OSError:
            self.skipTest("symlinks unavailable")
        with self.assertRaises(g9_evidence.EvidenceError):
            g9_evidence.validate(load(), root=self.root)

    def test_cli_exit_codes(self):
        self.assertEqual(g9_evidence.main(
            ["--manifest", str(MANIFEST), "--root", str(ROOT)]), 0)
        bad = self.root / "bad.json"
        data = load()
        data["final_go"] = True
        bad.write_text(json.dumps(data), encoding="utf-8")
        self.assertEqual(g9_evidence.main(
            ["--manifest", str(bad), "--root", str(ROOT)]), 2)
        bad.write_text("{not json", encoding="utf-8")
        self.assertEqual(g9_evidence.main(
            ["--manifest", str(bad), "--root", str(ROOT)]), 2)
        self.assertEqual(g9_evidence.main(
            ["--manifest", str(self.root / "absent.json"),
             "--root", str(ROOT)]), 2)


if __name__ == "__main__":
    unittest.main()
