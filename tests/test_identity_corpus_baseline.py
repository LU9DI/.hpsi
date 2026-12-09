"""D-15AD G1 regression baseline for the 21 D-15AB v1 manifests."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import audit_hpsi_container as hpsi  # noqa: E402

BASELINE = REPO_ROOT / "tests" / "fixtures" / "identity_corpus_baseline.json"
ALIASES = REPO_ROOT / "tests" / "fixtures" / "identity_alias_cases.json"


def materialize(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


class IdentityCorpusBaselineTests(unittest.TestCase):
    def test_the_baseline_records_the_d15ab_corpus_shape(self) -> None:
        document = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.assertEqual(document["format"], "hpsi-identity-corpus-baseline")
        self.assertEqual(document["version"], 1)
        self.assertEqual(document["expected"], {
            "case_count": 21,
            "accepted": 8,
            "rejected": 13,
            "embedded": 19,
            "standalone": 2,
        })
        self.assertEqual(
            document["source"]["report_sha256"],
            "3A71C78ED77247C12A4B170B58F69C91B57331C35C2089D274A394E96C9167B2",
        )
        ids = [case["id"] for case in document["cases"]]
        self.assertEqual(len(ids), 21)
        self.assertEqual(len(set(ids)), 21)

    def test_every_corpus_case_matches_the_materialized_hash_and_message(self) -> None:
        document = json.loads(BASELINE.read_text(encoding="utf-8"))
        aliases = json.loads(ALIASES.read_text(encoding="utf-8"))
        by_id = {case["id"]: case for case in aliases["cases"]}
        for case in document["cases"]:
            if case["source"] == "embedded":
                manifest = by_id[case["source_case"]]["manifest"]
                raw = materialize(manifest)
                loader = lambda: hpsi.ArchitectureOracle.load_document(manifest)
            else:
                path = REPO_ROOT / case["path"]
                raw = path.read_bytes()
                loader = lambda: hpsi.ArchitectureOracle.load(path)
            self.assertEqual(len(raw), case["bytes"], f"{case['id']}: byte length")
            self.assertEqual(
                hashlib.sha256(raw).hexdigest().upper(),
                case["sha256"],
                f"{case['id']}: SHA-256",
            )
            try:
                loader()
                verdict = "accept"
                message = None
            except hpsi.HpsiFormatError as error:
                verdict = "reject"
                message = str(error)
            self.assertEqual(verdict, case["verdict"], f"{case['id']}: verdict")
            if verdict == "reject":
                self.assertEqual(message, case["messages"]["python"], f"{case['id']}: message")


if __name__ == "__main__":
    unittest.main()

