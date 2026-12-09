//! D-15AD G1 regression baseline for the 21 D-15AB v1 manifests.
//!
//! This test replays the corpus through the current Rust parser and compares
//! the recorded verdict and message. It does not recompute SHA-256; the
//! Python companion test owns that check.

use std::fs;
use std::path::{Path, PathBuf};

use hpsi_ops::ArchitectureFacts;
use serde_json::Value;

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> Value {
    let path = repository().join("tests/fixtures").join(name);
    serde_json::from_str(&fs::read_to_string(&path).expect("fixture is readable"))
        .expect("fixture is JSON")
}

fn actual(raw: &[u8]) -> (bool, String) {
    let text = std::str::from_utf8(raw).expect("manifest is UTF-8");
    match ArchitectureFacts::from_json(text) {
        Ok(_) => (true, String::new()),
        Err(error) => (false, error.0),
    }
}

#[test]
fn the_baseline_records_the_d15ab_corpus_shape() {
    let document = fixture("identity_corpus_baseline.json");
    assert_eq!(document["format"], "hpsi-identity-corpus-baseline");
    assert_eq!(document["version"], 1);
    assert_eq!(document["expected"]["case_count"], 21);
    assert_eq!(document["expected"]["accepted"], 8);
    assert_eq!(document["expected"]["rejected"], 13);
    assert_eq!(document["expected"]["embedded"], 19);
    assert_eq!(document["expected"]["standalone"], 2);
    assert_eq!(
        document["source"]["report_sha256"],
        "3A71C78ED77247C12A4B170B58F69C91B57331C35C2089D274A394E96C9167B2"
    );
    let cases = document["cases"].as_array().expect("cases array");
    assert_eq!(cases.len(), 21);
    let mut ids = cases
        .iter()
        .map(|item| item["id"].as_str().expect("id"))
        .collect::<Vec<_>>();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 21);
}

#[test]
fn every_corpus_case_reports_the_rust_characterization() {
    let document = fixture("identity_corpus_baseline.json");
    let aliases = fixture("identity_alias_cases.json");
    let alias_cases = aliases["cases"].as_array().expect("alias cases");
    for case in document["cases"].as_array().expect("cases array") {
        let id = case["id"].as_str().unwrap();
        let source = case["source"].as_str().unwrap();
        let raw = match source {
            "embedded" => {
                let source_case = case["source_case"].as_str().unwrap();
                let manifest = alias_cases
                    .iter()
                    .find(|item| item["id"] == source_case)
                    .unwrap_or_else(|| panic!("{id}: source case {source_case} is absent"))
                    .get("manifest")
                    .expect("manifest");
                (serde_json::to_string_pretty(manifest).unwrap() + "\n").into_bytes()
            }
            "standalone" => {
                let path = case["path"].as_str().unwrap();
                fs::read(repository().join(path)).expect("standalone manifest")
            }
            other => panic!("{id}: unknown source {other}"),
        };
        assert_eq!(
            raw.len(),
            case["bytes"].as_u64().unwrap() as usize,
            "{id}: byte length differs"
        );
        let hash = case["sha256"].as_str().unwrap();
        assert_eq!(hash.len(), 64, "{id}: hash length");
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()), "{id}: hash alphabet");

        let (accepted, message) = actual(&raw);
        let expected = &case["messages"]["rust"];
        assert_eq!(
            accepted,
            case["verdict"] == "accept",
            "{id}: verdict differs; actual message={message:?}"
        );
        if accepted {
            assert!(expected.is_null(), "{id}: accepted case has a message");
        } else {
            assert_eq!(
                message,
                expected.as_str().expect("rejection message"),
                "{id}: message differs"
            );
        }
    }
}

