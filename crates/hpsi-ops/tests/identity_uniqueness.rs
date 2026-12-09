//! D-15AD G1 characterization for identity uniqueness.
//!
//! This test executes only the current behavior recorded in
//! tests/fixtures/identity_uniqueness_cases.json. The target objects are
//! D-15AA/D4 data for G2/G3 and are deliberately not executed here.

use std::fs;
use std::path::{Path, PathBuf};

use hpsi_ops::ArchitectureFacts;
use hpsi_ops::manifest_v3;
use serde_json::Value;

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture(name: &str) -> Value {
    let path = repository().join("tests/fixtures").join(name);
    serde_json::from_str(&fs::read_to_string(&path).expect("fixture is readable"))
        .expect("fixture is JSON")
}

fn cases(document: &Value) -> &Vec<Value> {
    document["cases"].as_array().expect("cases is an array")
}

fn case<'a>(document: &'a Value, id: &str) -> &'a Value {
    cases(document)
        .iter()
        .find(|item| item["id"] == id)
        .unwrap_or_else(|| panic!("case {id} is absent"))
}

fn actual(version: &str, document: &Value) -> (bool, Option<String>, String) {
    match version {
        "v1" | "v2" => {
            let raw = serde_json::to_string(document).expect("document serializes");
            match ArchitectureFacts::from_json(&raw) {
                Ok(_) => (true, None, String::new()),
                Err(error) => (false, None, error.0),
            }
        }
        "v3" => {
            let raw = serde_json::to_vec(document).expect("document serializes");
            match manifest_v3::parse(&raw) {
                Ok(_) => (true, None, String::new()),
                Err(failure) => (false, Some(failure.code.to_owned()), failure.detail),
            }
        }
        other => panic!("unknown version {other}"),
    }
}

#[test]
fn the_fixture_covers_the_g1_ids_and_their_categories() {
    let document = fixture("identity_uniqueness_cases.json");
    assert_eq!(document["format"], "hpsi-identity-uniqueness-cases");
    assert_eq!(document["version"], 1);
    let expected_ids = [
        "G01", "G02", "G03", "G04", "G05", "G05b", "G06", "G07", "G08", "G09",
        "G10", "G11", "G12", "G13", "G14", "G16", "G17",
    ];
    let ids = cases(&document)
        .iter()
        .map(|item| item["id"].as_str().expect("id is a string"))
        .collect::<Vec<_>>();
    assert_eq!(ids, expected_ids);
    let case_ids = document["case_ids"].as_array().expect("case_ids array");
    assert_eq!(case_ids.len(), 17);
    assert_eq!(case_ids.iter().filter(|id| id.as_str().is_some()).count(), 17);
    let categories = cases(&document)
        .iter()
        .map(|item| item["category"].as_str().expect("category is a string"))
        .collect::<Vec<_>>();
    for required in [
        "cross_literal_pure",
        "declared_alias_alias",
        "intra_aliases",
        "intra_role_evidence",
        "intra_role_evidence_discarded",
        "self_alias_explicit",
        "self_alias_derived",
        "cross_literal_derived",
        "effective_alias_alias",
        "duplicate_name",
        "effective_alias_alias_derived",
        "self_and_cross",
        "order_inversion",
        "positive_control",
        "evidence_not_effective",
    ] {
        assert!(categories.contains(&required), "missing category {required}");
    }
    for item in cases(&document) {
        let id = item["id"].as_str().unwrap();
        assert!(
            item["order"].as_str().is_some_and(|order| !order.is_empty()),
            "{id} has no order label"
        );
        let notes = item["notes"].as_array().expect("notes array");
        assert!(
            !notes.is_empty()
                && notes
                    .iter()
                    .all(|note| note.as_str().is_some_and(|text| !text.is_empty())),
            "{id} has no notes"
        );
        for version in ["v1", "v2", "v3"] {
            assert!(
                item["documents"][version].is_object(),
                "{id} has no {version} document"
            );
            for dialect in ["rust", "python"] {
                let expected = &item["expect"][version][dialect];
                assert!(
                    matches!(expected["verdict"].as_str(), Some("accept") | Some("reject")),
                    "{id} {version} {dialect} has no verdict"
                );
                assert!(
                    expected["message"].is_string(),
                    "{id} {version} {dialect} has no message"
                );
            }
        }
    }
}

#[test]
fn current_behavior_matches_the_characterization() {
    let document = fixture("identity_uniqueness_cases.json");
    for item in cases(&document) {
        let id = item["id"].as_str().unwrap();
        for version in ["v1", "v2", "v3"] {
            let (accepted, code, message) = actual(version, &item["documents"][version]);
            let expected = &item["expect"][version]["rust"];
            let expected_accepted = expected["verdict"] == "accept";
            assert_eq!(
                accepted, expected_accepted,
                "{id} {version}: verdict differs; actual message={message:?}"
            );
            assert_eq!(
                code.as_deref(),
                expected["code"].as_str(),
                "{id} {version}: code differs"
            );
            if !accepted {
                assert_eq!(
                    message,
                    expected["message"].as_str().unwrap(),
                    "{id} {version}: message differs"
                );
            }
        }
    }
}

#[test]
fn the_known_v2_entry_discard_divergence_is_recorded() {
    let document = fixture("identity_uniqueness_cases.json");
    let item = case(&document, "G05b");
    assert_eq!(item["expect"]["v2"]["rust"]["verdict"], "accept");
    assert_eq!(item["expect"]["v2"]["python"]["verdict"], "reject");
    let divergences = document["divergences"].as_array().expect("divergences array");
    assert!(divergences.iter().any(|entry| {
        entry["case"] == "G05b"
            && entry["version"] == "v2"
            && entry["rust"] == "accept"
            && entry["python"] == "reject"
    }));
}

#[test]
fn targets_are_complete_data_and_are_not_executed() {
    let document = fixture("identity_uniqueness_cases.json");
    let expected_targets = ["G01", "G02", "G08", "G09", "G13", "G14"];
    for item in cases(&document) {
        let id = item["id"].as_str().unwrap();
        if expected_targets.contains(&id) {
            let target = item["target"].as_object().expect("target object");
            for (version, value) in target {
                assert!(
                    matches!(version.as_str(), "v1" | "v2"),
                    "{id} has an unexpected target version"
                );
                assert_eq!(value["verdict"], "reject");
                let message = value["messages"]["rust"].as_str().expect("target message");
                assert_eq!(
                    message,
                    value["messages"]["python"].as_str().expect("target message"),
                    "{id} target messages differ"
                );
                assert!(message.starts_with("alias \""), "{id} target lacks the D4 form");
                assert!(
                    !message.contains("{alias_entry}") && !message.starts_with("alias_entry:"),
                    "{id} target must have no alias_entry prefix"
                );
                assert!(
                    message.ends_with("; one name belongs to one parameter"),
                    "{id} target lacks the D4 suffix"
                );
            }
        } else {
            assert!(
                item.get("target").is_none(),
                "{id} must not have an unplanned target"
            );
        }
    }
    for required in expected_targets {
        assert!(case(&document, required)["target"].is_object());
    }
}

#[test]
fn encoding_cases_are_well_formed_target_data_only() {
    let document = fixture("identity_message_encoding_cases.json");
    assert_eq!(document["format"], "hpsi-identity-message-encoding-cases");
    assert_eq!(document["version"], 1);
    assert_eq!(document["case_count"], 10);
    let rows = cases(&document);
    assert_eq!(rows.len(), 10);
    let mut ids = Vec::new();
    for row in rows {
        let id = row["id"].as_str().expect("encoding id");
        assert!(id.starts_with("G15-"));
        ids.push(id);
        for field in ["alias", "alias_entry", "canonical_entry", "expected_message"] {
            assert!(row[field].is_string(), "{id} lacks {field}");
        }
        let message = row["expected_message"].as_str().unwrap();
        assert!(message.starts_with("alias \""), "{id} lacks the D4 opening");
        assert!(
            message.ends_with("; one name belongs to one parameter"),
            "{id} lacks the D4 suffix"
        );
        assert!(!message.contains("alias_entry:"), "{id} carries a prefix");
    }
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), 10);
}

#[test]
fn parsing_the_fixture_does_not_mutate_it() {
    let path = repository().join("tests/fixtures/identity_uniqueness_cases.json");
    let before = fs::read(&path).expect("fixture bytes before");
    let document = fixture("identity_uniqueness_cases.json");
    for item in cases(&document) {
        for version in ["v1", "v2", "v3"] {
            let _ = actual(version, &item["documents"][version]);
        }
    }
    let after = fs::read(&path).expect("fixture bytes after");
    assert_eq!(before, after, "G18: parsing must not modify the fixture");
}

