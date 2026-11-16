//! Differential test: the Rust half of the manifest `rules` contract.
//!
//! `tests/fixtures/manifest_rules_cases.json` is read here and, through an
//! implementation written separately in `tools/audit_hpsi_container.py`, by
//! `tests/test_manifest_rules_parity.py`. Neither calls the other and neither
//! shares code with it, so agreement on every breach — its kind, its severity,
//! its subject and its rendered detail — is evidence about the contract rather
//! than about one implementation.
//!
//! The table is deliberately small and pure: `check_manifest_rules` is a function
//! of the declared rules and two name sets. Whether the artifact is a source file
//! or a container changes where the two sets come from, never what the rules mean.

use hpsi_ops::{
    ArchitectureFacts, ManifestRules, RuleBreach, RuleBreachKind, RuleSeverity,
    UnknownTensorPolicy, check_manifest_rules,
};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::path::PathBuf;

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/manifest_rules_cases.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    serde_json::from_str(&text).expect("shared rules cases must be valid JSON")
}

fn cases() -> Vec<Value> {
    fixture()["cases"]
        .as_array()
        .expect("`cases` must be an array")
        .clone()
}

fn names<'a>(case: &'a Value, key: &str) -> Vec<&'a str> {
    case[key]
        .as_array()
        .unwrap_or_else(|| panic!("`{key}` must be an array"))
        .iter()
        .map(|item| item.as_str().expect("names must be strings"))
        .collect()
}

fn rules(case: &Value) -> ManifestRules {
    let block = &case["rules"];
    let token = block["unknown_tensors"]
        .as_str()
        .expect("unknown_tensors must be a string");
    ManifestRules {
        unknown_tensors: UnknownTensorPolicy::parse(token)
            .unwrap_or_else(|| panic!("{token:?} is not a policy")),
        require_sha256: block["require_sha256"].as_bool().expect("require_sha256"),
        require_all_source_tensors: block["require_all_source_tensors"]
            .as_bool()
            .expect("require_all_source_tensors"),
    }
}

fn render(breach: &RuleBreach) -> Value {
    json!({
        "kind": breach.kind.as_str(),
        "severity": breach.severity.as_str(),
        "subject": breach.subject,
        "detail": breach.detail,
    })
}

#[test]
fn the_shared_table_covers_every_rule_and_every_severity() {
    let cases = cases();
    assert!(cases.len() >= 15, "only {} rules cases", cases.len());

    let ids: Vec<&str> = cases
        .iter()
        .filter_map(|case| case["id"].as_str())
        .collect();
    assert_eq!(
        ids.len(),
        ids.iter().collect::<HashSet<_>>().len(),
        "case ids must be unique"
    );

    let breaches: Vec<&Value> = cases
        .iter()
        .flat_map(|case| case["expect"].as_array().expect("expect").iter())
        .collect();
    assert!(!breaches.is_empty(), "no case expects a breach");

    for kind in ["unknown_tensor", "omitted_source_tensor"] {
        assert!(
            breaches.iter().any(|breach| breach["kind"] == json!(kind)),
            "no case expects a {kind} breach"
        );
    }
    for severity in ["violation", "finding"] {
        assert!(
            breaches
                .iter()
                .any(|breach| breach["severity"] == json!(severity)),
            "no case expects a {severity}"
        );
    }
    // Both policies and both boolean rules appear on both sides of their domain.
    let policies: HashSet<&str> = cases
        .iter()
        .filter_map(|case| case["rules"]["unknown_tensors"].as_str())
        .collect();
    assert_eq!(
        policies.len(),
        2,
        "both unknown_tensors policies must appear"
    );
    for key in ["require_all_source_tensors", "require_sha256"] {
        let values: HashSet<bool> = cases
            .iter()
            .filter_map(|case| case["rules"][key].as_bool())
            .collect();
        assert_eq!(values.len(), 2, "both values of {key} must appear");
    }
    // A clean pair must be represented, or the table only proves rejection.
    assert!(
        cases
            .iter()
            .any(|case| case["expect"].as_array().is_some_and(Vec::is_empty)),
        "no case expects a clean result"
    );
}

#[test]
fn every_case_produces_exactly_the_documented_breaches() {
    for case in cases() {
        let id = case["id"].as_str().expect("id");
        let entries = names(&case, "entries");
        let declared = names(&case, "declared");
        let produced: Vec<Value> = check_manifest_rules(&rules(&case), &entries, &declared)
            .iter()
            .map(render)
            .collect();
        assert_eq!(
            produced,
            case["expect"].as_array().expect("expect").clone(),
            "case {id}: the Rust rule table disagrees with the shared contract"
        );
    }
}

#[test]
fn a_version_1_manifest_enforces_nothing() {
    // No rules block, no rules: absence of a declaration is never permission to
    // enforce one, and it is never permission to ignore one either, because there
    // is nothing to enforce.
    let facts = ArchitectureFacts::from_json(
        &json!({
            "format": "hpsi-architecture-manifest",
            "version": 1,
            "model_type": "fixture",
            "tensors": [{"name": "dense.weight", "weight_orientation": "linear_out_in"}],
        })
        .to_string(),
    )
    .expect("v1 manifest");
    assert!(facts.rules.is_none());
    assert!(facts.check_rules(&["something.else"]).is_empty());
}

#[test]
fn the_facts_convenience_uses_the_entry_names() {
    let case = cases()
        .into_iter()
        .find(|case| case["id"] == json!("unknown_entry_rejected"))
        .expect("the unknown-entry case must exist");
    let facts = ArchitectureFacts::from_json(
        &json!({
            "format": "hpsi-architecture-manifest",
            "version": 1,
            "model_type": "fixture",
            "tensors": [{"name": "declared.weight", "weight_orientation": "linear_out_in"}],
        })
        .to_string(),
    )
    .expect("v1 manifest");
    let mut facts = facts;
    // A version 1 document cannot carry rules, so the rules are attached the way
    // a version 2 parse would attach them, and the same function decides.
    facts.rules = Some(rules(&case));
    let breaches = facts.check_rules(&[]);
    assert_eq!(breaches.len(), 1);
    assert_eq!(breaches[0].kind, RuleBreachKind::UnknownTensor);
    assert_eq!(breaches[0].severity, RuleSeverity::Violation);
    assert_eq!(breaches[0].subject, "declared.weight");
}
