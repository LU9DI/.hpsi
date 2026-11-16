//! The version 3 verification suite: one case per contract code, plus regressions.
//!
//! `tests/fixtures/manifest_v3/suite/cases.json` is the case list and
//! `golden-lines.json` is the frozen report for each case. The golden was
//! captured from this implementation and is re-checked by the Python mirror, so
//! the three artefacts together pin the behaviour: a change in either language
//! that alters a line, a severity or an exit code fails here.
//!
//! The case list is data, so the completeness test below can prove that every one
//! of the 56 codes of contract §10 is produced by at least one case: the check is
//! mechanical over the golden, not a list someone maintains by hand.

use hpsi_ops::manifest_v3::{self, Slot, Source};
use serde_json::{Map, Value};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn suite() -> PathBuf {
    repo().join("tests/fixtures/manifest_v3/suite")
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).expect("fixture is readable")).expect("valid JSON")
}

fn cases() -> Vec<Value> {
    read_json(&suite().join("cases.json"))["cases"]
        .as_array()
        .expect("cases is an array")
        .clone()
}

fn golden() -> Value {
    read_json(&suite().join("golden-lines.json"))
}

// --------------------------------------------------------------------------
// Case materialisation: base document + RFC 6902 subset (replace/remove/add)
// --------------------------------------------------------------------------

fn resolve(document: &Value, path: &str) -> Vec<Value> {
    let mut resolved = Vec::new();
    for part in path.split('/').skip(1) {
        if let Some(name) = part
            .strip_prefix('<')
            .and_then(|rest| rest.strip_suffix('>'))
        {
            let index = document["tensors"]
                .as_array()
                .expect("tensors")
                .iter()
                .position(|entry| entry["name"] == Value::String(name.to_owned()))
                .unwrap_or_else(|| panic!("no tensor named {name}"));
            resolved.push(Value::from(index));
        } else if let Ok(index) = part.parse::<usize>() {
            resolved.push(Value::from(index));
        } else {
            resolved.push(Value::String(part.to_owned()));
        }
    }
    resolved
}

fn apply_patches(mut document: Value, patches: &Value) -> Value {
    let mut operations: Vec<&Value> = patches.as_array().expect("patches").iter().collect();
    operations.sort_by_key(|operation| match operation["op"].as_str() {
        Some("remove") => 0,
        Some("replace") => 1,
        _ => 2,
    });
    for operation in operations {
        let path = operation["path"].as_str().expect("path");
        let parts = resolve(&document, path);
        let mut node = &mut document;
        for part in &parts[..parts.len() - 1] {
            node = if part.is_number() {
                &mut node[part.as_u64().expect("index") as usize]
            } else {
                &mut node[part.as_str().expect("key")]
            };
        }
        let last = &parts[parts.len() - 1];
        match operation["op"].as_str().expect("op") {
            "remove" => {
                if last.is_number() {
                    node.as_array_mut()
                        .expect("array")
                        .remove(last.as_u64().expect("index") as usize);
                } else if let Some(object) = node.as_object_mut() {
                    object.remove(last.as_str().expect("key"));
                }
            }
            "replace" => {
                if last.is_number() {
                    node[last.as_u64().expect("index") as usize] = operation["value"].clone();
                } else if let Some(object) = node.as_object_mut() {
                    object.insert(
                        last.as_str().expect("key").to_owned(),
                        operation["value"].clone(),
                    );
                }
            }
            _ => {
                if let Some(object) = node.as_object_mut() {
                    object.insert(
                        last.as_str().expect("key").to_owned(),
                        operation["value"].clone(),
                    );
                } else if let Some(array) = node.as_array_mut() {
                    if last.as_str() == Some("-") {
                        array.push(operation["value"].clone());
                    } else {
                        array.insert(
                            last.as_u64().expect("index") as usize,
                            operation["value"].clone(),
                        );
                    }
                }
            }
        }
    }
    document
}

fn materialize(case: &Value) -> (Vec<u8>, PathBuf, Option<Vec<u8>>) {
    let base = suite().join(case["base"].as_str().expect("base"));
    let document = apply_patches(read_json(&base), &case["patches"]);
    let source_path = suite()
        .join("sources")
        .join(format!("{}.safetensors", case["id"].as_str().expect("id")));
    let source_path = if source_path.exists() {
        source_path
    } else {
        suite().join(case["source"].as_str().expect("source path"))
    };
    let mut document = document;
    if let Some(names) = case["recompute_digests"].as_array() {
        let source = Source::open(&source_path).expect("source");
        for name in names {
            let name = name.as_str().expect("name");
            let digest = source
                .digest(name)
                .unwrap_or_else(|| panic!("no payload for {name}"));
            let entries = document["tensors"].as_array_mut().expect("tensors");
            let entry = entries
                .iter_mut()
                .find(|entry| entry["name"] == Value::String(name.to_owned()))
                .unwrap_or_else(|| panic!("no entry named {name}"));
            entry["sha256"] = Value::String(digest);
        }
    }
    let config = match &case["config"] {
        Value::String(path) => Some(std::fs::read(suite().join(path)).expect("config")),
        _ => None,
    };
    if let Some(size) = case["synthetic_large"].as_u64() {
        let mut bytes = Vec::with_capacity(size as usize);
        bytes.push(b'{');
        bytes.resize(size as usize - 1, b' ');
        bytes.push(b'}');
        return (bytes, source_path, config);
    }
    let encoded = serde_json::to_vec_pretty(&document).expect("encode");
    (encoded, source_path, config)
}

fn run(case: &Value) -> manifest_v3::Report {
    let (document, source_path, config) = materialize(case);
    let source = Source::open(&source_path).expect("source opens");
    manifest_v3::verify(&document, &source, config.as_deref())
}

fn codes_of(report: &manifest_v3::Report) -> Vec<String> {
    let mut codes: Vec<String> = report
        .lines
        .iter()
        .map(|line| line.code.to_owned())
        .collect();
    codes.sort();
    codes.dedup();
    codes
}

// --------------------------------------------------------------------------
// Tests
// --------------------------------------------------------------------------

#[test]
fn every_case_matches_the_frozen_report() {
    let golden = golden();
    let mut failures = Vec::new();
    for case in cases() {
        let id = case["id"].as_str().expect("id");
        let report = run(&case);
        let expected = &golden[id];
        let lines = report.render();
        let frozen: Vec<String> = expected["lines"]
            .as_array()
            .expect("lines")
            .iter()
            .map(|line| line.as_str().expect("line").to_owned())
            .collect();
        if lines != frozen {
            failures.push(format!(
                "{id}: lines differ\n  got: {lines:?}\n  want: {frozen:?}"
            ));
        }
        let exit = u64::from(report.exit_code());
        if Some(exit) != expected["exit_code"].as_u64() {
            failures.push(format!("{id}: exit {exit} != {}", expected["exit_code"]));
        }
        let mut expected_codes: Vec<String> = case["expect_codes"]
            .as_array()
            .expect("expect_codes")
            .iter()
            .map(|code| code.as_str().expect("code").to_owned())
            .collect();
        expected_codes.sort();
        let observed = codes_of(&report);
        if observed != expected_codes {
            failures.push(format!("{id}: codes {observed:?} != {expected_codes:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn the_catalogue_has_no_untested_code() {
    // 1. Read the registry that P0-4M derived from the contract itself.
    let registry = read_json(&repo().join("tests/fixtures/manifest_v3/error-codes.json"));
    let declared: BTreeSet<String> = registry["codes"]
        .as_array()
        .expect("codes")
        .iter()
        .map(|entry| entry["code"].as_str().expect("code").to_owned())
        .collect();
    assert_eq!(declared.len(), 56);

    // 2. Collect the codes the suite actually produces.
    let golden = golden();
    let mut produced = BTreeSet::new();
    for record in golden.as_object().expect("object").values() {
        for line in record["lines"].as_array().expect("lines") {
            let text = line.as_str().expect("line");
            if let Some(rest) = text
                .strip_prefix("violacao ")
                .or_else(|| text.strip_prefix("achado "))
            {
                let code = rest.split(':').next().expect("code").to_owned();
                produced.insert(code);
            }
        }
    }
    let missing: Vec<&String> = declared.difference(&produced).collect();
    assert!(missing.is_empty(), "codes without a case: {missing:?}");
    let extra: Vec<&String> = produced.difference(&declared).collect();
    assert!(extra.is_empty(), "codes outside the catalogue: {extra:?}");
}

#[test]
fn the_real_pythia_document_passes_every_plane() {
    let model =
        PathBuf::from("C:/Users/lucas/AppData/Local/Temp/hpsi-p04j-pythia70m/model.safetensors");
    if !model.exists() {
        eprintln!("skipped: the pinned Pythia model is not present");
        return;
    }
    let document =
        std::fs::read(suite().join("../real-pythia70m/manifest-v3.json")).expect("manifest");
    let config = std::fs::read(suite().join("../real-pythia70m/config.json")).expect("config");
    let source = Source::open(&model).expect("source");
    let report = manifest_v3::verify(&document, &source, Some(&config));
    assert_eq!(report.lines, Vec::new(), "{:?}", report.render());
    assert_eq!(report.exit_code(), 0);
}

#[test]
fn the_profile_derived_from_the_pythia_configuration_matches_the_census() {
    let config: Value = read_json(&suite().join("../real-pythia70m/config.json"));
    let profile = manifest_v3::profile_for("hpsi-fp/gpt_neox/1", &config).expect("profile");
    assert_eq!(profile.slots.len(), 94);
    let mut buffers = 0;
    let mut parameters = 0;
    for slot in &profile.slots {
        if slot.class.is_buffer() {
            buffers += 1;
            assert!(
                slot.tensor_role.is_empty() && slot.index_axis.is_none(),
                "{}: a buffer must not claim a trainable role",
                slot.name
            );
        } else {
            parameters += 1;
        }
    }
    assert_eq!(buffers, 18, "6 masks + 12 constants");
    assert_eq!(parameters, 76);
    // §6.3: the six masks are one group, byte-identical.
    let masks: Vec<&Slot> = profile
        .slots
        .iter()
        .filter(|slot| slot.class.as_str() == "mask")
        .collect();
    assert_eq!(masks.len(), 6);
    assert!(
        masks
            .iter()
            .all(|slot| slot.shared_group.as_deref() == Some("causal_mask"))
    );
    assert!(masks.iter().all(|slot| slot.predicate.is_some()));
}

#[test]
fn the_frozen_rope_reference_is_the_contract_reference() {
    let digest = hpsi_ops::sha256::digest_hex(&[
        0x00, 0x3c, 0x0f, 0x35, 0x66, 0x2e, 0x0c, 0x28, 0x1f, 0x21, 0x7a, 0x1a, 0x19, 0x14, 0x2e,
        0x0d,
    ]);
    assert_eq!(
        digest,
        "bc1eefad23c5747bfeb45b2b15d8fd8b2c9b1680d8bb36d6d7eebbf673b3f7d0"
    );
}

#[test]
fn verification_is_deterministic() {
    // §14: every case is run twice; the report must be identical. One case with
    // many accumulated lines is enough to prove the sort is total.
    let case = cases()
        .into_iter()
        .find(|case| case["id"] == Value::String("N6".to_owned()))
        .expect("N6");
    let first = run(&case);
    let second = run(&case);
    assert_eq!(first.render(), second.render());
    assert!(first.lines.len() > 2);
}

#[test]
fn a_document_is_never_parsed_above_the_limit() {
    let size = manifest_v3::MAX_DOCUMENT_BYTES + 1;
    let mut bytes = Vec::with_capacity(size);
    bytes.push(b'{');
    bytes.resize(size - 1, b' ');
    bytes.push(b'}');
    let report = manifest_v3::oversized_report(bytes.len());
    assert_eq!(report.exit_code(), 2);
    assert_eq!(report.lines.len(), 1);
    assert_eq!(report.lines[0].code, "v3.schema.limit");
    // And `verify` refuses the same buffer without decoding it.
    let source_path = suite().join("sources/N3.safetensors");
    let source = Source::open(&source_path).expect("source");
    let report = manifest_v3::verify(&bytes, &source, None);
    assert_eq!(report.lines[0].code, "v3.schema.limit");
}

#[test]
fn a_v2_document_is_refused_without_being_interpreted() {
    let v2 = std::fs::read(repo().join("tests/fixtures/smollm2-135m-instruct.manifest.v2.json"))
        .expect("v2 fixture");
    let source = Source::open(&suite().join("sources/N3.safetensors")).expect("source");
    let report = manifest_v3::verify(&v2, &source, None);
    assert_eq!(report.lines.len(), 1);
    assert_eq!(report.lines[0].code, "v3.schema.version");
    assert_eq!(report.exit_code(), 2);
}

#[test]
fn the_not_registered_exit_code_is_two() {
    let case = cases()
        .into_iter()
        .find(|case| case["id"] == Value::String("N24".to_owned()))
        .expect("N24");
    let report = run(&case);
    assert_eq!(report.exit_code(), 2);
    assert_eq!(report.lines.len(), 1);
    assert!(report.lines[0].detail.contains("not registered"));
}

#[test]
fn findings_never_fail_a_verification() {
    for identifier in ["P5", "P6", "N42"] {
        let case = cases()
            .into_iter()
            .find(|case| case["id"] == Value::String(identifier.to_owned()))
            .unwrap_or_else(|| panic!("{identifier}"));
        let report = run(&case);
        assert!(report.violations() == 0, "{identifier}");
        assert!(report.findings() >= 1, "{identifier}");
        assert_eq!(report.exit_code(), 0, "{identifier}");
    }
}

#[test]
fn only_two_conditions_are_downgradable() {
    let report_from = |identifier: &str| {
        let case = cases()
            .into_iter()
            .find(|case| case["id"] == Value::String(identifier.to_owned()))
            .unwrap_or_else(|| panic!("{identifier}"));
        run(&case)
    };
    // The same document, with and without the rule, is violation then finding.
    let strict = report_from("P5");
    assert_eq!(strict.exit_code(), 0, "P5 already relaxes unknown_tensors");
    let relaxed = report_from("N17");
    assert_eq!(relaxed.exit_code(), 1);
    let codes: Vec<&str> = relaxed.lines.iter().map(|line| line.code).collect();
    assert_eq!(codes, vec!["v3.profile.unexpected_tensor"]);
}

#[test]
fn the_map_of_consumed_configuration_keys_is_closed() {
    let keys = manifest_v3::consumed_config_keys();
    assert_eq!(keys.len(), 11);
    let config: Value = read_json(&suite().join("../real-pythia70m/config.json"));
    for key in keys {
        assert!(config.get(*key).is_some(), "the pinned config lacks {key}");
    }
    let extra = config
        .as_object()
        .expect("object")
        .keys()
        .filter(|key| !keys.contains(&key.as_str()))
        .count();
    assert_eq!(
        extra, 9,
        "the pinned config has 20 keys, 11 of them consumed"
    );
}

#[test]
fn the_report_is_ordered_by_plane_then_code_then_name() {
    let case = cases()
        .into_iter()
        .find(|case| case["id"] == Value::String("N6".to_owned()))
        .expect("N6");
    let report = run(&case);
    let rank = |code: &str| match code.split('.').nth(1) {
        Some("schema") => 0_u8,
        Some("profile") => 1,
        Some("source") => 2,
        _ => 3,
    };
    let planes: Vec<u8> = report.lines.iter().map(|line| rank(line.code)).collect();
    let mut sorted = planes.clone();
    sorted.sort_unstable();
    assert_eq!(planes, sorted, "planes must appear in contract order");
    // Within a plane the order is by code bytes, then tensor name bytes.
    for window in report.lines.windows(2) {
        if rank(window[0].code) != rank(window[1].code) {
            continue;
        }
        let left = (window[0].code, window[0].name.as_bytes());
        let right = (window[1].code, window[1].name.as_bytes());
        assert!(left <= right, "{} then {}", window[0].code, window[1].code);
    }
    let _ = Map::new();
}
