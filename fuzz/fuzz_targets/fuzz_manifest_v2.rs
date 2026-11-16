#![no_main]

//! Exercises the version 2 architectural manifest parser on its own.
//!
//! The input is arbitrary bytes interpreted as a manifest document. Everything a
//! manifest can say is reachable here: model identity, the structural
//! fingerprint, parameter classes, layer slots, groupings, aliases, role
//! evidence and the role-resolution policy that the manifest selects.
//!
//! Two properties are checked on every accepted document, because both are
//! claims the parser makes about itself:
//!
//! * the policy is the one the declared version selects — a version 1 manifest
//!   never becomes a version 2 policy, and a version 2 manifest never keeps the
//!   version 1 reading;
//! * parsing the same bytes twice yields the same facts. A manifest that parsed
//!   differently on a second read would make every downstream audit
//!   unreproducible.
//!
//! Rejections are not asserted to be any particular message: the parser owns its
//! wording, and a fuzz target that froze it would fail on every improvement. What
//! is asserted is that a rejection is a `Result::Err` and not a panic.

use hpsi_ops::{
    ArchitectureFacts, EntryLayout, LayoutContext, RoleResolutionPolicy, TensorRole,
    WeightOrientation, validate_entry_layout,
};
use libfuzzer_sys::fuzz_target;
use serde_json::Value;

const MAX_INPUT: usize = 256 * 1024;
/// Expectations sampled for the layout table, so one accepted document cannot
/// turn into unbounded work (a manifest may declare up to a million entries).
const MAX_SAMPLE: usize = 16;

/// A comparable summary of everything the audit consumes from one manifest.
///
/// Building it twice is how determinism is checked without requiring the facts
/// type to implement `PartialEq` (it holds no ordering guarantee it should
/// promise).
fn summary(facts: &ArchitectureFacts) -> String {
    let mut out = format!(
        "policy={} fingerprint={} sha256={} model_type={:?} entries={}",
        facts.role_policy.as_str(),
        facts.identity.structural_fingerprint,
        facts.identity.payload_sha256,
        facts.model_type,
        facts.expectations.len()
    );
    for expectation in facts.expectations.iter().take(MAX_SAMPLE) {
        out.push_str(&format!(
            "|{} roles={:?} orientation={:?} axis={:?} shape={:?} aliases={:?}",
            expectation.name,
            expectation
                .roles
                .iter()
                .map(|role| role.as_str())
                .collect::<Vec<_>>(),
            expectation.orientation.map(|item| item.as_str()),
            expectation.index_axis,
            expectation.source_shape,
            expectation.aliases,
        ));
    }
    out
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT {
        return;
    }
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(facts) = ArchitectureFacts::from_json(text) else {
        return;
    };

    // Which policy the document selects is visible in the document itself, so the
    // relationship can be checked without trusting the parser's own report.
    let declared: Value = serde_json::from_str(text).expect("an accepted manifest is valid JSON");
    let version = declared.get("version").and_then(Value::as_u64);
    match version {
        Some(1) => {
            assert_eq!(
                facts.role_policy,
                RoleResolutionPolicy::V1,
                "a version 1 manifest must keep the version 1 policy"
            );
            // Version 1 states no identity signals at all: names and shapes are
            // not proof, so nothing may claim otherwise.
            assert!(!facts.identity.structural_fingerprint);
            assert!(!facts.identity.payload_sha256);
        }
        Some(2) => {
            assert_eq!(
                facts.role_policy,
                RoleResolutionPolicy::V2,
                "a version 2 manifest must select the version 2 policy"
            );
            // An accepted version 2 document has passed the structural
            // fingerprint; that is the only way it can be accepted at all.
            assert!(
                facts.identity.structural_fingerprint,
                "an accepted version 2 manifest must have established the fingerprint"
            );
            // The fingerprint also ties the indexing axis to the indexed role.
            for expectation in facts.expectations.iter().take(MAX_SAMPLE) {
                if expectation.index_axis.is_some() {
                    assert!(
                        expectation.roles.contains(&TensorRole::EmbeddingTable),
                        "{}: an accepted entry indexes an axis without the embedding_table role",
                        expectation.name
                    );
                }
                if expectation.roles.contains(&TensorRole::EmbeddingTable) {
                    assert_eq!(
                        expectation.index_axis,
                        Some(0),
                        "{}: an accepted Llama embedding must index axis 0",
                        expectation.name
                    );
                }
            }
        }
        _ => panic!("architectural manifest accepted with an unknown version {version:?}"),
    }

    // Determinism: the same bytes must produce the same facts.
    let again = ArchitectureFacts::from_json(text).expect("an accepted manifest parses twice");
    assert_eq!(
        summary(&facts),
        summary(&again),
        "parsing is not deterministic"
    );

    // Every expectation must be internally coherent, and the layout table must
    // reach every sampled entry without panicking.
    for expectation in facts.expectations.iter().take(MAX_SAMPLE) {
        assert!(
            !expectation.name.trim().is_empty(),
            "an accepted entry has an empty name"
        );
        let mut roles = expectation.roles.clone();
        let declared_roles = roles.len();
        roles.sort_by_key(|role| role.as_str());
        roles.dedup();
        assert_eq!(
            roles.len(),
            declared_roles,
            "{}: accepted roles are not a set",
            expectation.name
        );
        // A manifest states something checkable, never a bare name. Version 1
        // has no such rule (`parameter_class` is what carries it in version 2),
        // so the check is made where the parser enforces it.
        let effective = expectation.effective_orientation();
        if expectation.roles.contains(&TensorRole::LinearProjection) {
            assert_eq!(effective, Some(WeightOrientation::LinearOutIn));
        }
        let layout = EntryLayout {
            source_shape: expectation
                .source_shape
                .map(|shape| shape.to_vec())
                .unwrap_or_default(),
            orientation: expectation.orientation,
            logical_shape: expectation.source_shape,
            role: expectation.roles.first().copied(),
            index_axis: expectation.index_axis,
            context: LayoutContext::Manifest,
            quantized: false,
            codebook_count: 1,
            stored_index_bytes: 0,
            calibrated: false,
        };
        let _ = validate_entry_layout(&layout);
        // A lookup is answered without panicking, for a name that exists and for
        // one that does not.
        assert!(facts.expectation(&expectation.name).is_some());
    }
    let _ = facts.expectation("");
});
