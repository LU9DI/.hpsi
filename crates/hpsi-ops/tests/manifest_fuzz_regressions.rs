//! Regression tests for the manifest corpus used by the P0-4I fuzz targets.
//!
//! Every seed under `fuzz/regressions/manifests/` is read here with
//! `include_str!`, so these tests run without a working directory and cannot
//! drift from the corpus the fuzzers use. Each seed differs from an accepted
//! manifest in exactly one deliberate way, and the test states what the right
//! answer is: rejection with a named reason, or acceptance with a specific
//! resolution state.
//!
//! The container is the same mixed container the `fuzz_manifest_audit` target
//! builds at run time: one tensor whose role the container states explicitly,
//! one it states as `unknown`, one where it states nothing, and one the manifest
//! never names.

use hpsi_format::{
    DType, FormatError, MemorySource, ModelReader, ModelWriter, ReaderLimits, StreamingTensorInput,
};
use hpsi_ops::{
    ARCHITECTURE_MANIFEST_FORMAT, ArchitectureFacts, ManifestIdentity, RoleConfidence,
    RoleResolutionOrigin, RoleResolutionPolicy, RoleState, TensorRole, audit_container,
};
use serde_json::json;
use std::sync::Arc;

const HIDDEN: u64 = 16;
const INTERMEDIATE: u64 = 32;
const VOCAB: u64 = 32;

const Q_PROJ: &str = "model.layers.0.self_attn.q_proj.weight";
const DOWN_PROJ: &str = "model.layers.0.mlp.down_proj.weight";
const EMBEDDING: &str = "model.embed_tokens.weight";
const UNRELATED: &str = "dense.weight";

macro_rules! seed {
    ($name:literal) => {
        include_str!(concat!("../../../fuzz/regressions/manifests/", $name))
    };
}

// ------------------------------------------------------------- the container

fn entry(name: &str, shape: [u64; 2], role: Option<&str>) -> serde_json::Value {
    let mut value = json!({
        "name": name,
        "source_dtype": "F32",
        "source_shape": [shape[0], shape[1]],
        "disposition": "preserve_raw",
        "weight_orientation": "linear_out_in",
        "orientation_source": "legacy_default",
        "logical_shape": [shape[0], shape[1]],
    });
    if let Some(role) = role {
        value["tensor_role"] = json!(role);
    }
    value
}

/// One tensor per container-side claim state: explicit, `unknown`, and absent.
fn mixed_container() -> ModelReader {
    let tensors: &[(&str, [u64; 2], Option<&str>)] = &[
        (DOWN_PROJ, [HIDDEN, INTERMEDIATE], Some("linear_projection")),
        (Q_PROJ, [HIDDEN, HIDDEN], Some("linear_projection")),
        (EMBEDDING, [VOCAB, HIDDEN], Some("unknown")),
        (UNRELATED, [4, 32], None),
    ];
    let inputs: Vec<StreamingTensorInput> = tensors
        .iter()
        .enumerate()
        .map(|(index, (name, shape, _))| StreamingTensorInput {
            tensor_id: index as u32 + 1,
            name: (*name).to_owned(),
            dtype: DType::F32,
            dimensions: shape.to_vec(),
            block_lengths: vec![shape[0] * shape[1] * 4],
        })
        .collect();
    let payloads: Vec<Vec<u8>> = inputs
        .iter()
        .map(|tensor| vec![0_u8; tensor.block_lengths[0] as usize])
        .collect();
    let entries: Vec<serde_json::Value> = tensors
        .iter()
        .map(|(name, shape, role)| entry(name, *shape, *role))
        .collect();
    let mut output = std::io::Cursor::new(Vec::new());
    ModelWriter::write_streaming_with_metadata(
        &mut output,
        &inputs,
        Some(json!({"user": {"source_tensors": entries}})),
        |tensor_index, _block_index, sink| {
            let payload = payloads
                .get(tensor_index)
                .ok_or(FormatError::InvalidBlock("mixed container tensor"))?;
            sink.write_all(payload)
                .map_err(|_| FormatError::InvalidBlock("mixed container write"))?;
            Ok(payload.len() as u64)
        },
    )
    .expect("the mixed container must be writable");
    ModelReader::open(
        Arc::new(MemorySource::new(Arc::<[u8]>::from(output.into_inner()))),
        &ReaderLimits::default(),
    )
    .expect("the mixed container must reopen")
}

fn rejection(text: &str) -> String {
    ArchitectureFacts::from_json(text)
        .expect_err("the seed must be refused")
        .to_string()
}

// --------------------------------------------------------------- acceptance

#[test]
fn a_valid_manifest_agrees_resolves_and_leaves_the_rest_unknown() {
    let facts = ArchitectureFacts::from_json(seed!("seed_v2_valid_tied.json"))
        .expect("the base seed is a complete Llama fingerprint");
    assert_eq!(facts.role_policy, RoleResolutionPolicy::V2);
    assert!(
        facts.identity.verified(),
        "the base seed declares every hash"
    );

    let audit = audit_container(&mixed_container(), Some(&facts));
    assert!(audit.invalid.is_empty(), "{:?}", audit.invalid);
    assert!(audit.role_conflicts.is_empty());

    // Container and definition agree.
    let down = audit.facts(DOWN_PROJ).expect("audited");
    assert_eq!(down.role, Some(TensorRole::LinearProjection));
    assert_eq!(down.role_resolution.state, RoleState::Confirmed);
    assert_eq!(down.role_resolution.origin, RoleResolutionOrigin::Agreement);
    assert_eq!(down.role_resolution.confidence, RoleConfidence::Agreement);

    // The container stated `unknown`, so the definition supplied the role, and it
    // is weaker than an agreement by construction.
    let embedding = audit.facts(EMBEDDING).expect("audited");
    assert_eq!(embedding.role, Some(TensorRole::Unknown));
    assert_eq!(embedding.role_resolution.state, RoleState::Confirmed);
    assert_eq!(
        embedding.role_resolution.origin,
        RoleResolutionOrigin::Manifest
    );
    assert_eq!(
        embedding.role_resolution.confidence,
        RoleConfidence::ManifestDeclared
    );
    assert_eq!(
        embedding.role_resolution.primary,
        Some(TensorRole::EmbeddingTable)
    );

    // The container stated nothing and the definition never names it.
    let unrelated = audit.facts(UNRELATED).expect("audited");
    assert_eq!(unrelated.role, None);
    assert_eq!(unrelated.role_resolution.state, RoleState::Unknown);

    // Two agreements (the two projections the container states) and one
    // substitution (the embedding); the tensor nobody names stays unknown.
    assert_eq!(audit.roles_resolved_from_manifest, 1);
    assert_eq!(audit.count_role_state(RoleState::Confirmed), 3);
    assert_eq!(audit.count_role_state(RoleState::Unknown), 1);
}

#[test]
fn an_explicit_contradiction_is_diagnosed_and_the_tensor_is_refused() {
    let facts = ArchitectureFacts::from_json(seed!("seed_v2_role_conflict.json"))
        .expect("the conflict seed is well formed");
    let audit = audit_container(&mixed_container(), Some(&facts));
    assert_eq!(audit.role_conflicts.len(), 1, "{:?}", audit.role_conflicts);
    let conflict = &audit.role_conflicts[0];
    assert_eq!(conflict.tensor, DOWN_PROJ);
    assert_eq!(conflict.container_role, TensorRole::LinearProjection);
    assert_eq!(conflict.manifest_roles, vec![TensorRole::EmbeddingTable]);
    assert!(
        conflict.detail.contains("role_conflict"),
        "{}",
        conflict.detail
    );
    // Neither side wins: the tensor carries no status and appears as a finding.
    assert!(audit.facts(DOWN_PROJ).is_none());
    assert!(
        audit
            .invalid
            .iter()
            .any(|finding| finding.contains(DOWN_PROJ)),
        "{:?}",
        audit.invalid
    );
    // Nothing else was disturbed.
    assert_eq!(
        audit
            .facts(EMBEDDING)
            .expect("audited")
            .role_resolution
            .state,
        RoleState::Confirmed
    );
}

#[test]
fn a_multi_role_declaration_never_invents_a_primary() {
    let facts = ArchitectureFacts::from_json(seed!("seed_v2_roles_multi.json"))
        .expect("the multi-role seed is well formed");
    let expectation = facts.expectation(Q_PROJ).expect("declared");
    assert_eq!(expectation.roles.len(), 2);
    let audit = audit_container(&mixed_container(), Some(&facts));
    let q_proj = audit.facts(Q_PROJ).expect("audited");
    assert_eq!(q_proj.role_resolution.state, RoleState::Confirmed);
    assert_eq!(q_proj.role_resolution.roles.len(), 2);
    assert_eq!(
        q_proj.role_resolution.primary, None,
        "a two-role entry must not be reduced to one"
    );
}

#[test]
fn a_definition_that_states_only_unknown_establishes_nothing() {
    let facts = ArchitectureFacts::from_json(seed!("seed_v2_unknown_roles.json"))
        .expect("the unknown-only seed is well formed");
    let audit = audit_container(&mixed_container(), Some(&facts));
    let down = audit.facts(DOWN_PROJ).expect("audited");
    // A container role the definition does not evidence is not confirmed, and a
    // definition that says only `unknown` declares nothing.
    assert_eq!(down.role_resolution.state, RoleState::Unknown);
    assert_eq!(down.role_resolution.confidence, RoleConfidence::Unresolved);
    // `unknown` is per entry: the embedding entry in the same manifest still
    // states `embedding_table`, and that is still supplied.
    assert_eq!(audit.roles_resolved_from_manifest, 1);
    assert_eq!(
        audit
            .facts(EMBEDDING)
            .expect("audited")
            .role_resolution
            .primary,
        Some(TensorRole::EmbeddingTable)
    );
}

#[test]
fn a_manifest_without_payload_hashes_cannot_supply_a_role() {
    let facts = ArchitectureFacts::from_json(seed!("seed_v2_no_hashes.json"))
        .expect("the hash-free seed is well formed");
    assert_eq!(facts.role_policy, RoleResolutionPolicy::V2);
    assert!(facts.identity.structural_fingerprint);
    assert!(
        !facts.identity.payload_sha256,
        "a manifest without hashes proves no content identity"
    );
    assert!(!facts.identity.verified());

    let audit = audit_container(&mixed_container(), Some(&facts));
    let embedding = audit.facts(EMBEDDING).expect("audited");
    assert_eq!(
        embedding.role_resolution.state,
        RoleState::Unknown,
        "identity by name and shape alone must not supply a role"
    );
    assert_eq!(audit.roles_resolved_from_manifest, 0);
    let note = embedding
        .role_resolution
        .note
        .as_deref()
        .expect("the refusal must be explained");
    assert!(note.contains("identity"), "{note}");
}

#[test]
fn a_version_1_manifest_keeps_the_version_1_reading() {
    let facts = ArchitectureFacts::from_json(seed!("seed_v1_legacy.json"))
        .expect("the legacy seed is well formed");
    assert_eq!(facts.role_policy, RoleResolutionPolicy::V1);
    assert_eq!(facts.identity, ManifestIdentity::none());

    let audit = audit_container(&mixed_container(), Some(&facts));
    // Agreement is still agreement under version 1.
    let down = audit.facts(DOWN_PROJ).expect("audited");
    assert_eq!(down.role_resolution.state, RoleState::Confirmed);
    assert_eq!(down.role_resolution.origin, RoleResolutionOrigin::Agreement);
    // Version 1 reads `unknown` as an explicit role, so a definition that does
    // not evidence it is a contradiction — exactly the pre-P0-4G diagnostic.
    let conflict = audit
        .role_conflicts
        .iter()
        .find(|conflict| conflict.tensor == EMBEDDING)
        .expect("version 1 must still report this contradiction");
    assert!(
        conflict.detail.contains("declared role unknown"),
        "{}",
        conflict.detail
    );
    assert!(audit.facts(EMBEDDING).is_none());
}

// ---------------------------------------------------------------- rejection

#[test]
fn a_missing_structural_slot_is_refused_by_name() {
    let message = rejection(seed!("seed_v2_missing_slot.json"));
    assert!(
        message.contains("missing layer slot 0:mlp.up_proj"),
        "{message}"
    );
}

#[test]
fn a_tensor_declared_twice_is_refused() {
    let message = rejection(seed!("seed_v2_duplicate_name.json"));
    assert!(
        message.contains("declares the same tensor twice"),
        "{message}"
    );
}

#[test]
fn a_malformed_payload_hash_is_refused() {
    let message = rejection(seed!("seed_v2_bad_hash.json"));
    assert!(message.contains("64 hexadecimal characters"), "{message}");
}

#[test]
fn an_unknown_field_is_refused_rather_than_ignored() {
    let message = rejection(seed!("seed_v2_unknown_field.json"));
    assert!(message.contains("unknown field"), "{message}");
}

#[test]
fn a_grouping_that_contradicts_its_shape_is_refused() {
    let message = rejection(seed!("seed_v2_bad_grouping.json"));
    assert!(message.contains("selectors"), "{message}");
}

#[test]
fn an_alias_claimed_twice_is_refused() {
    let message = rejection(seed!("seed_v2_duplicate_alias.json"));
    assert!(message.contains("declared more than once"), "{message}");
}

#[test]
fn a_shape_that_contradicts_the_configuration_is_refused() {
    let message = rejection(seed!("seed_v2_wrong_shape.json"));
    assert!(message.contains("does not match the"), "{message}");
}

#[test]
fn a_truncated_document_is_refused_as_json() {
    let message = rejection(seed!("seed_v2_truncated.json"));
    assert!(message.contains("not valid JSON"), "{message}");
}

#[test]
fn a_deeply_nested_document_is_refused_without_exhausting_the_stack() {
    let message = rejection(seed!("seed_deep_nesting.json"));
    assert!(message.contains("not valid JSON"), "{message}");
}

// ------------------------------------------------------------- known gaps

#[test]
fn the_declared_rules_are_not_enforced_by_the_rust_audit() {
    // Finding F1 of the P0-4I report. The `rules` block is validated for its
    // vocabulary and then not applied: `unknown_tensors: "reject"` does not
    // reject a manifest whose names are absent from the container, and
    // `require_all_source_tensors` cannot be applied by the Rust audit at all,
    // because that audit never sees the source. The Python auditor does enforce
    // both, in `verify_source`, where the source is available.
    //
    // This test pins the current behaviour so that enforcing the rules later is a
    // deliberate change with a failing test to update, not a silent difference.
    let mut document: serde_json::Value =
        serde_json::from_str(seed!("seed_v2_valid_tied.json")).expect("seed");
    document["rules"]["unknown_tensors"] = json!("reject");
    document["rules"]["require_all_source_tensors"] = json!(true);
    let facts = ArchitectureFacts::from_json(&document.to_string())
        .expect("a strict rules block is still a valid manifest");

    // The container declares four tensors and the manifest names eleven, so eight
    // manifest entries have no counterpart here.
    let audit = audit_container(&mixed_container(), Some(&facts));
    assert!(
        audit.invalid.is_empty(),
        "today the audit reports nothing: {:?}",
        audit.invalid
    );
    assert!(audit.role_conflicts.is_empty());
}

// -------------------------------------------------------------- determinism

#[test]
fn every_seed_classifies_the_same_way_twice() {
    let seeds = [
        seed!("seed_v2_valid_tied.json"),
        seed!("seed_v2_role_conflict.json"),
        seed!("seed_v2_roles_multi.json"),
        seed!("seed_v2_unknown_roles.json"),
        seed!("seed_v2_no_hashes.json"),
        seed!("seed_v2_missing_slot.json"),
        seed!("seed_v2_duplicate_name.json"),
        seed!("seed_v2_bad_hash.json"),
        seed!("seed_v2_unknown_field.json"),
        seed!("seed_v2_bad_grouping.json"),
        seed!("seed_v2_duplicate_alias.json"),
        seed!("seed_v2_wrong_shape.json"),
        seed!("seed_v1_legacy.json"),
        seed!("seed_v2_truncated.json"),
        seed!("seed_deep_nesting.json"),
    ];
    for text in seeds {
        let first = ArchitectureFacts::from_json(text).map(|facts| {
            (
                facts.role_policy,
                facts.identity,
                facts.model_type.clone(),
                facts
                    .expectations
                    .iter()
                    .map(|item| (item.name.clone(), item.roles.clone(), item.orientation))
                    .collect::<Vec<_>>(),
            )
        });
        let second = ArchitectureFacts::from_json(text).map(|facts| {
            (
                facts.role_policy,
                facts.identity,
                facts.model_type.clone(),
                facts
                    .expectations
                    .iter()
                    .map(|item| (item.name.clone(), item.roles.clone(), item.orientation))
                    .collect::<Vec<_>>(),
            )
        });
        match (first, second) {
            (Ok(left), Ok(right)) => assert_eq!(left, right),
            (Err(left), Err(right)) => assert_eq!(left.to_string(), right.to_string()),
            _ => panic!("a manifest classified differently on a second read"),
        }
    }
}

#[test]
fn the_corpus_uses_the_one_manifest_format() {
    // A guard against a seed drifting to another format: every seed either
    // parses as this format or is one of the two deliberately broken documents.
    for (name, text) in [
        ("valid", seed!("seed_v2_valid_tied.json")),
        ("v1", seed!("seed_v1_legacy.json")),
    ] {
        let document: serde_json::Value = serde_json::from_str(text).expect(name);
        assert_eq!(document["format"], json!(ARCHITECTURE_MANIFEST_FORMAT));
    }
}
