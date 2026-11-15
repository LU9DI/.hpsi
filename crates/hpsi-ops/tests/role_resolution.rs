//! Architectural role resolution (P0-4G).
//!
//! The container is one witness about what a tensor is for, and an external
//! model definition is another. These tests pin the policy that combines them:
//!
//! * `unknown` (or no role) is the *absence* of a claim, never a wildcard, so it
//!   can be resolved by a version 2 manifest that proved the tensor's identity —
//!   and only then;
//! * two explicit, incompatible declarations are a conflict that is reported and
//!   never resolved by precedence;
//! * version 1 manifests keep exactly the reading they always had.
//!
//! The container side is hand-authored metadata, not importer output, so each
//! case states precisely what a producer wrote. The manifest side is a complete
//! (small) Llama fingerprint: it is validated structurally, and names play no
//! part in that validation, which is why a test can name a slot freely.

use hpsi_format::{
    DType, FormatError, MemorySource, ModelReader, ModelWriter, ReaderLimits, StreamingTensorInput,
};
use hpsi_ops::{
    ArchitectureFacts, CODEBOOK_SIZE, GROUP_SIZE, OrientationAssurance, RoleAssurance,
    RoleConfidence, RoleResolutionOrigin, RoleResolutionPolicy, RoleState, TensorRole,
    audit_container, resolve_vq_layout,
};
use serde_json::{Value, json};
use std::io::Cursor;
use std::sync::Arc;

// --------------------------------------------------------------- identities

/// Deterministic stand-in for a payload digest.
///
/// The Rust audit validates that a version 2 manifest declares a hash for every
/// entry; only the Python auditor, which has the source file, can recompute one.
/// A fabricated but well-formed value therefore exercises exactly the Rust rule.
fn digest(tag: &str) -> String {
    let mut state = 0xcbf2_9ce4_8422_2325_u64;
    for byte in tag.bytes() {
        state ^= u64::from(byte);
        state = state.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut out = String::with_capacity(64);
    for _ in 0..4 {
        out.push_str(&format!("{state:016x}"));
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
    }
    out
}

// ------------------------------------------------------------ fake model v2

const HIDDEN: u64 = 16;
const INTERMEDIATE: u64 = 32;
const VOCAB: u64 = 32;
const KV_DIM: u64 = 8;

const EMBEDDING: &str = "model.embed_tokens.weight";
const DOWN_PROJ: &str = "model.layers.0.mlp.down_proj.weight";
const Q_PROJ: &str = "model.layers.0.self_attn.q_proj.weight";

fn matrix_entry(name: &str, block: &str, shape: [u64; 2], roles: Value) -> Value {
    json!({
        "name": name,
        "shape": [shape[0], shape[1]],
        "dtype": "F32",
        "sha256": digest(name),
        "parameter_class": "matrix",
        "tensor_role": roles,
        "orientation": "linear_out_in",
        "layer": {"index": 0, "block": block},
    })
}

/// A complete version 2 manifest for a one-layer tied Llama.
///
/// Every slot of the structural fingerprint is present exactly once, every entry
/// declares a payload hash, and no entry relies on its name to be recognised:
/// the fingerprint is built from `layer.block` and the shapes derived from
/// `architecture.config`.
fn v2_manifest() -> Value {
    let mut tensors = vec![
        json!({
            "name": EMBEDDING,
            "shape": [VOCAB, HIDDEN],
            "dtype": "F32",
            "sha256": digest(EMBEDDING),
            "parameter_class": "embedding_matrix",
            "tensor_role": ["embedding_table"],
            "orientation": "linear_out_in",
            "index_axis": 0,
        }),
        json!({
            "name": "model.norm.weight",
            "shape": [HIDDEN],
            "dtype": "F32",
            "sha256": digest("model.norm.weight"),
            "parameter_class": "norm",
        }),
        json!({
            "name": "model.layers.0.input_layernorm.weight",
            "shape": [HIDDEN],
            "dtype": "F32",
            "sha256": digest("model.layers.0.input_layernorm.weight"),
            "parameter_class": "norm",
            "layer": {"index": 0, "block": "input_layernorm"},
        }),
        json!({
            "name": "model.layers.0.post_attention_layernorm.weight",
            "shape": [HIDDEN],
            "dtype": "F32",
            "sha256": digest("model.layers.0.post_attention_layernorm.weight"),
            "parameter_class": "norm",
            "layer": {"index": 0, "block": "post_attention_layernorm"},
        }),
        matrix_entry(
            Q_PROJ,
            "self_attn.q_proj",
            [HIDDEN, HIDDEN],
            json!(["linear_projection"]),
        ),
        matrix_entry(
            "model.layers.0.self_attn.k_proj.weight",
            "self_attn.k_proj",
            [KV_DIM, HIDDEN],
            json!(["linear_projection"]),
        ),
        matrix_entry(
            "model.layers.0.self_attn.v_proj.weight",
            "self_attn.v_proj",
            [KV_DIM, HIDDEN],
            json!(["linear_projection"]),
        ),
        matrix_entry(
            "model.layers.0.self_attn.o_proj.weight",
            "self_attn.o_proj",
            [HIDDEN, HIDDEN],
            json!(["linear_projection"]),
        ),
        matrix_entry(
            "model.layers.0.mlp.gate_proj.weight",
            "mlp.gate_proj",
            [INTERMEDIATE, HIDDEN],
            json!(["linear_projection"]),
        ),
        matrix_entry(
            "model.layers.0.mlp.up_proj.weight",
            "mlp.up_proj",
            [INTERMEDIATE, HIDDEN],
            json!(["linear_projection"]),
        ),
        matrix_entry(
            DOWN_PROJ,
            "mlp.down_proj",
            [HIDDEN, INTERMEDIATE],
            json!(["linear_projection"]),
        ),
    ];
    tensors[0]["sha256"] = json!(digest(EMBEDDING));
    json!({
        "format": "hpsi-architecture-manifest",
        "version": 2,
        "model": {
            "id": "fixture/role-resolution",
            "revision": "0".repeat(40),
            "license": "apache-2.0",
            "files": [{"path": "model.safetensors", "bytes": 1024, "sha256": digest("file")}],
        },
        "architecture": {
            "class": "LlamaForCausalLM",
            "model_type": "llama",
            "config": {
                "hidden_size": HIDDEN,
                "intermediate_size": INTERMEDIATE,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "vocab_size": VOCAB,
                "tie_word_embeddings": true,
                "torch_dtype": "float32",
                "attention_bias": false,
                "mlp_bias": false,
            },
        },
        "rules": {
            "unknown_tensors": "report",
            "require_sha256": true,
            "require_all_source_tensors": false,
        },
        "provenance": {"generator": "role-resolution-tests", "derived_from": ["config.json"]},
        "tensors": tensors,
    })
}

fn v2_facts() -> ArchitectureFacts {
    ArchitectureFacts::from_json(&v2_manifest().to_string()).expect("fixture manifest must parse")
}

/// The same manifest with one entry's `tensor_role` replaced.
fn v2_facts_with_roles(name: &str, roles: Value) -> ArchitectureFacts {
    let mut manifest = v2_manifest();
    let entries = manifest["tensors"].as_array_mut().expect("tensors");
    let entry = entries
        .iter_mut()
        .find(|entry| entry["name"] == json!(name))
        .expect("named entry must exist");
    entry["tensor_role"] = roles;
    ArchitectureFacts::from_json(&manifest.to_string()).expect("mutated manifest must parse")
}

fn v1_facts(name: &str, roles: Value) -> ArchitectureFacts {
    ArchitectureFacts::from_json(
        &json!({
            "format": "hpsi-architecture-manifest",
            "version": 1,
            "model_type": "fixture",
            "tensors": [{
                "name": name,
                "weight_orientation": "linear_out_in",
                "tensor_role": roles,
            }],
        })
        .to_string(),
    )
    .expect("v1 manifest must parse")
}

// ------------------------------------------------------- container crafting

fn item_bytes(dtype: DType) -> u64 {
    match dtype {
        DType::F32 | DType::F64 | DType::I32 | DType::I64 => 4,
        DType::F16 | DType::Bf16 | DType::I16 => 2,
        _ => 1,
    }
}

fn handcrafted(tensors: &[(&str, DType, Vec<u64>)], entries: Vec<Value>) -> ModelReader {
    let inputs: Vec<StreamingTensorInput> = tensors
        .iter()
        .enumerate()
        .map(|(index, (name, dtype, shape))| StreamingTensorInput {
            tensor_id: index as u32 + 1,
            name: (*name).to_owned(),
            dtype: *dtype,
            dimensions: shape.clone(),
            block_lengths: vec![shape.iter().product::<u64>() * item_bytes(*dtype)],
        })
        .collect();
    let payloads: Vec<Vec<u8>> = inputs
        .iter()
        .map(|tensor| vec![0_u8; tensor.block_lengths[0] as usize])
        .collect();
    let mut output = Cursor::new(Vec::new());
    ModelWriter::write_streaming_with_metadata(
        &mut output,
        &inputs,
        Some(json!({"user": {"source_tensors": entries}})),
        |tensor_index, _block_index, sink| {
            let payload = payloads
                .get(tensor_index)
                .ok_or(FormatError::InvalidBlock("unknown handcrafted tensor"))?;
            sink.write_all(payload)
                .map_err(|_| FormatError::InvalidBlock("handcrafted write failed"))?;
            Ok(payload.len() as u64)
        },
    )
    .expect("handcrafted container must write");
    ModelReader::open(
        Arc::new(MemorySource::new(Arc::<[u8]>::from(output.into_inner()))),
        &ReaderLimits::default(),
    )
    .expect("written container must reopen")
}

/// A `preserve_raw` provenance entry for a rank-2 F32 tensor.
fn raw_entry(name: &str, shape: [u64; 2], role: &str) -> Value {
    json!({
        "name": name,
        "source_dtype": "F32",
        "source_shape": [shape[0], shape[1]],
        "disposition": "preserve_raw",
        "weight_orientation": "linear_out_in",
        "orientation_source": "legacy_default",
        "logical_shape": [shape[0], shape[1]],
        "tensor_role": role,
    })
}

/// A `quantize_vq` provenance entry plus the companion tensors it needs.
fn quantized_container(
    name: &str,
    shape: [u64; 2],
    role: &str,
    entries: Vec<Value>,
) -> ModelReader {
    let selectors_per_row = shape[1] / GROUP_SIZE as u64;
    let bytes_per_row = selectors_per_row / 2;
    let tensors = [
        (
            format!("{name}.hpsi_vq.codebook"),
            DType::F32,
            vec![1, CODEBOOK_SIZE as u64, GROUP_SIZE as u64],
        ),
        (
            format!("{name}.hpsi_vq.indices"),
            DType::Opaque,
            vec![shape[0] * bytes_per_row],
        ),
    ];
    let borrowed: Vec<(&str, DType, Vec<u64>)> = tensors
        .iter()
        .map(|(name, dtype, dims)| (name.as_str(), *dtype, dims.clone()))
        .collect();
    let mut entries = entries;
    entries.push(json!({
        "name": name,
        "source_dtype": "F32",
        "source_shape": [shape[0], shape[1]],
        "disposition": "quantize_vq",
        "weight_orientation": "linear_out_in",
        "orientation_source": "legacy_default",
        "logical_shape": [shape[0], shape[1]],
        "tensor_role": role,
    }));
    handcrafted(&borrowed, entries)
}

// ------------------------------------------------------------------ policy

#[test]
fn a_v2_manifest_supplies_the_role_of_a_container_that_never_established_it() {
    let reader = handcrafted(
        &[(DOWN_PROJ, DType::F32, vec![HIDDEN, INTERMEDIATE])],
        vec![raw_entry(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown")],
    );
    let facts = v2_facts();
    assert_eq!(facts.role_policy, RoleResolutionPolicy::V2);
    assert!(facts.identity.verified());

    let audit = audit_container(&reader, Some(&facts));
    assert!(audit.invalid.is_empty(), "{:?}", audit.invalid);
    assert_eq!(audit.role_conflicts.len(), 0);
    assert_eq!(audit.role_policy, Some(RoleResolutionPolicy::V2));
    assert_eq!(audit.roles_resolved_from_manifest, 1);

    let facts = audit.facts(DOWN_PROJ).expect("audited");
    // Three claims stay separately readable.
    assert_eq!(facts.role, Some(TensorRole::Unknown));
    assert_eq!(facts.architecture_roles, vec![TensorRole::LinearProjection]);
    assert_eq!(facts.role_resolution.state, RoleState::Confirmed);
    assert_eq!(
        facts.role_resolution.primary,
        Some(TensorRole::LinearProjection)
    );
    assert_eq!(facts.role_resolution.origin, RoleResolutionOrigin::Manifest);
    assert_eq!(
        facts.role_resolution.confidence,
        RoleConfidence::ManifestDeclared
    );
    // The container's own declaration was never confirmed: it said nothing.
    assert_eq!(facts.role_assurance, RoleAssurance::DeclaredNotConfirmed);
    // Role resolution never touches layout assurance.
    assert_eq!(
        facts.assurance,
        OrientationAssurance::ArchitecturallyConfirmed
    );
}

#[test]
fn a_v2_manifest_supplied_indexed_role_keeps_the_tensor_out_of_matvec() {
    // The container cannot say what this tensor is. The manifest can, and what it
    // says is a lookup: serving it through the projection kernel would answer a
    // different question, so no acceptance flag may open that path.
    let reader = quantized_container(EMBEDDING, [VOCAB, HIDDEN], "unknown", Vec::new());
    let facts = v2_facts_with_roles(EMBEDDING, json!(["embedding_table"]));
    let audit = audit_container(&reader, Some(&facts));
    assert!(audit.invalid.is_empty(), "{:?}", audit.invalid);
    let audited = audit.facts(EMBEDDING).expect("audited");
    assert_eq!(
        audited.role_resolution.primary,
        Some(TensorRole::EmbeddingTable)
    );
    assert_eq!(audited.effective_roles(), vec![TensorRole::EmbeddingTable]);
    let error = resolve_vq_layout(&reader, EMBEDDING, Some(&facts), true)
        .expect_err("a manifest-resolved table must stay out of matvec");
    assert!(error.to_string().contains("is not a projection"), "{error}");
    assert!(error.to_string().contains("manifest"), "{error}");
}

#[test]
fn agreement_is_reported_apart_from_a_manifest_substitution() {
    let reader = handcrafted(
        &[(Q_PROJ, DType::F32, vec![HIDDEN, HIDDEN])],
        vec![raw_entry(Q_PROJ, [HIDDEN, HIDDEN], "linear_projection")],
    );
    let audit = audit_container(&reader, Some(&v2_facts()));
    assert!(audit.invalid.is_empty(), "{:?}", audit.invalid);
    let facts = audit.facts(Q_PROJ).expect("audited");
    assert_eq!(facts.role_resolution.state, RoleState::Confirmed);
    assert_eq!(
        facts.role_resolution.origin,
        RoleResolutionOrigin::Agreement
    );
    assert_eq!(facts.role_resolution.confidence, RoleConfidence::Agreement);
    assert_eq!(facts.role_assurance, RoleAssurance::Confirmed);
    assert_eq!(audit.roles_confirmed, 1);
    assert_eq!(audit.roles_resolved_from_manifest, 0);
}

#[test]
fn two_explicit_incompatible_declarations_are_a_conflict_not_a_precedence() {
    let reader = quantized_container(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "other", Vec::new());
    let audit = audit_container(&reader, Some(&v2_facts()));
    assert_eq!(audit.role_conflicts.len(), 1, "{:?}", audit.role_conflicts);
    let conflict = &audit.role_conflicts[0];
    assert_eq!(conflict.tensor, DOWN_PROJ);
    assert_eq!(conflict.container_role, TensorRole::Other);
    assert_eq!(conflict.manifest_roles, vec![TensorRole::LinearProjection]);
    // The diagnostic names both sides and the policy, so it is reproducible.
    assert!(
        conflict.detail.contains("tensor_role=other"),
        "{}",
        conflict.detail
    );
    assert!(
        conflict.detail.contains("[linear_projection]"),
        "{}",
        conflict.detail
    );
    assert!(conflict.detail.contains("policy v2"), "{}", conflict.detail);
    // The contradicted tensor carries no status at all.
    assert!(audit.facts(DOWN_PROJ).is_none());
    assert_eq!(audit.rank2_tensors, 0);
    assert_eq!(audit.invalid.len(), 1, "{:?}", audit.invalid);
    assert!(
        audit.invalid[0].contains("role_conflict"),
        "{}",
        audit.invalid[0]
    );
    // And it cannot be reconstructed, acceptance flag or not.
    assert!(resolve_vq_layout(&reader, DOWN_PROJ, Some(&v2_facts()), true).is_err());
}

#[test]
fn a_v1_manifest_keeps_the_original_reading_of_unknown() {
    // Before the policy existed, `unknown` was an explicit role that the
    // definition did not evidence, so it was a contradiction. Version 1 is
    // preserved exactly: nothing is silently upgraded by this phase.
    let reader = handcrafted(
        &[(DOWN_PROJ, DType::F32, vec![HIDDEN, INTERMEDIATE])],
        vec![raw_entry(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown")],
    );
    let facts = v1_facts(DOWN_PROJ, json!(["linear_projection"]));
    assert_eq!(facts.role_policy, RoleResolutionPolicy::V1);
    assert!(!facts.identity.verified());
    let audit = audit_container(&reader, Some(&facts));
    assert_eq!(audit.role_conflicts.len(), 1, "{:?}", audit.role_conflicts);
    assert!(
        audit.invalid[0].contains(
            "declared role unknown but the model definition evidences only [linear_projection]"
        ),
        "{}",
        audit.invalid[0]
    );
    assert_eq!(audit.roles_resolved_from_manifest, 0);
}

#[test]
fn unknown_on_both_sides_stays_unknown() {
    let reader = handcrafted(
        &[(DOWN_PROJ, DType::F32, vec![HIDDEN, INTERMEDIATE])],
        vec![raw_entry(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown")],
    );
    // A definition that states `unknown` states no specific role, so there is
    // nothing to confirm and nothing to contradict.
    let facts = v2_facts_with_roles(DOWN_PROJ, json!(["unknown"]));
    let audit = audit_container(&reader, Some(&facts));
    assert!(audit.invalid.is_empty(), "{:?}", audit.invalid);
    let audited = audit.facts(DOWN_PROJ).expect("audited");
    assert_eq!(audited.role_resolution.state, RoleState::Unknown);
    assert_eq!(audited.role_resolution.primary, None);
    assert_eq!(
        audited.role_resolution.confidence,
        RoleConfidence::Unresolved
    );
    assert!(audited.effective_roles().contains(&TensorRole::Unknown));
    // The layout still comes from the manifest, and is still confirmed: the two
    // questions are independent.
    assert_eq!(
        audited.assurance,
        OrientationAssurance::ArchitecturallyConfirmed
    );
}

#[test]
fn a_manifest_without_payload_hashes_cannot_supply_a_role() {
    // Identity by name and shape alone is not identity: the same name can label
    // different bytes. A version 2 manifest that declares no payload hash keeps
    // the container's `unknown` unresolved instead of confirming a role.
    let mut manifest = v2_manifest();
    manifest["rules"]["require_sha256"] = json!(false);
    for entry in manifest["tensors"].as_array_mut().expect("tensors") {
        entry.as_object_mut().expect("entry").remove("sha256");
    }
    let facts = ArchitectureFacts::from_json(&manifest.to_string()).expect("manifest must parse");
    assert_eq!(facts.role_policy, RoleResolutionPolicy::V2);
    assert!(!facts.identity.payload_sha256);
    assert!(!facts.identity.verified());

    let reader = handcrafted(
        &[(DOWN_PROJ, DType::F32, vec![HIDDEN, INTERMEDIATE])],
        vec![raw_entry(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown")],
    );
    let audit = audit_container(&reader, Some(&facts));
    assert!(audit.invalid.is_empty(), "{:?}", audit.invalid);
    let audited = audit.facts(DOWN_PROJ).expect("audited");
    assert_eq!(audited.role_resolution.state, RoleState::Unknown);
    assert_eq!(audited.role_resolution.primary, None);
    assert_eq!(audit.roles_resolved_from_manifest, 0);
    let note = audited
        .role_resolution
        .note
        .as_deref()
        .expect("an unresolved role must say why");
    assert!(note.contains("identity"), "{note}");
}

#[test]
fn a_container_without_a_manifest_reads_exactly_as_before() {
    let reader = quantized_container(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown", Vec::new());
    let audit = audit_container(&reader, None);
    assert!(audit.invalid.is_empty(), "{:?}", audit.invalid);
    assert_eq!(audit.role_policy, None);
    for facts in &audit.tensors {
        assert_eq!(facts.role_resolution.state, RoleState::Unknown);
        assert_eq!(
            facts.role_resolution.origin,
            RoleResolutionOrigin::Container
        );
        assert_eq!(facts.role_assurance, RoleAssurance::DeclaredNotConfirmed);
        assert_eq!(facts.assurance, OrientationAssurance::DeclaredNotVerified);
    }
    // The explicit acceptance flag still lifts the unverified gate for `unknown`.
    resolve_vq_layout(&reader, DOWN_PROJ, None, true).expect("explicit acceptance");
    assert!(resolve_vq_layout(&reader, DOWN_PROJ, None, false).is_err());
}

#[test]
fn a_missing_or_duplicated_tensor_is_a_finding_not_a_guess() {
    let mut missing = raw_entry(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown");
    missing
        .as_object_mut()
        .expect("entry")
        .remove("source_shape");
    let reader = handcrafted(&[(Q_PROJ, DType::F32, vec![HIDDEN, HIDDEN])], vec![missing]);
    let audit = audit_container(&reader, Some(&v2_facts()));
    assert_eq!(audit.invalid.len(), 1, "{:?}", audit.invalid);
    assert!(
        audit.invalid[0].contains("no source_shape and no tensor of that name"),
        "{}",
        audit.invalid[0]
    );

    let reader = handcrafted(
        &[(DOWN_PROJ, DType::F32, vec![HIDDEN, INTERMEDIATE])],
        vec![
            raw_entry(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown"),
            raw_entry(DOWN_PROJ, [HIDDEN, INTERMEDIATE], "unknown"),
        ],
    );
    let audit = audit_container(&reader, Some(&v2_facts()));
    assert_eq!(audit.invalid.len(), 1, "{:?}", audit.invalid);
    assert!(
        audit.invalid[0].contains("declares the same tensor more than once"),
        "{}",
        audit.invalid[0]
    );
}
