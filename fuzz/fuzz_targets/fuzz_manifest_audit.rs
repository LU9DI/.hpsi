#![no_main]

//! Exercises role resolution end to end: a manifest document against a container.
//!
//! The input is a manifest. The container is built once per process from
//! constants below, so the fuzzer controls the declaration side while the
//! container side stays fixed and known. Both containers are small, valid and
//! written by the production writer, so the audit reaches the policy instead of
//! stopping at the reader:
//!
//! * one records `linear_projection` on a projection, `unknown` on an embedding
//!   and no role at all on a third tensor, so every container-side claim state is
//!   present in a single run;
//! * the other shares no name with any conventional manifest, so the
//!   "nothing matched" path is exercised too.
//!
//! The invariants are the ones the policy promises, never the wording of a
//! diagnostic:
//!
//! * a role resolved from the manifest implies a verified manifest identity, and
//!   can only ever be `manifest_declared` confidence — never agreement;
//! * a container that stated `unknown` or stated nothing is never read as
//!   agreement with anything;
//! * a conflict resolves nothing and the tensor carries no status;
//! * an invalid manifest changes nothing: the audit must be identical to the one
//!   performed with no manifest at all.

use std::sync::{Arc, OnceLock};

use hpsi_format::{
    DType, FormatError, MemorySource, ModelReader, ModelWriter, ReaderLimits, StreamingTensorInput,
};
use hpsi_ops::{
    ArchitectureFacts, OrientationAudit, RoleConfidence, RoleResolutionOrigin, RoleState,
    RuleBreachKind, RuleSeverity, TensorRole, UnknownTensorPolicy, audit_container,
};
use libfuzzer_sys::fuzz_target;
use serde_json::json;

const MAX_INPUT: usize = 256 * 1024;

const DOWN_PROJ: &str = "model.layers.0.mlp.down_proj.weight";
const Q_PROJ: &str = "model.layers.0.self_attn.q_proj.weight";
const EMBEDDING: &str = "model.embed_tokens.weight";
const UNRELATED: &str = "dense.weight";

fn entry(name: &str, shape: [u64; 2], role: &str) -> serde_json::Value {
    let mut value = entry_without_role(name, shape);
    value["tensor_role"] = json!(role);
    value
}

/// The same entry with no `tensor_role` field at all: the container states
/// nothing, which is a third state distinct from stating `unknown`.
fn entry_without_role(name: &str, shape: [u64; 2]) -> serde_json::Value {
    json!({
        "name": name,
        "source_dtype": "F32",
        "source_shape": [shape[0], shape[1]],
        "disposition": "preserve_raw",
        "weight_orientation": "linear_out_in",
        "orientation_source": "legacy_default",
        "logical_shape": [shape[0], shape[1]],
    })
}

/// One container, written by the production writer at first use.
fn build(tensors: &[(&str, [u64; 2])], entries: Vec<serde_json::Value>) -> Vec<u8> {
    let inputs: Vec<StreamingTensorInput> = tensors
        .iter()
        .enumerate()
        .map(|(index, (name, shape))| StreamingTensorInput {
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
    let mut output = std::io::Cursor::new(Vec::new());
    ModelWriter::write_streaming_with_metadata(
        &mut output,
        &inputs,
        Some(json!({"user": {"source_tensors": entries}})),
        |tensor_index, _block_index, sink| {
            let payload = payloads
                .get(tensor_index)
                .ok_or(FormatError::InvalidBlock("fuzz fixture tensor"))?;
            std::io::Write::write_all(sink, payload)
                .map_err(|_| FormatError::InvalidBlock("fuzz fixture write"))?;
            Ok(payload.len() as u64)
        },
    )
    .expect("the fuzz container must be writable");
    output.into_inner()
}

fn mixed_container() -> &'static ModelReader {
    static READER: OnceLock<ModelReader> = OnceLock::new();
    READER.get_or_init(|| {
        let bytes = build(
            &[
                (DOWN_PROJ, [16, 32]),
                (Q_PROJ, [16, 16]),
                (EMBEDDING, [32, 16]),
                (UNRELATED, [4, 32]),
            ],
            vec![
                entry(DOWN_PROJ, [16, 32], "linear_projection"),
                entry(Q_PROJ, [16, 16], "linear_projection"),
                entry(EMBEDDING, [32, 16], "unknown"),
                entry_without_role(UNRELATED, [4, 32]),
            ],
        );
        ModelReader::open(
            Arc::new(MemorySource::new(Arc::<[u8]>::from(bytes))),
            &ReaderLimits::default(),
        )
        .expect("the fuzz container must reopen")
    })
}

/// A container whose tensors no conventional manifest names.
fn unrelated_container() -> &'static ModelReader {
    static READER: OnceLock<ModelReader> = OnceLock::new();
    READER.get_or_init(|| {
        let bytes = build(
            &[("layer.weight", [8, 8])],
            vec![entry("layer.weight", [8, 8], "linear_projection")],
        );
        ModelReader::open(
            Arc::new(MemorySource::new(Arc::<[u8]>::from(bytes))),
            &ReaderLimits::default(),
        )
        .expect("the fuzz container must reopen")
    })
}

fn counts(audit: &OrientationAudit) -> Vec<usize> {
    vec![
        audit.tensors.len(),
        audit.rank2_tensors,
        audit.undeclared_rank2_tensors,
        audit.roles_declared,
        audit.roles_confirmed,
        audit.roles_resolved_from_manifest,
        audit.role_conflicts.len(),
        audit.rule_violations.len(),
        audit.rule_findings.len(),
        audit.invalid.len(),
        audit.count_role_state(RoleState::Unknown),
        audit.count_role_state(RoleState::Confirmed),
        audit.count_role_state(RoleState::Conflict),
    ]
}

fn check(audit: &OrientationAudit, facts: Option<&ArchitectureFacts>) {
    let mut confirmed = 0;
    let mut unknown = 0;
    let mut from_manifest = 0;
    for tensor in &audit.tensors {
        let resolution = &tensor.role_resolution;
        match resolution.state {
            RoleState::Confirmed => {
                confirmed += 1;
                assert!(
                    !resolution.roles.is_empty(),
                    "{}: confirmed without a role",
                    tensor.name
                );
                assert_ne!(
                    resolution.origin,
                    RoleResolutionOrigin::Unresolved,
                    "{}: confirmed without an origin",
                    tensor.name
                );
            }
            RoleState::Unknown => {
                unknown += 1;
                assert!(
                    resolution.roles.is_empty(),
                    "{}: unknown state carries a role",
                    tensor.name
                );
                assert_eq!(
                    resolution.confidence,
                    RoleConfidence::Unresolved,
                    "{}: unknown state carries a confidence",
                    tensor.name
                );
            }
            RoleState::Conflict => {
                // A conflicted tensor is refused before it becomes a tensor
                // fact, so it cannot reach this loop.
                panic!("{}: a conflicted tensor was audited", tensor.name);
            }
        }
        assert_eq!(
            resolution.primary.is_some(),
            resolution.roles.len() == 1,
            "{}: primary must exist exactly for a single role",
            tensor.name
        );
        match resolution.confidence {
            RoleConfidence::Agreement => {
                assert_eq!(resolution.origin, RoleResolutionOrigin::Agreement);
                assert_eq!(resolution.state, RoleState::Confirmed);
            }
            RoleConfidence::ManifestDeclared => {
                assert_eq!(resolution.origin, RoleResolutionOrigin::Manifest);
                assert_eq!(resolution.state, RoleState::Confirmed);
            }
            RoleConfidence::Unresolved => {
                assert_ne!(resolution.state, RoleState::Confirmed);
            }
        }
        if resolution.origin == RoleResolutionOrigin::Manifest {
            from_manifest += 1;
            let facts = facts.expect("a manifest-supplied role without a manifest");
            assert!(
                facts.identity.verified(),
                "{}: role supplied without a verified manifest identity",
                tensor.name
            );
            // The substitution rule exists for a container that made no claim.
            assert!(
                tensor.role.is_none() || tensor.role == Some(TensorRole::Unknown),
                "{}: the manifest overrode an explicit container role",
                tensor.name
            );
        }
        // `unknown` is the absence of a claim: it can never agree with anything.
        if tensor.role.is_none() || tensor.role == Some(TensorRole::Unknown) {
            assert_ne!(
                resolution.confidence,
                RoleConfidence::Agreement,
                "{}: unknown was read as agreement",
                tensor.name
            );
            // A container that stated nothing established nothing: the only two
            // legitimate outcomes are "unresolved" or a definition-supplied role.
            assert!(
                matches!(
                    resolution.confidence,
                    RoleConfidence::Unresolved | RoleConfidence::ManifestDeclared
                ),
                "{}: an absent claim produced {:?} confidence",
                tensor.name,
                resolution.confidence
            );
        }
        // The resolved role is never outside what the definition evidences.
        if let Some(primary) = resolution.primary {
            assert!(
                tensor.architecture_roles.is_empty()
                    || tensor.architecture_roles.contains(&primary),
                "{}: resolved a role the definition does not evidence",
                tensor.name
            );
        }
    }
    assert_eq!(audit.count_role_state(RoleState::Confirmed), confirmed);
    assert_eq!(audit.count_role_state(RoleState::Unknown), unknown);
    assert_eq!(
        confirmed + unknown,
        audit.tensors.len(),
        "every audited tensor must be in exactly one state"
    );
    assert_eq!(audit.roles_resolved_from_manifest, from_manifest);
    // A refused tensor carries no status and is reported as a conflict.
    for conflict in &audit.role_conflicts {
        assert!(
            audit.facts(&conflict.tensor).is_none(),
            "{}: a conflicted tensor kept a status",
            conflict.tensor
        );
    }
    // The manifest's declared rules are applied, and the split between refusing
    // and reporting follows the policy the manifest itself selected. A rule
    // without a manifest would be a rule enforced against nothing.
    let rules = facts.and_then(|facts| facts.rules);
    assert_eq!(audit.rules.is_some(), rules.is_some());
    if rules.is_none() {
        assert!(audit.rule_violations.is_empty());
        assert!(audit.rule_findings.is_empty());
    }
    if let Some(rules) = rules {
        for breach in &audit.rule_violations {
            assert_eq!(breach.severity, RuleSeverity::Violation);
            assert!(!breach.subject.is_empty());
            assert!(!breach.detail.is_empty());
            // A breach is only fatal because the manifest said so.
            match breach.kind {
                RuleBreachKind::UnknownTensor => {
                    assert_eq!(rules.unknown_tensors, UnknownTensorPolicy::Reject)
                }
                RuleBreachKind::OmittedSourceTensor => {
                    assert!(rules.require_all_source_tensors)
                }
            }
        }
        for breach in &audit.rule_findings {
            assert_eq!(breach.severity, RuleSeverity::Finding);
            assert!(!breach.subject.is_empty());
            match breach.kind {
                RuleBreachKind::UnknownTensor => {
                    assert_eq!(rules.unknown_tensors, UnknownTensorPolicy::Report)
                }
                RuleBreachKind::OmittedSourceTensor => {
                    assert!(!rules.require_all_source_tensors)
                }
            }
        }
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT {
        return;
    }
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let parsed = ArchitectureFacts::from_json(text);
    let facts = parsed.as_ref().ok();
    for reader in [mixed_container(), unrelated_container()] {
        let audit = audit_container(reader, facts);
        check(&audit, facts);
        if facts.is_none() {
            // A rejected manifest must not change a single outcome: the audit has
            // to be the one performed with no manifest at all.
            let baseline = audit_container(reader, None);
            assert_eq!(
                counts(&audit),
                counts(&baseline),
                "a rejected manifest changed the audit"
            );
            assert!(audit.role_conflicts.is_empty());
            assert_eq!(audit.roles_resolved_from_manifest, 0);
            assert_eq!(audit.role_policy, None);
            assert!(!audit.architecture_supplied);
        }
    }
});
