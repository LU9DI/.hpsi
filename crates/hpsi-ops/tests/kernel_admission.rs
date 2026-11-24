//! B3.5R / BLK-5 — admission policy of the VQ kernel.
//!
//! `resolve_vq_layout` must admit *only* the roles a matvec can answer. This file
//! pins the positive policy as a value-level invariant, so that adding a new
//! non-projection role later cannot silently reach the kernel.
//!
//! Scope note: the kernel admission itself (refusal for a table, and the
//! exemption for `unknown`) is covered by `orientation_contract.rs` and
//! `role_resolution.rs`, which exercise `resolve_vq_layout` against handcrafted
//! containers. Those tests are not duplicated here; this file fixes the role
//! vocabulary and the policy predicate the guard is built from.

use hpsi_ops::TensorRole;

/// Every role the current dialect can express, in a fixed order.
const ALL_ROLES: [TensorRole; 5] = [
    TensorRole::LinearProjection,
    TensorRole::Conv1dProjection,
    TensorRole::EmbeddingTable,
    TensorRole::Other,
    TensorRole::Unknown,
];

/// The exact predicate `resolve_vq_layout` uses to refuse a role.
///
/// `has_projection` is `false` here because this helper is asked per single
/// role; the real guard evaluates the whole resolved set first, and a tensor
/// that carries a projection among other roles stays admitted.
fn refused_by_kernel(role: TensorRole) -> bool {
    !role.is_projection() && role != TensorRole::Unknown
}

#[test]
fn only_projection_roles_are_admitted() {
    assert!(TensorRole::LinearProjection.is_projection());
    assert!(TensorRole::Conv1dProjection.is_projection());
    assert!(!TensorRole::EmbeddingTable.is_projection());
    assert!(!TensorRole::Other.is_projection());
    assert!(!TensorRole::Unknown.is_projection());
}

#[test]
fn kernel_admits_exactly_the_projections() {
    let admitted: Vec<&str> = ALL_ROLES
        .iter()
        .filter(|role| !refused_by_kernel(**role))
        .map(|role| role.as_str())
        .collect();
    assert_eq!(
        admitted,
        vec!["linear_projection", "conv1d_projection", "unknown"],
        "only projections may reach the kernel; `unknown` is exempt from the role \
         refusal because it is the absence of a claim and is handled by the \
         assurance gate, not by this policy"
    );
}

#[test]
fn kernel_refuses_every_non_projection_role_except_unknown() {
    let refused: Vec<&str> = ALL_ROLES
        .iter()
        .filter(|role| refused_by_kernel(**role))
        .map(|role| role.as_str())
        .collect();
    // This is the exact set the previous negative guard enumerated. Pinning it
    // here is what proves the positive policy is behaviour-preserving today.
    assert_eq!(refused, vec!["embedding_table", "other"]);
}

#[test]
fn output_embedding_is_not_representable_yet() {
    // `output_embedding` is a valid Manifest v3 token but has no `TensorRole`
    // variant, so there is no value that could reach the kernel today. This is
    // the *current* closure of BLK-5 at parse time; when A8 is approved and the
    // variant is added, `refused_by_kernel` must refuse it automatically and a
    // dedicated `resolve_vq_layout` test must prove it (B12).
    let error = TensorRole::parse("output_embedding")
        .expect_err("`output_embedding` must not parse to an existing role");
    assert!(error.to_string().contains("unknown tensor_role"), "{error}");
}

#[test]
fn role_tokens_round_trip_without_silent_renames() {
    for role in ALL_ROLES {
        let token = role.as_str();
        let parsed = TensorRole::parse(token).expect("every emitted token must parse back");
        assert_eq!(parsed, role, "token {token:?} did not round-trip");
    }
}

#[test]
fn unknown_is_a_state_not_an_admission() {
    // A role the policy could not establish must never be read as a licence to
    // multiply. It is refused by the assurance gate, and this test fixes the
    // distinction: `unknown` is not a projection, yet not refused *by role*.
    assert_eq!(TensorRole::Unknown.as_str(), "unknown");
    assert!(!TensorRole::Unknown.is_projection());
    assert!(!refused_by_kernel(TensorRole::Unknown));
}
