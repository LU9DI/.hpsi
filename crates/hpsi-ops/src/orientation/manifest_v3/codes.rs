//! The closed catalogue of version 3 diagnostic codes.
//!
//! Contract §10 fixes 56 codes and their plane, default severity and exit code;
//! the container integration contract (P0-4Q §10) adds fifteen and freezes the
//! catalogue at **71**. Nothing outside this table may be emitted: a verifier
//! that invents a code has stopped being a second opinion and become a third
//! specification. The table is the single place a code's plane is declared, so
//! the report ordering (§9.3) and the exit code (§11) are derived from it rather
//! than restated per call site.

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Plane {
    Schema,
    /// Container mode only, between `schema` and `profile` (P0-4Q §9.1).
    Binding,
    Profile,
    Source,
    Content,
}

impl Plane {
    pub fn as_str(self) -> &'static str {
        match self {
            Plane::Schema => "schema",
            Plane::Binding => "binding",
            Plane::Profile => "profile",
            Plane::Source => "source",
            Plane::Content => "content",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Violation,
    Finding,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Severity::Violation => "violation",
            Severity::Finding => "finding",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Code {
    pub id: &'static str,
    pub plane: Plane,
    pub default_severity: Severity,
    /// `true` only for the two conditions §10.1/§10.2 route to exit code 2.
    pub exit_two: bool,
    /// Contract §9.4: only these two conditions may be downgraded by `rules`.
    pub downgradable: bool,
}

const fn code(id: &'static str, plane: Plane, exit_two: bool, downgradable: bool) -> Code {
    Code {
        id,
        plane,
        // Severity is decided by `rules`, never by the catalogue (§9.4); the one
        // fixed finding is `config_file_unverified`, emitted explicitly.
        default_severity: Severity::Violation,
        exit_two,
        downgradable,
    }
}

const S: Plane = Plane::Schema;
const B: Plane = Plane::Binding;
const P: Plane = Plane::Profile;
const O: Plane = Plane::Source;
const C: Plane = Plane::Content;

pub const CODES: &[Code] = &[
    // §10.1 — schema, exit 2.
    code("v3.schema.format", S, true, false),
    code("v3.schema.version", S, true, false),
    code("v3.schema.unknown_field", S, true, false),
    code("v3.schema.missing_field", S, true, false),
    code("v3.schema.type", S, true, false),
    code("v3.schema.limit", S, true, false),
    code("v3.schema.name", S, true, false),
    code("v3.schema.duplicate_name", S, true, false),
    code("v3.schema.duplicate_alias", S, true, false),
    code("v3.schema.class", S, true, false),
    code("v3.schema.field_not_allowed", S, true, false),
    code("v3.schema.field_required", S, true, false),
    code("v3.schema.shape", S, true, false),
    code("v3.schema.dtype", S, true, false),
    code("v3.schema.sha256", S, true, false),
    code("v3.schema.orientation", S, true, false),
    code("v3.schema.index_axis", S, true, false),
    code("v3.schema.layer", S, true, false),
    code("v3.schema.grouping", S, true, false),
    code("v3.schema.fusion", S, true, false),
    code("v3.schema.predicate", S, true, false),
    code("v3.schema.shared_group", S, true, false),
    code("v3.schema.absent", S, true, false),
    code("v3.schema.fingerprint", S, true, false),
    code("v3.schema.config", S, true, false),
    code("v3.schema.model", S, true, false),
    code("v3.schema.provenance", S, true, false),
    code("v3.schema.rules", S, true, false),
    // P0-4Q §10.1 — binding, container mode only; never exits 2.
    code("v3.binding.undeclared", B, false, false),
    code("v3.binding.required", B, false, false),
    code("v3.binding.declaration", B, false, false),
    code("v3.binding.manifest_bytes", B, false, false),
    code("v3.binding.manifest_sha256", B, false, false),
    code("v3.binding.fingerprint", B, false, false),
    code("v3.binding.schema_version", B, false, false),
    code("v3.binding.metadata_duplicate", B, false, false),
    code("v3.binding.metadata_orphan", B, false, false),
    code("v3.binding.class_rank", B, false, false),
    code("v3.binding.class_conflict", B, false, false),
    code("v3.binding.role_conflict", B, false, false),
    // §10.2 — profile; only `not_registered` exits 2.
    code("v3.profile.not_registered", P, true, false),
    code("v3.profile.architecture_mismatch", P, false, false),
    code("v3.profile.config_key", P, false, false),
    code("v3.profile.missing_slot", P, false, false),
    code("v3.profile.unexpected_tensor", P, false, true),
    code("v3.profile.class_mismatch", P, false, false),
    code("v3.profile.shape_mismatch", P, false, false),
    code("v3.profile.dtype_mismatch", P, false, false),
    code("v3.profile.layer_mismatch", P, false, false),
    code("v3.profile.role_mismatch", P, false, false),
    code("v3.profile.index_axis_mismatch", P, false, false),
    code("v3.profile.norm_component_mismatch", P, false, false),
    code("v3.profile.fusion_mismatch", P, false, false),
    code("v3.profile.predicate_mismatch", P, false, false),
    code("v3.profile.shared_group_mismatch", P, false, false),
    code("v3.profile.absent_required", P, false, false),
    code("v3.profile.absent_unexpected", P, false, false),
    code("v3.profile.tied_mismatch", P, false, false),
    // §10.3 — source.
    code("v3.source.missing", O, false, false),
    code("v3.source.shape_mismatch", O, false, false),
    code("v3.source.dtype_mismatch", O, false, false),
    code("v3.source.sha256_mismatch", O, false, false),
    code("v3.source.omitted", O, false, true),
    code("v3.source.absent_present", O, false, false),
    code("v3.source.shared_group_unequal", O, false, false),
    code("v3.source.tied_payload_equal", O, false, false),
    code("v3.source.config_file_unverified", O, false, false),
    // P0-4Q §10.2 — three new source codes, container mode only.
    code("v3.source.codec_unsupported", O, false, false),
    code("v3.source.disposition_incompatible", O, false, false),
    code("v3.source.sha256_unverifiable", O, false, false),
    // §10.4 — content.
    code("v3.content.predicate", C, false, false),
];

pub fn lookup(id: &str) -> Option<&'static Code> {
    CODES.iter().find(|entry| entry.id == id)
}

pub fn plane_of(id: &str) -> Plane {
    lookup(id).map(|entry| entry.plane).unwrap_or(Plane::Schema)
}

/// The code that is reported as a fixed finding and never as a violation (§9.4).
pub const CONFIG_FILE_UNVERIFIED: &str = "v3.source.config_file_unverified";
/// P0-4Q §8.1 line 1: a container that declares no manifest, in `optional` mode.
pub const BINDING_UNDECLARED: &str = "v3.binding.undeclared";
/// P0-4Q §8.1 line 17: a quantized tensor with no declared source digest.
pub const SHA256_UNVERIFIABLE: &str = "v3.source.sha256_unverifiable";

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// The 56 codes of the P0-4L contract, frozen in this exact set and order.
    const HISTORICAL: [&str; 56] = [
        "v3.schema.format",
        "v3.schema.version",
        "v3.schema.unknown_field",
        "v3.schema.missing_field",
        "v3.schema.type",
        "v3.schema.limit",
        "v3.schema.name",
        "v3.schema.duplicate_name",
        "v3.schema.duplicate_alias",
        "v3.schema.class",
        "v3.schema.field_not_allowed",
        "v3.schema.field_required",
        "v3.schema.shape",
        "v3.schema.dtype",
        "v3.schema.sha256",
        "v3.schema.orientation",
        "v3.schema.index_axis",
        "v3.schema.layer",
        "v3.schema.grouping",
        "v3.schema.fusion",
        "v3.schema.predicate",
        "v3.schema.shared_group",
        "v3.schema.absent",
        "v3.schema.fingerprint",
        "v3.schema.config",
        "v3.schema.model",
        "v3.schema.provenance",
        "v3.schema.rules",
        "v3.profile.not_registered",
        "v3.profile.architecture_mismatch",
        "v3.profile.config_key",
        "v3.profile.missing_slot",
        "v3.profile.unexpected_tensor",
        "v3.profile.class_mismatch",
        "v3.profile.shape_mismatch",
        "v3.profile.dtype_mismatch",
        "v3.profile.layer_mismatch",
        "v3.profile.role_mismatch",
        "v3.profile.index_axis_mismatch",
        "v3.profile.norm_component_mismatch",
        "v3.profile.fusion_mismatch",
        "v3.profile.predicate_mismatch",
        "v3.profile.shared_group_mismatch",
        "v3.profile.absent_required",
        "v3.profile.absent_unexpected",
        "v3.profile.tied_mismatch",
        "v3.source.missing",
        "v3.source.shape_mismatch",
        "v3.source.dtype_mismatch",
        "v3.source.sha256_mismatch",
        "v3.source.omitted",
        "v3.source.absent_present",
        "v3.source.shared_group_unequal",
        "v3.source.tied_payload_equal",
        "v3.source.config_file_unverified",
        "v3.content.predicate",
    ];

    /// The fifteen codes P0-4Q §10 adds, in catalogue order.
    const ADDED: [&str; 15] = [
        "v3.binding.undeclared",
        "v3.binding.required",
        "v3.binding.declaration",
        "v3.binding.manifest_bytes",
        "v3.binding.manifest_sha256",
        "v3.binding.fingerprint",
        "v3.binding.schema_version",
        "v3.binding.metadata_duplicate",
        "v3.binding.metadata_orphan",
        "v3.binding.class_rank",
        "v3.binding.class_conflict",
        "v3.binding.role_conflict",
        "v3.source.codec_unsupported",
        "v3.source.disposition_incompatible",
        "v3.source.sha256_unverifiable",
    ];

    #[test]
    fn catalogue_is_the_contract_catalogue() {
        // P0-4Q §10.3: 56 historical + 12 binding + 3 source = 71, frozen.
        assert_eq!(CODES.len(), 71);
        assert_eq!(
            CODES.iter().filter(|c| c.plane == Plane::Schema).count(),
            28
        );
        assert_eq!(
            CODES.iter().filter(|c| c.plane == Plane::Binding).count(),
            12
        );
        assert_eq!(
            CODES.iter().filter(|c| c.plane == Plane::Profile).count(),
            18
        );
        assert_eq!(
            CODES.iter().filter(|c| c.plane == Plane::Source).count(),
            12
        );
        assert_eq!(
            CODES.iter().filter(|c| c.plane == Plane::Content).count(),
            1
        );
        // §11: the whole schema plane exits 2, and so does `not_registered`.
        assert_eq!(CODES.iter().filter(|c| c.exit_two).count(), 29);
        assert!(
            CODES
                .iter()
                .filter(|c| c.plane == Plane::Schema)
                .all(|c| c.exit_two)
        );
        assert!(
            CODES
                .iter()
                .filter(|c| c.plane != Plane::Schema)
                .filter(|c| c.exit_two)
                .map(|c| c.id)
                .eq(["v3.profile.not_registered"])
        );
        assert_eq!(CODES.iter().filter(|c| c.downgradable).count(), 2);
        let ids: HashSet<_> = CODES.iter().map(|c| c.id).collect();
        assert_eq!(ids.len(), 71);
        for entry in CODES {
            assert!(
                entry
                    .id
                    .starts_with(&format!("v3.{}", entry.plane.as_str())),
                "{} is filed under the wrong plane",
                entry.id
            );
        }
        assert_eq!(
            CODES
                .iter()
                .filter(|c| c.default_severity == Severity::Finding)
                .count(),
            0,
            "severity is decided by rules, not by the catalogue"
        );
    }

    #[test]
    fn the_fifty_six_historical_codes_are_unchanged() {
        for id in HISTORICAL {
            let entry = lookup(id).unwrap_or_else(|| panic!("{id} was removed"));
            assert!(!entry.id.is_empty());
        }
        // Same order, same planes: the historical catalogue is a prefix of the
        // schema/profile/source/content subsequences.
        let flattened: Vec<&'static str> = CODES
            .iter()
            .filter(|c| c.plane != Plane::Binding)
            .filter(|c| !ADDED.contains(&c.id))
            .map(|c| c.id)
            .collect();
        assert_eq!(flattened, HISTORICAL.to_vec());
    }

    #[test]
    fn the_fifteen_added_codes_are_frozen() {
        for id in ADDED {
            let entry = lookup(id).unwrap_or_else(|| panic!("{id} is missing"));
            assert!(!entry.exit_two, "{id} must never exit 2");
        }
        assert_eq!(
            lookup(BINDING_UNDECLARED).map(|c| c.plane),
            Some(Plane::Binding)
        );
        assert_eq!(
            lookup(SHA256_UNVERIFIABLE).map(|c| c.plane),
            Some(Plane::Source)
        );
    }

    #[test]
    fn binding_sorts_between_schema_and_profile() {
        assert!(Plane::Schema < Plane::Binding);
        assert!(Plane::Binding < Plane::Profile);
    }
}
