//! The closed catalogue of version 3 diagnostic codes.
//!
//! Contract §10 fixes 56 codes and their plane, default severity and exit code.
//! Nothing outside this table may be emitted: a verifier that invents a code has
//! stopped being a second opinion and become a third specification. The table is
//! the single place a code's plane is declared, so the report ordering (§9.3)
//! and the exit code (§11) are derived from it rather than restated per call site.

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Plane {
    Schema,
    Profile,
    Source,
    Content,
}

impl Plane {
    pub fn as_str(self) -> &'static str {
        match self {
            Plane::Schema => "schema",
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn catalogue_is_the_contract_catalogue() {
        assert_eq!(CODES.len(), 56);
        assert_eq!(
            CODES.iter().filter(|c| c.plane == Plane::Schema).count(),
            28
        );
        assert_eq!(
            CODES.iter().filter(|c| c.plane == Plane::Profile).count(),
            18
        );
        assert_eq!(CODES.iter().filter(|c| c.plane == Plane::Source).count(), 9);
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
        assert_eq!(ids.len(), 56);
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
}
