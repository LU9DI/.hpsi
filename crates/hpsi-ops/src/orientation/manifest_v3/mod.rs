//! Architecture manifest version 3: verification in four planes.
//!
//! The contract (docs/audits/2026-11-16-hpsi-p04l-manifest-v3-contract.md) fixes
//! the grammar, the closed enumerations, the three content predicates, the 56
//! diagnostic codes, the plane order and the exit codes. This module implements
//! it and nothing else: no predicate is evaluated, no expression from the
//! document is executed, and no name is allowed to prove an identity.
//!
//! Planes (§9.1):
//!
//! 1. `schema`  — is the document well formed?
//! 2. `profile` — does it correspond to the fingerprint it declares?
//! 3. `source`  — does it correspond to the Safetensors file?
//! 4. `content` — does the file correspond to the profile?
//!
//! Planes 1 and 2 are preconditions (§9.2): a document that is not a v3 document,
//! or that disagrees with its own profile, is not compared against a file at all.
//! Within planes 3 and 4 every occurrence is accumulated and the report is sorted
//! by `(plane, code, name bytes, detail bytes)`.

mod codes;
mod container;
mod planes;
mod profile;
mod schema;

pub use codes::{CODES, Plane, Severity};
pub use container::{
    Artifact, BindingContext, BindingMode, ClassState, ContainerSource, Declaration,
    DeclarationState, Identity, Provenance, check_binding,
};
pub use planes::{Source, SourceTensor, TensorSource};
pub use profile::{GPT_NEOX, Profile, Slot};
pub use schema::{
    Class, DType, Document, Entry, Failure, LayerRef, MAX_DOCUMENT_BYTES, Predicate, VERSION,
    is_sha256, parse, valid_fingerprint, valid_name,
};

use codes::plane_of;
use profile::CONSUMED_KEYS;
use schema::Fusion;

/// One diagnostic line. `name` is the ordering key and is not printed twice: the
/// detail already carries the tensor name in backticks (§9.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub severity: Severity,
    pub code: &'static str,
    pub name: String,
    pub detail: String,
}

impl Line {
    fn render(&self) -> String {
        let label = match self.severity {
            Severity::Violation => "violacao",
            Severity::Finding => "achado",
        };
        format!("{label} {}: {}", self.code, self.detail)
    }
}

#[derive(Debug, Clone)]
pub struct Report {
    pub fingerprint: String,
    pub lines: Vec<Line>,
    /// Present only in container mode (§9.4).
    pub summary: Option<ContainerSummary>,
}

/// The two aggregate lines of P0-4Q §9.4. They exist so that the distinctions of
/// §4.2 (class) and §5.4 (identity) are visible aggregated, not only line by line.
#[derive(Debug, Clone)]
pub struct ContainerSummary {
    pub mode: BindingMode,
    pub declared: bool,
    pub fingerprint: Option<String>,
    pub manifest_sha256: Option<String>,
    pub recomputed: usize,
    pub declared_identity: usize,
    pub unavailable: usize,
    pub confirmed: usize,
    pub only_container: usize,
    pub only_manifest: usize,
    pub absent: usize,
}

impl ContainerSummary {
    pub fn lines(&self) -> Vec<String> {
        let fingerprint = self.fingerprint.clone().unwrap_or_else(|| "-".to_owned());
        let manifest = self
            .manifest_sha256
            .clone()
            .unwrap_or_else(|| "-".to_owned());
        vec![
            format!(
                "vinculo: modo={} declarado={} fingerprint={fingerprint} manifesto={manifest}",
                self.mode.as_str(),
                if self.declared { "sim" } else { "nao" }
            ),
            format!(
                "identidade: recomputada={} declarada={} indisponivel={} classes: confirmadas={} so_container={} so_manifesto={} ausentes={}",
                self.recomputed,
                self.declared_identity,
                self.unavailable,
                self.confirmed,
                self.only_container,
                self.only_manifest,
                self.absent
            ),
        ]
    }
}

impl Report {
    fn new(fingerprint: impl Into<String>) -> Self {
        Self {
            fingerprint: fingerprint.into(),
            lines: Vec::new(),
            summary: None,
        }
    }

    fn push(&mut self, severity: Severity, failure: Failure) {
        self.lines.push(Line {
            severity,
            code: failure.code,
            name: failure.name,
            detail: failure.detail,
        });
    }

    pub fn violations(&self) -> usize {
        self.lines
            .iter()
            .filter(|line| line.severity == Severity::Violation)
            .count()
    }

    pub fn findings(&self) -> usize {
        self.lines
            .iter()
            .filter(|line| line.severity == Severity::Finding)
            .count()
    }

    /// Contract §11. Findings never fail a verification.
    pub fn exit_code(&self) -> u8 {
        if self.lines.iter().any(|line| {
            line.severity == Severity::Violation
                && codes::lookup(line.code).is_some_and(|entry| entry.exit_two)
        }) {
            return 2;
        }
        if self.violations() > 0 {
            return 1;
        }
        0
    }

    pub fn sort(&mut self) {
        self.lines.sort_by(|left, right| {
            (
                plane_of(left.code) as u8,
                left.code,
                left.name.as_bytes(),
                left.detail.as_bytes(),
            )
                .cmp(&(
                    plane_of(right.code) as u8,
                    right.code,
                    right.name.as_bytes(),
                    right.detail.as_bytes(),
                ))
        });
    }

    /// The report as printed by the CLI: one line per diagnostic, then a summary
    /// with the counts and the fingerprint (§11).
    pub fn render(&self) -> Vec<String> {
        let mut lines: Vec<String> = self.lines.iter().map(Line::render).collect();
        let fingerprint = if self.fingerprint.is_empty() {
            "-".to_owned()
        } else {
            self.fingerprint.clone()
        };
        lines.push(format!(
            "resumo: violacoes={} achados={} fingerprint={fingerprint}",
            self.violations(),
            self.findings()
        ));
        if let Some(summary) = &self.summary {
            lines.extend(summary.lines());
        }
        lines
    }
}

/// Verify one document against one source. `config_file` is the raw content of
/// the configuration file, or `None` when the caller does not have it (§9.4).
pub fn verify(document: &[u8], source: &dyn TensorSource, config_file: Option<&[u8]>) -> Report {
    verify_with_mode(document, source, config_file, None)
}

/// Verify one document against one container (P0-4Q §9.1). The only difference
/// from `verify` is the `binding` plane between `schema` and `profile`, the
/// execution mode, and the two summary lines of §9.4.
pub fn verify_container(
    document: &[u8],
    container: &ContainerSource,
    config_file: Option<&[u8]>,
    mode: BindingMode,
) -> Report {
    verify_with_mode(document, container, config_file, Some(mode))
}

fn verify_with_mode(
    document: &[u8],
    source: &dyn TensorSource,
    config_file: Option<&[u8]>,
    mode: Option<BindingMode>,
) -> Report {
    let mut report = Report::new("");

    // Plane 1 — a first failure ends the verification without a report (§9.2).
    let parsed = match schema::parse(document) {
        Ok(parsed) => parsed,
        Err(failure) => {
            report.push(Severity::Violation, failure);
            report.sort();
            return report;
        }
    };
    report.fingerprint = parsed.architecture.fingerprint.clone();

    // Plane 1.5 — `binding`, container mode only. A violation stops the run: a
    // document that belongs to another container must not produce 94
    // `v3.source.missing` lines (§9.2).
    if let (Some(mode), Some(container)) = (mode, source.container()) {
        let context = BindingContext {
            mode,
            document_bytes: document.len(),
            document_sha256: crate::sha256::digest_hex(document),
        };
        let failures = check_binding(&parsed, container, &context);
        let mut stops = false;
        for failure in failures {
            let severity = binding_severity(&failure);
            if severity == Severity::Violation {
                stops = true;
            }
            report.push(severity, failure);
        }
        if stops {
            report.summary = Some(summarize(&parsed, container, mode, &report));
            report.sort();
            return report;
        }
    }

    // Plane 2 — resolve the fingerprint, then compare slots.
    let derived = match profile::resolve(
        &parsed.architecture.fingerprint,
        &parsed.architecture.config,
    ) {
        Ok(derived) => derived,
        Err(failure) => {
            report.push(Severity::Violation, failure);
            if let (Some(mode), Some(container)) = (mode, source.container()) {
                report.summary = Some(summarize(&parsed, container, mode, &report));
            }
            report.sort();
            return report;
        }
    };

    match check_profile(&parsed, &derived) {
        Err(failure) => report.push(Severity::Violation, failure),
        Ok(accumulated) => {
            if !accumulated.is_empty() {
                for (severity, failure) in accumulated {
                    report.push(severity, failure);
                }
            } else {
                // Planes 3 and 4.
                for failure in planes::check_source(&parsed, &derived, source, config_file) {
                    let severity = severity_for(&failure, &parsed);
                    report.push(severity, failure);
                }
                for failure in planes::check_content(&parsed, source) {
                    report.push(Severity::Violation, failure);
                }
            }
        }
    }

    if let (Some(mode), Some(container)) = (mode, source.container()) {
        report.summary = Some(summarize(&parsed, container, mode, &report));
    }
    report.sort();
    report
}

/// P0-4Q §10: the two fixed findings of the binding and source planes; every
/// other code in those planes is a violation.
fn binding_severity(failure: &Failure) -> Severity {
    match failure.code {
        codes::BINDING_UNDECLARED => Severity::Finding,
        _ => Severity::Violation,
    }
}

/// Compute the §9.4 aggregates. `confirmed` also requires that the source plane
/// left no violation for the tensor (§4.2).
fn summarize(
    document: &Document,
    container: &ContainerSource,
    mode: BindingMode,
    report: &Report,
) -> ContainerSummary {
    use std::collections::BTreeSet;

    let violated: BTreeSet<&str> = report
        .lines
        .iter()
        .filter(|line| line.severity == Severity::Violation)
        .map(|line| line.name.as_str())
        .collect();

    let mut compared: BTreeSet<String> = BTreeSet::new();
    for entry in &document.tensors {
        if container.identity(&entry.name).is_some() {
            compared.insert(entry.name.clone());
        }
    }
    for name in container.source_names() {
        if container.identity(name).is_some() {
            compared.insert(name.clone());
        }
    }

    let mut summary = ContainerSummary {
        mode,
        declared: container.declaration().present(),
        fingerprint: None,
        manifest_sha256: None,
        recomputed: 0,
        declared_identity: 0,
        unavailable: 0,
        confirmed: 0,
        only_container: 0,
        only_manifest: 0,
        absent: 0,
    };
    if let DeclarationState::Present(declaration) = container.declaration() {
        summary.fingerprint = Some(declaration.fingerprint.clone());
        summary.manifest_sha256 = Some(declaration.manifest_sha256.clone());
    }

    for name in &compared {
        match container.identity(name) {
            Some(Identity::Recomputed { .. }) => summary.recomputed += 1,
            Some(Identity::Declared { .. }) => summary.declared_identity += 1,
            Some(Identity::Unavailable) => summary.unavailable += 1,
            None => {}
        }
        match container.class_state(document, name, !violated.contains(name.as_str())) {
            ClassState::Confirmed => summary.confirmed += 1,
            ClassState::ContainerDeclared => summary.only_container += 1,
            ClassState::ManifestDeclared => summary.only_manifest += 1,
            ClassState::None => summary.absent += 1,
        }
    }

    summary
}

/// Contract §9.4: exactly two conditions may be downgraded, and only by `rules`.
fn severity_for(failure: &Failure, document: &Document) -> Severity {
    match failure.code {
        "v3.profile.unexpected_tensor" => {
            if document.rules.unknown_tensors_reject {
                Severity::Violation
            } else {
                Severity::Finding
            }
        }
        "v3.source.omitted" => {
            if document.rules.require_all_source_tensors {
                Severity::Violation
            } else {
                Severity::Finding
            }
        }
        codes::CONFIG_FILE_UNVERIFIED => Severity::Finding,
        codes::SHA256_UNVERIFIABLE => Severity::Finding,
        _ => Severity::Violation,
    }
}

/// Plane 2. Returns `Err` for the first failure, or the accumulated coverage
/// problems (`missing_slot`, `unexpected_tensor`) when everything else agreed.
fn check_profile(
    document: &Document,
    profile: &Profile,
) -> Result<Vec<(Severity, Failure)>, Failure> {
    if document.architecture.class != profile.class {
        return Err(Failure::new(
            "v3.profile.architecture_mismatch",
            "",
            format!(
                "`architecture.class` is `{}`, profile `{}` requires `{}`",
                document.architecture.class, profile.id, profile.class
            ),
        ));
    }
    if document.architecture.model_type != profile.model_type {
        return Err(Failure::new(
            "v3.profile.architecture_mismatch",
            "",
            format!(
                "`architecture.model_type` is `{}`, profile `{}` requires `{}`",
                document.architecture.model_type, profile.id, profile.model_type
            ),
        ));
    }

    // §6.4: tied-ness is expressed by the config, the slot set and `absent`. The
    // test is the presence of the output head, which is a property of the slot
    // set; the *role* of a declared embedding is compared per slot later, so that
    // a wrong role is reported as `role_mismatch` and not as a tied mismatch.
    let head_described = document
        .tensors
        .iter()
        .any(|entry| entry.name == "embed_out.weight");
    if profile.tie_word_embeddings && head_described {
        return Err(Failure::new(
            "v3.profile.tied_mismatch",
            "embed_out.weight",
            "`config.tie_word_embeddings` is true but the document describes `embed_out.weight`",
        ));
    }
    if !profile.tie_word_embeddings && !head_described {
        return Err(Failure::new(
            "v3.profile.tied_mismatch",
            "embed_out.weight",
            "`config.tie_word_embeddings` is false but the document does not describe `embed_out.weight`",
        ));
    }

    for (name, reason) in &profile.absent {
        match document.absent.iter().find(|item| &item.name == name) {
            None => {
                return Err(Failure::new(
                    "v3.profile.absent_required",
                    name,
                    format!("`{name}` must be declared absent with reason `{reason}`"),
                ));
            }
            Some(item) if &item.reason != reason => {
                return Err(Failure::new(
                    "v3.profile.tied_mismatch",
                    name,
                    format!(
                        "`{name}` is declared absent with reason `{}`, expected `{reason}`",
                        item.reason
                    ),
                ));
            }
            Some(_) => {}
        }
    }
    for item in &document.absent {
        if !profile.absent.iter().any(|(name, _)| name == &item.name) {
            return Err(Failure::new(
                "v3.profile.absent_unexpected",
                &item.name,
                format!(
                    "`{}` is declared absent but profile `{}` does not expect it",
                    item.name, profile.id
                ),
            ));
        }
    }

    // Slot order is the profile's byte order over names, so the first failure is
    // the same in every implementation.
    let mut covered: Vec<bool> = vec![false; document.tensors.len()];
    for slot in &profile.slots {
        let Some(index) = document.tensors.iter().position(|entry| {
            entry.name == slot.name || entry.aliases.iter().any(|alias| alias == &slot.name)
        }) else {
            continue;
        };
        let entry = &document.tensors[index];
        covered[index] = true;
        compare_slot(slot, entry)?;
    }

    let mut accumulated = Vec::new();
    for slot in &profile.slots {
        let described = document.tensors.iter().any(|entry| {
            entry.name == slot.name || entry.aliases.iter().any(|alias| alias == &slot.name)
        });
        if !described {
            accumulated.push((
                Severity::Violation,
                Failure::new(
                    "v3.profile.missing_slot",
                    &slot.name,
                    format!("`{}` (slot `{}`) is not described", slot.name, slot.key),
                ),
            ));
        }
    }
    for (index, entry) in document.tensors.iter().enumerate() {
        if covered[index] {
            continue;
        }
        let failure = Failure::new(
            "v3.profile.unexpected_tensor",
            &entry.name,
            format!("`{}` has no slot in profile `{}`", entry.name, profile.id),
        );
        let severity = severity_for(&failure, document);
        accumulated.push((severity, failure));
    }
    Ok(accumulated)
}

fn compare_slot(slot: &Slot, entry: &Entry) -> Result<(), Failure> {
    let at = |code: &'static str, message: String| Failure::new(code, &entry.name, message);
    if entry.class != slot.class {
        return Err(at(
            "v3.profile.class_mismatch",
            format!(
                "`{}`: class is `{}`, profile requires `{}`",
                entry.name,
                entry.class.as_str(),
                slot.class.as_str()
            ),
        ));
    }
    if entry.shape != slot.shape {
        return Err(at(
            "v3.profile.shape_mismatch",
            format!(
                "`{}`: shape is {}, profile requires {}",
                entry.name,
                render_shape(&entry.shape),
                render_shape(&slot.shape)
            ),
        ));
    }
    if entry.dtype != slot.dtype {
        return Err(at(
            "v3.profile.dtype_mismatch",
            format!(
                "`{}`: dtype is {}, profile requires {}",
                entry.name,
                entry.dtype.as_str(),
                slot.dtype.as_str()
            ),
        ));
    }
    if entry.layer != slot.layer {
        return Err(at(
            "v3.profile.layer_mismatch",
            format!(
                "`{}`: layer is {}, profile requires {}",
                entry.name,
                render_layer(entry.layer.as_ref()),
                render_layer(slot.layer.as_ref())
            ),
        ));
    }
    if !same_roles(&entry.tensor_role, &slot.tensor_role) {
        return Err(at(
            "v3.profile.role_mismatch",
            format!(
                "`{}`: tensor_role is {}, profile requires {}",
                entry.name,
                render_roles(&entry.tensor_role),
                render_roles(&slot.tensor_role)
            ),
        ));
    }
    if entry.index_axis != slot.index_axis {
        return Err(at(
            "v3.profile.index_axis_mismatch",
            format!(
                "`{}`: index_axis is {}, profile requires {}",
                entry.name,
                render_optional(entry.index_axis.map(|axis| axis.to_string())),
                render_optional(slot.index_axis.map(|axis| axis.to_string()))
            ),
        ));
    }
    if entry.norm_component != slot.norm_component {
        return Err(at(
            "v3.profile.norm_component_mismatch",
            format!(
                "`{}`: norm_component is {}, profile requires {}",
                entry.name,
                render_optional(entry.norm_component.clone()),
                render_optional(slot.norm_component.clone())
            ),
        ));
    }
    if entry.fusion != slot.fusion {
        return Err(at(
            "v3.profile.fusion_mismatch",
            format!(
                "`{}`: fusion is {}, profile requires {}",
                entry.name,
                render_fusion(entry.fusion.as_ref()),
                render_fusion(slot.fusion.as_ref())
            ),
        ));
    }
    if entry.shared_group != slot.shared_group {
        return Err(at(
            "v3.profile.shared_group_mismatch",
            format!(
                "`{}`: shared_group is {}, profile requires {}",
                entry.name,
                render_optional(entry.shared_group.clone()),
                render_optional(slot.shared_group.clone())
            ),
        ));
    }
    if entry.predicate != slot.predicate {
        return Err(at(
            "v3.profile.predicate_mismatch",
            format!(
                "`{}`: predicate is {}, profile requires {}",
                entry.name,
                render_predicate(entry.predicate.as_ref()),
                render_predicate(slot.predicate.as_ref())
            ),
        ));
    }
    Ok(())
}

fn same_roles(left: &[String], right: &[String]) -> bool {
    let mut left = left.to_vec();
    let mut right = right.to_vec();
    left.sort();
    right.sort();
    left == right
}

fn render_shape(shape: &[u64]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn render_layer(layer: Option<&LayerRef>) -> String {
    match layer {
        Some(layer) => format!("index={} block=`{}`", layer.index, layer.block),
        None => "null".to_owned(),
    }
}

fn render_roles(roles: &[String]) -> String {
    if roles.is_empty() {
        return "[]".to_owned();
    }
    format!(
        "[{}]",
        roles
            .iter()
            .map(|role| format!("`{role}`"))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Float text is not comparable between languages (`1e-5` vs `1e-05`), so an
/// integral value prints as a decimal and anything else prints as the bits of
/// its IEEE-754 representation. §9.3's "decimal without separators" applies to
/// the integers in these diagnostics, which are the only ones that carry meaning.
fn render_number(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 9.007_199_254_740_992e15 {
        format!("{}", value as i64)
    } else {
        format!("0x{:016x}", value.to_bits())
    }
}

fn render_optional(value: Option<String>) -> String {
    value.unwrap_or_else(|| "null".to_owned())
}

fn render_fusion(fusion: Option<&Fusion>) -> String {
    match fusion {
        None => "null".to_owned(),
        Some(fusion) => format!(
            "components={} axis={} splits=[{}]",
            render_roles(&fusion.components),
            fusion.axis,
            fusion
                .splits
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn render_predicate(predicate: Option<&Predicate>) -> String {
    match predicate {
        None => "null".to_owned(),
        Some(predicate) => match (predicate.base, predicate.dim) {
            (Some(base), Some(dim)) => format!(
                "kind=`{}` base={} dim={dim}",
                predicate.kind,
                render_number(base)
            ),
            _ => format!("kind=`{}`", predicate.kind),
        },
    }
}

/// Derive the slot table for a fingerprint and configuration. Exposed so the
/// profile can be inspected without a document, which is how the P1 comparison
/// against the P0-4J census is written.
pub fn profile_for(fingerprint: &str, config: &serde_json::Value) -> Result<Profile, Failure> {
    profile::resolve(fingerprint, config)
}

/// Convenience wrapper used by the CLI and the tests.
pub fn verify_paths(
    document: &std::path::Path,
    source: &std::path::Path,
    config: Option<&std::path::Path>,
) -> Result<Report, String> {
    let bytes = read_bounded(document, MAX_DOCUMENT_BYTES)?;
    let config_bytes = match config {
        Some(path) => Some(read_bounded(path, 1024 * 1024)?),
        None => None,
    };
    let source = Source::open(source)?;
    Ok(verify(&bytes, &source, config_bytes.as_deref()))
}

/// Container-mode convenience wrapper (P0-4Q §13).
pub fn verify_container_paths(
    document: &std::path::Path,
    container: &std::path::Path,
    config: Option<&std::path::Path>,
    mode: BindingMode,
) -> Result<Report, String> {
    let bytes = read_bounded(document, MAX_DOCUMENT_BYTES)?;
    let config_bytes = match config {
        Some(path) => Some(read_bounded(path, 1024 * 1024)?),
        None => None,
    };
    let source = ContainerSource::open(container)?;
    Ok(verify_container(
        &bytes,
        &source,
        config_bytes.as_deref(),
        mode,
    ))
}

/// The report for a document that exceeds the byte limit (§8).
///
/// The limit exists to bound memory before decoding, so the bytes are never
/// parsed. The diagnostic is still a normal schema line with exit code 2: a
/// verifier that silently refused to look would leave the operator guessing.
pub fn oversized_report(len: usize) -> Report {
    let mut report = Report::new("");
    report.push(
        Severity::Violation,
        Failure::new(
            "v3.schema.limit",
            "",
            format!("document is {len} bytes, limit is {MAX_DOCUMENT_BYTES}"),
        ),
    );
    report.sort();
    report
}

/// Read a file under a hard cap, enforced *before* the read completes (§8).
pub fn read_bounded(path: &std::path::Path, limit: usize) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut buffer = Vec::new();
    let read = file
        .take(limit as u64 + 1)
        .read_to_end(&mut buffer)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    if read > limit {
        return Err(format!(
            "{}: file exceeds the {limit} byte limit",
            path.display()
        ));
    }
    Ok(buffer)
}

/// Document size, checked by callers that already hold the bytes.
pub fn document_exceeds_limit(len: usize) -> bool {
    len > MAX_DOCUMENT_BYTES
}

/// Exposed for the catalogue-completeness test.
pub fn all_codes() -> Vec<&'static str> {
    CODES.iter().map(|entry| entry.id).collect()
}

/// Exposed for the CLI's `--explain` style summary and for tests.
pub fn consumed_config_keys() -> &'static [&'static str] {
    CONSUMED_KEYS
}
