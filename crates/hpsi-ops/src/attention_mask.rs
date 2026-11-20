//! B2.3 — causal attention masks: validation before any consumption.
//!
//! The six `gpt_neox.layers.{0..5}.attention.bias` buffers of Pythia-70M are not
//! weights: they are a persistent 0/1 `U8` buffer of shape `[1, 1, 2048, 2048]`
//! that selects which key positions a query may see. Consuming one without
//! proving what it is produces a model that stops being causal without ever
//! raising an error, so the order of this module is: **verify, then read**.
//!
//! Three independent gates separate the bytes from a consumer:
//!
//! 1. the complete four-plane v3 verification of the manifest against the
//!    container (`schema`, `binding`, `profile`, `source`, `content`), in
//!    container mode and with [`BindingMode::Required`]. `hpsi verify` is CRC32C
//!    integrity only and is explicitly **not** enough (P0-4S §3.4 measured that a
//!    semantically broken mask with every CRC refreshed passes `hpsi verify`);
//! 2. this module's own structural, semantic, identity and `shared_group` checks,
//!    which do not trust the report's counts and re-read the payload;
//! 3. the type system: [`MaskSet`] is the only value that can read a mask window,
//!    and it has no constructor that skips gates 1 and 2.
//!
//! # The six masks stay six
//!
//! The document declares six entries, the container stores six payloads and the
//! verifier requires the six to be equal to each other. This module preserves
//! that: [`MaskIdentity`] is recorded per tensor — name, layer index, `tensor_id`,
//! first block, block count, payload span, own SHA-256 and own population count.
//! Nothing here deduplicates, aliases or rewrites storage, and `representation_ref`
//! is never read: a mask is a raw `U8` payload and is treated as one.
//!
//! # The bytes that are consumed are the bytes that were verified (B2.4)
//!
//! A container is a mutable file. `FileSource` reads with `pread`/`seek_read`,
//! so every read returns whatever the file holds *at that moment*, and B2.3's
//! `read_window` re-read the container on every call: the digest that was
//! trusted, the rows that were scanned and the bytes a consumer received came
//! from three different reads of a path nobody held still. B2.4 closes that
//! window by **materialising each mask payload exactly once, during
//! verification, into an immutable buffer that [`MaskSet`] owns**, and by
//! removing the container from the consumption API entirely:
//!
//! * [`MaskSet::verify`] reads each mask payload once, and hashes *and* scans
//!   *that same buffer*. One read, one set of bytes, one proof.
//! * The declared SHA-256 in the bound document is the authority that pins the
//!   buffer: whatever the file did between the four-plane verification and this
//!   read, a snapshot is accepted only if its own digest equals the digest the
//!   document declared. Bytes that are not the validated bytes cannot be
//!   stored, and therefore cannot be consumed later.
//! * [`MaskSet::read_window`] and [`MaskSet::read_row`] take no container. After
//!   verification there is no path, no handle and no mutable backing storage in
//!   the consumption path, so a modification, a truncation or a substitution of
//!   the file cannot reach a consumer.
//! * The snapshot is `Arc<[u8]>`: shared immutably between clones of the set,
//!   never behind a `Cell`, `RefCell` or `Mutex`, so concurrent reads from `&MaskSet`
//!   are safe by the type system rather than by convention.
//!
//! The cost is resident memory, and it is bounded and declared:
//! [`MAX_SNAPSHOT_BYTES`]. Pythia-70M keeps six `[1, 1, 2048, 2048]` masks, i.e.
//! 24 MiB — the payload, never the 29.8 MB container.
//!
//! # Windowed consumption
//!
//! [`MaskSet::read_window`] copies exactly the rows the caller asks for out of the
//! snapshot, and re-validates the triangle of every row it returns **before**
//! writing a single byte into the caller's buffer. A read therefore either
//! returns a fully validated window or leaves the caller's buffer untouched; an
//! I/O failure cannot happen at this point at all, because there is no I/O.

use crate::manifest_v3::{
    BindingMode, Class, ContainerSource, DType, Document, Entry, Severity, parse, verify_container,
};
use crate::sha256::digest_hex;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

/// The one `shared_group` a causal mask may belong to (P0-4L §7).
pub const MASK_GROUP: &str = "causal_mask";
/// The one content predicate a causal mask must declare (P0-4L §7).
pub const MASK_PREDICATE: &str = "causal_mask_tril";
/// The naming convention that identifies a causal mask in a GPT-NeoX document.
pub const MASK_NAME_SUFFIX: &str = ".attention.bias";
/// The largest mask side the verifier reads row by row. The predicate uses the
/// same order of magnitude; a larger declared side is refused instead of being
/// allocated.
pub const MAX_MASK_SIDE: u64 = 1_048_576;

/// The largest total mask payload a verified set may hold resident.
///
/// The masks are snapshotted, not the container: a set holds `side * side` bytes
/// per mask and nothing else. Pythia-70M needs 6 × 4 MiB = 24 MiB, 9.4% of this
/// bound; the bound is set above the largest GPT-NeoX-class mask set the roadmap
/// contemplates (44 layers × 4 MiB = 176 MiB) so that a legitimate model is
/// refused for its architecture, never for this constant, while a declared
/// `[1, 1, 1048576, 1048576]` mask (1 TiB) is refused before anything is
/// allocated.
pub const MAX_SNAPSHOT_BYTES: u64 = 256 * 1024 * 1024;

// --------------------------------------------------------------------------
// Errors
// --------------------------------------------------------------------------

/// Which of the gates refused, in the vocabulary of the B2.3 report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskFailure {
    /// The document is not a v3 document this module can parse at all.
    ManifestInvalid,
    /// The four-plane verification did not pass (or did not run in container
    /// mode with a declared manifest).
    ManifestUnverified,
    /// A mask the model requires is absent or absent-declared.
    MaskAbsent,
    /// A mask, its layer or its container identity is not unique.
    MaskAmbiguous,
    /// Shape, rank, dtype, class, predicate or codec is not the mask structure.
    Structure,
    /// The bytes are not the lower-triangular 0/1 pattern.
    Semantics,
    /// The payload SHA-256 does not match the declared one, or is missing.
    Identity,
    /// The members of `causal_mask` are not byte-identical.
    SharedGroup,
    /// A read asked for something the verified set does not allow.
    Consumption,
    /// The bytes could not be taken from the container in full, so no set could
    /// be built. Deterministic: the payload is read exactly once, and a short,
    /// failed or truncated read refuses the set instead of leaving a partial
    /// snapshot behind.
    Origin,
}

impl MaskFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ManifestInvalid => "manifest-invalid",
            Self::ManifestUnverified => "manifest-unverified",
            Self::MaskAbsent => "mask-absent",
            Self::MaskAmbiguous => "mask-ambiguous",
            Self::Structure => "structure",
            Self::Semantics => "semantics",
            Self::Identity => "identity",
            Self::SharedGroup => "shared-group",
            Self::Consumption => "consumption",
            Self::Origin => "origin",
        }
    }
}

/// A refusal with a stable category, the tensor it concerns (when there is one)
/// and a detail that names the coordinate or the field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskError {
    pub failure: MaskFailure,
    pub name: String,
    pub detail: String,
}

impl MaskError {
    fn new(failure: MaskFailure, name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            failure,
            name: name.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for MaskError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.name.is_empty() {
            write!(formatter, "{}: {}", self.failure.as_str(), self.detail)
        } else {
            write!(
                formatter,
                "{}: `{}`: {}",
                self.failure.as_str(),
                self.name,
                self.detail
            )
        }
    }
}

impl std::error::Error for MaskError {}

// --------------------------------------------------------------------------
// The verified set
// --------------------------------------------------------------------------

/// Everything this module knows about one mask, recorded per tensor and never
/// shared with a sibling even when the six payloads are byte-identical.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaskIdentity {
    pub name: String,
    pub layer_index: u64,
    /// The container's own tensor id: six masks have six distinct ids.
    pub tensor_id: u32,
    /// First block of this tensor in the container's block directory.
    pub first_block: u64,
    pub block_count: u32,
    /// Byte span of the mask payload in the container file.
    pub payload_start: u64,
    pub payload_end: u64,
    /// Recomputed SHA-256 of this tensor's payload, equal to the declared one.
    pub sha256: String,
    /// Number of `1` bytes found in the full triangular scan.
    pub ones: u64,
}

/// A verified set of causal masks. The only value from which a mask window can be
/// read, and only constructible through [`MaskSet::verify`].
///
/// The set owns an immutable snapshot of every mask payload. Nothing in it is
/// reachable from the container after `verify` returns, and nothing in it can be
/// mutated through a shared reference.
#[derive(Clone)]
pub struct MaskSet {
    group: String,
    fingerprint: String,
    manifest_sha256: String,
    side: u64,
    masks: Vec<MaskIdentity>,
    /// One immutable payload per mask, in the same order as `masks`. Length is
    /// `side * side` and is established once, by the only constructor.
    payloads: Vec<Arc<[u8]>>,
}

impl fmt::Debug for MaskSet {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The payloads are 24 MiB in the real model; a derived `Debug` would
        // print every byte of them.
        formatter
            .debug_struct("MaskSet")
            .field("group", &self.group)
            .field("fingerprint", &self.fingerprint)
            .field("manifest_sha256", &self.manifest_sha256)
            .field("side", &self.side)
            .field("masks", &self.masks)
            .field("snapshot_bytes", &self.snapshot_bytes())
            .finish()
    }
}

impl MaskSet {
    /// Verify the manifest and the masks, in that order, and return the set that
    /// consumption requires.
    ///
    /// `expected_members` is the number of layers the caller's model definition
    /// says must carry a causal mask: `Some(6)` for Pythia-70M. When it is
    /// present, the document must declare exactly that many masks, with layer
    /// indices `0..n`, so a missing or duplicated layer cannot pass silently.
    ///
    /// The verification runs with [`BindingMode::Required`]: a container that
    /// declares no manifest, or that declares a different one, cannot produce a
    /// consumable set. That is what makes `hpsi verify` insufficient by
    /// construction instead of by convention.
    pub fn verify(
        document_bytes: &[u8],
        container: &ContainerSource,
        config_file: Option<&[u8]>,
        expected_members: Option<usize>,
    ) -> Result<Self, MaskError> {
        // The document is parsed before the verification report is consulted so
        // that a malformed document is named as such, not as a verification
        // failure. Both gates are mandatory; only the diagnostic differs.
        let document = parse(document_bytes).map_err(|failure| {
            MaskError::new(MaskFailure::ManifestInvalid, failure.name, failure.detail)
        })?;
        let report = verify_container(
            document_bytes,
            container,
            config_file,
            BindingMode::Required,
        );
        if report.exit_code() != 0 {
            let mut causes = report
                .lines
                .iter()
                .filter(|line| line.severity == Severity::Violation)
                .map(|line| format!("{} {}", line.code, line.name))
                .take(4)
                .collect::<Vec<_>>();
            if causes.is_empty() {
                causes.push("the verification produced no report".to_owned());
            }
            return Err(MaskError::new(
                MaskFailure::ManifestUnverified,
                "",
                format!(
                    "the v3 manifest verification reported {} violation(s): {}",
                    report.violations(),
                    causes.join("; ")
                ),
            ));
        }
        let manifest_sha256 = match report.summary.as_ref() {
            Some(summary) if summary.declared => summary
                .manifest_sha256
                .clone()
                .unwrap_or_else(|| "<unavailable>".to_owned()),
            _ => {
                return Err(MaskError::new(
                    MaskFailure::ManifestUnverified,
                    "",
                    "the container does not declare the manifest it was verified against",
                ));
            }
        };
        Self::assemble(&document, container, manifest_sha256, expected_members)
    }

    fn assemble(
        document: &Document,
        container: &ContainerSource,
        manifest_sha256: String,
        expected_members: Option<usize>,
    ) -> Result<Self, MaskError> {
        let mut members: Vec<&Entry> = document
            .tensors
            .iter()
            .filter(|entry| entry.shared_group.as_deref() == Some(MASK_GROUP))
            .collect();

        // A `mask` tensor outside the group would be compared only against
        // itself: `check_source` compares shared groups, and nothing else groups
        // masks. That is the gap B2.3 has to close, not reproduce.
        for entry in &document.tensors {
            if entry.class == Class::Mask
                && entry.shared_group.as_deref() != Some(MASK_GROUP)
                && !members.iter().any(|member| member.name == entry.name)
            {
                return Err(MaskError::new(
                    MaskFailure::MaskAmbiguous,
                    &entry.name,
                    format!(
                        "a `mask` tensor is not declared in `shared_group` `{MASK_GROUP}`, so its identity would never be compared with its siblings"
                    ),
                ));
            }
        }

        // A document that says a causal mask is absent cannot be consumed as if
        // the mask were optional: GPT-NeoX has one per layer or it does not run.
        for absent in &document.absent {
            if absent.name.ends_with(MASK_NAME_SUFFIX) {
                return Err(MaskError::new(
                    MaskFailure::MaskAbsent,
                    &absent.name,
                    format!(
                        "the document declares this causal mask absent ({}), and a causal mask cannot be reconstructed from the container",
                        absent.reason
                    ),
                ));
            }
        }

        members.sort_by(|left, right| left.name.cmp(&right.name));

        if let Some(expected) = expected_members {
            if members.len() != expected {
                return Err(MaskError::new(
                    MaskFailure::MaskAbsent,
                    "",
                    format!(
                        "the document declares {} causal mask(s), the model definition requires {expected}",
                        members.len()
                    ),
                ));
            }
        }
        if members.len() < 2 {
            return Err(MaskError::new(
                MaskFailure::MaskAbsent,
                "",
                format!(
                    "a `{MASK_GROUP}` group needs at least two members to prove equality, found {}",
                    members.len()
                ),
            ));
        }

        check_layers(&members, expected_members)?;

        let mut side: Option<u64> = None;
        let mut masks: Vec<MaskIdentity> = Vec::with_capacity(members.len());
        let mut payloads: Vec<Arc<[u8]>> = Vec::with_capacity(members.len());
        let mut reference: Option<(String, String)> = None;

        for entry in &members {
            let entry_side = check_entry(entry)?;
            match side {
                None => {
                    // The resident budget is decided once, from the declared side,
                    // before a single payload byte is allocated.
                    expect_snapshot_budget(entry_side, members.len(), &entry.name)?;
                    side = Some(entry_side);
                }
                Some(known) if known != entry_side => {
                    return Err(MaskError::new(
                        MaskFailure::Structure,
                        &entry.name,
                        format!(
                            "mask side is {entry_side}, while `{}` declares {known}",
                            members[0].name
                        ),
                    ));
                }
                Some(_) => {}
            }

            let shape = container_identity(container, entry, entry_side)?;
            let declared = entry.sha256.as_deref().ok_or_else(|| {
                MaskError::new(
                    MaskFailure::Identity,
                    &entry.name,
                    "the document declares no `sha256` for this mask, so its payload cannot be identified",
                )
            })?;

            // One read. The digest below and the triangle scan below are computed
            // over this buffer and over nothing else, so identity and content can
            // never describe two different reads of a changing file.
            let payload = snapshot_payload(container, entry, entry_side)?;
            let digest = digest_hex(&payload);
            if digest != declared {
                return Err(MaskError::new(
                    MaskFailure::Identity,
                    &entry.name,
                    format!("payload sha256 is `{digest}`, the document declares `{declared}`"),
                ));
            }

            match &reference {
                None => reference = Some((digest.clone(), declared.to_owned())),
                Some((group_digest, group_declared)) => {
                    if &digest != group_digest {
                        return Err(MaskError::new(
                            MaskFailure::SharedGroup,
                            &entry.name,
                            format!(
                                "payload sha256 is `{digest}`, but `{MASK_GROUP}` requires `{group_digest}` from `{}`",
                                members[0].name
                            ),
                        ));
                    }
                    if declared != group_declared {
                        return Err(MaskError::new(
                            MaskFailure::SharedGroup,
                            &entry.name,
                            format!(
                                "the document declares `{declared}` for this mask but `{group_declared}` for `{}`",
                                members[0].name
                            ),
                        ));
                    }
                }
            }

            let ones = scan_snapshot(&payload, &entry.name, entry_side)?;
            masks.push(MaskIdentity {
                name: entry.name.clone(),
                layer_index: entry.layer.as_ref().map_or(0, |layer| layer.index),
                tensor_id: shape.tensor_id,
                first_block: shape.first_block,
                block_count: shape.block_count,
                payload_start: shape.payload_start,
                payload_end: shape.payload_end,
                sha256: digest,
                ones,
            });
            payloads.push(Arc::from(payload));
        }

        let side = side.ok_or_else(|| {
            MaskError::new(
                MaskFailure::MaskAbsent,
                "",
                "the document declares no causal mask",
            )
        })?;
        Ok(Self {
            group: MASK_GROUP.to_owned(),
            fingerprint: document.architecture.fingerprint.clone(),
            manifest_sha256,
            side,
            masks,
            payloads,
        })
    }

    pub fn group(&self) -> &str {
        &self.group
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// SHA-256 of the manifest document this set was verified against.
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Square side of the masks; the masks are `[1, 1, side, side]`.
    pub fn side(&self) -> u64 {
        self.side
    }

    /// The masks in document order, one independent identity each.
    pub fn masks(&self) -> &[MaskIdentity] {
        &self.masks
    }

    pub fn len(&self) -> usize {
        self.masks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.masks.is_empty()
    }

    pub fn mask(&self, index: usize) -> Option<&MaskIdentity> {
        self.masks.get(index)
    }

    /// The immutable payload snapshot of one mask, in full.
    ///
    /// This is the exact buffer whose SHA-256 is the recorded [`MaskIdentity::sha256`]
    /// and whose triangle was proved during verification. It cannot be mutated
    /// after `verify` returns, and it is the only thing [`MaskSet::read_window`]
    /// reads.
    pub fn payload(&self, index: usize) -> Option<&[u8]> {
        self.payloads.get(index).map(|payload| &payload[..])
    }

    /// Total resident bytes of the payload snapshot: `side * side * len()`.
    ///
    /// Independent of the container: a 29.8 MB container with six masks costs
    /// 24 MiB here, never 29.8 MB.
    pub fn snapshot_bytes(&self) -> u64 {
        self.payloads
            .iter()
            .map(|payload| payload.len() as u64)
            .sum()
    }

    /// Read `output.len() / side` complete rows starting at `start_row` of one
    /// mask, from the immutable snapshot, and prove the triangle of every row
    /// **before** writing anything into `output`.
    ///
    /// There is no container argument because there is no container read: after
    /// verification the bytes live in this set. A read that would leave the mask
    /// or that is not a whole number of rows is refused, and a row that no longer
    /// matches the triangle leaves `output` exactly as the caller left it — a
    /// failed read never exposes a partially valid window.
    ///
    /// An empty `output` is the neutral operation: it reads nothing and succeeds
    /// only when `start_row` is inside the mask.
    pub fn read_window(
        &self,
        index: usize,
        start_row: u64,
        output: &mut [u8],
    ) -> Result<(), MaskError> {
        let (mask, payload) = match (self.masks.get(index), self.payloads.get(index)) {
            (Some(mask), Some(payload)) => (mask, payload),
            _ => {
                return Err(MaskError::new(
                    MaskFailure::Consumption,
                    "",
                    format!(
                        "mask index {index} is outside the verified set of {} mask(s)",
                        self.masks.len()
                    ),
                ));
            }
        };
        let side = self.side;
        let side_bytes = usize::try_from(side).map_err(|_| {
            MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                "the mask side does not fit the address space",
            )
        })?;
        if output.is_empty() {
            if start_row > side {
                return Err(MaskError::new(
                    MaskFailure::Consumption,
                    &mask.name,
                    format!("row {start_row} is outside the mask of side {side}"),
                ));
            }
            return Ok(());
        }
        if output.len() % side_bytes != 0 {
            return Err(MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                format!(
                    "the output buffer is {} bytes, not a whole number of {side}-byte rows",
                    output.len()
                ),
            ));
        }
        let rows = u64::try_from(output.len() / side_bytes).map_err(|_| {
            MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                "the requested row count does not fit the row domain",
            )
        })?;
        if rows > side || start_row > side - rows {
            return Err(MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                format!(
                    "rows [{start_row}, {}) exceed the mask of side {side}",
                    start_row.saturating_add(rows)
                ),
            ));
        }

        let offset = start_row.checked_mul(side).ok_or_else(|| {
            MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                "the window offset overflows",
            )
        })?;
        let start = usize::try_from(offset).map_err(|_| {
            MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                "the window offset does not fit the address space",
            )
        })?;
        let end = start.checked_add(output.len()).ok_or_else(|| {
            MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                "the window end overflows",
            )
        })?;
        let window = payload.get(start..end).ok_or_else(|| {
            MaskError::new(
                MaskFailure::Consumption,
                &mask.name,
                format!("the verified snapshot has no bytes for [{start_row}, {})", start_row + rows),
            )
        })?;

        // Prove every byte before touching the caller's buffer.
        for (step, row) in window.chunks_exact(side_bytes).enumerate() {
            let absolute = start_row.checked_add(step as u64).ok_or_else(|| {
                MaskError::new(MaskFailure::Consumption, &mask.name, "row overflow")
            })?;
            check_pattern(row, absolute, side).map_err(|error| {
                MaskError::new(
                    MaskFailure::Semantics,
                    &mask.name,
                    format!("while reading row {absolute}: {}", error.detail),
                )
            })?;
        }
        output.copy_from_slice(window);
        Ok(())
    }

    /// Convenience for one row. `output` must be exactly `side` bytes.
    pub fn read_row(&self, index: usize, row: u64, output: &mut [u8]) -> Result<(), MaskError> {
        let side = u64::try_from(output.len()).unwrap_or(u64::MAX);
        if side != self.side {
            return Err(MaskError::new(
                MaskFailure::Consumption,
                self.masks.get(index).map_or("", |mask| mask.name.as_str()),
                format!(
                    "one row is {} bytes, the buffer is {}",
                    self.side,
                    output.len()
                ),
            ));
        }
        self.read_window(index, row, output)
    }
}

// --------------------------------------------------------------------------
// Checks
// --------------------------------------------------------------------------

fn check_layers(members: &[&Entry], expected: Option<usize>) -> Result<(), MaskError> {
    let mut layers = BTreeSet::new();
    for entry in members {
        let layer = entry.layer.as_ref().ok_or_else(|| {
            MaskError::new(
                MaskFailure::Structure,
                &entry.name,
                "a causal mask must declare `layer.index` so its position in the model is known",
            )
        })?;
        if !layers.insert(layer.index) {
            return Err(MaskError::new(
                MaskFailure::MaskAmbiguous,
                &entry.name,
                format!(
                    "layer index {} is declared by more than one causal mask",
                    layer.index
                ),
            ));
        }
    }
    if let Some(expected) = expected {
        let observed: Vec<u64> = layers.iter().copied().collect();
        let required: Vec<u64> = (0..expected as u64).collect();
        if observed != required {
            return Err(MaskError::new(
                MaskFailure::MaskAmbiguous,
                "",
                format!("causal mask layer indices are {observed:?}, expected {required:?}"),
            ));
        }
    }
    Ok(())
}

/// Structural validation of one document entry. Returns the mask side.
fn check_entry(entry: &Entry) -> Result<u64, MaskError> {
    if entry.class != Class::Mask {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!(
                "class is `{}`, expected `mask`",
                super::manifest_v3::Class::Mask.as_str()
            ),
        ));
    }
    if entry.dtype != DType::U8 {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!("dtype is {}, expected U8", entry.dtype.as_str()),
        ));
    }
    if entry.shape.len() != 4 || entry.shape[0] != 1 || entry.shape[1] != 1 {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!("shape is {:?}, expected [1, 1, side, side]", entry.shape),
        ));
    }
    let side = entry.shape[2];
    if side == 0 || entry.shape[3] != side {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!("shape {:?} is not a square mask", entry.shape),
        ));
    }
    if side > MAX_MASK_SIDE {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!("mask side {side} exceeds the readable bound of {MAX_MASK_SIDE}"),
        ));
    }
    let predicate = entry.predicate.as_ref().ok_or_else(|| {
        MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!("no `predicate` is declared; a mask must declare `{MASK_PREDICATE}`"),
        )
    })?;
    if predicate.kind != MASK_PREDICATE {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!(
                "predicate is `{}`, expected `{MASK_PREDICATE}`",
                predicate.kind
            ),
        ));
    }
    if predicate.base.is_some() || predicate.dim.is_some() {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!("`{MASK_PREDICATE}` takes neither `base` nor `dim`"),
        ));
    }
    if entry.layer.is_none() {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            "a causal mask must declare `layer.index`",
        ));
    }
    match entry.sha256.as_deref() {
        Some(digest)
            if digest.len() == 64
                && digest
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)) => {}
        Some(digest) => {
            return Err(MaskError::new(
                MaskFailure::Identity,
                &entry.name,
                format!("`sha256` is `{digest}`, expected 64 lowercase hexadecimal digits"),
            ));
        }
        None => {
            return Err(MaskError::new(
                MaskFailure::Identity,
                &entry.name,
                "the document declares no `sha256` for this mask",
            ));
        }
    }
    Ok(side)
}

struct ContainerIdentity {
    tensor_id: u32,
    first_block: u64,
    block_count: u32,
    payload_start: u64,
    payload_end: u64,
}

fn container_identity(
    container: &ContainerSource,
    entry: &Entry,
    side: u64,
) -> Result<ContainerIdentity, MaskError> {
    if container
        .duplicate_names()
        .iter()
        .any(|duplicate| duplicate == &entry.name)
    {
        return Err(MaskError::new(
            MaskFailure::MaskAmbiguous,
            &entry.name,
            "the container declares this tensor name more than once",
        ));
    }
    if let Some(provenance) = container.provenance(&entry.name) {
        if provenance.disposition.as_deref() == Some("quantize_vq") {
            return Err(MaskError::new(
                MaskFailure::MaskAmbiguous,
                &entry.name,
                "the container records this mask as `quantize_vq`; a mask has no quantized representation and its payload identity would be a declaration",
            ));
        }
    }
    let artifact = container.artifact(&entry.name).ok_or_else(|| {
        MaskError::new(
            MaskFailure::MaskAbsent,
            &entry.name,
            "the container carries no payload for this mask",
        )
    })?;
    if artifact.codec != 1 {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!(
                "codec is {}, and only the RAW codec (1) can be validated as a mask",
                artifact.codec
            ),
        ));
    }
    if artifact.dtype != hpsi_format::DType::U8 {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!(
                "the container stores dtype {:?}, expected U8",
                artifact.dtype
            ),
        ));
    }
    if artifact.shape != [1, 1, side, side] {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!(
                "the container stores shape {:?}, expected [1, 1, {side}, {side}]",
                artifact.shape
            ),
        ));
    }
    let expected_bytes = side.checked_mul(side).ok_or_else(|| {
        MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            "mask byte count overflows",
        )
    })?;
    let logical = artifact.logical_nbytes();
    if logical != expected_bytes {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            format!("the container stores {logical} mask bytes, expected {expected_bytes}"),
        ));
    }
    let (payload_start, payload_end) = payload_span(artifact)?;

    let reader = container.reader();
    let mut found: Option<(u32, u64, u32)> = None;
    for tensor in reader.tensors() {
        if reader
            .metadata
            .tensor_names
            .get(tensor.name_ref as usize)
            .map(String::as_str)
            == Some(entry.name.as_str())
        {
            if found.is_some() {
                return Err(MaskError::new(
                    MaskFailure::MaskAmbiguous,
                    &entry.name,
                    "the container tensor directory describes this name twice",
                ));
            }
            found = Some((
                tensor.tensor_id,
                tensor.first_block_index,
                tensor.block_count,
            ));
        }
    }
    let (tensor_id, first_block, block_count) = found.ok_or_else(|| {
        MaskError::new(
            MaskFailure::MaskAbsent,
            &entry.name,
            "the container tensor directory has no tensor for this mask",
        )
    })?;
    if block_count == 0 {
        return Err(MaskError::new(
            MaskFailure::Structure,
            &entry.name,
            "the mask tensor has no blocks",
        ));
    }
    Ok(ContainerIdentity {
        tensor_id,
        first_block,
        block_count,
        payload_start,
        payload_end,
    })
}

fn payload_span(artifact: &crate::manifest_v3::Artifact) -> Result<(u64, u64), MaskError> {
    let first = artifact.blocks.first().ok_or_else(|| {
        MaskError::new(
            MaskFailure::Structure,
            "",
            "the mask artifact has no blocks",
        )
    })?;
    let last = artifact.blocks.last().expect("a non-empty block list");
    Ok((first.2, last.2.saturating_add(last.3)))
}

/// Refuse a declared mask size whose resident snapshot would exceed
/// [`MAX_SNAPSHOT_BYTES`], before any payload byte is allocated.
fn expect_snapshot_budget(side: u64, members: usize, name: &str) -> Result<(), MaskError> {
    let per_mask = side.checked_mul(side).ok_or_else(|| {
        MaskError::new(
            MaskFailure::Structure,
            name,
            "mask byte count overflows",
        )
    })?;
    let total = per_mask
        .checked_mul(u64::try_from(members).unwrap_or(u64::MAX))
        .ok_or_else(|| {
            MaskError::new(
                MaskFailure::Structure,
                name,
                "the mask snapshot total overflows",
            )
        })?;
    if total > MAX_SNAPSHOT_BYTES {
        return Err(MaskError::new(
            MaskFailure::Structure,
            name,
            format!(
                "{members} mask(s) of side {side} need {total} resident bytes, above the declared snapshot bound of {MAX_SNAPSHOT_BYTES}"
            ),
        ));
    }
    Ok(())
}

/// Take the one and only read of a mask payload into an owned buffer.
///
/// The length is the verified logical byte count (`side * side`), checked against
/// the container's own block directory by [`container_identity`] before this is
/// called. A short, failed or truncated read refuses the whole set: there is no
/// partially filled snapshot anywhere, because the buffer is constructed, filled
/// and only then moved into the set.
fn snapshot_payload(
    container: &ContainerSource,
    entry: &Entry,
    side: u64,
) -> Result<Vec<u8>, MaskError> {
    let length = side
        .checked_mul(side)
        .and_then(|bytes| usize::try_from(bytes).ok())
        .ok_or_else(|| {
            MaskError::new(
                MaskFailure::Structure,
                &entry.name,
                "mask byte count does not fit the address space",
            )
        })?;
    let mut buffer: Vec<u8> = Vec::new();
    buffer.try_reserve_exact(length).map_err(|_| {
        MaskError::new(
            MaskFailure::Origin,
            &entry.name,
            format!("the {length}-byte payload snapshot could not be allocated"),
        )
    })?;
    buffer.resize(length, 0);
    container
        .read_logical(&entry.name, 0, &mut buffer)
        .map_err(|failure| {
            MaskError::new(
                MaskFailure::Origin,
                &entry.name,
                format!(
                    "{}: {} — the payload could not be read in full, so no set can be built from it",
                    failure.code, failure.detail
                ),
            )
        })?;
    Ok(buffer)
}

/// Prove the whole snapshot: the 0/1 domain and the lower triangle, inclusive of
/// the diagonal, row by row, over the very buffer that will be consumed.
fn scan_snapshot(payload: &[u8], name: &str, side: u64) -> Result<u64, MaskError> {
    let row_bytes = usize::try_from(side).map_err(|_| {
        MaskError::new(
            MaskFailure::Semantics,
            name,
            "the mask side does not fit the address space",
        )
    })?;
    let expected = side.checked_mul(side).ok_or_else(|| {
        MaskError::new(
            MaskFailure::Semantics,
            name,
            "mask byte count overflows",
        )
    })?;
    if payload.len() as u64 != expected {
        return Err(MaskError::new(
            MaskFailure::Semantics,
            name,
            format!(
                "the payload is {} bytes, a {side}x{side} mask is {expected}",
                payload.len()
            ),
        ));
    }
    let mut ones = 0_u64;
    for (index, row) in payload.chunks_exact(row_bytes).enumerate() {
        ones += check_pattern(row, index as u64, side)
            .map_err(|error| MaskError::new(MaskFailure::Semantics, name, error.detail))?;
    }
    Ok(ones)
}

/// The semantic core: row `row_index` must be `1` on columns `<= row_index` and
/// `0` above it, and no byte may leave `{0, 1}`. Returns the number of ones.
fn check_pattern(row: &[u8], row_index: u64, side: u64) -> Result<u64, MaskError> {
    if row.len() as u64 != side {
        return Err(MaskError::new(
            MaskFailure::Semantics,
            "",
            format!("row {row_index} is {} bytes, expected {side}", row.len()),
        ));
    }
    if row_index >= side {
        return Err(MaskError::new(
            MaskFailure::Semantics,
            "",
            format!("row {row_index} is outside the mask of side {side}"),
        ));
    }
    let mut ones = 0_u64;
    for (column, byte) in row.iter().enumerate() {
        let expected: u8 = u8::from((column as u64) <= row_index);
        if *byte != expected {
            let detail = if *byte > 1 {
                format!(
                    "row {row_index} column {column} is {byte}, expected {expected} (0/1 domain, lower triangle inclusive)"
                )
            } else {
                format!(
                    "row {row_index} column {column} is {byte}, expected {expected} (lower triangle inclusive)"
                )
            };
            return Err(MaskError::new(MaskFailure::Semantics, "", detail));
        }
        if *byte == 1 {
            ones += 1;
        }
    }
    Ok(ones)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest_v3::{Class, DType, LayerRef, Predicate};

    fn mask_entry(name: &str) -> Entry {
        Entry {
            name: name.to_owned(),
            aliases: Vec::new(),
            shape: vec![1, 1, 8, 8],
            dtype: DType::U8,
            sha256: Some(
                "d2c740349fbe04218c82bb0593e20a26ca0de0c6805d2fc985aa3d01a2ce1e0a".to_owned(),
            ),
            class: Class::Mask,
            tensor_role: Vec::new(),
            orientation: None,
            index_axis: None,
            layer: Some(LayerRef {
                index: 0,
                block: "attention.causal_mask".to_owned(),
            }),
            grouping: None,
            fusion: None,
            norm_component: None,
            shared_group: Some(MASK_GROUP.to_owned()),
            predicate: Some(Predicate {
                kind: MASK_PREDICATE.to_owned(),
                base: None,
                dim: None,
            }),
        }
    }

    #[test]
    fn a_canonical_entry_is_accepted_and_reports_its_side() {
        assert_eq!(check_entry(&mask_entry("m")).unwrap(), 8);
    }

    #[test]
    fn a_rank_three_mask_is_refused() {
        let mut entry = mask_entry("m");
        entry.shape = vec![1, 8, 8];
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
    }

    #[test]
    fn a_non_square_or_odd_shape_is_refused() {
        let mut entry = mask_entry("m");
        entry.shape = vec![1, 1, 8, 7];
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
        entry.shape = vec![1, 2, 8, 8];
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
        entry.shape = vec![1, 1, 0, 0];
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
    }

    #[test]
    fn a_side_beyond_the_readable_bound_is_refused_before_allocating() {
        let mut entry = mask_entry("m");
        entry.shape = vec![1, 1, MAX_MASK_SIDE + 1, MAX_MASK_SIDE + 1];
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
    }

    #[test]
    fn a_non_u8_mask_is_refused() {
        let mut entry = mask_entry("m");
        entry.dtype = DType::F16;
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
    }

    #[test]
    fn a_mask_of_another_class_is_refused() {
        let mut entry = mask_entry("m");
        entry.class = Class::Matrix;
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
    }

    #[test]
    fn a_mask_without_the_causal_predicate_is_refused() {
        let mut entry = mask_entry("m");
        entry.predicate = None;
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
        entry.predicate = Some(Predicate {
            kind: "negative_infinity_scalar".to_owned(),
            base: None,
            dim: None,
        });
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
        entry.predicate = Some(Predicate {
            kind: MASK_PREDICATE.to_owned(),
            base: Some(10_000.0),
            dim: None,
        });
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Structure
        );
    }

    #[test]
    fn a_mask_without_a_digest_is_refused_as_an_identity_failure() {
        let mut entry = mask_entry("m");
        entry.sha256 = None;
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Identity
        );
        entry.sha256 =
            Some("D2C740349FBE04218C82BB0593E20A26CA0DE0C6805D2FC985AA3D01A2CE1E0A".to_owned());
        assert_eq!(
            check_entry(&entry).unwrap_err().failure,
            MaskFailure::Identity
        );
    }

    #[test]
    fn duplicate_layer_indices_are_ambiguous() {
        let mut lower = mask_entry("a");
        lower.layer = Some(LayerRef {
            index: 0,
            block: "attention.causal_mask".to_owned(),
        });
        let mut upper = mask_entry("b");
        upper.layer = Some(LayerRef {
            index: 0,
            block: "attention.causal_mask".to_owned(),
        });
        let members = vec![&lower, &upper];
        assert_eq!(
            check_layers(&members, Some(2)).unwrap_err().failure,
            MaskFailure::MaskAmbiguous
        );
        assert_eq!(
            check_layers(&members, None).unwrap_err().failure,
            MaskFailure::MaskAmbiguous
        );
    }

    #[test]
    fn a_missing_layer_is_reported_as_absent() {
        let mut first = mask_entry("a");
        first.layer = Some(LayerRef {
            index: 0,
            block: "attention.causal_mask".to_owned(),
        });
        let mut second = mask_entry("b");
        second.layer = Some(LayerRef {
            index: 2,
            block: "attention.causal_mask".to_owned(),
        });
        let members = vec![&first, &second];
        assert_eq!(
            check_layers(&members, Some(3)).unwrap_err().failure,
            MaskFailure::MaskAmbiguous
        );
    }

    #[test]
    fn the_triangle_is_proved_to_the_diagonal() {
        let good: Vec<u8> = vec![1, 1, 0, 0, 1, 1, 1, 0];
        assert_eq!(check_pattern(&good[..4], 1, 4).unwrap(), 2);
        assert_eq!(check_pattern(&good[4..], 2, 4).unwrap(), 3);
    }

    #[test]
    fn a_leaked_upper_triangle_cell_is_named() {
        let row = [1_u8, 1, 1, 0];
        let error = check_pattern(&row, 1, 4).unwrap_err();
        assert_eq!(error.failure, MaskFailure::Semantics);
        assert!(
            error.detail.contains("row 1 column 2 is 1, expected 0"),
            "{error}"
        );
    }

    #[test]
    fn an_inverted_mask_is_refused_at_the_first_upper_cell() {
        let row = [0_u8, 1, 0, 0];
        let error = check_pattern(&row, 0, 4).unwrap_err();
        assert!(
            error.detail.contains("row 0 column 0 is 0, expected 1"),
            "{error}"
        );
    }

    #[test]
    fn a_missing_diagonal_cell_is_named() {
        let row = [1_u8, 1, 0, 0];
        let error = check_pattern(&row, 2, 4).unwrap_err();
        assert!(
            error.detail.contains("row 2 column 2 is 0, expected 1"),
            "{error}"
        );
    }

    #[test]
    fn a_byte_outside_the_domain_is_refused_even_when_it_means_true() {
        let row = [1_u8, 3, 0, 0];
        let error = check_pattern(&row, 1, 4).unwrap_err();
        assert!(error.detail.contains("is 3, expected 1"), "{error}");
        assert!(error.detail.contains("0/1 domain"), "{error}");
        let row = [1_u8, 1, 255, 0];
        let error = check_pattern(&row, 1, 4).unwrap_err();
        assert!(error.detail.contains("is 255, expected 0"), "{error}");
    }

    #[test]
    fn a_row_of_the_wrong_length_is_refused() {
        assert_eq!(
            check_pattern(&[1_u8, 1], 0, 4).unwrap_err().failure,
            MaskFailure::Semantics
        );
    }

    #[test]
    fn a_row_outside_the_mask_is_refused() {
        assert_eq!(
            check_pattern(&[1_u8, 1, 1, 1], 4, 4).unwrap_err().failure,
            MaskFailure::Semantics
        );
    }

    #[test]
    fn a_snapshot_above_the_declared_bound_is_refused() {
        // Six masks of side 2048 is the real model: 24 MiB, accepted.
        assert!(expect_snapshot_budget(2048, 6, "m").is_ok());
        // Forty-four layers is the largest GPT-NeoX-class mask set the roadmap
        // contemplates: 176 MiB, still accepted.
        assert!(expect_snapshot_budget(2048, 44, "m").is_ok());
        // Sixty-five layers would need more than the declared bound.
        let error = expect_snapshot_budget(2048, 65, "m").unwrap_err();
        assert_eq!(error.failure, MaskFailure::Structure);
        assert!(error.detail.contains("snapshot bound"), "{error}");
        // `MAX_MASK_SIDE` alone would allow 1 TiB for one mask; the budget is the
        // second, independent limit.
        assert!(expect_snapshot_budget(MAX_MASK_SIDE, 1, "m").is_err());
        // Overflow is refused rather than wrapped.
        assert!(expect_snapshot_budget(u64::MAX, 2, "m").is_err());
    }

    #[test]
    fn a_snapshot_is_exactly_the_side_squared_bytes_and_the_triangle_is_proved() {
        let side = 8_usize;
        let payload = (0..side)
            .flat_map(|row| (0..side).map(move |column| u8::from(column <= row)))
            .collect::<Vec<u8>>();
        assert_eq!(scan_snapshot(&payload, "m", side as u64).unwrap(), 36);
        // A snapshot of the wrong length is refused, not truncated to fit.
        assert_eq!(
            scan_snapshot(&payload[..63], "m", side as u64)
                .unwrap_err()
                .failure,
            MaskFailure::Semantics
        );
        // A single leaked upper-triangle cell is named with its coordinate.
        let mut leaked = payload.clone();
        leaked[3 * side + 6] = 1;
        let error = scan_snapshot(&leaked, "m", side as u64).unwrap_err();
        assert!(error.detail.contains("row 3 column 6 is 1"), "{error}");
    }

    #[test]
    fn the_full_triangle_counts_the_expected_population() {
        let side = 8_usize;
        let ones: u64 = (0..side)
            .map(|row| {
                let bytes: Vec<u8> = (0..side).map(|column| u8::from(column <= row)).collect();
                check_pattern(&bytes, row as u64, side as u64).unwrap()
            })
            .sum();
        assert_eq!(ones, (side as u64) * (side as u64 + 1) / 2);
    }
}
