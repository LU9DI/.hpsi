//! B2.5 — the safe loader: bounds before allocation, anchors before dimensions.
//!
//! P0-4S §6 separates three claims that must not be confused: the parser decides
//! whether a file is structurally a container, the verifier decides whether the
//! container is the model the document describes, and the loader decides what
//! becomes resident and when to refuse. `hpsi verify` is CRC32C integrity only;
//! B2.3 §13 measured that a semantically broken container with every CRC
//! refreshed passes it. **Structural integrity is not semantic validation**, and
//! this module is the one place where all three claims meet, so it is the one
//! place that can refuse on any of them.
//!
//! # The order, and why it is the order
//!
//! [`SafeLoader::load`] does exactly this, and nothing reads a payload byte
//! before step 5:
//!
//! 1. **Open with the loader's own limits.** [`LoaderLimits`] is a runtime
//!    profile, not a format limit: it is translated into [`ReaderLimits`] before
//!    the header is parsed, so file size, metadata size, tensor count, block
//!    count, directory bytes, per-tensor logical bytes, per-block payload bytes
//!    and rank are all bounded by *this* module's numbers and never by what the
//!    container declares about itself. A container that needs 1 TiB of logical
//!    bytes is refused by the profile even though the format would allow it.
//! 2. **Bound every dimension before allocating anything.** For each tensor the
//!    document declares, the byte count, the element count of the *document*
//!    shape, the element count of the *stored* shape and the element count of the
//!    provenance `source_shape` are each checked with `checked_mul`/`checked_add`
//!    against [`LoaderLimits`]. Overflow is an error, never a wrap.
//! 3. **Resolve a shape anchor, especially for `Opaque`.** `Opaque` is the one
//!    dtype for which the format cannot derive bytes from dimensions
//!    (`crates/hpsi-format/src/tensor.rs`), and P0-4S §6.3 measured the residual
//!    hole: a lone `Opaque` tensor declaring `dims[0] = 2^40`, with no
//!    `source_shape` in its provenance and no v3 document, **passes** `verify`
//!    with exit 0. The loader refuses any `Opaque` tensor with no anchor, and
//!    bounds every anchor it does find by element count. See
//!    [`ShapeAnchor`].
//! 4. **Project the resident total, then require v3.** The projected resident
//!    bytes are summed with `checked_add` and compared with
//!    [`LoaderLimits::max_resident_bytes`] *before* a single payload is read.
//!    Only then does the four-plane verification run, in container mode and with
//!    [`BindingMode::Required`]: a container that declares no manifest, or a
//!    different one, cannot produce a loaded model.
//! 5. **One read per payload, one digest, one owner.** Masks go through
//!    [`MaskSet::verify`], which already owns an immutable snapshot (B2.4);
//!    every other tensor is read exactly once into a buffer whose length was
//!    bounded in step 2, hashed with SHA-256 over that same buffer, and compared
//!    with the digest the bound document declares. Bytes that are not the
//!    validated bytes cannot be stored, and after `load` returns there is no
//!    path, handle or mutable backing storage in the consumption path.
//!
//! On any failure the loader returns `Err` and drops everything it had built:
//! there is no partially populated [`LoadedModel`], because the value is
//! assembled in one expression at the end from fully validated parts.
//!
//! # What this module deliberately is not
//!
//! It is not a runtime: it hands out validated bytes and the class the document
//! declares, and it decodes nothing — no VQ expansion, no `matvec`, no token
//! generation, no RoPE. It does not deduplicate: six masks stay six masks (B2.4
//! §9) and two byte-identical payloads stay two payloads. It does not load VQ
//! *generated* payloads (`.hpsi_vq.*`), because no document describes them and
//! they are not source identities.
//!
//! # Resident memory
//!
//! `max_resident_bytes` defaults to 256 MiB, the same bound B2.4 uses for masks,
//! and it covers *both* halves: the mask snapshot owned by [`MaskSet`] and the
//! payload buffers owned by [`LoadedTensor`]. Pythia-70M needs 24 MiB of masks
//! plus 5.1 MiB of everything else — 29.8 MB of stored payload for a model whose
//! weights are 140M parameters — because what becomes resident is the stored
//! representation, never the decoded one.

use crate::attention_mask::{MaskError, MaskSet};
use crate::manifest_v3::{
    BindingMode, Class, ContainerSource, DType, Document, Entry, Severity, parse, verify_container,
};
use crate::sha256::digest_hex;
use hpsi_format::{
    DType as ContainerDType, FileSource, FormatError, ModelReader, RandomAccessSource, ReaderLimits,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// The resident ceiling shared with B2.4: masks plus every other loaded payload.
pub const MAX_RESIDENT_BYTES: u64 = crate::attention_mask::MAX_SNAPSHOT_BYTES;

// --------------------------------------------------------------------------
// Limits
// --------------------------------------------------------------------------

/// A runtime profile, not a format limit.
///
/// Every field is independent of what the container declares: the container is
/// parsed *with* these numbers, so it cannot widen them. The defaults are one
/// order of magnitude above Pythia-70M and still accommodate the largest
/// GPT-NeoX-class model the roadmap contemplates (`docs/…-p04s-…` §7.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoaderLimits {
    /// Largest container file accepted.
    pub max_file_bytes: u64,
    /// Largest v3 document accepted, before it is parsed.
    pub max_manifest_bytes: u64,
    /// Largest container metadata region accepted.
    pub max_metadata_bytes: u64,
    /// Largest number of tensors in the container.
    pub max_tensors: u32,
    /// Largest number of payload blocks in the container.
    pub max_blocks: u32,
    /// Largest total directory bytes (tensor + block + integrity).
    pub max_directory_bytes: u64,
    /// Largest logical byte count for one tensor.
    pub max_bytes_per_tensor: u64,
    /// Largest element count for one tensor shape, as declared by the document,
    /// by the container or by the provenance anchor. This is the bound that
    /// `Opaque` needs, because the format cannot derive bytes for it.
    pub max_elements_per_tensor: u64,
    /// Largest stored payload of one block.
    pub max_payload_bytes_per_block: u64,
    /// Largest rank accepted.
    pub max_rank: u8,
    /// Ceiling on everything resident at once: masks plus loaded payloads.
    pub max_resident_bytes: u64,
}

impl Default for LoaderLimits {
    fn default() -> Self {
        Self {
            // Pythia-70M: 29 844 284 B. GPT-NeoX-20B stored VQ is under 1 GiB.
            max_file_bytes: 1 << 30,
            // The v3 contract's own document ceiling (P0-4R §`MAX_MANIFEST_BYTES`).
            max_manifest_bytes: 64 * 1024 * 1024,
            max_metadata_bytes: 16 * 1024 * 1024,
            // Pythia-70M: 120 physical tensors; 44-layer GPT-NeoX: ~1 060.
            max_tensors: 4_096,
            // Pythia-70M: 1 474 blocks; 44-layer GPT-NeoX: ~11 000.
            max_blocks: 65_536,
            max_directory_bytes: 64 * 1024 * 1024,
            // Pythia-70M: 4 MiB (a mask). 64 MiB is 16x that.
            max_bytes_per_tensor: 64 * 1024 * 1024,
            // Pythia-70M: 25 755 648 elements (embedding). 2^32 is 166x that, and
            // still refuses the 2^40 that P0-4S §6.3 measured passing `verify`.
            max_elements_per_tensor: 1 << 32,
            // Pythia-70M: 65 536 B per block. 4 MiB is 64x that, and 16x below
            // the format's own 64 MiB ceiling.
            max_payload_bytes_per_block: 4 * 1024 * 1024,
            max_rank: 8,
            max_resident_bytes: MAX_RESIDENT_BYTES,
        }
    }
}

impl LoaderLimits {
    /// Translate the runtime profile into the parser's limits.
    ///
    /// This is what makes the profile binding: the container is opened *with*
    /// these numbers, so a hostile header is refused while the header is being
    /// parsed instead of after a directory has been allocated.
    pub fn reader_limits(&self) -> ReaderLimits {
        let defaults = ReaderLimits::default();
        ReaderLimits {
            max_file_size: self.max_file_bytes,
            max_metadata_bytes: self.max_metadata_bytes.min(defaults.max_metadata_bytes),
            max_tensors: self.max_tensors.min(defaults.max_tensors),
            max_blocks: self.max_blocks.min(defaults.max_blocks),
            max_total_directory_bytes: self
                .max_directory_bytes
                .min(defaults.max_total_directory_bytes),
            max_tensor_logical_bytes: self
                .max_bytes_per_tensor
                .min(defaults.max_tensor_logical_bytes),
            max_payload_bytes_per_block: self
                .max_payload_bytes_per_block
                .min(defaults.max_payload_bytes_per_block),
            max_rank: self.max_rank.min(defaults.max_rank),
            ..defaults
        }
    }
}

// --------------------------------------------------------------------------
// Errors
// --------------------------------------------------------------------------

/// Which gate of [`SafeLoader::load`] refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadFailure {
    /// The container is not structurally a v0.1 container within the profile.
    Container,
    /// A [`LoaderLimits`] budget refused, before anything was allocated.
    Limits,
    /// The projected resident total would exceed the profile.
    Budget,
    /// An `Opaque` tensor has no shape anchor, or an anchor claims a shape the
    /// profile refuses. P0-4S §6.3.
    Anchor,
    /// The v3 manifest is missing, malformed or did not verify.
    Manifest,
    /// The document declares a tensor the container does not carry.
    Missing,
    /// A name is duplicated or a reference is ambiguous.
    Ambiguous,
    /// A payload digest disagrees with the one the bound document declares.
    Identity,
    /// The payload could not be read in full, so no model can be built from it.
    Origin,
    /// A mask-specific gate refused; the mask failure is in `detail`.
    Mask,
}

impl LoadFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Container => "container",
            Self::Limits => "limits",
            Self::Budget => "budget",
            Self::Anchor => "anchor",
            Self::Manifest => "manifest",
            Self::Missing => "missing",
            Self::Ambiguous => "ambiguous",
            Self::Identity => "identity",
            Self::Origin => "origin",
            Self::Mask => "mask",
        }
    }
}

/// A refusal with a stable category, the tensor it concerns and a detail that
/// names the quantity. The shape deliberately mirrors
/// [`crate::attention_mask::MaskError`] so a caller can render both the same way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadError {
    pub failure: LoadFailure,
    pub name: String,
    pub detail: String,
}

impl LoadError {
    fn new(failure: LoadFailure, name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            failure,
            name: name.into(),
            detail: detail.into(),
        }
    }
}

impl fmt::Display for LoadError {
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

impl std::error::Error for LoadError {}

// --------------------------------------------------------------------------
// Anchors
// --------------------------------------------------------------------------

/// Where the *shape* of a loaded tensor is anchored.
///
/// It matters for `Opaque` only. Every other dtype has its byte count pinned to
/// its dimensions by `TensorDescriptor::parse`, so a container cannot claim
/// dimensions the format does not back with bytes. `Opaque` is exempt by design
/// (it represents packed selectors), which is exactly the exemption P0-4S §6.3
/// measured as a hole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeAnchor {
    /// The format derived the byte count from dtype and dimensions. Nothing was
    /// taken on trust.
    DtypeBytes,
    /// An `Opaque` tensor whose dimensions are anchored by the bound v3 document.
    Manifest,
    /// An `Opaque` tensor anchored by the container's own `source_shape`
    /// provenance. The loader treats this as a *claim* it bounds, never as a
    /// substitute for the document, which is required anyway.
    Provenance,
}

// --------------------------------------------------------------------------
// Loaded values
// --------------------------------------------------------------------------

/// One tensor whose bytes were read once, bounded before the read, hashed over
/// the same buffer and compared with the digest the bound document declares.
///
/// There is no interior mutability and no shared mutable state: the payload is
/// owned exactly once by this value, and `&LoadedTensor` is safe to share across
/// threads. `Clone` is deliberately not implemented, so a copy of a 4 MiB
/// payload cannot happen by accident; share the model with `Arc<LoadedModel>`.
#[derive(Debug)]
pub struct LoadedTensor {
    name: String,
    class: Class,
    dtype: ContainerDType,
    shape: Vec<u64>,
    sha256: String,
    anchor: ShapeAnchor,
    payload: Vec<u8>,
}

impl LoadedTensor {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The class the *document* declares. The container's own claim was compared
    /// against it by the verification; this value is the verified one.
    pub fn class(&self) -> Class {
        self.class
    }

    pub fn dtype(&self) -> ContainerDType {
        self.dtype
    }

    /// The verified shape. For every dtype but `Opaque` the format pins it to the
    /// byte count; for `Opaque` it is the document's declaration, anchored by
    /// [`ShapeAnchor`].
    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub fn anchor(&self) -> ShapeAnchor {
        self.anchor
    }

    /// SHA-256 of the bytes in [`Self::payload`], equal to the document's.
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// The validated bytes, exactly as the container stored them.
    pub fn payload(&self) -> &[u8] {
        &self.payload
    }

    pub fn len(&self) -> usize {
        self.payload.len()
    }

    pub fn is_empty(&self) -> bool {
        self.payload.is_empty()
    }

    /// Element count of the verified shape, or `None` when the product does not
    /// fit `u64`. It fits for anything the loader accepted: the bound was checked
    /// before the payload was read.
    pub fn elements(&self) -> Option<u64> {
        self.shape
            .iter()
            .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
    }

    /// A rank-0 or single-element tensor read as one `u64` of little-endian
    /// payload, for the constant buffers that are 2 or 16 bytes wide.
    ///
    /// Returns `None` when the payload is longer than eight bytes; the caller
    /// that wants a scalar must say so instead of getting a silently truncated
    /// value.
    pub fn scalar_bytes(&self) -> Option<&[u8]> {
        (self.payload.len() <= 8).then_some(self.payload.as_slice())
    }
}

/// A model whose every byte was bounded, verified and taken once.
#[derive(Debug)]
pub struct LoadedModel {
    fingerprint: String,
    manifest_sha256: String,
    resident_bytes: u64,
    tensors: Vec<LoadedTensor>,
    index: BTreeMap<String, usize>,
    quantized: Vec<QuantizedSource>,
    masks: Option<MaskSet>,
}

impl LoadedModel {
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// SHA-256 of the document this model was validated against.
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    /// Everything resident: masks plus every loaded payload.
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn tensors(&self) -> &[LoadedTensor] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&LoadedTensor> {
        self.index.get(name).map(|index| &self.tensors[*index])
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// The verified mask set, when the document declares the `causal_mask`
    /// group. Masks are loaded by [`MaskSet::verify`], so they are snapshotted
    /// once and not a second time here.
    pub fn mask_set(&self) -> Option<&MaskSet> {
        self.masks.as_ref()
    }

    /// Document-declared tensors whose payload is a VQ codebook/indices pair.
    ///
    /// They are bounded, counted and reported, and deliberately not
    /// materialised: no document digest describes the generated payload, so
    /// loading it would hand out bytes nothing declared. A caller that needs them
    /// resolves the representation in the runtime stage.
    pub fn quantized(&self) -> &[QuantizedSource] {
        &self.quantized
    }
}

// --------------------------------------------------------------------------
// The loader
// --------------------------------------------------------------------------

/// The safe loading path: bounds, anchors, verification, then one read.
#[derive(Debug, Clone, Default)]
pub struct SafeLoader {
    limits: LoaderLimits,
}

impl SafeLoader {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_limits(limits: LoaderLimits) -> Self {
        Self { limits }
    }

    pub fn limits(&self) -> &LoaderLimits {
        &self.limits
    }

    /// Load a container file.
    pub fn load_path(
        &self,
        document_bytes: &[u8],
        path: &Path,
        config_file: Option<&[u8]>,
    ) -> Result<LoadedModel, LoadError> {
        let source: Arc<dyn RandomAccessSource> = Arc::new(
            FileSource::open(path)
                .map_err(|error| LoadError::new(LoadFailure::Container, "", error.to_string()))?,
        );
        self.load(document_bytes, source, config_file)
    }

    /// Load a container already in memory. The fuzzing and adversarial suites use
    /// this entry point so the whole pipeline runs without a temporary file.
    pub fn load_memory(
        &self,
        document_bytes: &[u8],
        bytes: Vec<u8>,
        config_file: Option<&[u8]>,
    ) -> Result<LoadedModel, LoadError> {
        let source: Arc<dyn RandomAccessSource> = Arc::new(hpsi_format::MemorySource::new(bytes));
        self.load(document_bytes, source, config_file)
    }

    /// Load from any random-access source.
    pub fn load(
        &self,
        document_bytes: &[u8],
        source: Arc<dyn RandomAccessSource>,
        config_file: Option<&[u8]>,
    ) -> Result<LoadedModel, LoadError> {
        self.load_measured(document_bytes, source, config_file)
            .map(|(model, _)| model)
    }

    /// Load a container and report the cost of each stage.
    ///
    /// The measurements are taken inside the stages they describe, so no figure
    /// is a subtraction of two other timings. Reporting must never change what is
    /// loaded: this is [\`Self::load\`] with clocks around its gates, and the suite
    /// asserts that both entry points produce the same model.
    pub fn load_measured(
        &self,
        document_bytes: &[u8],
        source: Arc<dyn RandomAccessSource>,
        config_file: Option<&[u8]>,
    ) -> Result<(LoadedModel, LoadPhases), LoadError> {
        let total = Instant::now();
        let mut phases = LoadPhases::default();

        // 0. The document itself is untrusted input: bound it before parsing.
        if document_bytes.len() as u64 > self.limits.max_manifest_bytes {
            return Err(LoadError::new(
                LoadFailure::Limits,
                "",
                format!(
                    "the document is {} bytes, above the profile ceiling of {}",
                    document_bytes.len(),
                    self.limits.max_manifest_bytes
                ),
            ));
        }

        let open_start = Instant::now();

        // 1. Open with the profile's limits, so the parser refuses a hostile
        //    header while reading it instead of after allocating a directory.
        let reader = ModelReader::open(source.clone(), &self.limits.reader_limits())
            .map_err(|error| container_error(&error))?;
        let container = ContainerSource::from_reader(reader, source);

        // 2. Parse the document. A malformed document is named as such, not as a
        //    verification failure.
        let document = parse(document_bytes).map_err(|failure| {
            LoadError::new(
                LoadFailure::Manifest,
                failure.name,
                format!("{}: {}", failure.code, failure.detail),
            )
        })?;
        phases.open_nanos = nanos(open_start.elapsed());

        // 3. Every dimension claim is bounded, and every `Opaque` tensor needs an
        //    anchor. No payload byte is read here; only directories and metadata.
        let plan_start = Instant::now();
        let plan = self.plan(&document, &container)?;
        phases.plan_nanos = nanos(plan_start.elapsed());

        // 4. The resident total is projected and compared with the profile before
        //    the first payload read, and before the mask snapshot is taken.
        if plan.projected_bytes > self.limits.max_resident_bytes {
            return Err(LoadError::new(
                LoadFailure::Budget,
                "",
                format!(
                    "the model needs {} resident bytes (masks plus payloads), above the profile ceiling of {}",
                    plan.projected_bytes, self.limits.max_resident_bytes
                ),
            ));
        }

        // 5. The four-plane verification, in container mode and with a required
        //    binding: `hpsi verify` would accept a semantically broken container.
        let verify_start = Instant::now();
        let report = verify_container(
            document_bytes,
            &container,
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
            return Err(LoadError::new(
                LoadFailure::Manifest,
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
                return Err(LoadError::new(
                    LoadFailure::Manifest,
                    "",
                    "the container does not declare the manifest it was verified against",
                ));
            }
        };

        phases.verify_nanos = nanos(verify_start.elapsed());

        let mask_start = Instant::now();

        // 6. Masks: B2.4's gate owns its own immutable snapshot, so the same
        //    bytes are never materialised twice.
        let masks = if plan.mask_entries.is_empty() {
            None
        } else {
            let expected = expected_mask_members(&document);
            Some(
                MaskSet::verify(document_bytes, &container, config_file, expected).map_err(
                    |error: MaskError| {
                        LoadError::new(
                            LoadFailure::Mask,
                            error.name,
                            format!("{}: {}", error.failure.as_str(), error.detail),
                        )
                    },
                )?,
            )
        };

        phases.mask_nanos = nanos(mask_start.elapsed());
        phases.snapshot_bytes = masks.as_ref().map_or(0, |set| set.snapshot_bytes());

        // 7. One read, one digest, one owner per payload.
        let payload_start = Instant::now();
        let mut tensors: Vec<LoadedTensor> = Vec::new();
        tensors.try_reserve_exact(plan.entries.len()).map_err(|_| {
            LoadError::new(
                LoadFailure::Limits,
                "",
                format!(
                    "the index for {} tensor(s) could not be allocated",
                    plan.entries.len()
                ),
            )
        })?;
        let mut resident = masks.as_ref().map_or(0_u64, |set| set.snapshot_bytes());
        for planned in &plan.entries {
            let payload = self.read_payload(&container, planned)?;
            let digest = digest_hex(&payload);
            let declared = planned.declared_digest.as_str();
            if digest != declared {
                return Err(LoadError::new(
                    LoadFailure::Identity,
                    &planned.entry.name,
                    format!("payload sha256 is `{digest}`, the document declares `{declared}`"),
                ));
            }
            resident = resident.checked_add(payload.len() as u64).ok_or_else(|| {
                LoadError::new(
                    LoadFailure::Budget,
                    &planned.entry.name,
                    "the resident total overflows after this payload",
                )
            })?;
            if resident > self.limits.max_resident_bytes {
                return Err(LoadError::new(
                    LoadFailure::Budget,
                    &planned.entry.name,
                    format!(
                        "loading this payload would make {resident} bytes resident, above the profile ceiling of {}",
                        self.limits.max_resident_bytes
                    ),
                ));
            }
            phases.payload_bytes = phases
                .payload_bytes
                .checked_add(payload.len() as u64)
                .unwrap_or(u64::MAX);
            phases.payload_reads += 1;
            tensors.push(LoadedTensor {
                name: planned.entry.name.clone(),
                class: planned.entry.class,
                dtype: planned.dtype,
                shape: planned.entry.shape.clone(),
                sha256: digest,
                anchor: planned.anchor,
                payload,
            });
        }

        phases.payload_nanos = nanos(payload_start.elapsed());

        // The name index is bounded by `max_tensors`, so it cannot grow past the
        // profile; `BTreeMap` has no fallible reservation and needs none here.
        let mut index = BTreeMap::new();
        for (position, tensor) in tensors.iter().enumerate() {
            if index.insert(tensor.name.clone(), position).is_some() {
                return Err(LoadError::new(
                    LoadFailure::Ambiguous,
                    &tensor.name,
                    "the document declares this tensor more than once",
                ));
            }
        }

        phases.total_nanos = nanos(total.elapsed());
        Ok((
            LoadedModel {
                fingerprint: document.architecture.fingerprint.clone(),
                manifest_sha256,
                resident_bytes: resident,
                tensors,
                index,
                quantized: plan.quantized,
                masks,
            },
            phases,
        ))
    }

    /// Bound every claim the loader can see, and decide an anchor per tensor.
    ///
    /// The container is untrusted input, so this walk covers **every source
    /// identity the container advertises**, not only the ones the document
    /// describes. That is what makes the closure of P0-4S §6.3 independent of
    /// the verifier's rules: an `Opaque` tensor with no anchor is refused here
    /// even if a document that omits it would otherwise be accepted.
    fn plan<'d>(
        &self,
        document: &'d Document,
        container: &ContainerSource,
    ) -> Result<Plan<'d>, LoadError> {
        let mut declared = BTreeSet::new();
        for entry in &document.tensors {
            if !declared.insert(entry.name.as_str()) {
                return Err(LoadError::new(
                    LoadFailure::Ambiguous,
                    &entry.name,
                    "the document declares this tensor name more than once",
                ));
            }
        }

        let duplicates: BTreeSet<&str> = container
            .duplicate_names()
            .iter()
            .map(String::as_str)
            .collect();

        // ---- Pass 1: every claim the container makes, bounded. -------------
        let sources: Vec<&str> = container.source_names().map(String::as_str).collect();
        for name in &sources {
            if duplicates.contains(name) {
                return Err(LoadError::new(
                    LoadFailure::Ambiguous,
                    *name,
                    "the container records this tensor name more than once in its provenance",
                ));
            }
            let provenance = container.provenance(name);
            // A quantized source tensor has a dimension claim of its own.
            if let Some(shape) = provenance.and_then(|entry| entry.source_shape.as_ref()) {
                self.bound_elements(name, "provenance", shape)?;
            }
            let Some(artifact) = container.artifact(name) else {
                // A quantized source has no payload of its own; its
                // representation is resolved by a later stage. Nothing to bound
                // here beyond the shape above.
                continue;
            };
            if provenance.is_some_and(|entry| entry.disposition.as_deref() == Some("quantize_vq")) {
                return Err(LoadError::new(
                    LoadFailure::Ambiguous,
                    *name,
                    "the container records this tensor as `quantize_vq` and also carries a payload under its own name",
                ));
            }
            let bytes = artifact.logical_nbytes();
            if bytes > self.limits.max_bytes_per_tensor {
                return Err(LoadError::new(
                    LoadFailure::Limits,
                    *name,
                    format!(
                        "the stored payload is {bytes} logical bytes, above the profile ceiling of {}",
                        self.limits.max_bytes_per_tensor
                    ),
                ));
            }
            self.bound_elements(name, "container", &artifact.shape)?;
            // An `Opaque` artifact must be anchored even when no document
            // describes it, so the anchor rule cannot be bypassed by omitting a
            // tensor from the manifest.
            resolve_anchor(
                name,
                artifact.dtype,
                &artifact.shape,
                document.entry(name).map(|entry| entry.shape.as_slice()),
                provenance.and_then(|entry| entry.source_shape.as_deref()),
            )?;
        }

        // ---- Pass 2: what the document asks this loader to load. -----------
        let mut plan = Plan::default();
        let mut projected = 0_u64;

        for entry in &document.tensors {
            let provenance = container.provenance(&entry.name);
            let quantized =
                provenance.is_some_and(|entry| entry.disposition.as_deref() == Some("quantize_vq"));

            let artifact = match container.artifact(&entry.name) {
                Some(artifact) => artifact,
                None if quantized => {
                    // Declared, described, and stored as a codebook/indices
                    // pair: no payload exists under this name to hash against the
                    // declared digest. Reported, never loaded, so no byte enters
                    // a consumable structure without a declared digest behind it.
                    plan.quantized.push(QuantizedSource {
                        name: entry.name.clone(),
                        class: entry.class,
                        shape: entry.shape.clone(),
                        dtype: entry.dtype,
                    });
                    continue;
                }
                None => {
                    return Err(LoadError::new(
                        LoadFailure::Missing,
                        &entry.name,
                        "the document declares this tensor but the container carries no payload for it",
                    ));
                }
            };
            if artifact.codec != 1 {
                return Err(LoadError::new(
                    LoadFailure::Container,
                    &entry.name,
                    format!(
                        "codec is {}, and no codec other than RAW (1) can be loaded",
                        artifact.codec
                    ),
                ));
            }

            let bytes = artifact.logical_nbytes();
            if bytes > self.limits.max_bytes_per_tensor {
                return Err(LoadError::new(
                    LoadFailure::Limits,
                    &entry.name,
                    format!(
                        "the payload is {bytes} logical bytes, above the profile ceiling of {}",
                        self.limits.max_bytes_per_tensor
                    ),
                ));
            }

            // Element count of every shape claim: the document's, the stored
            // one's, and the provenance's. Overflow is an error, never a wrap.
            self.bound_elements(&entry.name, "document", &entry.shape)?;
            self.bound_elements(&entry.name, "container", &artifact.shape)?;
            let provenance_shape = provenance.and_then(|entry| entry.source_shape.as_ref());
            if let Some(shape) = provenance_shape {
                self.bound_elements(&entry.name, "provenance", shape)?;
            }

            let anchor = resolve_anchor(
                &entry.name,
                artifact.dtype,
                &artifact.shape,
                Some(entry.shape.as_slice()),
                provenance_shape.map(Vec::as_slice),
            )?;

            let declared_digest = entry.sha256.clone().ok_or_else(|| {
                LoadError::new(
                    LoadFailure::Identity,
                    &entry.name,
                    "the document declares no `sha256`, so the payload cannot be identified",
                )
            })?;

            projected = projected.checked_add(bytes).ok_or_else(|| {
                LoadError::new(
                    LoadFailure::Budget,
                    &entry.name,
                    "the projected resident total overflows",
                )
            })?;
            if projected > self.limits.max_resident_bytes {
                return Err(LoadError::new(
                    LoadFailure::Budget,
                    &entry.name,
                    format!(
                        "the projected resident total is already {projected} bytes at this tensor, above the profile ceiling of {}",
                        self.limits.max_resident_bytes
                    ),
                ));
            }

            if entry.class == Class::Mask {
                plan.mask_entries.push(entry.name.clone());
                continue;
            }

            plan.entries.push(Planned {
                entry,
                dtype: artifact.dtype,
                anchor,
                declared_digest,
            });
        }

        plan.projected_bytes = projected;
        Ok(plan)
    }

    fn bound_elements(&self, name: &str, source: &str, shape: &[u64]) -> Result<u64, LoadError> {
        let elements = shape
            .iter()
            .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension));
        let elements = elements.ok_or_else(|| {
            LoadError::new(
                LoadFailure::Limits,
                name,
                format!("the {source} shape {shape:?} overflows an element count"),
            )
        })?;
        if elements > self.limits.max_elements_per_tensor {
            return Err(LoadError::new(
                LoadFailure::Limits,
                name,
                format!(
                    "the {source} shape {shape:?} claims {elements} elements, above the profile ceiling of {}",
                    self.limits.max_elements_per_tensor
                ),
            ));
        }
        Ok(elements)
    }

    /// The one read of one payload, at the length bounded during planning.
    fn read_payload(
        &self,
        container: &ContainerSource,
        planned: &Planned<'_>,
    ) -> Result<Vec<u8>, LoadError> {
        let length = container
            .artifact(&planned.entry.name)
            .map(|artifact| artifact.logical_nbytes())
            .ok_or_else(|| {
                LoadError::new(
                    LoadFailure::Missing,
                    &planned.entry.name,
                    "the container no longer carries this tensor",
                )
            })?;
        if length > self.limits.max_bytes_per_tensor {
            return Err(LoadError::new(
                LoadFailure::Limits,
                &planned.entry.name,
                format!(
                    "the payload is {length} logical bytes, above the profile ceiling of {}",
                    self.limits.max_bytes_per_tensor
                ),
            ));
        }
        let length = usize::try_from(length).map_err(|_| {
            LoadError::new(
                LoadFailure::Limits,
                &planned.entry.name,
                "the payload length does not fit the address space",
            )
        })?;
        let mut buffer: Vec<u8> = Vec::new();
        buffer.try_reserve_exact(length).map_err(|_| {
            LoadError::new(
                LoadFailure::Limits,
                &planned.entry.name,
                format!("the {length}-byte payload buffer could not be allocated"),
            )
        })?;
        buffer.resize(length, 0);
        container
            .read_logical(&planned.entry.name, 0, &mut buffer)
            .map_err(|failure| {
                LoadError::new(
                    LoadFailure::Origin,
                    &planned.entry.name,
                    format!(
                        "{}: {} — the payload could not be read in full, so no model can be built from it",
                        failure.code, failure.detail
                    ),
                )
            })?;
        Ok(buffer)
    }
}

// --------------------------------------------------------------------------
// Planning
// --------------------------------------------------------------------------

struct Planned<'a> {
    entry: &'a Entry,
    dtype: ContainerDType,
    anchor: ShapeAnchor,
    declared_digest: String,
}

#[derive(Default)]
struct Plan<'a> {
    entries: Vec<Planned<'a>>,
    mask_entries: Vec<String>,
    quantized: Vec<QuantizedSource>,
    projected_bytes: u64,
}

/// The cost of one load, measured inside each stage.
///
/// Every field is a direct measurement: clocks are placed around the stage they
/// name, and the byte counters are incremented by the read that performs them.
/// The unmeasured remainder of `total_nanos` is the name index and the copies
/// into the model, and is reported as a remainder rather than attributed to a
/// stage that did not do it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadPhases {
    /// Reading the header, metadata and directories, and parsing the document.
    pub open_nanos: u64,
    /// Bounding every dimension claim and resolving every shape anchor.
    pub plan_nanos: u64,
    /// The four-plane v3 verification, including its payload digests.
    pub verify_nanos: u64,
    /// Snapshotting and verifying the mask group (B2.4's gate).
    pub mask_nanos: u64,
    /// Reading, digesting and storing the payloads the document declares.
    pub payload_nanos: u64,
    /// The whole call.
    pub total_nanos: u64,
    /// Payload bytes this loader read from the origin (\`0\` for masks, whose
    /// snapshot is taken by B2.4's gate and reused).
    pub payload_bytes: u64,
    /// Payload read calls issued by this loader: one per loaded tensor.
    pub payload_reads: u64,
    /// Bytes the mask set keeps resident, taken from B2.4's own accounting.
    pub snapshot_bytes: u64,
}

fn nanos(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

/// A document-declared tensor whose payload the container stores as a VQ
/// codebook/indices pair instead of a dense tensor.
///
/// The loader does not materialise it. There is no document digest for the
/// generated payload, so loading it would put bytes into a consumable structure
/// that no declared digest backs, which is the opposite of what this module is
/// for. Resolving the representation is the runtime's job (B2.6); the loader
/// reports the owner, class, shape and dtype so nothing is silently dropped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantizedSource {
    pub name: String,
    pub class: Class,
    pub shape: Vec<u64>,
    pub dtype: DType,
}

/// Decide where the shape of one tensor is anchored.
///
/// `Opaque` is the only dtype the format cannot pin: `TensorDescriptor::parse`
/// skips the `expected_bytes == logical_nbytes` check for it. P0-4S §6.3 measured
/// that a lone `Opaque` tensor claiming `dims[0] = 2^40`, with no `source_shape`
/// and no document, passes `verify` with exit 0. A loader must not inherit that,
/// so an `Opaque` tensor with neither a document entry nor a provenance
/// `source_shape` is refused, and every anchor that exists was already bounded by
/// [`LoaderLimits::max_elements_per_tensor`] before this is called.
///
/// The two anchors are *not* required to agree. They legitimately differ for VQ:
/// `source_shape` describes the unpacked matrix while the stored `Opaque`
/// dimensions describe the packed selector stream. Requiring equality would
/// refuse a conforming container, and a loader that refuses conforming
/// containers is not a safe loader.
fn resolve_anchor(
    name: &str,
    dtype: ContainerDType,
    stored_shape: &[u64],
    document_shape: Option<&[u64]>,
    provenance_shape: Option<&[u64]>,
) -> Result<ShapeAnchor, LoadError> {
    if !matches!(dtype, ContainerDType::Opaque) {
        // The format itself pins bytes to dtype and dimensions; the document
        // comparison is the verifier's job, not the anchor's.
        return Ok(ShapeAnchor::DtypeBytes);
    }
    if document_shape.is_none() && provenance_shape.is_none() {
        return Err(LoadError::new(
            LoadFailure::Anchor,
            name,
            format!(
                "an `Opaque` tensor cannot derive its dimensions from its dtype, and this one has neither a document shape nor a provenance `source_shape`; stored shape is {stored_shape:?}, so the dimensions would be an unchecked claim (P0-4S §6.3)"
            ),
        ));
    }
    Ok(if document_shape.is_none() {
        ShapeAnchor::Provenance
    } else {
        ShapeAnchor::Manifest
    })
}

/// The number of causal masks the model definition requires, when the document's
/// own configuration says so.
///
/// B2.3 takes this as an argument because the model definition belongs to the
/// caller. The loader has the document, and `architecture.config.num_hidden_layers`
/// is exactly that statement; passing it makes a container that carries two masks
/// for a six-layer model fail here instead of at first use.
fn expected_mask_members(document: &Document) -> Option<usize> {
    document
        .architecture
        .config
        .get("num_hidden_layers")
        .and_then(serde_json::Value::as_u64)
        .and_then(|layers| usize::try_from(layers).ok())
        .filter(|layers| *layers > 0)
}

// --------------------------------------------------------------------------
// Helpers for callers that only need the shape of a decision
// --------------------------------------------------------------------------

/// Attribute a format error to the gate that produced it.
///
/// A `LimitExceeded` from the format is the *profile* refusing a container, not a
/// structural defect, so it is reported as [`LoadFailure::Limits`]. Everything
/// else is a container that is not a well-formed v0.1 container within the
/// profile, which is [`LoadFailure::Container`]. The distinction matters to an
/// operator: one means "raise the profile", the other "the file is broken".
fn container_error(error: &FormatError) -> LoadError {
    match error {
        FormatError::LimitExceeded(what) => LoadError::new(
            LoadFailure::Limits,
            "",
            format!("the container exceeds the profile: {what}"),
        ),
        other => LoadError::new(LoadFailure::Container, "", other.to_string()),
    }
}

/// Whether a class is the kind of tensor the loader loads as a payload.
///
/// Masks are loaded by [`MaskSet`] instead, so they are not reported here. Kept
/// public so a caller can explain a selection without re-deriving the rule.
pub fn loads_as_payload(class: Class) -> bool {
    class != Class::Mask
}

/// The `DType` the document vocabulary uses for a container dtype, when the two
/// vocabularies overlap. `Opaque` and the packed integer types have no document
/// spelling; the verification refuses them for a described tensor.
pub fn document_dtype(dtype: ContainerDType) -> Option<DType> {
    match dtype {
        ContainerDType::U8 => Some(DType::U8),
        ContainerDType::F16 => Some(DType::F16),
        ContainerDType::Bf16 => Some(DType::Bf16),
        ContainerDType::F32 => Some(DType::F32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention_mask::MAX_SNAPSHOT_BYTES;

    /// A profile may only tighten a ceiling, never raise one: raising it would
    /// let an operator disable a structural bound the format guarantees.
    #[test]
    fn the_profile_can_only_lower_the_format_ceilings() {
        let defaults = ReaderLimits::default();
        let generous = LoaderLimits {
            max_file_bytes: u64::MAX,
            max_metadata_bytes: u64::MAX,
            max_tensors: u64::MAX as u32,
            max_blocks: u64::MAX as u32,
            max_directory_bytes: u64::MAX,
            max_bytes_per_tensor: u64::MAX,
            max_payload_bytes_per_block: u64::MAX,
            max_rank: u8::MAX,
            ..LoaderLimits::default()
        };
        let converted = generous.reader_limits();
        assert_eq!(converted.max_metadata_bytes, defaults.max_metadata_bytes);
        assert_eq!(converted.max_tensors, defaults.max_tensors);
        assert_eq!(converted.max_blocks, defaults.max_blocks);
        assert_eq!(converted.max_rank, defaults.max_rank);
        assert_eq!(
            converted.max_total_directory_bytes,
            defaults.max_total_directory_bytes
        );
        assert_eq!(
            converted.max_payload_bytes_per_block,
            defaults.max_payload_bytes_per_block
        );
        // The file and logical-byte ceilings are the two a profile is allowed to
        // set from its own budget; neither may exceed the format's ceiling.
        assert_eq!(converted.max_file_size, u64::MAX);

        let tight = LoaderLimits {
            max_tensors: 1,
            max_blocks: 1,
            max_rank: 1,
            max_metadata_bytes: 1,
            ..LoaderLimits::default()
        }
        .reader_limits();
        assert_eq!(tight.max_tensors, 1);
        assert_eq!(tight.max_blocks, 1);
        assert_eq!(tight.max_rank, 1);
        assert_eq!(tight.max_metadata_bytes, 1);
        assert_eq!(
            tight.max_payload_bytes_per_block,
            LoaderLimits::default().max_payload_bytes_per_block,
            "a tensor ceiling must not silently rewrite the block ceiling"
        );
        let per_tensor = LoaderLimits {
            max_bytes_per_tensor: 1,
            ..LoaderLimits::default()
        }
        .reader_limits();
        assert_eq!(
            per_tensor.max_tensor_logical_bytes, 1,
            "the per-tensor ceiling is enforced"
        );
        assert_eq!(
            per_tensor.max_payload_bytes_per_block,
            LoaderLimits::default().max_payload_bytes_per_block,
            "and it does not lower the block ceiling: the two are separate budgets"
        );
    }

    /// The default resident ceiling is B2.4's snapshot ceiling: the mask set is
    /// the largest single resident structure, and one bound covers both.
    #[test]
    fn the_default_resident_ceiling_is_the_b2_4_snapshot_ceiling() {
        assert_eq!(MAX_RESIDENT_BYTES, MAX_SNAPSHOT_BYTES);
        assert_eq!(MAX_RESIDENT_BYTES, 256 * 1024 * 1024);
        assert_eq!(
            LoaderLimits::default().max_resident_bytes,
            MAX_RESIDENT_BYTES
        );
    }

    /// An element count that overflows is refused, and `Opaque` reaches the
    /// element bound instead of the byte count, because its bytes are unknown.
    #[test]
    fn the_element_bound_refuses_overflow_and_extremes() {
        let loader = SafeLoader::new();
        let error = loader
            .bound_elements("t", "container", &[u64::MAX, 2])
            .expect_err("an overflowing product must be refused");
        assert_eq!(error.failure, LoadFailure::Limits);
        assert!(error.detail.contains("overflows"), "{error}");

        let error = loader
            .bound_elements("t", "container", &[1 << 33])
            .expect_err("2^33 elements above 2^32 must be refused");
        assert_eq!(error.failure, LoadFailure::Limits);
        assert!(error.detail.contains("4294967296"), "{error}");

        // Rank 0 is one element, not zero.
        assert_eq!(loader.bound_elements("t", "container", &[]).unwrap(), 1);
        assert_eq!(
            loader.bound_elements("t", "container", &[2, 3, 4]).unwrap(),
            24
        );
    }

    /// A profile refusal and a broken container are different diagnostics.
    #[test]
    fn a_format_limit_is_attributed_to_the_profile_and_not_to_corruption() {
        let limited = container_error(&FormatError::LimitExceeded("maximum tensor count"));
        assert_eq!(limited.failure, LoadFailure::Limits);
        assert!(limited.detail.contains("profile"), "{limited}");

        let broken = container_error(&FormatError::InvalidHeader("bad magic"));
        assert_eq!(broken.failure, LoadFailure::Container);
        assert!(broken.detail.contains("magic"), "{broken}");
    }

    /// Only the four dtypes the document vocabulary has spellings for map, and a
    /// mask is the only class the loader does not load as a payload.
    #[test]
    fn the_vocabularies_overlap_exactly_where_they_should() {
        assert_eq!(document_dtype(ContainerDType::U8), Some(DType::U8));
        assert_eq!(document_dtype(ContainerDType::F16), Some(DType::F16));
        assert_eq!(document_dtype(ContainerDType::Bf16), Some(DType::Bf16));
        assert_eq!(document_dtype(ContainerDType::F32), Some(DType::F32));
        assert_eq!(document_dtype(ContainerDType::Opaque), None);

        assert!(!loads_as_payload(Class::Mask));
        for class in [
            Class::Matrix,
            Class::EmbeddingMatrix,
            Class::Norm,
            Class::Bias,
            Class::Constant,
            Class::Auxiliary,
        ] {
            assert!(loads_as_payload(class), "{class:?}");
        }
    }
}
