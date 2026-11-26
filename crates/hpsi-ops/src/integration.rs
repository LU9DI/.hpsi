//! B2.6 — experimental vertical integration over a real GPT-NeoX checkpoint.
//!
//! **This module is not a runtime, not a model support claim and not a product
//! path.** It exists to answer one question with evidence: can the components
//! finished in B2.1–B2.5 be made to operate together on the pinned
//! `EleutherAI/pythia-70m-deduped` container, and where exactly do they stop
//! working together? The answer is recorded in
//! `docs/audits/2026-11-20-hpsi-b26-experimental-integration.md`.
//!
//! # The path, and the order of its gates
//!
//! [`ExperimentalIntegration::open_source`] runs, in this order, and reads no
//! container byte before step 5:
//!
//! 1. **The document is bounded and parsed** by the v3 parser, so a malformed
//!    document is a `Document` failure and not a later mystery.
//! 2. **Checkpoint identity is read from the document and compared with what the
//!    caller requires**: model id, revision, architecture class, model type,
//!    fingerprint, and the digest of the configuration bytes. A checkpoint that is
//!    not the one asked for is refused here, before the container is opened. The
//!    mission pins `EleutherAI/pythia-70m-deduped` at revision `e93a9fa…`; that
//!    pin lives in the caller's [`CheckpointExpectation`], never in this module.
//! 3. **The container is bounded before it is read** ([`IntegrationLimits`]), and
//!    a file path is materialised into exactly one immutable in-memory buffer.
//! 4. **(path entry only)** the loader's own profile refuses an oversized file
//!    while its header is parsed.
//! 5. **B2.5's [`SafeLoader`] loads the model**: v3 four-plane verification with a
//!    required binding, one read per payload, one digest, one owner, and B2.4's
//!    immutable mask snapshot.
//! 6. **The embedding binding is resolved and validated** against the same
//!    immutable bytes (see [`EmbeddingBinding`]), and a [`LookupExecutor`] is
//!    constructed once to prove the pair is actually consumable. A pair that the
//!    executor would refuse is refused here, so no `ExperimentalIntegration` value
//!    exists for a container whose embedding cannot be read.
//!
//! Only then is the value assembled. There is no partially built integration: on
//! any failure `open` returns `Err` and everything it built is dropped.
//!
//! # What is integrated, exactly
//!
//! | Component | Integrated how | Consumed by |
//! | --- | --- | --- |
//! | v3 document + config | parsed, identity-compared, verified by the loader | loader, binding |
//! | `SafeLoader` (B2.5) | one call, profile-bounded | this module |
//! | `LoadedModel` payloads | owned, digest-matched, read only through the model | [`Self::model`] |
//! | `MaskSet` (B2.3/B2.4) | snapshot owned by the loader, consumed by row windows | [`Self::mask_row`] |
//! | B2.1 lookup kernel | `LookupExecutor::lookup_rows` over the embedding pair | [`Self::lookup_embeddings`] |
//!
//! # What is deliberately not integrated
//!
//! No `matvec`, no attention, no RoPE, no layer norm, no logits, no token
//! generation, no KV cache, no tied/untied resolution beyond recording what the
//! document states, and no VQ pair other than the input embedding. The other 25
//! quantized sources of Pythia-70M are bounded and reported by the loader and are
//! not consumed here: consuming them without an executor that knows which
//! question they answer would be a claim this phase cannot support.
//!
//! # Ownership and the origin
//!
//! The path is built so that both consumers — the loader and the VQ executor —
//! read the *same* bytes:
//!
//! * [`ExperimentalIntegration::open_path`] reads the file once into an
//!   `Arc<[u8]>` ([`hpsi_format::MemorySource`]) and hands clones of the same
//!   handle to the loader, to the binding and to every executor built afterwards.
//! * [`ExperimentalIntegration::open_source`] is the seam for a caller-provided
//!   source; ownership of immutability is then the caller's, and
//!   [`ExperimentalIntegration::snapshot`] says so instead of implying otherwise.
//!
//! With the memory path, overwriting the file on disk after `open` cannot change
//! what the loader validated or what the lookup decodes. That is a property of the
//! bytes being owned, not of a second check.
//!
//! # The container digest (G-9)
//!
//! Opening a container does **not** hash it. [`ExperimentalIntegration::container_digest`]
//! computes the SHA-256 of the owned buffer on request and caches it; nothing in
//! the document, the container or any gate compares that value, so it is not an
//! integrity guarantee and its absence is never evidence of validity. A
//! caller-provided source has no digest at all, because this module cannot vouch
//! for bytes it does not own.

use crate::activation::WeightOrientation;
use crate::attention_mask::{MaskError, MaskSet};
use crate::loader::{
    LoadError, LoadPhases, LoadedModel, LoaderLimits, SafeLoader, loads_as_payload,
};
use crate::manifest_v3::{Class, DType as DocumentDType, Document, Entry, parse};
use crate::orientation::{
    OrientationAssurance, OrientationError, TensorOrientationFacts, resolve_vq_lookup_pair,
};
use crate::sha256::digest_hex;
use crate::vq::{GROUP_SIZE, LookupExecutor, LookupLayout, VqError};
use hpsi_format::{DType as ContainerDType, MemorySource, ModelReader, RandomAccessSource};
use serde_json::Value;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::sync::OnceLock;
use std::time::Instant;

/// The input embedding table of a GPT-NeoX checkpoint. It is the one tensor this
/// phase consumes through the B2.1 kernel, because it is the one whose question
/// ("give me row `id`") the kernel answers without a runtime around it.
pub const EMBEDDING_TABLE: &str = "gpt_neox.embed_in.weight";

/// The output head, present only when the checkpoint does not tie it.
pub const OUTPUT_EMBEDDING: &str = "embed_out.weight";

/// Ceiling on one lookup's output buffer. 64 MiB is 32 768 Pythia rows of 512
/// `f32`, the largest batch this phase exercises. The bound exists because a
/// caller-supplied row count must never decide an allocation.
pub const MAX_LOOKUP_OUTPUT_BYTES: u64 = 64 * 1024 * 1024;

/// Ceiling on one lookup's row count, kept below the kernel's own 2^20 so the
/// integration refuses before the kernel has to. It is set so that a full batch of
/// Pythia's 512 columns lands exactly on [`MAX_LOOKUP_OUTPUT_BYTES`]; a wider table
/// is bounded by the byte ceiling instead.
pub const MAX_LOOKUP_ROWS: u32 = 1 << 15;

// --------------------------------------------------------------------------
// Limits
// --------------------------------------------------------------------------

/// The runtime profile of the experimental path.
///
/// The loader profile is the *same object* B2.5 uses, so every bound B2.5
/// established is inherited rather than re-derived. The three added fields bound
/// what this module allocates on its own: the container snapshot and the two
/// lookup buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegrationLimits {
    pub loader: LoaderLimits,
    /// Ceiling on the immutable container snapshot. Defaults to the loader's own
    /// file ceiling, because the snapshot is the file.
    pub max_container_bytes: u64,
    /// Ceiling on rows in one lookup call.
    pub max_lookup_rows: u32,
    /// Ceiling on the `f32` output buffer of one lookup call.
    pub max_lookup_output_bytes: u64,
}

impl Default for IntegrationLimits {
    fn default() -> Self {
        let loader = LoaderLimits::default();
        Self {
            max_container_bytes: loader.max_file_bytes,
            loader,
            max_lookup_rows: MAX_LOOKUP_ROWS,
            max_lookup_output_bytes: MAX_LOOKUP_OUTPUT_BYTES,
        }
    }
}

// --------------------------------------------------------------------------
// Errors
// --------------------------------------------------------------------------

/// Which gate of the experimental path refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntegrationFailure {
    /// The document is not a v3 document, or could not be read as one.
    Document,
    /// The checkpoint is not the one the caller requires.
    Identity,
    /// The container is not structurally a v0.1 container within the profile.
    Container,
    /// A [`IntegrationLimits`] or [`LoaderLimits`] budget refused.
    Limit,
    /// B2.5's loader refused; the loader's own category is in the detail.
    Load,
    /// The embedding source could not be resolved, contradicts the document, or
    /// is not the pair the kernel requires.
    Binding,
    /// The kernel refused a lookup that the binding had accepted.
    Lookup,
    /// A payload read failed at a gate this module owns.
    Source,
}

impl IntegrationFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Identity => "identity",
            Self::Container => "container",
            Self::Limit => "limit",
            Self::Load => "load",
            Self::Binding => "binding",
            Self::Lookup => "lookup",
            Self::Source => "source",
        }
    }
}

/// A refusal that names its gate, its subject and the quantity it refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntegrationError {
    pub failure: IntegrationFailure,
    pub subject: String,
    pub detail: String,
}

impl IntegrationError {
    fn new(
        failure: IntegrationFailure,
        subject: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        Self {
            failure,
            subject: subject.into(),
            detail: detail.into(),
        }
    }

    fn at(failure: IntegrationFailure, subject: &str, detail: impl fmt::Display) -> Self {
        Self::new(failure, subject, detail.to_string())
    }
}

impl fmt::Display for IntegrationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.subject.is_empty() {
            write!(formatter, "{}: {}", self.failure.as_str(), self.detail)
        } else {
            write!(
                formatter,
                "{}: `{}`: {}",
                self.failure.as_str(),
                self.subject,
                self.detail
            )
        }
    }
}

impl std::error::Error for IntegrationError {}

impl From<LoadError> for IntegrationError {
    fn from(error: LoadError) -> Self {
        Self::new(
            IntegrationFailure::Load,
            error.name,
            format!("{}: {}", error.failure.as_str(), error.detail),
        )
    }
}

// --------------------------------------------------------------------------
// Checkpoint identity
// --------------------------------------------------------------------------

/// What the caller requires the checkpoint to be.
///
/// The values are the caller's pin, not this module's: the audit report records
/// which values were used for B2.6, and a later phase can pin a different
/// revision without editing this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointExpectation {
    pub model_id: String,
    /// Full 40-hex-character revision, exactly as the v3 schema requires it.
    pub revision: String,
    pub fingerprint: String,
    pub class: String,
    pub model_type: String,
}

impl CheckpointExpectation {
    pub fn new(
        model_id: impl Into<String>,
        revision: impl Into<String>,
        fingerprint: impl Into<String>,
        class: impl Into<String>,
        model_type: impl Into<String>,
    ) -> Self {
        Self {
            model_id: model_id.into(),
            revision: revision.into(),
            fingerprint: fingerprint.into(),
            class: class.into(),
            model_type: model_type.into(),
        }
    }
}

/// The identity a document declares, read after the document was parsed.
///
/// `class`, `model_type`, `fingerprint`, `config_file` and `config` come from the
/// typed [`Document`]; `model.id`, `model.revision` and `model.license` are read
/// from the same bytes because the v3 `Document` validates them and does not keep
/// them. Reading them here is a second look at bytes that were already proven to
/// be a v3 document, not a second schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointIdentity {
    pub model_id: String,
    pub revision: String,
    pub license: String,
    pub fingerprint: String,
    pub class: String,
    pub model_type: String,
    pub config_path: String,
    pub config_bytes: u64,
    /// SHA-256 of the configuration bytes the caller supplied, which must equal
    /// the digest the document declares for its own config file.
    pub config_sha256: String,
    /// `architecture.config.tie_word_embeddings`, when the config states it.
    pub tie_word_embeddings: Option<bool>,
    pub hidden_size: Option<u64>,
    pub num_hidden_layers: Option<u64>,
    pub vocab_size: Option<u64>,
}

impl CheckpointIdentity {
    /// Read and cross-check the identity of a document this caller is about to
    /// load, against the configuration bytes it will pass to the verifier.
    pub fn read(
        document_bytes: &[u8],
        document: &Document,
        config_bytes: &[u8],
        limits: &IntegrationLimits,
    ) -> Result<Self, IntegrationError> {
        if document_bytes.len() as u64 > limits.loader.max_manifest_bytes {
            return Err(IntegrationError::new(
                IntegrationFailure::Limit,
                "",
                format!(
                    "the document is {} bytes, above the profile ceiling of {}",
                    document_bytes.len(),
                    limits.loader.max_manifest_bytes
                ),
            ));
        }
        let root: Value = serde_json::from_slice(document_bytes).map_err(|error| {
            IntegrationError::new(
                IntegrationFailure::Document,
                "",
                format!("the document is not valid JSON: {error}"),
            )
        })?;
        let model = root.get("model").ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Document,
                "",
                "the document has no `model` block",
            )
        })?;

        let config_file = &document.architecture.config_file;
        let config_sha256 = digest_hex(config_bytes);
        if config_bytes.len() as u64 != config_file.bytes {
            return Err(IntegrationError::new(
                IntegrationFailure::Identity,
                &config_file.path,
                format!(
                    "the configuration supplied is {} bytes, the document declares {}",
                    config_bytes.len(),
                    config_file.bytes
                ),
            ));
        }
        if config_sha256 != config_file.sha256 {
            return Err(IntegrationError::new(
                IntegrationFailure::Identity,
                &config_file.path,
                format!(
                    "the configuration supplied hashes to `{config_sha256}`, the document declares `{}`",
                    config_file.sha256
                ),
            ));
        }

        let config = &document.architecture.config;
        Ok(Self {
            model_id: text(model, "id", "model.id")?,
            revision: text(model, "revision", "model.revision")?,
            license: text(model, "license", "model.license")?,
            fingerprint: document.architecture.fingerprint.clone(),
            class: document.architecture.class.clone(),
            model_type: document.architecture.model_type.clone(),
            config_path: config_file.path.clone(),
            config_bytes: config_file.bytes,
            config_sha256,
            tie_word_embeddings: config.get("tie_word_embeddings").and_then(Value::as_bool),
            hidden_size: count(config, "hidden_size"),
            num_hidden_layers: count(config, "num_hidden_layers"),
            vocab_size: count(config, "vocab_size"),
        })
    }

    /// Refuse a document that is not the checkpoint the caller pinned.
    ///
    /// Every field is compared exactly. There is no normalisation, no
    /// case-folding and no prefix match: a checkpoint identity is an identity.
    pub fn require(&self, expectation: &CheckpointExpectation) -> Result<(), IntegrationError> {
        let checks = [
            ("model.id", &self.model_id, &expectation.model_id),
            ("model.revision", &self.revision, &expectation.revision),
            (
                "architecture.fingerprint",
                &self.fingerprint,
                &expectation.fingerprint,
            ),
            ("architecture.class", &self.class, &expectation.class),
            (
                "architecture.model_type",
                &self.model_type,
                &expectation.model_type,
            ),
        ];
        for (field, observed, expected) in checks {
            if observed != expected {
                return Err(IntegrationError::new(
                    IntegrationFailure::Identity,
                    "",
                    format!(
                        "`{field}` is `{observed}`, the caller requires `{expected}`; this is not the pinned checkpoint"
                    ),
                ));
            }
        }
        Ok(())
    }
}

fn text(object: &Value, key: &str, label: &str) -> Result<String, IntegrationError> {
    object
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Document,
                "",
                format!("`{label}` is missing or is not a string"),
            )
        })
}

fn count(object: &Value, key: &str) -> Option<u64> {
    object.get(key).and_then(Value::as_u64)
}

// --------------------------------------------------------------------------
// The embedding binding
// --------------------------------------------------------------------------

/// What proves that the input embedding table is the table the kernel may read.
///
/// The binding is the meeting point of five independent statements:
///
/// 1. the **document** says the tensor is an `embedding_matrix`, that its shape is
///    `[rows, cols]`, that its role is `embedding_table` and that it indexes axis
///    0 (see [`Entry`]);
/// 2. the **container provenance** says the tensor is `quantize_vq` with the same
///    `source_shape` and the same logical shape (read through
///    the audited pair resolver, which also validates the pair's physical consistency);
/// 3. the **physical pair** has a codebook of `[k, 16, 8]` `f32` and an `Opaque`
///    selector stream of exactly the bytes the kernel row-addresses, computed by
///    the crate's single selector arithmetic
///    ([`crate::orientation::index_payload_bytes`]); a row whose selector count is
///    odd has no byte-aligned start, so such a table is not representable at all;
/// 4. **content identity**: the SHA-256 of both payloads, recomputed here over the
///    bytes the kernel will read, so the report can name what was consumed; the
///    document's own digest for the logical tensor is recorded beside it as the
///    *declared* source identity, and is never presented as the pair's digest;
/// 5. the **kernel's own constructor**, which re-validates descriptors, row
///    alignment and the block partition against the resolved layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingBinding {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub codebook_count: usize,
    pub codebook_tensor_id: u32,
    pub indices_tensor_id: u32,
    pub codebook_bytes: u64,
    pub indices_bytes: u64,
    pub codebook_sha256: String,
    pub indices_sha256: String,
    /// The digest the *document* declares for the logical (dense) tensor. It is a
    /// declared source identity, recomputed by nobody in this path.
    pub declared_source_sha256: Option<String>,
    pub document_dtype: DocumentDType,
    /// Orientation as the container records it. `linear_out_in` here means the
    /// stored row index is the output/token index, which is what a lookup
    /// addresses.
    pub orientation: WeightOrientation,
    /// How well that orientation was established by the resolver, without the
    /// document. The document's role and axis are checked separately below and
    /// are what this phase relies on.
    pub orientation_assurance: OrientationAssurance,
    /// `architecture.config.vocab_size`, when the config states it. The row count
    /// is compared against it: a transposed table has the same selector byte count
    /// (the product `rows × cols` is symmetric), so only the configuration fixes
    /// the two dimensions independently.
    pub config_vocab_size: Option<u64>,
    /// `architecture.config.hidden_size`, when the config states it.
    pub config_hidden_size: Option<u64>,
}

impl EmbeddingBinding {
    /// Rebuild the lookup descriptor for this verified pair.
    ///
    /// Crate-private: the public lookup path is [`ExperimentalIntegration::lookup_embeddings`];
    /// no method hands a layout, of either capability, to a consumer.
    pub(crate) fn lookup_layout(&self) -> LookupLayout {
        LookupLayout::new(
            self.codebook_tensor_id,
            self.indices_tensor_id,
            self.rows,
            self.cols,
            self.codebook_count,
        )
    }

    /// Bytes one decoded row occupies in an `f32` output buffer.
    pub fn row_bytes(&self) -> u64 {
        (self.cols as u64).saturating_mul(4)
    }

    fn verify(
        reader: &ModelReader,
        document: &Document,
        identity: &CheckpointIdentity,
        name: &str,
        limits: &IntegrationLimits,
    ) -> Result<Self, IntegrationError> {
        let entry = document.entry(name).ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Binding,
                name,
                "the document does not describe this tensor",
            )
        })?;
        require_table_entry(name, entry)?;

        // (2) provenance + physical consistency, from the audited pair resolver.
        // The architectural confirmation is supplied by the document below, which
        // is why the pair resolver does not require it here; the resolver has no v3
        // bridge, and its projection role gate does not apply to a table this
        // binding has already identified as an embedding table (audit §7, G-2).
        let pair = resolve_vq_lookup_pair(reader, name).map_err(|error: OrientationError| {
            IntegrationError::new(
                IntegrationFailure::Binding,
                name,
                format!(
                    "the VQ layout could not be resolved from the container's provenance: {error}"
                ),
            )
        })?;
        let facts = &pair.facts;
        require_quantized(name, facts)?;
        require_shapes_agree(name, entry, facts)?;
        require_lookup_orientation(name, facts)?;

        let layout = &pair;
        if layout.rows as u64 != entry.shape[0] || layout.cols as u64 != entry.shape[1] {
            return Err(IntegrationError::new(
                IntegrationFailure::Binding,
                name,
                format!(
                    "the resolved layout is {}x{}, the document declares {:?}",
                    layout.rows, layout.cols, entry.shape
                ),
            ));
        }

        // (3a) the selector arithmetic: `rows × cols` is what the packed stream
        //      fixes, and it is symmetric, so this refuses a shape the pair cannot
        //      encode but does not by itself distinguish a transposed reading.
        //      The rule is the kernel's own, row-shaped one, not a second reading
        //      of the packing: a table the kernel cannot row-address is refused
        //      here instead of after 1.6 MB have been read for an executor that
        //      refuses. `[rows, 8]` at one codebook is exactly that case.
        let expected_indices = selector_bytes(layout.rows, layout.cols, layout.codebook_count)
            .ok_or_else(|| {
                IntegrationError::new(
                    IntegrationFailure::Binding,
                    name,
                    format!(
                        "a {0}x{1} table with {2} codebook(s) has no row-addressable selector stream, so the lookup kernel cannot index it",
                        layout.rows, layout.cols, layout.codebook_count
                    ),
                )
            })?;
        // (3b) each dimension separately, from the model configuration. This is
        //      the only check in the path that is independent of both the document
        //      entry and the container provenance, and it is what makes a
        //      transposed layout a refusal instead of a silent reinterpretation.
        if let Some(vocab) = identity.vocab_size {
            if layout.rows as u64 != vocab {
                return Err(IntegrationError::new(
                    IntegrationFailure::Binding,
                    name,
                    format!(
                        "the table has {} rows and `config.vocab_size` is {vocab}; a transposed reading is not a lookup",
                        layout.rows
                    ),
                ));
            }
        }
        if let Some(hidden) = identity.hidden_size {
            if layout.cols as u64 != hidden {
                return Err(IntegrationError::new(
                    IntegrationFailure::Binding,
                    name,
                    format!(
                        "the table has {} columns and `config.hidden_size` is {hidden}; a transposed reading is not a lookup",
                        layout.cols
                    ),
                ));
            }
        }
        let codebook = reader
            .tensor(layout.codebook_tensor_id)
            .map_err(|error| IntegrationError::at(IntegrationFailure::Binding, name, error))?;
        let indices = reader
            .tensor(layout.indices_tensor_id)
            .map_err(|error| IntegrationError::at(IntegrationFailure::Binding, name, error))?;
        let expected_codebook_bytes = (GROUP_SIZE as u64)
            .checked_mul(16)
            .and_then(|values| values.checked_mul(layout.codebook_count as u64))
            .and_then(|values| values.checked_mul(4))
            .ok_or_else(|| {
                IntegrationError::new(
                    IntegrationFailure::Binding,
                    name,
                    "the codebook byte count overflows",
                )
            })?;
        if codebook.dtype != ContainerDType::F32
            || codebook.rank != 3
            || codebook.dimensions[..3] != [layout.codebook_count as u64, 16, GROUP_SIZE as u64]
            || codebook.logical_nbytes != expected_codebook_bytes
        {
            return Err(IntegrationError::new(
                IntegrationFailure::Binding,
                name,
                format!(
                    "the codebook descriptor is dtype={:?} rank={} dims={:?} bytes={}, and the layout needs F32 rank 3 dims {:?} bytes {expected_codebook_bytes}",
                    codebook.dtype,
                    codebook.rank,
                    &codebook.dimensions[..usize::from(codebook.rank)],
                    codebook.logical_nbytes,
                    [layout.codebook_count as u64, 16, GROUP_SIZE as u64]
                ),
            ));
        }
        if indices.dtype != ContainerDType::Opaque
            || indices.rank != 1
            || indices.dimensions[0] != expected_indices
            || indices.logical_nbytes != expected_indices
        {
            return Err(IntegrationError::new(
                IntegrationFailure::Binding,
                name,
                format!(
                    "the selector descriptor is dtype={:?} rank={} dims0={} bytes={}, and {}x{} with {} codebook(s) needs {expected_indices} bytes",
                    indices.dtype,
                    indices.rank,
                    indices.dimensions[0],
                    indices.logical_nbytes,
                    layout.rows,
                    layout.cols,
                    layout.codebook_count
                ),
            ));
        }

        // (4) content identity over the bytes the kernel consumes, bounded by the
        // loader profile before a buffer is allocated.
        let codebook_payload = read_payload(reader, codebook, limits)?;
        let indices_payload = read_payload(reader, indices, limits)?;
        if codebook_payload.len() as u64 != expected_codebook_bytes
            || indices_payload.len() as u64 != expected_indices
        {
            return Err(IntegrationError::new(
                IntegrationFailure::Binding,
                name,
                format!(
                    "the pair read back {} and {} bytes, the descriptors require {expected_codebook_bytes} and {expected_indices}",
                    codebook_payload.len(),
                    indices_payload.len()
                ),
            ));
        }

        Ok(Self {
            name: name.to_owned(),
            rows: layout.rows,
            cols: layout.cols,
            codebook_count: layout.codebook_count,
            codebook_tensor_id: layout.codebook_tensor_id,
            indices_tensor_id: layout.indices_tensor_id,
            codebook_bytes: codebook_payload.len() as u64,
            indices_bytes: indices_payload.len() as u64,
            codebook_sha256: digest_hex(&codebook_payload),
            indices_sha256: digest_hex(&indices_payload),
            declared_source_sha256: entry.sha256.clone(),
            document_dtype: entry.dtype,
            orientation: facts.declared.unwrap_or(WeightOrientation::LinearOutIn),
            orientation_assurance: facts.assurance,
            config_vocab_size: identity.vocab_size,
            config_hidden_size: identity.hidden_size,
        })
    }

    /// Re-read both payloads from the same source and compare the digests.
    ///
    /// The kernel reads blocks on demand; this method proves that the bytes it
    /// would read are the bytes the binding hashed, without trusting a previous
    /// read. With the memory path the bytes cannot differ; the check is what makes
    /// that a measurement rather than an assumption.
    pub fn confirm_digests(
        &self,
        reader: &ModelReader,
        limits: &IntegrationLimits,
    ) -> Result<(), IntegrationError> {
        let codebook = reader
            .tensor(self.codebook_tensor_id)
            .map_err(|error| IntegrationError::at(IntegrationFailure::Source, &self.name, error))?;
        let indices = reader
            .tensor(self.indices_tensor_id)
            .map_err(|error| IntegrationError::at(IntegrationFailure::Source, &self.name, error))?;
        let codebook = read_payload(reader, codebook, limits)?;
        let indices = read_payload(reader, indices, limits)?;
        let codebook_sha256 = digest_hex(&codebook);
        let indices_sha256 = digest_hex(&indices);
        if codebook_sha256 != self.codebook_sha256 || indices_sha256 != self.indices_sha256 {
            return Err(IntegrationError::new(
                IntegrationFailure::Source,
                &self.name,
                format!(
                    "the pair now hashes to `{codebook_sha256}`/`{indices_sha256}`, the binding recorded `{}`/`{}`",
                    self.codebook_sha256, self.indices_sha256
                ),
            ));
        }
        Ok(())
    }
}

fn require_table_entry(name: &str, entry: &Entry) -> Result<(), IntegrationError> {
    if entry.class != Class::EmbeddingMatrix {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            format!(
                "the document classifies this tensor as `{}`, not `embedding_matrix`",
                class_token(entry.class)
            ),
        ));
    }
    if !entry
        .tensor_role
        .iter()
        .any(|role| role == "embedding_table")
    {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            format!(
                "the document states roles {:?}, and a lookup needs `embedding_table`",
                entry.tensor_role
            ),
        ));
    }
    if entry.index_axis != Some(0) {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            format!(
                "the document states index_axis={:?}, and a row lookup addresses axis 0",
                entry.index_axis
            ),
        ));
    }
    if entry.dtype == DocumentDType::U8 {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            "the document declares U8 for a float embedding table",
        ));
    }
    if entry.sha256.is_none() {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            "the document declares no `sha256` for the logical tensor",
        ));
    }
    Ok(())
}

fn require_quantized(name: &str, facts: &TensorOrientationFacts) -> Result<(), IntegrationError> {
    if facts.disposition != "quantize_vq" {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            format!(
                "the container records disposition `{}`; a lookup kernel needs `quantize_vq`",
                facts.disposition
            ),
        ));
    }
    Ok(())
}

fn require_shapes_agree(
    name: &str,
    entry: &Entry,
    facts: &TensorOrientationFacts,
) -> Result<(), IntegrationError> {
    let declared = [entry.shape[0], entry.shape[1]];
    if entry.shape.len() != 2 {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            format!("the document shape {:?} is not rank 2", entry.shape),
        ));
    }
    if [facts.source_shape[0], facts.source_shape[1]] != declared {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            format!(
                "the container's source_shape {:?} differs from the document's {:?}",
                facts.source_shape, entry.shape
            ),
        ));
    }
    if facts.logical_shape != Some(declared) {
        return Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            format!(
                "the container's logical_shape {:?} differs from the document's {:?}",
                facts.logical_shape, entry.shape
            ),
        ));
    }
    Ok(())
}

fn require_lookup_orientation(
    name: &str,
    facts: &TensorOrientationFacts,
) -> Result<(), IntegrationError> {
    match facts.declared {
        Some(WeightOrientation::LinearOutIn) => Ok(()),
        Some(WeightOrientation::Conv1DInOut) => Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            "the container records `conv1d_in_out`; a row lookup addresses the stored row, and this phase does not transpose",
        )),
        None => Err(IntegrationError::new(
            IntegrationFailure::Binding,
            name,
            "the container records no orientation for the table",
        )),
    }
}

fn class_token(class: Class) -> &'static str {
    match class {
        Class::Matrix => "matrix",
        Class::EmbeddingMatrix => "embedding_matrix",
        Class::Norm => "norm",
        Class::Bias => "bias",
        Class::Mask => "mask",
        Class::Constant => "constant",
        Class::Auxiliary => "auxiliary",
    }
}

/// Packed selector bytes a `rows × cols` table with `k` codebooks must store.
///
/// This is the *kernel's* representability predicate, not only the format's
/// packing arithmetic: B2.1 addresses row `r` at `r * bytes_per_row`, so a row
/// whose selector count is odd has no byte-aligned start and cannot be looked up.
/// The arithmetic itself is the crate's single implementation
/// ([`crate::orientation::index_payload_bytes`], which the layout matrix and the
/// Python auditor also use); the `1..=4` codebook bound is the kernel's own and is
/// kept here so this predicate refuses exactly what `LookupExecutor::new` refuses.
fn selector_bytes(rows: usize, cols: usize, codebook_count: usize) -> Option<u64> {
    if !(1..=4).contains(&codebook_count) {
        return None;
    }
    crate::orientation::index_payload_bytes(rows as u64, cols as u64, codebook_count as u64)
}

/// Read one tensor's payload, bounded by the loader profile before allocating.
fn read_payload(
    reader: &ModelReader,
    descriptor: &hpsi_format::TensorDescriptor,
    limits: &IntegrationLimits,
) -> Result<Vec<u8>, IntegrationError> {
    let declared = descriptor.logical_nbytes;
    if declared > limits.loader.max_bytes_per_tensor {
        return Err(IntegrationError::new(
            IntegrationFailure::Limit,
            "",
            format!(
                "a payload of {declared} bytes is above the profile ceiling of {}",
                limits.loader.max_bytes_per_tensor
            ),
        ));
    }
    let length = usize::try_from(declared).map_err(|_| {
        IntegrationError::new(
            IntegrationFailure::Limit,
            "",
            "a payload length does not fit the address space",
        )
    })?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(length).map_err(|_| {
        IntegrationError::new(
            IntegrationFailure::Limit,
            "",
            format!("the {length}-byte payload buffer could not be allocated"),
        )
    })?;
    buffer.resize(length, 0);
    for block_id in 0..descriptor.block_count {
        let block = reader
            .block(descriptor.tensor_id, block_id)
            .map_err(|error| IntegrationError::at(IntegrationFailure::Source, "", error))?;
        let start = usize::try_from(block.logical_offset).map_err(|_| {
            IntegrationError::new(
                IntegrationFailure::Source,
                "",
                "a logical offset does not fit the address space",
            )
        })?;
        let end = start
            .checked_add(block.logical_length as usize)
            .ok_or_else(|| {
                IntegrationError::new(
                    IntegrationFailure::Source,
                    "",
                    "a logical range overflows the address space",
                )
            })?;
        let destination = buffer.get_mut(start..end).ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Source,
                "",
                format!("a block range {start}..{end} falls outside the declared payload"),
            )
        })?;
        reader
            .read_block_into(descriptor.tensor_id, block_id, destination)
            .map_err(|error| IntegrationError::at(IntegrationFailure::Source, "", error))?;
    }
    Ok(buffer)
}

// --------------------------------------------------------------------------
// The integration
// --------------------------------------------------------------------------

/// Where the container bytes this integration consumes came from.
///
/// A snapshot never carries a container digest. The digest is a separate,
/// optional fact about the bytes ([`ExperimentalIntegration::container_digest`]),
/// so a snapshot that was cloned or shared cannot carry a stale one and cannot
/// be read as proof that the bytes were hashed at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainerSnapshot {
    /// Read once by this module into an immutable `Arc<[u8]>`. Nothing on disk can
    /// change afterwards, and the digest can be requested and cached safely.
    Owned { bytes: u64 },
    /// Provided by the caller. Immutability is the caller's responsibility, so
    /// there is no digest to name.
    CallerProvided,
}

/// The cost of opening the integration, measured inside each stage.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IntegrationPhases {
    /// Bounding and parsing the document.
    pub document_nanos: u64,
    /// Reading the identity and comparing it with the expectation.
    pub identity_nanos: u64,
    /// Materialising the container snapshot (path entry only).
    pub snapshot_nanos: u64,
    /// Always zero since G-9: opening no longer hashes the container. The digest is
    /// computed on request by [`ExperimentalIntegration::container_digest`], and its
    /// cost must be measured at that call site. The field remains so a B2.6/B3.2
    /// phase report can state explicitly that opening no longer pays for a hash.
    pub container_digest_nanos: u64,
    /// B2.5's loader: open, plan, verify, masks, payloads.
    pub load_nanos: u64,
    /// Resolving and validating the embedding binding, including its digests and
    /// one throwaway `LookupExecutor` construction.
    pub binding_nanos: u64,
    /// The whole call.
    pub total_nanos: u64,
    /// The loader's own stage breakdown, carried whole rather than re-derived.
    pub load: LoadPhases,
}

// Counts actual hash computations, so a unit test can prove the cache is used
// instead of inferring it from timing. Integration tests link the crate without
// `cfg(test)` and never see it.
#[cfg(test)]
static CONTAINER_DIGESTS_COMPUTED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// A checkpoint that passed identity, verification, loading, mask snapshot and
/// embedding binding, all over the same bytes.
pub struct ExperimentalIntegration {
    identity: CheckpointIdentity,
    snapshot: ContainerSnapshot,
    /// The exact bytes an `Owned` snapshot names. `None` for a caller-provided
    /// source, which owns no buffer this module can vouch for.
    owned: Option<Arc<[u8]>>,
    /// The digest, computed at most once and only when a caller asks for it.
    container_digest: OnceLock<String>,
    model: LoadedModel,
    source: Arc<dyn RandomAccessSource>,
    reader: ModelReader,
    binding: EmbeddingBinding,
    limits: IntegrationLimits,
}

impl fmt::Debug for ExperimentalIntegration {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExperimentalIntegration")
            .field("identity", &self.identity)
            .field("snapshot", &self.snapshot)
            .field("container_digest", &self.container_digest.get())
            .field("model", &self.model)
            .field("binding", &self.binding)
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl ExperimentalIntegration {
    /// Open a container file. The file is read exactly once, into one immutable
    /// buffer, before anything validates it.
    pub fn open_path(
        document_bytes: &[u8],
        config_bytes: &[u8],
        path: &Path,
        expectation: &CheckpointExpectation,
        limits: IntegrationLimits,
    ) -> Result<(Self, IntegrationPhases), IntegrationError> {
        let total = Instant::now();
        let mut phases = IntegrationPhases::default();
        let metadata = std::fs::metadata(path).map_err(|error| {
            IntegrationError::new(
                IntegrationFailure::Container,
                "",
                format!("the container could not be inspected: {error}"),
            )
        })?;
        if metadata.len() > limits.max_container_bytes {
            return Err(IntegrationError::new(
                IntegrationFailure::Limit,
                "",
                format!(
                    "the container is {} bytes, above the profile ceiling of {}",
                    metadata.len(),
                    limits.max_container_bytes
                ),
            ));
        }
        let snapshot_start = Instant::now();
        let bytes = std::fs::read(path).map_err(|error| {
            IntegrationError::new(
                IntegrationFailure::Container,
                "",
                format!("the container could not be read: {error}"),
            )
        })?;
        phases.snapshot_nanos = nanos(snapshot_start.elapsed());
        let integration = Self::open_owned(
            document_bytes,
            config_bytes,
            bytes,
            expectation,
            limits,
            &mut phases,
        )?;
        phases.total_nanos = nanos(total.elapsed());
        Ok((integration, phases))
    }

    /// Open from bytes this module already owns: one immutable `Arc<[u8]>`, and
    /// every consumer reads that one buffer. The digest is **not** computed here;
    /// ask for it with [`Self::container_digest`].
    pub fn open_owned(
        document_bytes: &[u8],
        config_bytes: &[u8],
        bytes: Vec<u8>,
        expectation: &CheckpointExpectation,
        limits: IntegrationLimits,
        phases: &mut IntegrationPhases,
    ) -> Result<Self, IntegrationError> {
        if bytes.len() as u64 > limits.max_container_bytes {
            return Err(IntegrationError::new(
                IntegrationFailure::Limit,
                "",
                format!(
                    "the container is {} bytes, above the profile ceiling of {}",
                    bytes.len(),
                    limits.max_container_bytes
                ),
            ));
        }
        let bytes: Arc<[u8]> = bytes.into();
        let snapshot = ContainerSnapshot::Owned {
            bytes: bytes.len() as u64,
        };
        let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(bytes.clone()));
        let mut integration = Self::open_source(
            document_bytes,
            config_bytes,
            source,
            expectation,
            limits,
            phases,
        )?;
        integration.snapshot = snapshot;
        integration.owned = Some(bytes);
        Ok(integration)
    }

    /// Open over a caller-provided source. This is the seam the adversarial suite
    /// uses to inject read failures; ownership of immutability is the caller's,
    /// and [`Self::snapshot`] reports `CallerProvided` rather than pretending.
    pub fn open_source(
        document_bytes: &[u8],
        config_bytes: &[u8],
        source: Arc<dyn RandomAccessSource>,
        expectation: &CheckpointExpectation,
        limits: IntegrationLimits,
        phases: &mut IntegrationPhases,
    ) -> Result<Self, IntegrationError> {
        // 1. The document, bounded and parsed.
        let document_start = Instant::now();
        if document_bytes.len() as u64 > limits.loader.max_manifest_bytes {
            return Err(IntegrationError::new(
                IntegrationFailure::Limit,
                "",
                format!(
                    "the document is {} bytes, above the profile ceiling of {}",
                    document_bytes.len(),
                    limits.loader.max_manifest_bytes
                ),
            ));
        }
        let document = parse(document_bytes).map_err(|failure| {
            IntegrationError::new(
                IntegrationFailure::Document,
                failure.name,
                format!("{}: {}", failure.code, failure.detail),
            )
        })?;
        phases.document_nanos = nanos(document_start.elapsed());

        // 2. Identity, before the container is consulted at all.
        let identity_start = Instant::now();
        let identity = CheckpointIdentity::read(document_bytes, &document, config_bytes, &limits)?;
        identity.require(expectation)?;
        phases.identity_nanos = nanos(identity_start.elapsed());

        // 3. B2.5's loader, over the same handle the binding will use.
        let load_start = Instant::now();
        let (model, load_phases) = SafeLoader::with_limits(limits.loader.clone())
            .load_measured(document_bytes, source.clone(), Some(config_bytes))
            .map_err(IntegrationError::from)?;
        phases.load = load_phases;
        phases.load_nanos = nanos(load_start.elapsed());

        // 4. The embedding binding, then one executor construction. Both read the
        //    same immutable bytes; a pair the kernel would refuse stops the whole
        //    value from existing.
        let binding_start = Instant::now();
        let reader = ModelReader::open(source.clone(), &limits.loader.reader_limits())
            .map_err(|error| IntegrationError::at(IntegrationFailure::Container, "", error))?;
        let binding =
            EmbeddingBinding::verify(&reader, &document, &identity, EMBEDDING_TABLE, &limits)?;
        LookupExecutor::new(&reader, binding.lookup_layout()).map_err(|error| {
            IntegrationError::new(
                IntegrationFailure::Binding,
                EMBEDDING_TABLE,
                format!("the lookup kernel refuses the pair: {error}"),
            )
        })?;
        phases.binding_nanos = nanos(binding_start.elapsed());

        Ok(Self {
            identity,
            snapshot: ContainerSnapshot::CallerProvided,
            owned: None,
            container_digest: OnceLock::new(),
            model,
            source,
            reader,
            binding,
            limits,
        })
    }

    pub fn identity(&self) -> &CheckpointIdentity {
        &self.identity
    }

    pub fn snapshot(&self) -> &ContainerSnapshot {
        &self.snapshot
    }

    /// SHA-256 of the exact container bytes this value opened, computed on
    /// request.
    ///
    /// This is a *name* for the immutable buffer and nothing more. No document
    /// field, no container field and no gate compares it with a reference, so it
    /// neither replaces nor strengthens the payload, manifest, binding or mask
    /// verifications B2.5 already performed. It exists so a report can cite the
    /// bytes a run consumed, and so two opens in the same process can be compared.
    ///
    /// The first call hashes the snapshot; later calls return the cached string
    /// without hashing again. The cache is safe because an `Owned` snapshot is an
    /// immutable `Arc<[u8]>`: later operations cannot change the bytes the digest
    /// names, and there is no path on disk left to follow. A value built from a
    /// caller-provided source has no such guarantee, so it has no digest: this
    /// method refuses with [`IntegrationFailure::Source`] instead of inventing one.
    pub fn container_digest(&self) -> Result<String, IntegrationError> {
        if let Some(cached) = self.container_digest.get() {
            return Ok(cached.clone());
        }
        let Some(bytes) = self.owned.as_deref() else {
            return Err(IntegrationError::new(
                IntegrationFailure::Source,
                "",
                "the container bytes were supplied by the caller, so this value has no immutable buffer whose digest it could name",
            ));
        };
        Ok(self
            .container_digest
            .get_or_init(|| {
                #[cfg(test)]
                CONTAINER_DIGESTS_COMPUTED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                digest_hex(bytes)
            })
            .clone())
    }

    /// The container digest if a caller already requested it, without computing it.
    ///
    /// `None` means "not computed yet", not "not computable": a caller-provided
    /// source can never produce one. Ask with [`Self::container_digest`].
    pub fn container_digest_if_computed(&self) -> Option<&str> {
        self.container_digest.get().map(String::as_str)
    }

    pub fn model(&self) -> &LoadedModel {
        &self.model
    }

    pub fn binding(&self) -> &EmbeddingBinding {
        &self.binding
    }

    pub fn limits(&self) -> &IntegrationLimits {
        &self.limits
    }

    /// The one source handle every consumer of this value reads through.
    pub fn source(&self) -> &Arc<dyn RandomAccessSource> {
        &self.source
    }

    /// The verified mask set the loader owns, if the document declares one.
    pub fn mask_set(&self) -> Option<&MaskSet> {
        self.model.mask_set()
    }

    /// Build a lookup executor over the embedding pair.
    ///
    /// The executor borrows the reader this value owns, so it cannot outlive the
    /// integration and it cannot be built from a different container. Building one
    /// per batch costs the codebook decode and the block-partition walk (B2.1
    /// measured 0.04 ms); hold one and reuse it when several batches are read.
    pub fn embedding_executor(&self) -> Result<LookupExecutor<'_>, IntegrationError> {
        LookupExecutor::new(&self.reader, self.binding.lookup_layout()).map_err(|error: VqError| {
            IntegrationError::new(
                IntegrationFailure::Binding,
                EMBEDDING_TABLE,
                format!("the lookup kernel refuses the pair: {error}"),
            )
        })
    }

    /// Decode embedding rows by absolute token id.
    ///
    /// The output is `rows.len() × cols` `f32`, row `i` at
    /// `output[i * cols .. (i + 1) * cols]`, exactly as B2.1 defines it. The buffer
    /// is bounded by [`IntegrationLimits`] *before* it is allocated, and the kernel
    /// re-checks the domain of every id.
    pub fn lookup_embeddings(&self, rows: &[u32]) -> Result<Vec<f32>, IntegrationError> {
        let requested = rows.len() as u64;
        if requested > u64::from(self.limits.max_lookup_rows) {
            return Err(IntegrationError::new(
                IntegrationFailure::Limit,
                EMBEDDING_TABLE,
                format!(
                    "{requested} rows were requested, above the profile ceiling of {}",
                    self.limits.max_lookup_rows
                ),
            ));
        }
        let cols = self.binding.cols as u64;
        let elements = requested.checked_mul(cols).ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Limit,
                EMBEDDING_TABLE,
                "the lookup output element count overflows",
            )
        })?;
        let bytes = elements.checked_mul(4).ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Limit,
                EMBEDDING_TABLE,
                "the lookup output byte count overflows",
            )
        })?;
        if bytes > self.limits.max_lookup_output_bytes {
            return Err(IntegrationError::new(
                IntegrationFailure::Limit,
                EMBEDDING_TABLE,
                format!(
                    "{requested} rows of {cols} columns need {bytes} output bytes, above the profile ceiling of {}",
                    self.limits.max_lookup_output_bytes
                ),
            ));
        }
        let length = usize::try_from(elements).map_err(|_| {
            IntegrationError::new(
                IntegrationFailure::Limit,
                EMBEDDING_TABLE,
                "the lookup output does not fit the address space",
            )
        })?;
        let mut output: Vec<f32> = Vec::new();
        output.try_reserve_exact(length).map_err(|_| {
            IntegrationError::new(
                IntegrationFailure::Limit,
                EMBEDDING_TABLE,
                format!("the {length}-element output buffer could not be allocated"),
            )
        })?;
        output.resize(length, 0.0);
        let mut executor = self.embedding_executor()?;
        executor.lookup_rows(rows, &mut output).map_err(|error| {
            IntegrationError::new(
                IntegrationFailure::Lookup,
                EMBEDDING_TABLE,
                format!("the lookup kernel refused the batch: {error}"),
            )
        })?;
        // The kernel guarantees this; asserting it here keeps the boundary honest
        // if the kernel ever changed.
        if output.len() as u64 != elements {
            return Err(IntegrationError::new(
                IntegrationFailure::Lookup,
                EMBEDDING_TABLE,
                format!(
                    "the kernel returned {} values, the batch needs {elements}",
                    output.len()
                ),
            ));
        }
        Ok(output)
    }

    /// Read one row of one verified causal mask and check its pattern.
    ///
    /// This is the only way this module touches a mask, and it goes through B2.4's
    /// window reader: `1` at and below the diagonal, `0` above, for the row
    /// returned. The check re-derives the expected byte sequence from the row index
    /// instead of trusting the snapshot.
    pub fn mask_row(&self, index: usize, row: u64) -> Result<Vec<u8>, IntegrationError> {
        let masks = self.model.mask_set().ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Binding,
                "",
                "the checkpoint declares no causal mask group",
            )
        })?;
        let side = masks.side();
        if row >= side {
            return Err(IntegrationError::new(
                IntegrationFailure::Binding,
                mask_name(masks, index)?,
                format!("row {row} is outside a mask of side {side}"),
            ));
        }
        let width = usize::try_from(side).map_err(|_| {
            IntegrationError::new(
                IntegrationFailure::Binding,
                "",
                "the mask side does not fit the address space",
            )
        })?;
        let mut window = vec![0_u8; width];
        masks
            .read_window(index, row, &mut window)
            .map_err(|error: MaskError| {
                IntegrationError::new(
                    IntegrationFailure::Binding,
                    error.name,
                    format!("{}: {}", error.failure.as_str(), error.detail),
                )
            })?;
        for (column, byte) in window.iter().enumerate() {
            let expected = u8::from(column as u64 <= row);
            if *byte != expected {
                return Err(IntegrationError::new(
                    IntegrationFailure::Binding,
                    mask_name(masks, index)?,
                    format!(
                        "row {row} column {column} is {byte}, and a causal mask requires {expected}"
                    ),
                ));
            }
        }
        Ok(window)
    }

    /// Re-read the embedding pair through the same source and compare it with the
    /// digest the binding recorded.
    pub fn confirm_embedding_digests(&self) -> Result<(), IntegrationError> {
        self.binding.confirm_digests(&self.reader, &self.limits)
    }

    /// Re-run the boundary checks that do not read the container again: the mask
    /// snapshot hashes to the identities B2.4 recorded, every loaded payload still
    /// hashes to its declared digest, and the embedding pair still hashes to the
    /// binding.
    ///
    /// The method is separate from `open` so its cost is measured separately and
    /// so the load benchmark stays comparable with B2.5's.
    pub fn audit_boundaries(&self) -> Result<BoundaryEvidence, IntegrationError> {
        let mut evidence = BoundaryEvidence::default();
        if let Some(masks) = self.model.mask_set() {
            for (index, identity) in masks.masks().iter().enumerate() {
                let payload = masks.payload(index).ok_or_else(|| {
                    IntegrationError::new(
                        IntegrationFailure::Source,
                        &identity.name,
                        "the mask set carries an identity without a payload",
                    )
                })?;
                let digest = digest_hex(payload);
                if digest != identity.sha256 {
                    return Err(IntegrationError::new(
                        IntegrationFailure::Source,
                        &identity.name,
                        format!(
                            "the snapshot hashes to `{digest}`, the identity says `{}`",
                            identity.sha256
                        ),
                    ));
                }
                evidence.masks_hashed += 1;
                evidence.mask_bytes += payload.len() as u64;
            }
        }
        for tensor in self.model.tensors() {
            let digest = digest_hex(tensor.payload());
            if digest != tensor.sha256() {
                return Err(IntegrationError::new(
                    IntegrationFailure::Source,
                    tensor.name(),
                    format!(
                        "the payload hashes to `{digest}`, the tensor says `{}`",
                        tensor.sha256()
                    ),
                ));
            }
            let expected =
                expected_payload_bytes(tensor.dtype(), tensor.shape()).ok_or_else(|| {
                    IntegrationError::new(
                        IntegrationFailure::Source,
                        tensor.name(),
                        format!(
                            "dtype {:?} and shape {:?} have no byte count",
                            tensor.dtype(),
                            tensor.shape()
                        ),
                    )
                })?;
            if expected != tensor.len() as u64 {
                return Err(IntegrationError::new(
                    IntegrationFailure::Source,
                    tensor.name(),
                    format!(
                        "shape {:?} with dtype {:?} needs {expected} bytes, the payload has {}",
                        tensor.shape(),
                        tensor.dtype(),
                        tensor.len()
                    ),
                ));
            }
            evidence.tensors_hashed += 1;
            evidence.tensor_bytes += tensor.len() as u64;
        }
        self.confirm_embedding_digests()?;
        evidence.pair_digests_confirmed = true;
        evidence.document_sha256 = self.model.manifest_sha256().to_owned();
        evidence.config_sha256 = self.identity.config_sha256.clone();
        Ok(evidence)
    }
}

fn mask_name(masks: &MaskSet, index: usize) -> Result<String, IntegrationError> {
    masks
        .mask(index)
        .map(|identity| identity.name.clone())
        .ok_or_else(|| {
            IntegrationError::new(
                IntegrationFailure::Binding,
                "",
                format!("mask index {index} is outside the set of {}", masks.len()),
            )
        })
}

/// Byte count of a dense payload, from its dtype and its verified shape.
///
/// The mapping is the format's own (`crates/hpsi-format/src/tensor.rs`), written
/// out here so this module re-derives the count instead of trusting the one the
/// descriptor was parsed with.
fn expected_payload_bytes(dtype: ContainerDType, shape: &[u64]) -> Option<u64> {
    let elements = shape
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))?;
    let bits = match dtype {
        // Packed selectors: the verified shape is already a byte count.
        ContainerDType::Opaque => return Some(elements),
        ContainerDType::U8 | ContainerDType::I8 => 8,
        ContainerDType::F16 | ContainerDType::Bf16 | ContainerDType::I16 => 16,
        ContainerDType::F32 | ContainerDType::I32 => 32,
        ContainerDType::F64 | ContainerDType::I64 => 64,
        ContainerDType::PackedU4 | ContainerDType::PackedI4 => 4,
        ContainerDType::PackedU2 | ContainerDType::PackedI2 => 2,
        ContainerDType::PackedU1 | ContainerDType::PackedI1 => 1,
    };
    let total = elements.checked_mul(bits)?;
    (total % 8 == 0).then_some(total / 8)
}

/// What [`ExperimentalIntegration::audit_boundaries`] proved.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BoundaryEvidence {
    pub masks_hashed: usize,
    pub mask_bytes: u64,
    pub tensors_hashed: usize,
    pub tensor_bytes: u64,
    pub pair_digests_confirmed: bool,
    pub document_sha256: String,
    pub config_sha256: String,
}

fn nanos(duration: std::time::Duration) -> u64 {
    u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX)
}

// --------------------------------------------------------------------------
// Coverage classification
// --------------------------------------------------------------------------

/// What the integration can actually do with one document tensor.
///
/// This is a *measured* classification: every variant is produced by looking at
/// what the loader and the binding did, not by reading the tensor's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Coverage {
    /// Loaded as a payload and delivered to the caller as bytes.
    LoadedPayload,
    /// Verified and retained by the mask set, readable by row window.
    LoadedMask,
    /// A VQ pair that this phase resolves and consumes through B2.1's kernel.
    QuantizedConsumed,
    /// A VQ pair whose bytes are bounded and reported, but for which no consumer
    /// exists in this phase.
    QuantizedNotConsumed,
    /// Absent from the document by design, with the reason the document states.
    AbsentByDesign,
    /// The document describes it and the container does not carry it: a defect,
    /// never a valid state of a loaded model.
    Missing,
}

impl Coverage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LoadedPayload => "loaded_payload",
            Self::LoadedMask => "loaded_mask",
            Self::QuantizedConsumed => "quantized_consumed",
            Self::QuantizedNotConsumed => "quantized_not_consumed",
            Self::AbsentByDesign => "absent_by_design",
            Self::Missing => "missing",
        }
    }
}

/// One row of the coverage matrix, for one document entry or one absent tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoverageRow {
    pub name: String,
    pub class: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub coverage: Coverage,
    /// Why this coverage, in one sentence.
    pub evidence: String,
}

/// Build the coverage matrix from what the integration actually produced.
pub fn coverage_matrix(
    document: &Document,
    integration: &ExperimentalIntegration,
) -> Vec<CoverageRow> {
    let model = integration.model();
    let mut rows = Vec::new();
    for entry in &document.tensors {
        let class = class_token(entry.class).to_owned();
        let dtype = match entry.dtype {
            DocumentDType::F16 => "F16",
            DocumentDType::Bf16 => "BF16",
            DocumentDType::F32 => "F32",
            DocumentDType::U8 => "U8",
        }
        .to_owned();
        let (coverage, evidence) = if entry.class == Class::Mask {
            // A mask is only reported as loaded when the verified set actually
            // carries this tensor: the matrix describes what happened, not what the
            // document asked for.
            match model
                .mask_set()
                .and_then(|set| set.masks().iter().find(|mask| mask.name == entry.name))
            {
                Some(identity) => (
                    Coverage::LoadedMask,
                    format!(
                        "B2.4 snapshot: tensor id {}, digest `{}`, {} ones in a {}x{} mask; rows readable through `mask_row`",
                        identity.tensor_id,
                        &identity.sha256[..12],
                        identity.ones,
                        model.mask_set().map_or(0, MaskSet::side),
                        model.mask_set().map_or(0, MaskSet::side)
                    ),
                ),
                None => (
                    Coverage::Missing,
                    "the document declares a mask the verified set does not carry".to_owned(),
                ),
            }
        } else if let Some(tensor) = model.tensor(&entry.name) {
            (
                Coverage::LoadedPayload,
                format!(
                    "loaded as {} bytes of {:?}; digest `{}` matches the document; no operator consumes it in this phase",
                    tensor.len(),
                    tensor.dtype(),
                    &tensor.sha256()[..12]
                ),
            )
        } else if model
            .quantized()
            .iter()
            .any(|source| source.name == entry.name)
        {
            if entry.name == integration.binding().name {
                (
                    Coverage::QuantizedConsumed,
                    format!(
                        "VQ pair consumed by the B2.1 lookup kernel: {}x{}, {} codebook(s), selectors `{}`",
                        integration.binding().rows,
                        integration.binding().cols,
                        integration.binding().codebook_count,
                        &integration.binding().indices_sha256[..12]
                    ),
                )
            } else {
                (
                    Coverage::QuantizedNotConsumed,
                    "VQ pair bounded and reported by the loader; no executor for this tensor in this phase"
                        .to_owned(),
                )
            }
        } else {
            (
                Coverage::Missing,
                "the document describes this tensor and neither the loader nor the binding produced it"
                    .to_owned(),
            )
        };
        rows.push(CoverageRow {
            name: entry.name.clone(),
            class,
            dtype,
            shape: entry.shape.clone(),
            coverage,
            evidence,
        });
    }
    for absent in &document.absent {
        rows.push(CoverageRow {
            name: absent.name.clone(),
            class: "<absent>".to_owned(),
            dtype: "<absent>".to_owned(),
            shape: Vec::new(),
            coverage: Coverage::AbsentByDesign,
            evidence: format!("the document declares it absent: {}", absent.reason),
        });
    }
    rows
}

/// Whether a loaded tensor is the kind the loader loads as a payload, kept as a
/// re-export so the matrix and the loader cannot disagree about the rule.
pub fn payload_class(class: Class) -> bool {
    loads_as_payload(class)
}

/// One line of the matrix, ready to be serialised by the evidence example.
impl CoverageRow {
    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "name": self.name,
            "class": self.class,
            "dtype": self.dtype,
            "shape": self.shape,
            "coverage": self.coverage.as_str(),
            "evidence": self.evidence,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPECTATION: fn() -> CheckpointExpectation = || {
        CheckpointExpectation::new(
            "EleutherAI/pythia-70m-deduped",
            "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
            "hpsi-fp/gpt_neox/1",
            "GPTNeoXForCausalLM",
            "gpt_neox",
        )
    };

    fn repository() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn pythia_document() -> Vec<u8> {
        std::fs::read(
            repository().join("tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"),
        )
        .expect("document")
    }

    fn pythia_config() -> Vec<u8> {
        std::fs::read(repository().join("tests/fixtures/manifest_v3/real-pythia70m/config.json"))
            .expect("config")
    }

    #[test]
    fn the_identity_is_read_from_the_document_and_cross_checked_against_the_config() {
        let document_bytes = pythia_document();
        let config = pythia_config();
        let document = parse(&document_bytes).expect("v3 document");
        let identity = CheckpointIdentity::read(
            &document_bytes,
            &document,
            &config,
            &IntegrationLimits::default(),
        )
        .expect("identity");
        assert_eq!(identity.model_id, "EleutherAI/pythia-70m-deduped");
        assert_eq!(
            identity.revision,
            "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
        );
        assert_eq!(identity.fingerprint, "hpsi-fp/gpt_neox/1");
        assert_eq!(identity.tie_word_embeddings, Some(false));
        assert_eq!(identity.hidden_size, Some(512));
        assert_eq!(identity.num_hidden_layers, Some(6));
        assert_eq!(identity.vocab_size, Some(50_304));
        assert_eq!(identity.config_sha256, digest_hex(&config));
        identity
            .require(&EXPECTATION())
            .expect("the pinned checkpoint");

        let other = CheckpointExpectation {
            revision: "0".repeat(40),
            ..EXPECTATION()
        };
        let error = identity.require(&other).expect_err("a different revision");
        assert_eq!(error.failure, IntegrationFailure::Identity);
        assert!(error.detail.contains("revision"), "{error}");
    }

    #[test]
    fn a_configuration_that_is_not_the_declared_one_is_an_identity_failure() {
        let document_bytes = pythia_document();
        let document = parse(&document_bytes).expect("v3 document");
        let mut config = pythia_config();
        config.push(b'\n');
        let error = CheckpointIdentity::read(
            &document_bytes,
            &document,
            &config,
            &IntegrationLimits::default(),
        )
        .expect_err("a different config");
        assert_eq!(error.failure, IntegrationFailure::Identity);
        assert!(error.detail.contains("bytes"), "{error}");
    }

    #[test]
    fn the_selector_arithmetic_is_the_packed_stream_and_refuses_invalid_shapes() {
        // Pythia's input embedding: 50 304 x 512 with one codebook.
        assert_eq!(selector_bytes(50_304, 512, 1), Some(1_609_728));
        // The product is symmetric, so the packed stream alone cannot tell a
        // transposed table apart. This is exactly why the binding also compares
        // each dimension with the configuration; see `EmbeddingBinding`.
        assert_eq!(selector_bytes(512, 50_304, 1), Some(1_609_728));
        // 16 x 32: 4 groups per row, one byte per two selectors, 16 rows.
        assert_eq!(selector_bytes(16, 32, 1), Some(32));
        assert_eq!(selector_bytes(0, 32, 1), Some(0));
        assert_eq!(selector_bytes(16, 33, 1), None);
        assert_eq!(selector_bytes(16, 32, 0), None);
        assert_eq!(selector_bytes(16, 32, 5), None);
        assert_eq!(selector_bytes(usize::MAX, 8, 4), None);
    }

    /// A table the kernel cannot row-address must be refused by the binding.
    ///
    /// `[4, 8]` at one codebook is one selector per row: the packed stream is
    /// four selectors, two bytes, and no row starts on a byte boundary. A
    /// whole-tensor rounding (`(selectors + 1) / 2`) accepted it as two bytes, so
    /// the binding claimed a layout the executor refuses — the pair passed the
    /// binding, 1.6 MB were read in the real case, and the failure surfaced later,
    /// from the wrong layer. The predicate is now the kernel's.
    #[test]
    fn a_table_the_kernel_cannot_row_address_is_refused_by_the_binding() {
        assert_eq!(selector_bytes(4, 8, 1), None, "one selector per row");
        assert_eq!(selector_bytes(4, 8, 3), None, "three per row");
        assert_eq!(selector_bytes(4, 24, 1), None, "three per row");
        // The same odd counts become addressable once the row is a multiple of
        // two selectors, and only then does the binding accept them.
        assert_eq!(selector_bytes(2, 8, 2), Some(2), "two per row, one byte");
        assert_eq!(
            selector_bytes(4, 16, 3),
            Some(12),
            "six per row, three bytes"
        );
    }

    /// The property behind both tests: every accepted shape has an even selector
    /// count per row, which is exactly what `LookupExecutor::new` requires.
    #[test]
    fn every_accepted_shape_has_a_byte_aligned_row() {
        for codebooks in 1..=4_u64 {
            for groups in 1..=16_u64 {
                let cols = (groups * GROUP_SIZE as u64) as usize;
                for rows in [0_usize, 1, 2, 3, 16, 50_304] {
                    let Some(bytes) = selector_bytes(rows, cols, codebooks as usize) else {
                        continue;
                    };
                    let selectors_per_row = groups * codebooks;
                    assert_eq!(
                        selectors_per_row % 2,
                        0,
                        "{rows}x{cols} with {codebooks} codebook(s) was accepted"
                    );
                    assert_eq!(
                        bytes,
                        (rows as u64) * (selectors_per_row / 2),
                        "{rows}x{cols} with {codebooks} codebook(s)"
                    );
                }
            }
        }
    }

    #[test]
    fn the_dense_byte_count_is_derived_from_dtype_and_shape() {
        assert_eq!(
            expected_payload_bytes(ContainerDType::F16, &[512]),
            Some(1024)
        );
        assert_eq!(
            expected_payload_bytes(ContainerDType::F16, &[]),
            Some(2),
            "a rank-0 scalar is one element"
        );
        assert_eq!(
            expected_payload_bytes(ContainerDType::U8, &[1, 1, 8, 8]),
            Some(64)
        );
        assert_eq!(
            expected_payload_bytes(ContainerDType::Opaque, &[64]),
            Some(64),
            "an Opaque shape is a byte count, and the loader anchored it"
        );
        assert_eq!(
            expected_payload_bytes(ContainerDType::F32, &[u64::MAX, 2]),
            None
        );
    }

    #[test]
    fn a_document_that_is_not_json_is_a_document_failure_and_not_a_panic() {
        let error = CheckpointIdentity::read(
            b"{",
            &parse(&pythia_document()).expect("document"),
            &[],
            &IntegrationLimits::default(),
        );
        // The length check fires first only when the limit is tiny; here the JSON
        // was already rejected by `parse` in the caller, so this path is the
        // serde error.
        assert_eq!(
            error.expect_err("not JSON").failure,
            IntegrationFailure::Document
        );
    }

    #[test]
    fn the_lookup_bounds_are_refused_before_an_allocation() {
        let limits = IntegrationLimits::default();
        assert_eq!(limits.max_lookup_rows, MAX_LOOKUP_ROWS);
        assert_eq!(limits.max_lookup_output_bytes, MAX_LOOKUP_OUTPUT_BYTES);
        // 32 768 rows of Pythia's 512 columns is exactly the 64 MiB ceiling.
        assert_eq!(
            u64::from(MAX_LOOKUP_ROWS) * 512 * 4,
            MAX_LOOKUP_OUTPUT_BYTES
        );
        assert_eq!(limits.max_container_bytes, limits.loader.max_file_bytes);
    }

    /// G-9: opening does not hash the container, and the first request hashes the
    /// owned buffer exactly once, after which the cached value is reused. The
    /// counter is test-only and makes "once" observable without timing.
    #[test]
    fn the_container_digest_is_computed_once_on_request() {
        let base = repository().join("tests/fixtures/manifest_v3/container");
        let document = std::fs::read(base.join("documents/manifest-clean.json")).expect("document");
        let config = std::fs::read(base.join("documents/config.json")).expect("config");
        let bytes = std::fs::read(base.join("containers/bound.hpsi")).expect("container");
        let expectation = CheckpointExpectation::new(
            "hpsi-fixture/gpt-neox-tiny-tied",
            "0000000000000000000000000000000000000000",
            "hpsi-fp/gpt_neox/1",
            "GPTNeoXForCausalLM",
            "gpt_neox",
        );
        let mut phases = IntegrationPhases::default();
        let integration = ExperimentalIntegration::open_owned(
            &document,
            &config,
            bytes.clone(),
            &expectation,
            IntegrationLimits::default(),
            &mut phases,
        )
        .expect("the committed fixture integrates");

        assert_eq!(
            phases.container_digest_nanos, 0,
            "opening must not hash the container"
        );
        assert!(
            integration.container_digest_if_computed().is_none(),
            "the digest exists only after a request"
        );
        assert_eq!(
            integration.snapshot(),
            &ContainerSnapshot::Owned {
                bytes: bytes.len() as u64
            }
        );

        let before = CONTAINER_DIGESTS_COMPUTED.load(std::sync::atomic::Ordering::SeqCst);
        let first = integration.container_digest().expect("digest");
        assert_eq!(
            first,
            digest_hex(&bytes),
            "the digest names the exact bytes"
        );
        let after_first = CONTAINER_DIGESTS_COMPUTED.load(std::sync::atomic::Ordering::SeqCst);
        assert_eq!(after_first, before + 1, "the first request hashes once");
        assert_eq!(
            integration.container_digest_if_computed(),
            Some(first.as_str())
        );

        let second = integration.container_digest().expect("digest");
        assert_eq!(second, first);
        assert_eq!(
            CONTAINER_DIGESTS_COMPUTED.load(std::sync::atomic::Ordering::SeqCst),
            after_first,
            "the second request must reuse the cached digest"
        );
    }
}
