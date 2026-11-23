//! B2.6 — integration and adversarial suite for the experimental vertical path.
//!
//! Every test is deterministic: no sleeps, no timing assertions and no reliance on
//! scheduling. A budget is exercised by configuring it, a read failure by
//! injecting it on a byte range, and a document attack by rewriting the JSON of a
//! committed fixture in memory.
//!
//! Two checkpoints are used:
//!
//! * the committed tied tiny GPT-NeoX fixture (`bound.hpsi` with two masks, 22
//!   payload tensors, nine quantized sources and `embed_out.weight` absent by
//!   design), which is fast and is what most failure cases are built on;
//! * the pinned real Pythia-70M artifact at `.tmp-phase4/phaseV3R/pythia94.hpsi`,
//!   an untracked scratch input. Every test that needs it is skipped with a
//!   message when it is absent; nothing here downloads or writes it.

use hpsi_format::{FileSource, ModelReader, RandomAccessSource, ReaderLimits};
use hpsi_ops::VqMatrixView;
use hpsi_ops::integration::{
    CheckpointExpectation, Coverage, ExperimentalIntegration, IntegrationFailure,
    IntegrationLimits, IntegrationPhases, coverage_matrix,
};
use hpsi_ops::manifest_v3::{BindingMode, ContainerSource, Severity, parse, verify_container};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

const EMBED_IN: &str = "gpt_neox.embed_in.weight";
const MASK_0: &str = "gpt_neox.layers.0.attention.bias";
const NORM_WEIGHT: &str = "gpt_neox.final_layer_norm.weight";
const PYTHIA_ARTIFACT: &str = ".tmp-phase4/phaseV3R/pythia94.hpsi";

// --------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixtures() -> PathBuf {
    repository().join("tests/fixtures/manifest_v3/container")
}

fn fixture_document() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/manifest-clean.json")).expect("document")
}

fn fixture_config() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/config.json")).expect("config")
}

fn fixture_container() -> PathBuf {
    fixtures().join("containers/bound.hpsi")
}

fn fixture_expectation() -> CheckpointExpectation {
    CheckpointExpectation::new(
        "hpsi-fixture/gpt-neox-tiny-tied",
        "0000000000000000000000000000000000000000",
        "hpsi-fp/gpt_neox/1",
        "GPTNeoXForCausalLM",
        "gpt_neox",
    )
}

fn pythia_document() -> Vec<u8> {
    std::fs::read(repository().join("tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"))
        .expect("document")
}

fn pythia_config() -> Vec<u8> {
    std::fs::read(repository().join("tests/fixtures/manifest_v3/real-pythia70m/config.json"))
        .expect("config")
}

fn pythia_container() -> Option<PathBuf> {
    let path = repository().join(PYTHIA_ARTIFACT);
    path.is_file().then_some(path)
}

fn pythia_expectation() -> CheckpointExpectation {
    CheckpointExpectation::new(
        "EleutherAI/pythia-70m-deduped",
        "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
        "hpsi-fp/gpt_neox/1",
        "GPTNeoXForCausalLM",
        "gpt_neox",
    )
}

fn open_fixture() -> ExperimentalIntegration {
    ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &fixture_container(),
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect("the committed fixture must integrate")
    .0
}

/// The Pythia integration is opened once and shared: it is the expensive fixture
/// and every positive assertion reads the same immutable value.
fn pythia() -> Option<&'static (ExperimentalIntegration, IntegrationPhases)> {
    static PYTHIA: OnceLock<Option<(ExperimentalIntegration, IntegrationPhases)>> = OnceLock::new();
    PYTHIA
        .get_or_init(|| {
            let path = pythia_container()?;
            Some(
                ExperimentalIntegration::open_path(
                    &pythia_document(),
                    &pythia_config(),
                    &path,
                    &pythia_expectation(),
                    IntegrationLimits::default(),
                )
                .expect("the pinned artifact must integrate"),
            )
        })
        .as_ref()
}

/// Parse, mutate and re-serialise a document. The mutation is a real document
/// rewrite: the bytes stop matching the manifest the container declares, which is
/// why the specific code is also asserted through `verify_container` in optional
/// binding mode.
fn mutated_document(base: &[u8], mutation: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let mut value: serde_json::Value = serde_json::from_slice(base).expect("document JSON");
    mutation(&mut value);
    serde_json::to_vec(&value).expect("serialise document")
}

fn entry<'a>(document: &'a mut serde_json::Value, name: &str) -> &'a mut serde_json::Value {
    document["tensors"]
        .as_array_mut()
        .expect("tensors")
        .iter_mut()
        .find(|entry| entry["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("the document describes `{name}`"))
}

/// The codes `verify_container` reports with optional binding, so a test can name
/// the rule that refused instead of only the gate that reported it.
fn committed_container(name: &str) -> Vec<u8> {
    std::fs::read(fixtures().join("containers").join(name)).expect("committed container")
}

/// Rewrite one provenance `source_dtype` in the container metadata, in place.
///
/// The replacement is the same length, so the metadata region, the directories and
/// the payload offsets stay where they are. The result is a container that is
/// structurally identical to `bound.hpsi` and declares a dtype the document does
/// not: the v3 source plane is the only rule that can catch it.
fn tamper_provenance_dtype(raw: &mut [u8], tensor: &str, from: &str, to: &str) {
    assert_eq!(
        from.len(),
        to.len(),
        "the tamper must preserve the byte count"
    );
    let anchor = format!("\"name\":\"{tensor}\"");
    let anchor_at = raw
        .windows(anchor.len())
        .position(|window| window == anchor.as_bytes())
        .unwrap_or_else(|| panic!("the container records `{tensor}`"));
    let needle = format!("\"source_dtype\":\"{from}\"");
    let at = raw[anchor_at..]
        .windows(needle.len())
        .position(|window| window == needle.as_bytes())
        .map(|offset| anchor_at + offset)
        .unwrap_or_else(|| panic!("`{tensor}` records a dtype"));
    let replacement = format!("\"source_dtype\":\"{to}\"");
    raw[at..at + needle.len()].copy_from_slice(replacement.as_bytes());
}

fn violation_codes(document: &[u8], container: &[u8], config: &[u8]) -> BTreeSet<String> {
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(container.to_vec()));
    let reader = ModelReader::open(source.clone(), &ReaderLimits::default()).expect("container");
    let container_source = ContainerSource::from_reader(reader, source);
    let report = verify_container(
        document,
        &container_source,
        Some(config),
        BindingMode::Optional,
    );
    report
        .lines
        .iter()
        .filter(|line| line.severity == Severity::Violation)
        .map(|line| line.code.to_owned())
        .collect()
}

fn open_memory(
    document: &[u8],
    container: Vec<u8>,
    expectation: &CheckpointExpectation,
    limits: IntegrationLimits,
) -> Result<ExperimentalIntegration, hpsi_ops::IntegrationError> {
    let mut phases = IntegrationPhases::default();
    ExperimentalIntegration::open_owned(
        document,
        &fixture_config(),
        container,
        expectation,
        limits,
        &mut phases,
    )
}

// --------------------------------------------------------------------------
// A source that counts reads and can fail a byte range
// --------------------------------------------------------------------------

struct ProbeSource {
    bytes: Vec<u8>,
    payload_start: u64,
    reads: AtomicUsize,
    bytes_read: AtomicUsize,
    payload_reads: AtomicUsize,
    /// `(start, end)` of a range whose reads fail, or `u64::MAX` for none.
    fail_start: std::sync::atomic::AtomicU64,
    fail_end: std::sync::atomic::AtomicU64,
}

impl ProbeSource {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Self::with_failure(bytes, u64::MAX, u64::MAX)
    }

    /// A source whose every read intersecting `start..end` fails.
    fn failing(bytes: Vec<u8>, start: u64, end: u64) -> Arc<Self> {
        Self::with_failure(bytes, start, end)
    }

    fn with_failure(bytes: Vec<u8>, fail_start: u64, fail_end: u64) -> Arc<Self> {
        // The payload region offset is the eighth `u64` of the v0.1 header.
        let payload_start = u64::from_le_bytes(bytes[72..80].try_into().expect("header"));
        Arc::new(Self {
            bytes,
            payload_start,
            reads: AtomicUsize::new(0),
            bytes_read: AtomicUsize::new(0),
            payload_reads: AtomicUsize::new(0),
            fail_start: std::sync::atomic::AtomicU64::new(fail_start),
            fail_end: std::sync::atomic::AtomicU64::new(fail_end),
        })
    }

    /// Reads that start inside the payload region.
    fn payload_reads(&self) -> usize {
        self.payload_reads.load(Ordering::Relaxed)
    }

    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }

    fn bytes_read(&self) -> usize {
        self.bytes_read.load(Ordering::Relaxed)
    }
}

impl RandomAccessSource for ProbeSource {
    fn len(&self) -> hpsi_format::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> hpsi_format::Result<()> {
        let (start, end) = (
            self.fail_start.load(Ordering::Relaxed),
            self.fail_end.load(Ordering::Relaxed),
        );
        {
            let read_end = offset + buffer.len() as u64;
            if start != u64::MAX && offset < end && read_end > start {
                return Err(hpsi_format::FormatError::Io(
                    "injected read failure in the probed range".to_owned(),
                ));
            }
        }
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes_read.fetch_add(buffer.len(), Ordering::Relaxed);
        if offset >= self.payload_start {
            self.payload_reads.fetch_add(1, Ordering::Relaxed);
        }
        let start = usize::try_from(offset)
            .map_err(|_| hpsi_format::FormatError::InvalidRegion("probe offset"))?;
        let end = start
            .checked_add(buffer.len())
            .ok_or(hpsi_format::FormatError::InvalidRegion("probe range"))?;
        let slice = self
            .bytes
            .get(start..end)
            .ok_or(hpsi_format::FormatError::InvalidRegion("probe range"))?;
        buffer.copy_from_slice(slice);
        Ok(())
    }
}

/// Byte span of one tensor's stored payload, or `None` when the container does not
/// carry it.
fn tensor_span(raw: &[u8], name: &str) -> Option<(u64, u64)> {
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(raw.to_vec()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).ok()?;
    let descriptor = reader.tensors().iter().find(|descriptor| {
        reader
            .metadata
            .tensor_names
            .get(descriptor.name_ref as usize)
            .map(String::as_str)
            == Some(name)
    })?;
    let mut start = u64::MAX;
    let mut end = 0_u64;
    for block_id in 0..descriptor.block_count {
        let block = reader.block(descriptor.tensor_id, block_id).ok()?;
        start = start.min(block.payload_offset);
        end = end.max(block.payload_offset + block.payload_length);
    }
    (start != u64::MAX).then_some((start, end))
}

// ==========================================================================
// Positive integration
// ==========================================================================

#[test]
fn the_pinned_pythia_checkpoint_integrates_end_to_end() {
    let Some((integration, phases)) = pythia() else {
        eprintln!("skipping: the pinned Pythia artifact is not present");
        return;
    };

    // Identity: the document is the pinned checkpoint and the config is the one
    // the document declares.
    assert_eq!(
        integration.identity().model_id,
        "EleutherAI/pythia-70m-deduped"
    );
    assert_eq!(
        integration.identity().revision,
        "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
    );
    assert_eq!(integration.identity().tie_word_embeddings, Some(false));
    assert_eq!(integration.identity().vocab_size, Some(50_304));
    assert_eq!(integration.identity().hidden_size, Some(512));

    // The container was read once and is owned. The digest is not computed by
    // opening (G-9): it is requested here and names the exact bytes on disk.
    let bytes = match integration.snapshot() {
        hpsi_ops::ContainerSnapshot::Owned { bytes } => {
            assert_eq!(*bytes, 29_844_284);
            assert_eq!(
                integration.container_digest().expect("digest"),
                hpsi_ops::sha256::digest_hex(&std::fs::read(pythia_container().unwrap()).unwrap())
            );
            *bytes
        }
        other => panic!("expected an owned snapshot, got {other:?}"),
    };
    assert_eq!(
        phases.container_digest_nanos, 0,
        "opening must not hash the container"
    );
    assert!(phases.snapshot_nanos > 0);
    assert!(phases.total_nanos >= phases.load_nanos);
    assert!(bytes > integration.model().resident_bytes());

    // B2.5's loader delivered 62 payloads, 26 quantized sources and six masks.
    assert_eq!(integration.model().len(), 62);
    assert_eq!(integration.model().quantized().len(), 26);
    assert_eq!(integration.model().fingerprint(), "hpsi-fp/gpt_neox/1");
    let masks = integration
        .mask_set()
        .expect("the checkpoint declares six masks");
    assert_eq!(masks.len(), 6);
    assert_eq!(masks.side(), 2048);
    assert_eq!(masks.snapshot_bytes(), 25_165_824);
    assert_eq!(integration.model().resident_bytes(), 25_247_852);

    // The binding names the table, its shape and the pair's identities.
    let binding = integration.binding();
    assert_eq!(binding.name, EMBED_IN);
    assert_eq!((binding.rows, binding.cols), (50_304, 512));
    assert_eq!(binding.codebook_count, 1);
    assert_eq!(binding.codebook_bytes, 512);
    assert_eq!(binding.indices_bytes, 1_609_728);
    // The document's digest describes the logical tensor, and it is not either
    // stored payload's digest: the two claims are kept apart.
    let declared = binding.declared_source_sha256.as_deref().expect("declared");
    assert_eq!(
        declared,
        "15f587c4f9c84039feb9d4197d51ff656160ddcd079bce2fc1ef14b0c835b371"
    );
    assert_ne!(declared, binding.codebook_sha256);
    assert_ne!(declared, binding.indices_sha256);

    // Lookup: the first and last rows are addressable, a repeated id is decoded
    // twice into bit-identical values, and the output has the declared width.
    let cols = binding.cols;
    let first = integration.lookup_embeddings(&[0]).expect("row 0");
    let last = integration
        .lookup_embeddings(&[50_303])
        .expect("the last row");
    assert_eq!(first.len(), cols);
    assert_eq!(last.len(), cols);
    let repeated = integration
        .lookup_embeddings(&[0, 50_303, 0])
        .expect("batch");
    assert_eq!(repeated.len(), 3 * cols);
    assert_eq!(repeated[..cols], first[..]);
    assert_eq!(repeated[cols..2 * cols], last[..]);
    assert_eq!(repeated[..cols], repeated[2 * cols..]);
    // Two calls produce the same bits, not merely the same numbers.
    let again = integration
        .lookup_embeddings(&[0, 50_303, 0])
        .expect("batch");
    assert_eq!(
        repeated
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        again
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    );

    // Masks are consumable by window, and the window is the causal row.
    let window = integration.mask_row(0, 0).expect("row 0");
    assert_eq!(window.len(), 2048);
    assert_eq!(window[0], 1);
    assert_eq!(window[1], 0);
    let last_row = integration.mask_row(5, 2047).expect("the last row");
    assert!(last_row.iter().all(|byte| *byte == 1));

    // The coverage matrix classifies every document entry exactly once.
    let document = parse(&pythia_document()).expect("document");
    let matrix = coverage_matrix(&document, integration);
    assert_eq!(matrix.len(), 94);
    assert!(matrix.iter().all(|row| row.coverage != Coverage::Missing));
    let counts = |coverage: Coverage| matrix.iter().filter(|row| row.coverage == coverage).count();
    assert_eq!(counts(Coverage::LoadedPayload), 62);
    assert_eq!(counts(Coverage::LoadedMask), 6);
    assert_eq!(counts(Coverage::QuantizedConsumed), 1);
    assert_eq!(counts(Coverage::QuantizedNotConsumed), 25);
}

#[test]
fn the_tied_fixture_reports_the_output_embedding_as_absent_by_design() {
    let integration = open_fixture();
    assert_eq!(integration.identity().tie_word_embeddings, Some(true));
    assert_eq!(integration.model().len(), 22);
    assert_eq!(integration.model().quantized().len(), 9);
    assert!(integration.model().tensor("embed_out.weight").is_none());

    let document = parse(&fixture_document()).expect("document");
    let matrix = coverage_matrix(&document, &integration);
    let absent = matrix
        .iter()
        .find(|row| row.name == "embed_out.weight")
        .expect("the matrix reports the absent output head");
    assert_eq!(absent.coverage, Coverage::AbsentByDesign);
    assert!(
        absent.evidence.contains("tied_embedding"),
        "{}",
        absent.evidence
    );
    assert_eq!(
        matrix
            .iter()
            .filter(|row| row.coverage == Coverage::QuantizedConsumed)
            .count(),
        1
    );

    // The tied checkpoint's table is the tiny one, and its lookup still works.
    assert_eq!(
        (integration.binding().rows, integration.binding().cols),
        (16, 32)
    );
    let values = integration.lookup_embeddings(&[0, 15, 0]).expect("lookup");
    assert_eq!(values.len(), 3 * 32);
    assert_eq!(values[..32], values[64..]);
}

#[test]
fn the_lookup_matches_an_independent_decode_of_the_same_bytes() {
    let integration = open_fixture();
    // A fresh reader on the file, independent of the integration's source handle:
    // the codebook and selectors are read again from the container and decoded by
    // `VqMatrixView`, which shares no addressing code with the block-wise lookup.
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(FileSource::open(fixture_container()).expect("container"));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    let binding = integration.binding();
    let codebook_tensor = reader.tensor(binding.codebook_tensor_id).expect("codebook");
    let indices_tensor = reader.tensor(binding.indices_tensor_id).expect("indices");
    let mut codebook_bytes = Vec::new();
    for block_id in 0..codebook_tensor.block_count {
        codebook_bytes.extend_from_slice(
            &reader
                .read_block(codebook_tensor.tensor_id, block_id)
                .unwrap()
                .payload,
        );
    }
    let mut indices_bytes = Vec::new();
    for block_id in 0..indices_tensor.block_count {
        indices_bytes.extend_from_slice(
            &reader
                .read_block(indices_tensor.tensor_id, block_id)
                .unwrap()
                .payload,
        );
    }
    assert_eq!(
        hpsi_ops::sha256::digest_hex(&codebook_bytes),
        binding.codebook_sha256
    );
    assert_eq!(
        hpsi_ops::sha256::digest_hex(&indices_bytes),
        binding.indices_sha256
    );
    let codebook: Vec<f32> = codebook_bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    let view = VqMatrixView::new(
        binding.rows,
        binding.cols,
        binding.codebook_count,
        &codebook,
        &indices_bytes,
    )
    .expect("the pair is a valid VQ matrix");
    let ids: [u32; 6] = [0, 1, 7, 15, 8, 0];
    let mut reference = vec![0.0_f32; ids.len() * binding.cols];
    view.decode_rows(&ids, &mut reference)
        .expect("reference decode");
    let integrated = integration.lookup_embeddings(&ids).expect("lookup");
    for (position, (expected, observed)) in reference.iter().zip(integrated.iter()).enumerate() {
        assert_eq!(
            expected.to_bits(),
            observed.to_bits(),
            "value {position} differs: {expected} vs {observed}"
        );
    }
}

#[test]
fn the_boundary_audit_rechecks_every_loaded_byte() {
    let integration = open_fixture();
    let evidence = integration.audit_boundaries().expect("boundaries");
    assert_eq!(evidence.masks_hashed, 2);
    assert_eq!(evidence.mask_bytes, 128);
    assert_eq!(evidence.tensors_hashed, 22);
    assert_eq!(evidence.tensor_bytes, 1_572);
    assert!(evidence.pair_digests_confirmed);
    assert_eq!(
        evidence.document_sha256,
        hpsi_ops::sha256::digest_hex(&fixture_document())
    );
    assert_eq!(
        evidence.config_sha256,
        hpsi_ops::sha256::digest_hex(&fixture_config())
    );
}

#[test]
fn the_lookup_outlives_a_rewritten_origin() {
    // A private copy of the fixture, so the committed file is never touched.
    let unique = format!(
        "hpsi-b26-origin-{}-{:?}.hpsi",
        std::process::id(),
        std::thread::current().id()
    );
    let path = std::env::temp_dir().join(unique.replace(['(', ')', ' '], ""));
    let mut bytes = std::fs::read(fixture_container()).expect("container");
    std::fs::write(&path, &bytes).expect("copy");

    let (integration, _) = ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &path,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect("the copy integrates");
    let ids: [u32; 3] = [0, 7, 15];
    let before = integration.lookup_embeddings(&ids).expect("lookup before");
    let mask_before = integration.mask_row(0, 5).expect("mask before");

    // Rewrite every byte of the origin with a different value, preserving length.
    for byte in bytes.iter_mut() {
        *byte = 0xA5;
    }
    std::fs::write(&path, &bytes).expect("rewrite");

    let after = integration.lookup_embeddings(&ids).expect("lookup after");
    assert_eq!(
        before
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        after
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        "the snapshot must not follow the file"
    );
    assert_eq!(integration.mask_row(0, 5).expect("mask after"), mask_before);
    integration
        .confirm_embedding_digests()
        .expect("the pair still hashes to the binding");

    // And the rewrite is real: a fresh open of the same path cannot load.
    let fresh = ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &path,
        &fixture_expectation(),
        IntegrationLimits::default(),
    );
    assert!(
        fresh.is_err(),
        "a rewritten container must not load; the origin test would be vacuous"
    );

    let _ = std::fs::remove_file(&path);
}

// ==========================================================================
// Adversarial: identity, document, manifest and binding
// ==========================================================================

#[test]
fn a_different_checkpoint_identity_is_refused_before_the_container_is_read() {
    let bytes = std::fs::read(fixture_container()).expect("container");
    let probe = ProbeSource::new(bytes);
    let source: Arc<dyn RandomAccessSource> = probe.clone();
    let mut phases = IntegrationPhases::default();

    for expectation in [
        CheckpointExpectation {
            revision: "1".repeat(40),
            ..fixture_expectation()
        },
        CheckpointExpectation {
            model_id: "EleutherAI/pythia-70m-deduped".to_owned(),
            ..fixture_expectation()
        },
        CheckpointExpectation {
            fingerprint: "hpsi-fp/other/1".to_owned(),
            ..fixture_expectation()
        },
    ] {
        let error = ExperimentalIntegration::open_source(
            &fixture_document(),
            &fixture_config(),
            source.clone(),
            &expectation,
            IntegrationLimits::default(),
            &mut phases,
        )
        .expect_err("a different identity must be refused");
        assert_eq!(error.failure, IntegrationFailure::Identity, "{error}");
    }
    assert_eq!(
        probe.reads(),
        0,
        "identity is decided before a single container byte is read"
    );
}

#[test]
fn a_configuration_that_is_not_the_bound_one_is_refused_before_the_container_is_read() {
    let probe = ProbeSource::new(std::fs::read(fixture_container()).expect("container"));
    let source: Arc<dyn RandomAccessSource> = probe.clone();
    let mut config = fixture_config();
    config.extend_from_slice(b" \n");
    let mut phases = IntegrationPhases::default();
    let error = ExperimentalIntegration::open_source(
        &fixture_document(),
        &config,
        source,
        &fixture_expectation(),
        IntegrationLimits::default(),
        &mut phases,
    )
    .expect_err("a different configuration must be refused");
    assert_eq!(error.failure, IntegrationFailure::Identity, "{error}");
    assert!(error.detail.contains("bytes"), "{error}");
    assert_eq!(probe.reads(), 0);
}

#[test]
fn a_malformed_document_is_refused_as_a_document_failure() {
    let bytes = std::fs::read(fixture_container()).expect("container");
    for document in [
        b"not json".to_vec(),
        // A well-formed JSON object that is not a v3 document.
        b"{\"format\":\"other\",\"version\":3}".to_vec(),
    ] {
        let error = open_memory(
            &document,
            bytes.clone(),
            &fixture_expectation(),
            IntegrationLimits::default(),
        )
        .expect_err("a malformed document must be refused");
        assert_eq!(error.failure, IntegrationFailure::Document, "{error}");
    }
}

#[test]
fn a_container_that_declares_a_different_source_digest_is_refused() {
    // `qdeclared-mismatch.hpsi` is `bound.hpsi` with one `source_sha256` changed to
    // zeros and the manifest declaration intact, so the binding still holds and the
    // source plane is what refuses.
    let container = committed_container("qdeclared-mismatch.hpsi");
    let codes = violation_codes(&fixture_document(), &container, &fixture_config());
    assert!(
        codes.iter().any(|code| code.contains("sha256_mismatch")),
        "expected a digest violation, got {codes:?}"
    );
    let error = open_memory(
        &fixture_document(),
        container,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a wrong source digest must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
    assert!(error.detail.contains("manifest"), "{error}");
}

#[test]
fn a_document_that_was_edited_cannot_keep_its_binding() {
    // Editing a v3-bound document changes its SHA-256, so the binding plane refuses
    // before the edited field is even inspected. This is why the shape, dtype and
    // digest rules above are exercised from the container side: a document edit
    // never reaches them.
    let other = std::fs::read(fixtures().join("documents/manifest-other.json")).expect("document");
    let codes = violation_codes(
        &other,
        &std::fs::read(fixture_container()).unwrap(),
        &fixture_config(),
    );
    assert!(
        codes.iter().any(|code| code.starts_with("v3.binding.")),
        "expected a binding violation, got {codes:?}"
    );
    let error = open_memory(
        &other,
        std::fs::read(fixture_container()).expect("container"),
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("an edited document must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
    assert!(error.detail.contains("manifest"), "{error}");
}

#[test]
fn a_container_whose_stored_shape_contradicts_the_document_is_refused() {
    // `bound-stored-rank1.hpsi` stores one scalar as `[1]` while the document
    // declares `[]`. The binding is intact; the source plane is the gate.
    let container = committed_container("bound-stored-rank1.hpsi");
    let codes = violation_codes(&fixture_document(), &container, &fixture_config());
    assert!(
        codes.iter().any(|code| code.contains("shape_mismatch")),
        "expected a shape violation, got {codes:?}"
    );
    let error = open_memory(
        &fixture_document(),
        container,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a contradicting stored shape must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
    assert!(error.detail.contains("manifest"), "{error}");
}

#[test]
fn a_container_whose_declared_dtype_contradicts_the_document_is_refused() {
    let mut container = std::fs::read(fixture_container()).expect("container");
    tamper_provenance_dtype(
        &mut container,
        "gpt_neox.layers.0.attention.dense.weight",
        "F16",
        "F32",
    );
    let codes = violation_codes(&fixture_document(), &container, &fixture_config());
    assert!(
        codes.iter().any(|code| code.contains("dtype_mismatch")),
        "expected a dtype violation, got {codes:?}"
    );
    let error = open_memory(
        &fixture_document(),
        container,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a contradicting dtype must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
}

#[test]
fn a_document_entry_the_container_cannot_satisfy_is_refused_as_missing() {
    let document = mutated_document(&fixture_document(), |document| {
        entry(document, NORM_WEIGHT)["name"] =
            serde_json::json!("gpt_neox.final_layer_norm.weight.missing");
    });
    let error = open_memory(
        &document,
        std::fs::read(fixture_container()).expect("container"),
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a described tensor with no payload must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
    assert!(
        error.detail.contains("missing"),
        "the loader must classify it as missing: {error}"
    );
}

#[test]
fn a_container_that_declares_a_different_manifest_is_refused_by_the_binding() {
    // `qmanifests-sha.hpsi` declares a manifest digest of zeros. The document is the
    // genuine one, so the binding is what fails: the container does not declare the
    // manifest it was verified against.
    let container = committed_container("qmanifests-sha.hpsi");
    let codes = violation_codes(&fixture_document(), &container, &fixture_config());
    assert!(
        codes
            .iter()
            .any(|code| code.starts_with("v3.binding.manifest")),
        "expected a binding violation, got {codes:?}"
    );
    let error = open_memory(
        &fixture_document(),
        container,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a container that declares another manifest must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
    assert!(error.detail.contains("manifest"), "{error}");
}

#[test]
fn a_mask_without_a_predicate_cannot_even_be_described() {
    // There is no path to an unverified mask because a mask cannot be described
    // without its predicate: the schema refuses the document before any mask byte
    // is considered. The gate is `Document`, not `Load`, and that is the stronger
    // result.
    let document = mutated_document(&fixture_document(), |document| {
        let mask = entry(document, MASK_0);
        mask.as_object_mut().expect("object").remove("predicate");
    });
    let codes = violation_codes(
        &document,
        &std::fs::read(fixture_container()).unwrap(),
        &fixture_config(),
    );
    assert!(
        codes
            .iter()
            .any(|code| code.contains("predicate") || code.contains("field_required")),
        "expected the mask predicate to be required, got {codes:?}"
    );
    let error = open_memory(
        &document,
        std::fs::read(fixture_container()).expect("container"),
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a mask without its predicate must not integrate");
    assert_eq!(error.failure, IntegrationFailure::Document, "{error}");
    assert!(error.detail.contains("predicate"), "{error}");

    // And in an accepted integration a mask is not reachable as a payload: the
    // payload path cannot serve mask bytes around the verified snapshot.
    let integration = open_fixture();
    assert!(integration.mask_set().is_some());
    assert!(integration.model().tensor(MASK_0).is_none());
}

#[test]
fn a_container_whose_mask_was_tampered_is_refused() {
    // `qtampered-mask.hpsi` has one mask byte changed with the CRCs refreshed: a
    // container that `hpsi verify` accepts. The mask gate is what refuses it.
    let container = committed_container("qtampered-mask.hpsi");
    let codes = violation_codes(&fixture_document(), &container, &fixture_config());
    assert!(!codes.is_empty(), "the tampered mask must be a violation");
    let error = open_memory(
        &fixture_document(),
        container,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a tampered mask must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
}

// ==========================================================================
// Adversarial: budgets, reads and the kernel
// ==========================================================================

#[test]
fn an_insufficient_resident_budget_is_refused_before_any_payload_is_read() {
    let probe = ProbeSource::new(std::fs::read(fixture_container()).expect("container"));
    let source: Arc<dyn RandomAccessSource> = probe.clone();
    let mut phases = IntegrationPhases::default();
    let limits = IntegrationLimits {
        loader: hpsi_ops::LoaderLimits {
            max_resident_bytes: 1_699,
            ..hpsi_ops::LoaderLimits::default()
        },
        ..IntegrationLimits::default()
    };
    let error = ExperimentalIntegration::open_source(
        &fixture_document(),
        &fixture_config(),
        source,
        &fixture_expectation(),
        limits,
        &mut phases,
    )
    .expect_err("one byte below the resident total must be refused");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
    assert!(error.detail.contains("budget"), "{error}");
    // A budget refusal happens before verification, so no read may land in the
    // payload region at all.
    assert_eq!(
        probe.payload_reads(),
        0,
        "no payload read may occur before the budget gate: {} payload reads, {} bytes total",
        probe.payload_reads(),
        probe.bytes_read()
    );
}

#[test]
fn a_container_above_the_profile_is_refused_before_it_is_read() {
    let bytes = std::fs::read(fixture_container()).expect("container");
    let limits = IntegrationLimits {
        max_container_bytes: 1_024,
        ..IntegrationLimits::default()
    };
    let error = open_memory(&fixture_document(), bytes, &fixture_expectation(), limits)
        .expect_err("an oversized container must be refused");
    assert_eq!(error.failure, IntegrationFailure::Limit, "{error}");
    assert!(
        error.detail.contains("263") || error.detail.contains("1024"),
        "{error}"
    );
}

#[test]
fn an_injected_read_failure_while_loading_leaves_no_integration() {
    let bytes = std::fs::read(fixture_container()).expect("container");
    let (start, end) = tensor_span(&bytes, NORM_WEIGHT).expect("span");
    let probe = ProbeSource::failing(bytes, start, end);
    let source: Arc<dyn RandomAccessSource> = probe.clone();
    let mut phases = IntegrationPhases::default();
    let error = ExperimentalIntegration::open_source(
        &fixture_document(),
        &fixture_config(),
        source,
        &fixture_expectation(),
        IntegrationLimits::default(),
        &mut phases,
    )
    .expect_err("a payload that cannot be read must not produce a model");
    assert_eq!(error.failure, IntegrationFailure::Load, "{error}");
    assert!(probe.reads() > 0, "the failure must have been injected");
    assert!(
        error.detail.contains(NORM_WEIGHT),
        "the refusal must name the unreadable tensor: {error}"
    );
}

#[test]
fn a_failure_between_subsystems_leaves_no_integration() {
    // The pair is read by the binding and by the lookup kernel; the loader does
    // not load it (it is a quantized source) and the v3 verification only compares
    // its declared identity. Failing exactly that range therefore exercises a
    // failure *after* a successful load.
    let bytes = std::fs::read(fixture_container()).expect("container");
    let (start, end) = tensor_span(&bytes, &format!("{EMBED_IN}.hpsi_vq.indices")).expect("span");
    let probe = ProbeSource::failing(bytes, start, end);
    let source: Arc<dyn RandomAccessSource> = probe.clone();
    let mut phases = IntegrationPhases::default();
    let error = ExperimentalIntegration::open_source(
        &fixture_document(),
        &fixture_config(),
        source,
        &fixture_expectation(),
        IntegrationLimits::default(),
        &mut phases,
    )
    .expect_err("an embedding pair that cannot be read must not produce an integration");
    assert_eq!(error.failure, IntegrationFailure::Source, "{error}");
    // The loader had already succeeded, which is what makes this a cross-subsystem
    // failure rather than a load failure.
    assert!(
        phases.load.payload_reads > 0,
        "the loader must have completed its own payload reads first"
    );
}

#[test]
fn a_lookup_above_the_profile_is_refused_without_building_an_executor() {
    let integration = open_fixture();
    let cols = integration.binding().cols as u64;

    let narrow = ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &fixture_container(),
        &fixture_expectation(),
        IntegrationLimits {
            max_lookup_rows: 2,
            ..IntegrationLimits::default()
        },
    )
    .expect("still integrates")
    .0;
    let error = narrow
        .lookup_embeddings(&[0, 1, 2])
        .expect_err("three rows exceed a ceiling of two");
    assert_eq!(error.failure, IntegrationFailure::Limit, "{error}");
    assert!(error.detail.contains("rows"), "{error}");
    narrow.lookup_embeddings(&[0, 1]).expect("two rows fit");

    let tight = ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &fixture_container(),
        &fixture_expectation(),
        IntegrationLimits {
            max_lookup_output_bytes: cols * 4,
            ..IntegrationLimits::default()
        },
    )
    .expect("still integrates")
    .0;
    tight.lookup_embeddings(&[0]).expect("one row fits");
    let error = tight
        .lookup_embeddings(&[0, 1])
        .expect_err("two rows exceed the byte ceiling");
    assert_eq!(error.failure, IntegrationFailure::Limit, "{error}");
    assert!(error.detail.contains("bytes"), "{error}");
    let _ = integration;
}

#[test]
fn a_row_outside_the_table_is_refused_by_the_kernel() {
    let integration = open_fixture();
    let rows = integration.binding().rows as u32;
    let error = integration
        .lookup_embeddings(&[rows])
        .expect_err("one past the last row must be refused");
    assert_eq!(error.failure, IntegrationFailure::Lookup, "{error}");
    assert!(error.detail.contains("row"), "{error}");
    let error = integration
        .lookup_embeddings(&[u32::MAX])
        .expect_err("u32::MAX must be refused");
    assert_eq!(error.failure, IntegrationFailure::Lookup, "{error}");
    // The last valid row still works, so the domain is a bound and not an
    // off-by-one rejection.
    integration
        .lookup_embeddings(&[rows - 1])
        .expect("the last row is addressable");
}

#[test]
fn a_request_for_a_tensor_that_is_not_the_embedding_cannot_be_bound() {
    // The integration binds exactly one tensor and offers no seam to bind another:
    // the only constructor of a binding is inside `open`, and `lookup_embeddings`
    // uses the binding it produced. This test fixes that the public surface has no
    // "load this other tensor through the kernel" path.
    let integration = open_fixture();
    assert_eq!(integration.binding().name, EMBED_IN);
    assert_ne!(
        integration.binding().name,
        "gpt_neox.layers.0.attention.dense.weight"
    );
    assert!(
        integration
            .model()
            .tensor("gpt_neox.layers.0.attention.dense.weight")
            .is_none()
    );
}

#[test]
fn the_integrated_lookup_reproduces_the_original_dense_embedding_bit_for_bit() {
    // The tiny tied fixture is the one checkpoint here whose dense source is
    // committed: the document names `tiny-tied.safetensors`, and its bytes hash to
    // the digest the document declares. For this table the VQ representation is
    // lossless, so the integrated lookup can be compared with the *original* dense
    // tensor, not only with the stored pair.
    let integration = open_fixture();
    let source_path = repository().join("tests/fixtures/manifest_v3/corpus/tiny-tied.safetensors");
    let raw = std::fs::read(&source_path).expect("the committed dense source");
    let document: serde_json::Value =
        serde_json::from_slice(&fixture_document()).expect("document JSON");
    let declared = &document["model"]["files"][0];
    assert_eq!(declared["path"].as_str(), Some("tiny-tied.safetensors"));
    assert_eq!(declared["bytes"].as_u64(), Some(raw.len() as u64));
    assert_eq!(
        declared["sha256"].as_str(),
        Some(hpsi_ops::sha256::digest_hex(&raw).as_str()),
        "the dense source must be the file the document names"
    );

    let source = hpsi_ops::SafeTensorFile::open(
        Arc::new(hpsi_format::MemorySource::new(raw)),
        64 * 1024 * 1024,
    )
    .expect("the committed Safetensors file parses");
    let info = source
        .tensors()
        .iter()
        .find(|tensor| tensor.name == EMBED_IN)
        .expect("the source carries the input embedding");
    assert_eq!(info.shape, vec![16, 32]);
    let total = 16 * 32;
    let original = source
        .read_f32_elements(EMBED_IN, 0, total)
        .expect("the dense values decode");
    assert_eq!(original.len(), total as usize);

    let rows: Vec<u32> = (0..16).collect();
    let decoded = integration.lookup_embeddings(&rows).expect("lookup");
    assert_eq!(decoded.len(), original.len());
    for (position, (expected, observed)) in original.iter().zip(decoded.iter()).enumerate() {
        assert_eq!(
            expected.to_bits(),
            observed.to_bits(),
            "value {position} (row {}, column {}) differs from the dense source: {expected} vs {observed}",
            position / 32,
            position % 32
        );
    }
}
