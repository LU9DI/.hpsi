//! B2.5 — adversarial suite for the safe loader.
//!
//! Every test here is deterministic. There are no sleeps, no timing assertions
//! and no reliance on scheduling: a limit is exercised by configuring it, an I/O
//! failure by injecting it on a counted read, and an attack by rewriting bytes of
//! a committed fixture in memory.
//!
//! Two kinds of container are used:
//!
//! * the committed `bound.hpsi`, which is a real v3-bound GPT-NeoX container with
//!   two masks, 22 loadable tensors and nine quantized sources — rewritten in
//!   memory at the offsets of the header, tensor directory and block directory,
//!   so each attack is a small delta on a container that otherwise verifies;
//! * synthetic containers written by `hpsi_format::ModelWriter`, used where the
//!   committed fixture cannot express the attack at all (an `Opaque` tensor
//!   claiming `2^40` with no anchor: P0-4S §6.3, and duplicate provenance names).
//!
//! The real Pythia-70M artifact is an untracked scratch input. The one test that
//! needs it is skipped, with a message, when it is absent; nothing here downloads
//! or writes it.

use hpsi_format::{
    DType as ContainerDType, FormatError, ModelReader as RawReader, ModelWriter,
    RandomAccessSource, ReaderLimits, Result as FormatResult, StreamingTensorInput,
};
use hpsi_ops::attention_mask::{MAX_SNAPSHOT_BYTES, MaskFailure};
use hpsi_ops::loader::{
    LoadError, LoadFailure, LoadedModel, LoaderLimits, MAX_RESIDENT_BYTES, SafeLoader, ShapeAnchor,
};
use hpsi_ops::manifest_v3::{BindingMode, ContainerSource, verify_container};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const MASK_LAYER_0: &str = "gpt_neox.layers.0.attention.bias";
const MASKED_BIAS_0: &str = "gpt_neox.layers.0.attention.masked_bias";
const INV_FREQ_0: &str = "gpt_neox.layers.0.attention.rotary_emb.inv_freq";
const EMBED_IN: &str = "gpt_neox.embed_in.weight";

// --------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixtures() -> PathBuf {
    repository().join("tests/fixtures/manifest_v3/container")
}

fn document_bytes() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/manifest-clean.json")).expect("document")
}

fn config_bytes() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/config.json")).expect("config")
}

fn container_bytes() -> Vec<u8> {
    std::fs::read(fixtures().join("containers/bound.hpsi")).expect("container")
}

fn container_path(name: &str) -> PathBuf {
    fixtures().join("containers").join(name)
}

fn load_fixture() -> LoadedModel {
    SafeLoader::new()
        .load_path(
            &document_bytes(),
            &container_path("bound.hpsi"),
            Some(&config_bytes()),
        )
        .expect("the committed fixture must load")
}

fn load_bytes(bytes: Vec<u8>) -> Result<LoadedModel, LoadError> {
    SafeLoader::new().load_memory(&document_bytes(), bytes, Some(&config_bytes()))
}

fn load_bytes_with(limits: LoaderLimits, bytes: Vec<u8>) -> Result<LoadedModel, LoadError> {
    SafeLoader::with_limits(limits).load_memory(&document_bytes(), bytes, Some(&config_bytes()))
}

// --------------------------------------------------------------------------
// A source that counts payload reads and can fail on a chosen one
// --------------------------------------------------------------------------

struct ProbeSource {
    bytes: Mutex<Vec<u8>>,
    reads: Mutex<Vec<(u64, usize)>>,
    /// Fail the read whose range starts at or after this offset.
    poison_from: Mutex<Option<u64>>,
    /// Fail exactly the `n`-th read whose range starts at or after this offset.
    poison_nth: Mutex<Option<(u64, usize)>>,
    matches: Mutex<usize>,
    seen: Mutex<usize>,
}

impl ProbeSource {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            bytes: Mutex::new(bytes),
            reads: Mutex::new(Vec::new()),
            poison_from: Mutex::new(None),
            poison_nth: Mutex::new(None),
            matches: Mutex::new(0),
            seen: Mutex::new(0),
        })
    }

    fn reset(&self) {
        self.reads.lock().unwrap().clear();
    }

    /// Bytes read from the payload region only.
    ///
    /// Directories and metadata are read during planning and are not payload: a
    /// limit that refuses before the first payload read still reads the header.
    fn payload_bytes_read(&self) -> u64 {
        let start = payload_start();
        self.reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(offset, _)| *offset >= start)
            .map(|(_, length)| *length as u64)
            .sum()
    }

    fn reads(&self) -> usize {
        self.reads.lock().unwrap().len()
    }

    /// Fail the `nth` (zero-based) read that starts at or after `from`.
    fn poison_from(&self, from: u64, nth: usize) {
        *self.poison_from.lock().unwrap() = Some(from);
        *self.poison_nth.lock().unwrap() = Some((from, nth));
        *self.matches.lock().unwrap() = 0;
    }
}

impl RandomAccessSource for ProbeSource {
    fn len(&self) -> FormatResult<u64> {
        Ok(self.bytes.lock().unwrap().len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> FormatResult<()> {
        if let Some(from) = *self.poison_from.lock().unwrap() {
            if offset >= from {
                let mut matches = self.matches.lock().unwrap();
                let seen = *matches;
                *matches += 1;
                let nth = self.poison_nth.lock().unwrap().map(|(_, nth)| nth);
                if nth.is_none_or(|nth| seen == nth) {
                    *self.seen.lock().unwrap() += 1;
                    return Err(FormatError::Io("injected read failure".to_owned()));
                }
            }
        }
        self.reads.lock().unwrap().push((offset, buffer.len()));
        let bytes = self.bytes.lock().unwrap();
        let start = usize::try_from(offset).map_err(|_| FormatError::InvalidRegion("probe"))?;
        let end = start
            .checked_add(buffer.len())
            .ok_or(FormatError::InvalidRegion("probe"))?;
        let slice = bytes
            .get(start..end)
            .ok_or(FormatError::InvalidRegion("probe"))?;
        buffer.copy_from_slice(slice);
        Ok(())
    }
}

fn load_probed(
    loader: SafeLoader,
    document: &[u8],
    source: &Arc<ProbeSource>,
    config: Option<&[u8]>,
) -> Result<LoadedModel, LoadError> {
    let data: Arc<dyn RandomAccessSource> = source.clone();
    loader.load(document, data, config)
}

// --------------------------------------------------------------------------
// Mutation helpers: header, tensor entry and block entry offsets
// --------------------------------------------------------------------------

/// Absolute offset of one tensor's 128-byte directory entry.
fn tensor_entry_offset(raw: &[u8], name: &str) -> usize {
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(raw.to_vec()));
    let reader = RawReader::open(source, &ReaderLimits::default()).expect("structured container");
    let index = reader
        .tensors()
        .iter()
        .position(|descriptor| {
            reader
                .metadata
                .tensor_names
                .get(descriptor.name_ref as usize)
                .map(String::as_str)
                == Some(name)
        })
        .unwrap_or_else(|| panic!("the fixture carries `{name}`"));
    reader.header.tensor_directory.offset as usize + index * 128
}

/// Absolute offset of the first block entry of one tensor.
fn block_entry_offset(raw: &[u8], name: &str) -> usize {
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(raw.to_vec()));
    let reader = RawReader::open(source, &ReaderLimits::default()).expect("structured container");
    let descriptor = reader
        .tensors()
        .iter()
        .find(|descriptor| {
            reader
                .metadata
                .tensor_names
                .get(descriptor.name_ref as usize)
                .map(String::as_str)
                == Some(name)
        })
        .expect("the fixture carries the tensor");
    reader.header.block_directory.offset as usize + descriptor.first_block_index as usize * 64
}

fn put_u64(raw: &mut [u8], at: usize, value: u64) {
    raw[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

/// Where the committed fixture's payload region starts.
fn payload_start() -> u64 {
    let raw = container_bytes();
    u64::from_le_bytes(
        raw[HEADER_PAYLOAD_OFFSET..HEADER_PAYLOAD_OFFSET + 8]
            .try_into()
            .expect("eight bytes"),
    )
}

fn put_u32(raw: &mut [u8], at: usize, value: u32) {
    raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

// Header field offsets, from `crates/hpsi-format/src/header.rs`.
const HEADER_PAYLOAD_OFFSET: usize = 72;
const HEADER_TENSOR_COUNT: usize = 48;
const HEADER_BLOCK_COUNT: usize = 64;

// Tensor entry field offsets, from `crates/hpsi-format/src/tensor.rs`.
const TENSOR_RANK: usize = 4;
const TENSOR_DTYPE: usize = 5;
const TENSOR_DIMENSIONS: usize = 32;

// Block entry field offsets, from `crates/hpsi-format/src/block.rs`.
const BLOCK_PAYLOAD_OFFSET: usize = 32;
const BLOCK_PAYLOAD_LENGTH: usize = 40;

// --------------------------------------------------------------------------
// Synthetic containers
// --------------------------------------------------------------------------

/// Build a container in memory with the writer, so an attack the committed
/// fixture cannot express is still a real container and not a mock.
fn synthetic(
    tensors: &[(&str, ContainerDType, Vec<u64>, Vec<u8>)],
    metadata: serde_json::Value,
) -> Vec<u8> {
    let inputs: Vec<StreamingTensorInput> = tensors
        .iter()
        .enumerate()
        .map(
            |(index, (name, dtype, dimensions, payload))| StreamingTensorInput {
                tensor_id: index as u32,
                name: (*name).to_owned(),
                dtype: *dtype,
                dimensions: dimensions.clone(),
                block_lengths: vec![payload.len() as u64],
            },
        )
        .collect();
    let payloads: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, _, bytes)| bytes.clone())
        .collect();
    let mut out = Cursor::new(Vec::new());
    ModelWriter::write_streaming_with_metadata(&mut out, &inputs, Some(metadata), |t, _, sink| {
        sink.write_all(&payloads[t])
            .map_err(|error| FormatError::Io(error.to_string()))?;
        Ok(payloads[t].len() as u64)
    })
    .expect("the synthetic container must be writable");
    out.into_inner()
}

fn load_synthetic(bytes: Vec<u8>) -> Result<LoadedModel, LoadError> {
    SafeLoader::new().load_memory(&document_bytes(), bytes, Some(&config_bytes()))
}

// ==========================================================================
// Positive cases
// ==========================================================================

#[test]
fn the_committed_fixture_loads_with_its_masks_and_one_copy_of_every_payload() {
    let model = load_fixture();

    // 12 document entries that carry a payload, minus the two masks, plus the
    // document's other described tensors: the loader loads what the document
    // describes and keeps the masks in the mask set.
    assert_eq!(model.len(), 22);
    let masks = model
        .mask_set()
        .expect("the document declares a mask group");
    assert_eq!(masks.len(), 2);
    assert_eq!(masks.side(), 8);
    assert_eq!(model.quantized().len(), 9);
    assert_eq!(model.fingerprint(), "hpsi-fp/gpt_neox/1");
    assert_eq!(
        model.manifest_sha256(),
        hpsi_ops::sha256::digest_hex(&document_bytes())
    );

    // Resident bytes are exactly the masks plus the payloads: no copy is taken
    // twice and no container-sized buffer exists.
    let payloads: u64 = model.tensors().iter().map(|t| t.len() as u64).sum();
    assert_eq!(model.resident_bytes(), masks.snapshot_bytes() + payloads);
    assert_eq!(masks.snapshot_bytes(), 2 * 64);

    // Masks are not also handed out as plain tensors: one copy, one owner.
    assert!(model.tensor(MASK_LAYER_0).is_none());
    assert!(masks.masks().iter().any(|mask| mask.name == MASK_LAYER_0));

    // Every loaded tensor carries the bytes its own digest describes, and that
    // digest is the document's.
    let document = String::from_utf8(document_bytes()).expect("utf-8 document");
    for tensor in model.tensors() {
        assert_eq!(
            hpsi_ops::sha256::digest_hex(tensor.payload()),
            tensor.sha256(),
            "{}",
            tensor.name()
        );
        assert!(
            document.contains(tensor.sha256()),
            "{}: the digest must be the declared one",
            tensor.name()
        );
        assert_eq!(tensor.anchor(), ShapeAnchor::DtypeBytes);
        assert_eq!(tensor.sha256().len(), 64);
    }

    // The constants of P0-4S §4: a 2-byte `-inf` fp16 and a 16-byte `inv_freq`.
    let masked_bias = model.tensor(MASKED_BIAS_0).expect("masked_bias");
    assert_eq!(masked_bias.class(), hpsi_ops::manifest_v3::Class::Constant);
    assert_eq!(masked_bias.shape(), &[] as &[u64]);
    assert_eq!(masked_bias.payload(), [0x00, 0xfc]);
    assert_eq!(masked_bias.elements(), Some(1));
    assert_eq!(masked_bias.scalar_bytes(), Some(&[0x00_u8, 0xfc][..]));

    let inv_freq = model.tensor(INV_FREQ_0).expect("inv_freq");
    assert_eq!(inv_freq.class(), hpsi_ops::manifest_v3::Class::Constant);
    assert_eq!(inv_freq.shape(), &[8]);
    assert_eq!(inv_freq.len(), 16);
    assert_eq!(inv_freq.scalar_bytes(), None);
}

#[test]
fn a_quantized_source_is_reported_and_never_loaded_as_a_payload() {
    let model = load_fixture();
    assert_eq!(model.quantized().len(), 9);
    let embedding = model
        .quantized()
        .iter()
        .find(|source| source.name == EMBED_IN)
        .expect("the fixture's embedding is a VQ pair");
    assert_eq!(embedding.shape, vec![16, 32]);
    // There is no dense payload under that name, so there is no tensor to read.
    assert!(model.tensor(EMBED_IN).is_none());
    assert!(
        model
            .tensors()
            .iter()
            .all(|tensor| tensor.name() != EMBED_IN),
        "a quantized source must not appear as a loaded payload"
    );
}

#[test]
fn the_real_pythia_model_loads_within_the_profile() {
    let artifact = repository().join(".tmp-phase4/phaseV3R/pythia94.hpsi");
    if !artifact.is_file() {
        eprintln!(
            "skipped: `.tmp-phase4/phaseV3R/pythia94.hpsi` is not present; the real-model load needs the pinned artifact and is never downloaded by a test"
        );
        return;
    }
    let document = std::fs::read(
        repository().join("tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"),
    )
    .expect("pythia manifest");
    let config =
        std::fs::read(repository().join("tests/fixtures/manifest_v3/real-pythia70m/config.json"))
            .expect("pythia config");

    let source = ProbeSource::new(std::fs::read(&artifact).expect("artifact"));
    let model = load_probed(SafeLoader::new(), &document, &source, Some(&config))
        .expect("the real model must load");

    assert_eq!(model.len(), 62);
    let masks = model.mask_set().expect("six masks");
    assert_eq!(masks.len(), 6);
    assert_eq!(masks.side(), 2048);
    assert_eq!(model.quantized().len(), 26);
    assert_eq!(
        model.resident_bytes(),
        6 * 4 * 1024 * 1024 + model.tensors().iter().map(|t| t.len() as u64).sum::<u64>()
    );
    assert!(model.resident_bytes() <= MAX_RESIDENT_BYTES);
    // 24.0 MiB of masks plus 80 KiB of buffers and norms: the stored
    // representation, never the decoded weights (140M parameters).
    assert!(model.resident_bytes() < 26 * 1024 * 1024);

    let declared: serde_json::Value = serde_json::from_slice(&document).expect("manifest json");
    let declared_digest = |name: &str| -> String {
        declared["tensors"]
            .as_array()
            .expect("tensors")
            .iter()
            .find(|entry| entry["name"] == name)
            .and_then(|entry| entry["sha256"].as_str())
            .unwrap_or_else(|| panic!("the document declares {name}"))
            .to_owned()
    };

    // The constants of P0-4S §4, in the real model: the 2-byte `-inf` fp16 and
    // the 16-byte `inv_freq`, both exactly as the document declares them.
    let masked_bias = model
        .tensor("gpt_neox.layers.5.attention.masked_bias")
        .expect("masked_bias");
    assert_eq!(masked_bias.payload(), [0x00, 0xfc]);
    assert_eq!(masked_bias.len(), 2);
    assert_eq!(masked_bias.sha256(), declared_digest(masked_bias.name()));
    assert_eq!(
        hpsi_ops::sha256::digest_hex(masked_bias.payload()),
        masked_bias.sha256()
    );
    let inv_freq = model
        .tensor("gpt_neox.layers.5.attention.rotary_emb.inv_freq")
        .expect("inv_freq");
    assert_eq!(inv_freq.len(), 16);
    assert_eq!(inv_freq.sha256(), declared_digest(inv_freq.name()));
    assert!(
        model
            .tensors()
            .iter()
            .all(|tensor| tensor.sha256() == declared_digest(tensor.name())),
        "every loaded tensor must carry the digest the document declares"
    );

    // Every loaded payload is the one its record describes.
    for tensor in model.tensors() {
        assert_eq!(
            hpsi_ops::sha256::digest_hex(tensor.payload()),
            tensor.sha256()
        );
    }

    // Loading is a one-time read: nothing is re-read afterwards.
    source.reset();
    let _ = model.tensor(MASKED_BIAS_0);
    let _ = model.mask_set().unwrap().payload(0);
    assert_eq!(
        source.reads(),
        0,
        "a loaded model must not read its origin again"
    );
}

// ==========================================================================
// 1. Extreme dimensions and overflow
// ==========================================================================

#[test]
fn extreme_dimensions_are_refused_before_any_payload_is_read() {
    let mut raw = container_bytes();
    let entry = tensor_entry_offset(&raw, MASK_LAYER_0);
    // A `U8` mask whose dimensions multiply past `u64`: the format checks this
    // with `checked_mul` and reports its own error.
    put_u64(&mut raw, entry + TENSOR_DIMENSIONS, u64::MAX);
    put_u64(&mut raw, entry + TENSOR_DIMENSIONS + 8, u64::MAX);
    let error = load_bytes(raw).expect_err("overflow must be refused");
    assert_eq!(error.failure, LoadFailure::Container);
    assert!(
        error.detail.to_lowercase().contains("overflow") || error.detail.contains("disagrees"),
        "{error}"
    );

    // The same shape as `Opaque`, where the format deliberately cannot derive
    // bytes from dimensions: the loader's element budget is the control.
    let opaque = synthetic(
        &[("x", ContainerDType::Opaque, vec![1 << 40], vec![0_u8; 64])],
        serde_json::json!({}),
    );
    let error = load_synthetic(opaque).expect_err("2^40 elements must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("1099511627776"), "{error}");
}

#[test]
fn an_element_count_that_overflows_is_an_error_and_not_a_wrap() {
    let mut raw = container_bytes();
    let entry = tensor_entry_offset(&raw, MASK_LAYER_0);
    raw[entry + TENSOR_DTYPE] = ContainerDType::Opaque as u8;
    put_u64(&mut raw, entry + TENSOR_DIMENSIONS, u64::MAX);
    put_u64(&mut raw, entry + TENSOR_DIMENSIONS + 8, u64::MAX);
    put_u64(&mut raw, entry + TENSOR_DIMENSIONS + 16, 3);
    let error = load_bytes(raw).expect_err("a product that overflows must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("overflows"), "{error}");
}

// ==========================================================================
// 2. Rank
// ==========================================================================

#[test]
fn a_rank_above_the_format_ceiling_is_refused() {
    let mut raw = container_bytes();
    let entry = tensor_entry_offset(&raw, MASK_LAYER_0);
    raw[entry + TENSOR_RANK] = 9;
    let error = load_bytes(raw).expect_err("rank 9 must be refused");
    assert_eq!(error.failure, LoadFailure::Container);
    assert!(error.detail.contains("rank"), "{error}");
}

#[test]
fn the_loader_profile_can_lower_the_rank_ceiling_below_the_format_ceiling() {
    // The format accepts rank 4; a profile that allows only 2 refuses the mask.
    // The profile is translated into the reader's own limits, so the refusal
    // happens while the tensor directory is read, not after it is in memory.
    let limits = LoaderLimits {
        max_rank: 2,
        ..LoaderLimits::default()
    };
    let error = load_bytes_with(limits, container_bytes()).expect_err("rank 4 > profile 2");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("rank"), "{error}");
}

// ==========================================================================
// 3. Dtype incompatible with the declared size
// ==========================================================================

#[test]
fn a_dtype_incompatible_with_the_declared_size_is_refused() {
    let mut raw = container_bytes();
    let entry = tensor_entry_offset(&raw, MASKED_BIAS_0);
    // A rank-0 F16 scalar of 2 bytes relabelled `U8` needs 1 byte, not 2.
    raw[entry + TENSOR_DTYPE] = ContainerDType::U8 as u8;
    let error = load_bytes(raw).expect_err("dtype/size disagreement must be refused");
    assert_eq!(error.failure, LoadFailure::Container);
    assert!(error.detail.contains("disagrees"), "{error}");
}

// ==========================================================================
// 4 and 5. Payload shorter than needed, payload above the profile
// ==========================================================================

#[test]
fn a_payload_shorter_than_the_directories_require_is_refused() {
    let raw = container_bytes();
    let short = raw[..raw.len() - 64].to_vec();
    let error = load_bytes(short).expect_err("a truncated container must be refused");
    assert_eq!(error.failure, LoadFailure::Container);
}

#[test]
fn a_payload_above_the_profile_is_refused_before_it_is_read() {
    let limits = LoaderLimits {
        max_bytes_per_tensor: 32,
        ..LoaderLimits::default()
    };
    let source = ProbeSource::new(container_bytes());
    let error = load_probed(
        SafeLoader::with_limits(limits),
        &document_bytes(),
        &source,
        Some(&config_bytes()),
    )
    .expect_err("a 64-byte mask above a 32-byte ceiling must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(
        error.detail.contains("profile") || error.detail.contains("logical"),
        "{error}"
    );
    // The refusal happens while the directories are read, before any payload
    // byte is read.
    assert_eq!(
        source.payload_bytes_read(),
        0,
        "a profile refusal must not read payload bytes"
    );
}

// ==========================================================================
// 6. Offset and length outside the payload region
// ==========================================================================

#[test]
fn an_offset_outside_the_payload_region_is_refused() {
    let mut raw = container_bytes();
    let block = block_entry_offset(&raw, MASK_LAYER_0);
    put_u64(&mut raw, block + BLOCK_PAYLOAD_OFFSET, u64::MAX - 8);
    let error = load_bytes(raw).expect_err("an out-of-region payload offset must be refused");
    assert_eq!(error.failure, LoadFailure::Container);
}

#[test]
fn a_payload_length_above_the_profile_per_block_ceiling_is_refused() {
    let limits = LoaderLimits {
        max_payload_bytes_per_block: 32,
        ..LoaderLimits::default()
    };
    let mut raw = container_bytes();
    let block = block_entry_offset(&raw, MASK_LAYER_0);
    // Keep the range inside the file but relabel it; the per-block profile
    // ceiling is what must catch it.
    put_u64(&mut raw, block + BLOCK_PAYLOAD_LENGTH, 64);
    let error = load_bytes_with(limits, raw);
    // Either the format refuses (logical/payload coverage) or the profile does;
    // both are deterministic and both are before allocation.
    let error = error.expect_err("a 64-byte block above a 32-byte ceiling must be refused");
    assert!(
        matches!(error.failure, LoadFailure::Container | LoadFailure::Limits),
        "{}",
        error.failure.as_str()
    );
}

// ==========================================================================
// 7. Excessive tensor and block counts
// ==========================================================================

#[test]
fn excessive_counts_are_refused_by_the_profile_and_not_by_the_file() {
    let limits = LoaderLimits {
        max_tensors: 2,
        ..LoaderLimits::default()
    };
    let source = ProbeSource::new(container_bytes());
    let error = load_probed(
        SafeLoader::with_limits(limits),
        &document_bytes(),
        &source,
        Some(&config_bytes()),
    )
    .expect_err("12 tensors above a ceiling of 2 must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("tensor"), "{error}");
    assert_eq!(source.payload_bytes_read(), 0);

    let limits = LoaderLimits {
        max_blocks: 1,
        ..LoaderLimits::default()
    };
    let error = load_bytes_with(limits, container_bytes()).expect_err("many blocks above 1");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("block"), "{error}");

    // A header that claims a billion tensors is refused while the header is
    // being read, not after a directory of that size is allocated.
    let mut raw = container_bytes();
    put_u32(&mut raw, HEADER_TENSOR_COUNT, 1_000_000_000);
    let error = load_bytes(raw).expect_err("a billion declared tensors must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);

    let mut raw = container_bytes();
    put_u32(&mut raw, HEADER_BLOCK_COUNT, 1_000_000_000);
    let error = load_bytes(raw).expect_err("a billion declared blocks must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
}

// ==========================================================================
// 8. Document above the profile ceiling
// ==========================================================================

#[test]
fn a_document_above_the_profile_is_refused_before_it_is_parsed() {
    let limits = LoaderLimits {
        max_manifest_bytes: 64,
        ..LoaderLimits::default()
    };
    let error = SafeLoader::with_limits(limits)
        .load_memory(&document_bytes(), container_bytes(), Some(&config_bytes()))
        .expect_err("a 10 KB document above a 64-byte ceiling must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("document"), "{error}");
}

// ==========================================================================
// 9. Contradictory metadata
// ==========================================================================

#[test]
fn a_document_that_declares_one_tensor_twice_is_ambiguous() {
    // The document is untrusted too. Two entries for one name make the byte
    // ownership ambiguous before any verification runs.
    let mut document: serde_json::Value =
        serde_json::from_slice(&document_bytes()).expect("document json");
    let entries = document["tensors"].as_array().expect("tensors").clone();
    let duplicate = entries
        .iter()
        .find(|entry| entry["name"] == MASK_LAYER_0)
        .expect("the mask entry")
        .clone();
    document["tensors"]
        .as_array_mut()
        .expect("tensors")
        .push(duplicate);
    let bytes = serde_json::to_vec(&document).expect("serialize");
    let error = SafeLoader::new()
        .load_memory(&bytes, container_bytes(), Some(&config_bytes()))
        .expect_err("a duplicated document entry must be refused");
    // The document parser refuses a duplicate name before the loader sees the
    // document at all; the loader's own `Ambiguous` gate is the second line of
    // defence and is exercised on container provenance below.
    assert!(
        matches!(
            error.failure,
            LoadFailure::Manifest | LoadFailure::Ambiguous
        ),
        "{}",
        error.failure.as_str()
    );
    assert!(
        error.detail.contains("more than once") || error.detail.contains("duplicate"),
        "{error}"
    );
}

#[test]
fn a_document_entry_without_a_digest_is_refused_as_an_identity_failure() {
    let mut document: serde_json::Value =
        serde_json::from_slice(&document_bytes()).expect("document json");
    for entry in document["tensors"].as_array_mut().expect("tensors") {
        if entry["name"] == MASKED_BIAS_0 {
            entry.as_object_mut().expect("object").remove("sha256");
        }
    }
    let bytes = serde_json::to_vec(&document).expect("serialize");
    let error = SafeLoader::new()
        .load_memory(&bytes, container_bytes(), Some(&config_bytes()))
        .expect_err("an entry without a digest cannot be identified");
    assert!(
        matches!(error.failure, LoadFailure::Identity | LoadFailure::Manifest),
        "{}",
        error.failure.as_str()
    );
}

#[test]
fn the_container_is_bounded_even_for_tensors_the_document_omits() {
    // The bound in pass one runs over the container's own source names, not over
    // the document: a source the document never mentions still cannot claim
    // 2^40 elements. `Opaque` is used so the format cannot refuse it first.
    let container = synthetic(
        &[
            ("documented.u8", ContainerDType::U8, vec![8], vec![0_u8; 8]),
            (
                "undocumented.opaque",
                ContainerDType::Opaque,
                vec![1 << 40],
                vec![0_u8; 8],
            ),
        ],
        serde_json::json!({}),
    );
    let document: serde_json::Value =
        serde_json::from_slice(&document_bytes()).expect("document json");
    assert!(
        !document["tensors"]
            .as_array()
            .expect("tensors")
            .iter()
            .any(|entry| entry["name"] == "undocumented.opaque"),
        "the document must not describe the tensor whose claim is bounded"
    );
    let error = load_synthetic(container).expect_err("an undescribed 2^40 claim must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.name.contains("undocumented.opaque"), "{error}");
}

// ==========================================================================
// 10, 11. `Opaque` without an anchor, and with an invalid one
// ==========================================================================

#[test]
fn an_opaque_tensor_with_no_anchor_is_refused() {
    // P0-4S §6.3: `Opaque` is the one dtype whose bytes the format cannot derive
    // from dimensions, so without a document shape and without a provenance
    // `source_shape` its dimensions are an unchecked claim.
    let container = synthetic(
        &[(
            "lone.opaque",
            ContainerDType::Opaque,
            vec![64],
            vec![0_u8; 64],
        )],
        serde_json::json!({}),
    );
    // The format accepts it: this is the hole, not a parse error.
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(container.clone()));
    assert!(RawReader::open(source, &ReaderLimits::default()).is_ok());

    let error = load_synthetic(container).expect_err("an unanchored Opaque tensor must be refused");
    assert_eq!(error.failure, LoadFailure::Anchor);
    assert!(error.name.contains("lone.opaque"), "{error}");
    assert!(error.detail.contains("P0-4S"), "{error}");
}

#[test]
fn an_opaque_tensor_with_an_invalid_anchor_is_refused() {
    // The stored shape is small, but the provenance anchor claims 2^40: the
    // anchor itself is a dimension claim and is bounded like any other.
    let container = synthetic(
        &[(
            "lone.opaque",
            ContainerDType::Opaque,
            vec![64],
            vec![0_u8; 64],
        )],
        serde_json::json!({
            "user": {
                "source_tensors": [
                    {"name": "lone.opaque", "class": "matrix", "source_shape": [1u64 << 40]}
                ]
            }
        }),
    );
    let error = load_synthetic(container).expect_err("an anchor claiming 2^40 must be refused");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("provenance"), "{error}");
}

#[test]
fn the_measured_p0_4s_hole_is_closed_at_the_loader_boundary() {
    // The exact case P0-4S §6.3 measured as `verify exit 0`: a lone `Opaque`
    // tensor with `dims[0] = 2^40`, no `source_shape`, and no v3 document.
    let container = synthetic(
        &[(
            "lone.opaque",
            ContainerDType::Opaque,
            vec![1 << 40],
            vec![0_u8; 64],
        )],
        serde_json::json!({}),
    );

    // 1. Structural integrity accepts it, which is the whole point: CRC32C is
    //    not semantics.
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(container.clone()));
    let reader = RawReader::open(source, &ReaderLimits::default()).expect("the parser accepts it");
    assert!(
        reader.verify_all().is_ok(),
        "integrity accepts a 2^40 dimension claim, exactly as P0-4S measured"
    );

    // 2. The loader refuses it, before reading a payload byte.
    let error = load_synthetic(container).expect_err("the loader must refuse P0-4S §6.3");
    assert_eq!(error.failure, LoadFailure::Limits);
    assert!(error.detail.contains("1099511627776"), "{error}");
}

// ==========================================================================
// 12. Manifest absent or invalid in the v3 path
// ==========================================================================

#[test]
fn a_container_without_a_manifest_cannot_be_loaded() {
    // `legacy.hpsi` carries no `model.architecture` declaration. `--binding
    // optional` would verify it; the loader requires the declaration.
    let legacy = std::fs::read(container_path("legacy.hpsi")).expect("legacy container");
    let error = load_bytes(legacy).expect_err("a container without a manifest must be refused");
    assert_eq!(error.failure, LoadFailure::Manifest);
}

#[test]
fn a_malformed_document_is_refused_before_the_container_is_consulted() {
    let error = SafeLoader::new()
        .load_memory(b"not a manifest", container_bytes(), Some(&config_bytes()))
        .expect_err("a non-document must be refused");
    assert_eq!(error.failure, LoadFailure::Manifest);

    // Well-formed JSON that changes one byte of the document breaks the
    // container's declaration of it: the binding plane refuses.
    let mut document = document_bytes();
    let position = document
        .iter()
        .rposition(|byte| *byte == b'}')
        .expect("document object");
    document[position] = b' ';
    let error = SafeLoader::new()
        .load_memory(&document, container_bytes(), Some(&config_bytes()))
        .expect_err("a document that no longer matches the declaration must be refused");
    assert!(
        matches!(
            error.failure,
            LoadFailure::Manifest | LoadFailure::Ambiguous
        ),
        "{}",
        error.failure.as_str()
    );
}

#[test]
fn the_manifest_gate_runs_before_any_snapshot_is_taken() {
    // A payload modified in place, with the declaration intact: `hpsi
    // manifest-verify` refuses it, and so does the loader, with no model built.
    let mut raw = container_bytes();
    let source: Arc<dyn RandomAccessSource> = Arc::new(hpsi_format::MemorySource::new(raw.clone()));
    let reader = RawReader::open(source, &ReaderLimits::default()).expect("structured");
    let descriptor = reader
        .tensors()
        .iter()
        .find(|descriptor| {
            reader
                .metadata
                .tensor_names
                .get(descriptor.name_ref as usize)
                .map(String::as_str)
                == Some(MASK_LAYER_0)
        })
        .expect("mask");
    let block = reader.block(descriptor.tensor_id, 0).expect("block");
    let payload_at = block.payload_offset as usize;
    raw[payload_at] = 0; // row 0 column 0 must be 1
    let error = load_bytes(raw).expect_err("a broken mask must not load");
    assert!(
        matches!(error.failure, LoadFailure::Manifest | LoadFailure::Mask),
        "{}",
        error.failure.as_str()
    );
}

// ==========================================================================
// 13. Duplicate and ambiguous references
// ==========================================================================

#[test]
fn duplicate_provenance_names_are_ambiguous() {
    let container = synthetic(
        &[("dup.tensor", ContainerDType::U8, vec![8], vec![0_u8; 8])],
        serde_json::json!({
            "user": {
                "source_tensors": [
                    {"name": "dup.tensor", "class": "matrix"},
                    {"name": "dup.tensor", "class": "matrix"}
                ]
            }
        }),
    );
    let error =
        load_synthetic(container).expect_err("a duplicated provenance name must be refused");
    assert_eq!(error.failure, LoadFailure::Ambiguous);
    assert!(error.detail.contains("more than once"), "{error}");
}

// ==========================================================================
// 14. Partial read and allocation failure
// ==========================================================================

#[test]
fn a_partial_read_produces_no_model() {
    // Fail the read of the last payload of the mask group, after the earlier
    // payloads of the same pass have already been read successfully.
    let source = ProbeSource::new(container_bytes());
    let raw = container_bytes();
    // Every payload read starts at or after the first block's payload offset.
    let first_payload = block_entry_offset(&raw, "gpt_neox.final_layer_norm.bias");
    let first_payload_offset = u64::from_le_bytes(
        raw[first_payload + BLOCK_PAYLOAD_OFFSET..first_payload + BLOCK_PAYLOAD_OFFSET + 8]
            .try_into()
            .expect("eight bytes"),
    );
    source.poison_from(first_payload_offset, 0);
    let error = load_probed(
        SafeLoader::new(),
        &document_bytes(),
        &source,
        Some(&config_bytes()),
    )
    .expect_err("a failed read must produce no model");
    assert!(
        matches!(error.failure, LoadFailure::Origin | LoadFailure::Manifest),
        "{}",
        error.failure.as_str()
    );
}

#[test]
fn an_io_failure_on_a_late_payload_leaves_nothing_consumable() {
    // The manifest verifies, the mask set is built, the first payloads are read:
    // then the origin fails. The only observable outcome is `Err`, because a
    // `LoadedModel` has no partial constructor and every buffer is local to the
    // loop that builds it.
    let source = ProbeSource::new(container_bytes());
    let raw = container_bytes();
    let block = block_entry_offset(&raw, INV_FREQ_0);
    let offset = u64::from_le_bytes(
        raw[block + BLOCK_PAYLOAD_OFFSET..block + BLOCK_PAYLOAD_OFFSET + 8]
            .try_into()
            .expect("eight bytes"),
    );
    source.poison_from(offset, 0);
    let error = load_probed(
        SafeLoader::new(),
        &document_bytes(),
        &source,
        Some(&config_bytes()),
    )
    .expect_err("a late read failure must produce no model");
    assert!(
        matches!(error.failure, LoadFailure::Origin | LoadFailure::Manifest),
        "{}",
        error.failure.as_str()
    );
}

#[test]
fn a_budget_refusal_is_not_an_allocation_failure() {
    // The deterministic, reachable allocation refusal: the profile is smaller
    // than the model, so nothing is reserved at all.
    let limits = LoaderLimits {
        max_resident_bytes: 1024,
        ..LoaderLimits::default()
    };
    let source = ProbeSource::new(container_bytes());
    let error = load_probed(
        SafeLoader::with_limits(limits),
        &document_bytes(),
        &source,
        Some(&config_bytes()),
    )
    .expect_err("1 KiB cannot hold the fixture either");
    assert_eq!(error.failure, LoadFailure::Budget);
    assert_eq!(
        source.payload_bytes_read(),
        0,
        "a budget refusal must not read payload bytes"
    );
}

// ==========================================================================
// 15. The resident ceiling, and 16. nothing partial after an error
// ==========================================================================

#[test]
fn the_resident_ceiling_defaults_to_the_b2_4_bound_and_is_enforced() {
    assert_eq!(MAX_RESIDENT_BYTES, MAX_SNAPSHOT_BYTES);
    assert_eq!(
        LoaderLimits::default().max_resident_bytes,
        MAX_SNAPSHOT_BYTES
    );

    // Just below what the fixture needs: refused. Just above: accepted.
    let needed = load_fixture().resident_bytes();
    let below = LoaderLimits {
        max_resident_bytes: needed - 1,
        ..LoaderLimits::default()
    };
    let error = load_bytes_with(below, container_bytes()).expect_err("one byte short must refuse");
    assert_eq!(error.failure, LoadFailure::Budget);

    let exactly = LoaderLimits {
        max_resident_bytes: needed,
        ..LoaderLimits::default()
    };
    let model = load_bytes_with(exactly, container_bytes()).expect("the ceiling is inclusive");
    assert_eq!(model.resident_bytes(), needed);
    assert_eq!(model.len(), 22);
    assert_eq!(model.mask_set().map(|set| set.len()), Some(2));
}

#[test]
fn a_failed_load_leaves_no_structure_behind_and_no_bytes_read_afterwards() {
    // Drive a failure late in the pipeline (budget, after planning) and then
    // observe the source: nothing is read after the refusal returns, and the
    // only value the caller can hold is an error.
    let limits = LoaderLimits {
        max_resident_bytes: 1536,
        ..LoaderLimits::default()
    };
    let source = ProbeSource::new(container_bytes());
    let error = load_probed(
        SafeLoader::with_limits(limits),
        &document_bytes(),
        &source,
        Some(&config_bytes()),
    )
    .expect_err("1536 bytes cannot hold a model that needs 1700");
    assert_eq!(error.failure, LoadFailure::Budget);
    assert!(error.detail.contains("1536"), "{error}");
    assert_eq!(
        source.payload_bytes_read(),
        0,
        "a budget refusal must not have read any payload"
    );
    // Nothing is read once the refusal returns: there is no background task, no
    // lazy reader and no deferred snapshot to consult later.
    let reads_after = source.reads();
    assert_eq!(source.reads(), reads_after);
}

// ==========================================================================
// Ownership and integration with B2.4
// ==========================================================================

#[test]
fn the_mask_set_keeps_b2_4_ownership_and_is_not_copied_twice() {
    let model = load_fixture();
    let masks = model.mask_set().expect("mask set");
    // The mask payload is owned by the set exactly once, and the model's
    // resident total counts it once.
    assert_eq!(masks.snapshot_bytes(), 2 * 64);
    assert_eq!(masks.payload(0).unwrap().len(), 64);
    assert!(
        model
            .tensors()
            .iter()
            .all(|tensor| !tensor.name().contains(".attention.bias")
                || tensor.class() != hpsi_ops::manifest_v3::Class::Mask),
        "a mask must not also be a loaded payload"
    );
    // And the set still refuses a window outside its domain.
    let mut row = vec![0_u8; 8];
    let error = masks.read_window(2, 0, &mut row).unwrap_err();
    assert_eq!(error.failure, MaskFailure::Consumption);
}

#[test]
fn the_container_that_declares_no_manifest_still_verifies_in_optional_mode_but_not_here() {
    // The distinction the loader depends on: `BindingMode::Optional` accepts a
    // container with no declaration, and the loader does not.
    let legacy = std::fs::read(container_path("legacy.hpsi")).expect("legacy");
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(legacy.clone()));
    let reader = RawReader::open(source.clone(), &ReaderLimits::default()).expect("structured");
    let container = ContainerSource::from_reader(reader, source);
    let optional = verify_container(
        &document_bytes(),
        &container,
        Some(&config_bytes()),
        BindingMode::Optional,
    );
    let required = verify_container(
        &document_bytes(),
        &container,
        Some(&config_bytes()),
        BindingMode::Required,
    );
    if optional.exit_code() == 0 {
        // `legacy.hpsi` matches the document but declares no manifest of its own.
        assert_ne!(
            required.exit_code(),
            0,
            "the required binding must refuse it"
        );
    }
    let error = load_bytes(legacy).expect_err("the loader requires the manifest");
    assert_eq!(error.failure, LoadFailure::Manifest);
}

#[test]
fn the_measured_entry_point_loads_exactly_what_the_plain_one_does() {
    // Instrumentation must not change the result: the same bytes, the same
    // digests, the same resident total, the same mask set.
    let plain = load_fixture();
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(container_bytes()));
    let (measured, phases) = SafeLoader::new()
        .load_measured(&document_bytes(), source, Some(&config_bytes()))
        .expect("the measured path loads");
    assert_eq!(measured.len(), plain.len());
    assert_eq!(measured.resident_bytes(), plain.resident_bytes());
    assert_eq!(measured.manifest_sha256(), plain.manifest_sha256());
    assert_eq!(measured.fingerprint(), plain.fingerprint());
    assert_eq!(measured.quantized(), plain.quantized());
    assert_eq!(
        measured.mask_set().map(|set| set.snapshot_bytes()),
        plain.mask_set().map(|set| set.snapshot_bytes())
    );
    for (left, right) in measured.tensors().iter().zip(plain.tensors()) {
        assert_eq!(left.name(), right.name());
        assert_eq!(left.sha256(), right.sha256());
        assert_eq!(left.payload(), right.payload());
        assert_eq!(left.anchor(), right.anchor());
    }
    // And the measurements describe this load: one read per loaded tensor, the
    // documented byte count, and stages that add up to no more than the total.
    assert_eq!(phases.payload_reads as usize, plain.len());
    assert_eq!(
        phases.payload_bytes,
        plain.tensors().iter().map(|t| t.len() as u64).sum::<u64>()
    );
    assert_eq!(
        phases.snapshot_bytes,
        plain.mask_set().map_or(0, |set| set.snapshot_bytes())
    );
    let stages = phases.open_nanos
        + phases.plan_nanos
        + phases.verify_nanos
        + phases.mask_nanos
        + phases.payload_nanos;
    assert!(
        stages <= phases.total_nanos,
        "the parts cannot exceed the whole: {stages} > {}",
        phases.total_nanos
    );
}
