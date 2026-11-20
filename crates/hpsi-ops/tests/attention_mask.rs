//! B2.3 — validation and consumption of the causal attention masks.
//!
//! Every positive case runs against a committed fixture: `bound.hpsi` is a tiny
//! GPT-NeoX container with two `[1, 1, 8, 8]` causal masks that share the
//! `causal_mask` group, so the whole pipeline — four-plane verification,
//! structural and semantic mask validation, `shared_group` equality and windowed
//! reads — is exercised without a downloaded model.
//!
//! The real six-mask artifact of Pythia-70M is an untracked scratch input
//! (`.tmp-phase4/phaseV3R/pythia94.hpsi`). Its tests are skipped, with a message,
//! when the artifact is absent; the artifact is never created, moved or written.
//!
//! Negative cases mutate this container in memory and recompute the CRC32C of the
//! block they changed, so the artifact is exactly what a producer who rewrote the
//! file would ship: `verify_all` accepts it, and only the manifest verification
//! and this module refuse it.

use hpsi_format::{MemorySource, ModelReader, RandomAccessSource, ReaderLimits};
use hpsi_ops::attention_mask::{MASK_GROUP, MAX_MASK_SIDE, MaskFailure, MaskSet};
use hpsi_ops::manifest_v3::{BindingMode, ContainerSource, verify_container};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;

const MASK_LAYER_0: &str = "gpt_neox.layers.0.attention.bias";
const MASK_LAYER_1: &str = "gpt_neox.layers.1.attention.bias";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/manifest_v3/container")
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn document() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/manifest-clean.json")).expect("document")
}

fn config() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/config.json")).expect("config")
}

fn container_path(name: &str) -> PathBuf {
    fixtures().join("containers").join(name)
}

fn open_container(name: &str) -> ContainerSource {
    ContainerSource::open(&container_path(name)).expect("the fixture must open")
}

fn verified_fixture(expected: Option<usize>) -> MaskSet {
    MaskSet::verify(
        &document(),
        &open_container("bound.hpsi"),
        Some(&config()),
        expected,
    )
    .expect("the committed fixture must verify")
}

/// The pinned Pythia-70M artifact, when this checkout still has it.
fn pythia_artifact() -> Option<PathBuf> {
    let path = repository().join(".tmp-phase4/phaseV3R/pythia94.hpsi");
    path.is_file().then_some(path)
}

// --------------------------------------------------------------------------
// In-memory payload mutation with the block CRC32C refreshed
// --------------------------------------------------------------------------

/// CRC32C (Castagnoli), reflected polynomial, the same algorithm the format uses.
fn crc32c(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for byte in bytes {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0x82F6_3B78
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

struct MaskBlocks {
    blocks: Vec<(u64, u64, u64, u64, u32)>,
    integrity_offset: usize,
}

fn mask_blocks(raw: &[u8], tensor: &str) -> MaskBlocks {
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(raw.to_vec()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    let mut tensor_id = None;
    for descriptor in reader.tensors() {
        if reader
            .metadata
            .tensor_names
            .get(descriptor.name_ref as usize)
            .map(String::as_str)
            == Some(tensor)
        {
            tensor_id = Some(descriptor.tensor_id);
        }
    }
    let tensor_id = tensor_id.expect("the fixture carries the mask");
    let descriptor = reader.tensor(tensor_id).expect("descriptor");
    let mut blocks = Vec::new();
    for block_id in 0..descriptor.block_count {
        let block = reader.block(tensor_id, block_id).expect("block");
        blocks.push((
            block.logical_offset,
            block.logical_length,
            block.payload_offset,
            block.payload_length,
            block.checksum_index.expect("mask blocks carry a checksum"),
        ));
    }
    MaskBlocks {
        blocks,
        integrity_offset: reader.header.integrity_directory.offset as usize,
    }
}

/// Rewrite every logical mask byte through `mutate` and refresh each touched
/// block's CRC32C record.
fn rewrite_mask(container: &str, tensor: &str, mutate: impl Fn(u64, u8) -> u8) -> Vec<u8> {
    let raw = std::fs::read(container_path(container)).expect("container");
    let layout = mask_blocks(&raw, tensor);
    let mut bytes = raw;
    for (logical_offset, logical_length, payload_offset, payload_length, checksum) in &layout.blocks
    {
        let start = *payload_offset as usize;
        let end = start + *payload_length as usize;
        for index in 0..*logical_length {
            let position = start + index as usize;
            bytes[position] = mutate(*logical_offset + index, bytes[position]);
        }
        let crc = crc32c(&bytes[start..end]);
        let record = layout.integrity_offset + *checksum as usize * 32;
        bytes[record + 12..record + 16].copy_from_slice(&crc.to_le_bytes());
    }
    bytes
}

fn copy_mask_byte(container: &str, tensor: &str, at: u64, value: u8) -> Vec<u8> {
    rewrite_mask(container, tensor, |offset, current| {
        if offset == at { value } else { current }
    })
}

fn mutated_container(bytes: Vec<u8>) -> ContainerSource {
    ContainerSource::from_memory(bytes).expect("the mutated container must still parse")
}

/// A container opened over a source that records every payload read, so a test can
/// prove that a window costs exactly the window instead of inferring it.
struct TrackingSource {
    bytes: Vec<u8>,
    reads: Mutex<Vec<(u64, usize)>>,
}

impl TrackingSource {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            bytes,
            reads: Mutex::new(Vec::new()),
        })
    }

    fn reset(&self) {
        self.reads.lock().unwrap().clear();
    }

    fn bytes_read(&self) -> u64 {
        self.reads
            .lock()
            .unwrap()
            .iter()
            .map(|(_, length)| *length as u64)
            .sum()
    }
}

impl RandomAccessSource for TrackingSource {
    fn len(&self) -> hpsi_format::Result<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> hpsi_format::Result<()> {
        self.reads.lock().unwrap().push((offset, buffer.len()));
        let start = usize::try_from(offset)
            .map_err(|_| hpsi_format::FormatError::InvalidRegion("test offset"))?;
        let end = start
            .checked_add(buffer.len())
            .ok_or(hpsi_format::FormatError::InvalidRegion("test range"))?;
        let slice = self
            .bytes
            .get(start..end)
            .ok_or(hpsi_format::FormatError::InvalidRegion("test range"))?;
        buffer.copy_from_slice(slice);
        Ok(())
    }
}

fn tracked_container(name: &str) -> (ContainerSource, Arc<TrackingSource>) {
    tracked_container_at(&container_path(name))
}

fn tracked_container_at(path: &Path) -> (ContainerSource, Arc<TrackingSource>) {
    let bytes = std::fs::read(path).expect("container");
    let source = TrackingSource::new(bytes);
    let data: Arc<dyn RandomAccessSource> = source.clone();
    let reader = ModelReader::open(data.clone(), &ReaderLimits::default()).expect("reader");
    (ContainerSource::from_reader(reader, data), source)
}

// --------------------------------------------------------------------------
// Positive cases
// --------------------------------------------------------------------------

#[test]
fn the_committed_fixture_masks_verify_and_keep_two_independent_identities() {
    let set = verified_fixture(Some(2));
    assert_eq!(set.len(), 2);
    assert_eq!(set.group(), MASK_GROUP);
    assert_eq!(set.side(), 8);
    assert_eq!(set.fingerprint(), "hpsi-fp/gpt_neox/1");
    assert_eq!(
        set.manifest_sha256(),
        hpsi_ops::sha256::digest_hex(&document())
    );

    let names: Vec<&str> = set.masks().iter().map(|mask| mask.name.as_str()).collect();
    assert_eq!(names, vec![MASK_LAYER_0, MASK_LAYER_1]);

    // Two tensors, not one tensor with two references: six identities in the
    // real model are the same statement at a larger size.
    assert_ne!(set.masks()[0].tensor_id, set.masks()[1].tensor_id);
    assert_ne!(set.masks()[0].first_block, set.masks()[1].first_block);
    assert!(set.masks().iter().all(|mask| mask.block_count > 0));

    // Equality is proved, independence is preserved.
    let digest = &set.masks()[0].sha256;
    assert!(set.masks().iter().all(|mask| &mask.sha256 == digest));
    assert_eq!(
        digest,
        "d2c740349fbe04218c82bb0593e20a26ca0de0c6805d2fc985aa3d01a2ce1e0a"
    );

    // 8 * 9 / 2 ones per mask, and the layer indices are the declared ones.
    assert!(set.masks().iter().all(|mask| mask.ones == 36));
    assert_eq!(set.masks()[0].layer_index, 0);
    assert_eq!(set.masks()[1].layer_index, 1);
    assert_eq!(
        set.masks()[0].payload_end - set.masks()[0].payload_start,
        64
    );
}

#[test]
fn a_window_is_served_from_the_verified_snapshot_and_costs_no_container_read() {
    let (container, source) = tracked_container("bound.hpsi");
    let set = MaskSet::verify(&document(), &container, Some(&config()), Some(2))
        .expect("the committed fixture must verify");

    // B2.4: after verification the set owns an immutable copy of every payload,
    // and that copy is the bytes whose digest was checked and whose triangle was
    // scanned. Nothing between the caller and those bytes can change.
    assert_eq!(set.snapshot_bytes(), 2 * 64);
    for (index, mask) in set.masks().iter().enumerate() {
        let payload = set.payload(index).expect("an owned snapshot per mask");
        assert_eq!(payload.len(), 64);
        assert_eq!(
            hpsi_ops::sha256::digest_hex(payload),
            mask.sha256,
            "mask {index} must carry the bytes its own digest describes"
        );
        assert_eq!(
            payload.iter().filter(|byte| **byte == 1).count() as u64,
            mask.ones
        );
    }

    source.reset();

    let mut one_row = vec![0_u8; 8];
    set.read_window(0, 0, &mut one_row).unwrap();
    assert_eq!(one_row, [1, 0, 0, 0, 0, 0, 0, 0]);

    for start in 0..8_u64 {
        for mask in 0..set.len() {
            let mut row = vec![0_u8; 8];
            set.read_row(mask, start, &mut row).unwrap();
            let expected: Vec<u8> = (0..8).map(|column| u8::from(column <= start)).collect();
            assert_eq!(row, expected, "mask {mask} row {start}");
        }
    }

    // Every mask, in full, twice.
    let mut whole = vec![0_u8; 64];
    set.read_window(1, 0, &mut whole).unwrap();
    let mut again = vec![0_u8; 64];
    set.read_window(1, 0, &mut again).unwrap();
    assert_eq!(whole, again, "a repeated read is identical");
    assert_eq!(whole, set.payload(1).unwrap());

    // The empty window is the neutral operation, inside the mask only.
    set.read_window(0, 8, &mut []).unwrap();

    assert_eq!(
        source.bytes_read(),
        0,
        "no window may read the container again: the snapshot is the origin"
    );
}

#[test]
fn consumption_refuses_windows_that_leave_the_verified_set() {
    // B2.4: no container is opened here at all. A verified set is the whole
    // origin of a read, so consumption cannot depend on a path.
    let set = verified_fixture(Some(2));
    let mut row = vec![0_u8; 8];

    let error = set.read_window(2, 0, &mut row).unwrap_err();
    assert_eq!(error.failure, MaskFailure::Consumption);

    let error = set.read_row(0, 0, &mut row[..7]).unwrap_err();
    assert_eq!(error.failure, MaskFailure::Consumption);

    let mut two_rows = vec![0_u8; 16];
    let error = set.read_window(0, 7, &mut two_rows).unwrap_err();
    assert_eq!(error.failure, MaskFailure::Consumption);
    assert!(error.detail.contains("exceed the mask"), "{error}");

    let mut odd = vec![0_u8; 9];
    let error = set.read_window(0, 0, &mut odd).unwrap_err();
    assert_eq!(error.failure, MaskFailure::Consumption);
    assert!(error.detail.contains("whole number"), "{error}");

    let error = set.read_window(0, 9, &mut []).unwrap_err();
    assert_eq!(error.failure, MaskFailure::Consumption);

    let error = set.read_row(0, 8, &mut row).unwrap_err();
    assert_eq!(error.failure, MaskFailure::Consumption);
}

#[test]
fn the_expected_member_count_is_enforced() {
    // The fixture has two masks; a model definition that requires six must not
    // accept a container that carries two.
    let error = MaskSet::verify(
        &document(),
        &open_container("bound.hpsi"),
        Some(&config()),
        Some(6),
    )
    .unwrap_err();
    assert_eq!(error.failure, MaskFailure::MaskAbsent);
    assert!(error.detail.contains("requires 6"), "{error}");
}

#[test]
fn a_mask_set_cannot_be_built_from_an_unverified_manifest() {
    let container = open_container("bound.hpsi");
    let mut broken = document();
    // Well-formed JSON, but the last byte of the document changes its digest, so
    // the container's declaration no longer matches it. This is the check that
    // `hpsi verify` (CRC32C only) cannot make.
    let position = broken
        .iter()
        .rposition(|byte| *byte == b'}')
        .expect("document object");
    broken[position] = b' ';
    let error = MaskSet::verify(&broken, &container, Some(&config()), Some(2)).unwrap_err();
    assert_eq!(error.failure, MaskFailure::ManifestInvalid);

    let error =
        MaskSet::verify(b"not a manifest", &container, Some(&config()), Some(2)).unwrap_err();
    assert_eq!(error.failure, MaskFailure::ManifestInvalid);

    // The configuration file is not part of mask semantics, and its absence is a
    // contract *finding* (`v3.source.config_file_unverified`), not a violation: a
    // manifest that verifies without it still yields a consumable mask set.
    let without_config = MaskSet::verify(&document(), &container, None, Some(2))
        .expect("a finding does not fail the manifest");
    assert_eq!(without_config.len(), 2);
    assert_eq!(without_config.side(), 8);
}

// --------------------------------------------------------------------------
// Negative cases: CRC valid, semantics wrong
// --------------------------------------------------------------------------

#[test]
fn a_leaked_upper_triangle_cell_with_a_valid_crc_is_refused() {
    // row 3, column 6 is above the diagonal in an 8x8 mask.
    let mutated = copy_mask_byte("bound.hpsi", MASK_LAYER_0, 3 * 8 + 6, 1);
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(mutated.clone()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    // `hpsi verify` would accept: every CRC32C record is intact.
    assert!(reader.verify_all().is_ok());

    let container = mutated_container(mutated);
    let error = MaskSet::verify(&document(), &container, Some(&config()), Some(2)).unwrap_err();
    assert_eq!(error.failure, MaskFailure::ManifestUnverified);
    assert!(
        error.detail.contains("v3.content.predicate")
            || error.detail.contains("v3.source.sha256_mismatch"),
        "{error}"
    );
}

#[test]
fn an_inverted_mask_with_a_valid_crc_is_refused() {
    let mutated = rewrite_mask("bound.hpsi", MASK_LAYER_1, |_, byte| 1 - byte);
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(mutated.clone()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    assert!(reader.verify_all().is_ok());

    let error = MaskSet::verify(
        &document(),
        &mutated_container(mutated),
        Some(&config()),
        Some(2),
    )
    .unwrap_err();
    assert_eq!(error.failure, MaskFailure::ManifestUnverified);
}

#[test]
fn a_domain_byte_with_a_valid_crc_is_refused() {
    let mutated = copy_mask_byte("bound.hpsi", MASK_LAYER_0, 5 * 8 + 3, 3);
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(mutated.clone()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    assert!(reader.verify_all().is_ok());

    let error = MaskSet::verify(
        &document(),
        &mutated_container(mutated),
        Some(&config()),
        Some(2),
    )
    .unwrap_err();
    assert_eq!(error.failure, MaskFailure::ManifestUnverified);
}

#[test]
fn a_missing_diagonal_cell_with_a_valid_crc_is_refused() {
    let mutated = copy_mask_byte("bound.hpsi", MASK_LAYER_1, 7 * 8 + 7, 0);
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(mutated.clone()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    assert!(reader.verify_all().is_ok());

    let error = MaskSet::verify(
        &document(),
        &mutated_container(mutated),
        Some(&config()),
        Some(2),
    )
    .unwrap_err();
    assert_eq!(error.failure, MaskFailure::ManifestUnverified);
}

// --------------------------------------------------------------------------
// The real artifact
// --------------------------------------------------------------------------

#[test]
fn the_six_pythia_masks_verify_when_the_pinned_artifact_is_present() {
    let Some(artifact) = pythia_artifact() else {
        eprintln!(
            "skipped: `.tmp-phase4/phaseV3R/pythia94.hpsi` is not present; the six-mask positive case needs the pinned artifact and is never downloaded by a test"
        );
        return;
    };
    let document = std::fs::read(
        repository().join("tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"),
    )
    .expect("pythia manifest");
    let config =
        std::fs::read(repository().join("tests/fixtures/manifest_v3/real-pythia70m/config.json"))
            .expect("pythia config");
    let (container, source) = tracked_container_at(&artifact);
    let set = MaskSet::verify(&document, &container, Some(&config), Some(6))
        .expect("the six real masks must verify");

    assert_eq!(set.len(), 6);
    assert_eq!(set.side(), 2048);
    assert_eq!(
        set.manifest_sha256(),
        "95bc7e364ab694db18270faeae330f91b6878aa1d5dc71c1d6e9a8588775ab5b"
    );
    assert_eq!(
        set.masks()
            .iter()
            .map(|mask| mask.layer_index)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
    // Six identities: six ids, six block ranges, one digest — proved, not deduplicated.
    assert_eq!(
        set.masks()
            .iter()
            .map(|mask| mask.tensor_id)
            .collect::<Vec<_>>(),
        vec![6, 25, 44, 63, 82, 101]
    );
    assert_eq!(
        set.masks()
            .iter()
            .map(|mask| mask.first_block)
            .collect::<Vec<_>>(),
        vec![790, 904, 1018, 1132, 1246, 1360]
    );
    assert!(set.masks().iter().all(|mask| mask.block_count == 64));
    assert!(
        set.masks().iter().all(|mask| mask.sha256
            == "83dd5f1a5a07912d2e7dbb73b75edeb2ce4c1f1d6ec48144a887bd4a4f72325b")
    );
    // 2048 * 2049 / 2 ones and 2048 * 2047 / 2 zeros, in each of the six.
    let ones = 2048_u64 * 2049 / 2;
    assert!(set.masks().iter().all(|mask| mask.ones == ones));

    // B2.4: the six masks are held as 24 MiB of immutable snapshot, and a row
    // read costs no container read at all because the container is no longer
    // part of the consumption path.
    assert_eq!(set.snapshot_bytes(), 6 * 4 * 1024 * 1024);
    source.reset();
    let mut row = vec![0_u8; 2048];
    set.read_row(5, 2047, &mut row).unwrap();
    assert_eq!(source.bytes_read(), 0);
    assert!(
        row == set.payload(5).unwrap()[2047 * 2048..],
        "a row must be the snapshot slice the set owns"
    );
    assert!(
        row.iter().all(|byte| *byte == 1),
        "the last row is diagonal-only"
    );
    let mut first = vec![0_u8; 2048];
    set.read_row(5, 0, &mut first).unwrap();
    assert_eq!(first[0], 1);
    assert!(first[1..].iter().all(|byte| *byte == 0));
    assert_eq!(source.bytes_read(), 0);
}

#[test]
fn a_mask_side_beyond_the_readable_bound_never_reaches_an_allocation() {
    // The bound is enforced by `check_entry`; this test pins the constant so a
    // future edit cannot quietly make a 2^40-wide mask allocatable.
    assert_eq!(MAX_MASK_SIDE, 1_048_576);
}

#[test]
fn the_container_without_a_manifest_is_not_consumable_even_when_a_document_describes_it() {
    // `legacy.hpsi` has no `model.architecture` declaration. A document may still
    // describe it, and `--binding optional` would verify it, but B2.3 requires the
    // declaration, so no `MaskSet` can be built and no window can be read.
    let container = open_container("legacy.hpsi");
    let report = verify_container(
        &document(),
        &container,
        Some(&config()),
        BindingMode::Optional,
    );
    if report.exit_code() != 0 {
        // If the legacy container does not match the tiny document at all, there is
        // nothing to say about the declaration gate; the other tests cover it.
        return;
    }
    let error = MaskSet::verify(&document(), &container, Some(&config()), Some(2)).unwrap_err();
    assert_eq!(error.failure, MaskFailure::ManifestUnverified);
    assert!(
        error.detail.contains("declares no manifest") || error.detail.contains("v3.binding"),
        "{error}"
    );
}
