//! B2.4 — the origin of the bytes a verified mask set consumes.
//!
//! B2.3 proved that a mask is validated before it is read. B2.4 asks a different
//! question: once a set exists, can anything that happens to the container
//! afterwards change what a consumer receives?
//!
//! Every test here is deterministic. Concurrency is exercised with threads that
//! are joined, never with sleeps; "another process" is a second `File::open` on
//! the same path, or a source shared with the container whose bytes are rewritten
//! at a point the test chooses. Nothing waits for a race and nothing asserts on
//! timing.
//!
//! The fixture is the committed `bound.hpsi`: two `[1, 1, 8, 8]` causal masks of
//! 64 bytes each, one block per mask. The six-mask Pythia-70M artifact is an
//! untracked scratch input; the one test that needs 64-block masks is skipped,
//! with a message, when it is absent. No test downloads, creates or moves it.

use hpsi_format::{
    FormatError, MemorySource, ModelReader, RandomAccessSource, ReaderLimits,
    Result as FormatResult,
};
use hpsi_ops::attention_mask::{MAX_SNAPSHOT_BYTES, MaskFailure, MaskSet};
use hpsi_ops::sha256::digest_hex;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

const LAYER_0: &str = "gpt_neox.layers.0.attention.bias";
const LAYER_1: &str = "gpt_neox.layers.1.attention.bias";

// --------------------------------------------------------------------------
// Fixtures
// --------------------------------------------------------------------------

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

fn raw_container(name: &str) -> Vec<u8> {
    std::fs::read(container_path(name)).expect("container")
}

/// A scratch copy of the fixture, so a test can mutate, truncate or replace a
/// real file without touching the committed one. The path is unique per test.
fn scratch_copy(tag: &str, bytes: &[u8]) -> PathBuf {
    let path = std::env::temp_dir().join(format!("hpsi-b24-{}-{tag}.hpsi", std::process::id()));
    std::fs::write(&path, bytes).expect("scratch container");
    path
}

fn tril(side: usize) -> Vec<u8> {
    (0..side)
        .flat_map(|row| (0..side).map(move |column| u8::from(column <= row)))
        .collect()
}

/// The block payload span and block list of one tensor.
fn layout_of(raw: &[u8], tensor: &str) -> Vec<(u64, u64)> {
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
    let descriptor = reader
        .tensor(tensor_id.expect("the mask"))
        .expect("descriptor");
    let mut blocks = Vec::new();
    for block_id in 0..descriptor.block_count {
        let block = reader.block(descriptor.tensor_id, block_id).expect("block");
        blocks.push((block.payload_offset, block.payload_length));
    }
    blocks
}

fn span(raw: &[u8], tensor: &str) -> (u64, u64) {
    let blocks = layout_of(raw, tensor);
    (
        blocks.first().map_or(0, |block| block.0),
        blocks.last().map_or(0, |block| block.0 + block.1),
    )
}

// --------------------------------------------------------------------------
// Sources
// --------------------------------------------------------------------------

/// A source whose bytes can be rewritten after the container was opened, the way
/// a second handle or another process rewrites a file under an open descriptor.
struct MutableSource {
    bytes: Mutex<Vec<u8>>,
    reads: Mutex<Vec<(u64, usize)>>,
    /// Reads whose range starts at or after this offset fail.
    poison_from: Mutex<Option<u64>>,
    /// Fail the `n`-th (zero-based) read that matches this exact range, so a
    /// test can fail the mask layer's own replay of a range the verifier already
    /// read, without depending on the total number of reads.
    poison_nth_match: Mutex<Option<((u64, usize), usize)>>,
    matches: Mutex<usize>,
}

impl MutableSource {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            bytes: Mutex::new(bytes),
            reads: Mutex::new(Vec::new()),
            poison_from: Mutex::new(None),
            poison_nth_match: Mutex::new(None),
            matches: Mutex::new(0),
        })
    }

    fn reset_reads(&self) {
        self.reads.lock().unwrap().clear();
    }

    fn reads_of(&self, start: u64, end: u64) -> usize {
        self.reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(offset, length)| *offset >= start && offset + *length as u64 <= end)
            .count()
    }

    fn overwrite(&self, offset: u64, bytes: &[u8]) {
        let mut guard = self.bytes.lock().unwrap();
        let start = offset as usize;
        guard[start..start + bytes.len()].copy_from_slice(bytes);
    }

    fn truncate(&self, length: usize) {
        self.bytes.lock().unwrap().truncate(length);
    }

    fn replace(&self, bytes: Vec<u8>) {
        *self.bytes.lock().unwrap() = bytes;
    }

    fn poison_nth_match(&self, offset: u64, length: usize, nth: usize) {
        *self.poison_nth_match.lock().unwrap() = Some(((offset, length), nth));
        *self.matches.lock().unwrap() = 0;
    }
}

impl RandomAccessSource for MutableSource {
    fn len(&self) -> FormatResult<u64> {
        Ok(self.bytes.lock().unwrap().len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> FormatResult<()> {
        if let Some(limit) = *self.poison_from.lock().unwrap() {
            if offset >= limit {
                return Err(FormatError::Io("injected read failure".to_owned()));
            }
        }
        {
            let target = *self.poison_nth_match.lock().unwrap();
            if let Some(((wanted_offset, wanted_length), nth)) = target {
                if wanted_offset == offset && wanted_length == buffer.len() {
                    let mut matches = self.matches.lock().unwrap();
                    let seen = *matches;
                    *matches += 1;
                    if seen == nth {
                        self.reads.lock().unwrap().push((offset, buffer.len()));
                        return Err(FormatError::Io("injected read failure".to_owned()));
                    }
                }
            }
            self.reads.lock().unwrap().push((offset, buffer.len()));
        }
        let bytes = self.bytes.lock().unwrap();
        let start = usize::try_from(offset).map_err(|_| FormatError::InvalidRegion("test"))?;
        let end = start
            .checked_add(buffer.len())
            .ok_or(FormatError::InvalidRegion("test"))?;
        let slice = bytes
            .get(start..end)
            .ok_or(FormatError::InvalidRegion("test"))?;
        buffer.copy_from_slice(slice);
        Ok(())
    }
}

fn container_over(source: &Arc<MutableSource>) -> hpsi_ops::manifest_v3::ContainerSource {
    let data: Arc<dyn RandomAccessSource> = source.clone();
    let reader = ModelReader::open(data.clone(), &ReaderLimits::default()).expect("reader");
    hpsi_ops::manifest_v3::ContainerSource::from_reader(reader, data)
}

fn verified_over(source: &Arc<MutableSource>) -> MaskSet {
    MaskSet::verify(
        &document(),
        &container_over(source),
        Some(&config()),
        Some(2),
    )
    .expect("the fixture must verify")
}

/// How many times the four-plane verification reads one exact payload range.
///
/// The mask layer's snapshot is the *next* read of that range, so poisoning
/// index `matching_reads_before_the_mask_layer(..)` fails exactly the mask
/// layer's snapshot and nothing the verifier does. Measured on an identical
/// container, so the index is counted, never raced.
fn matching_reads_before_the_mask_layer(raw: &[u8], offset: u64, length: usize) -> usize {
    let counting = MutableSource::new(raw.to_vec());
    let container = container_over(&counting);
    counting.reset_reads();
    let report = hpsi_ops::manifest_v3::verify_container(
        &document(),
        &container,
        Some(&config()),
        hpsi_ops::manifest_v3::BindingMode::Required,
    );
    assert_eq!(report.exit_code(), 0, "the fixture must verify on its own");
    counting
        .reads
        .lock()
        .unwrap()
        .iter()
        .filter(|(read_offset, read_length)| *read_offset == offset && *read_length == length)
        .count()
}

fn verified_copy(tag: &str) -> (PathBuf, MaskSet) {
    let raw = raw_container("bound.hpsi");
    let path = scratch_copy(tag, &raw);
    let container = hpsi_ops::manifest_v3::ContainerSource::open(&path).expect("opens");
    let set = MaskSet::verify(&document(), &container, Some(&config()), Some(2))
        .expect("the fixture must verify");
    (path, set)
}

// --------------------------------------------------------------------------
// 1. Validate, then modify the original file
// --------------------------------------------------------------------------

#[test]
fn a_verified_set_ignores_a_later_modification_of_the_file() {
    let raw = raw_container("bound.hpsi");
    let (path, set) = verified_copy("modified");

    // Overwrite the whole first mask with its bitwise complement: same length,
    // a completely different payload, and every CRC32C still what it was.
    let (start, end) = span(&raw, LAYER_0);
    let mut bytes = std::fs::read(&path).expect("re-read");
    for byte in &mut bytes[start as usize..end as usize] {
        *byte = 1 - *byte;
    }
    std::fs::write(&path, &bytes).expect("overwrite");

    let mut window = vec![0_u8; 64];
    set.read_window(0, 0, &mut window)
        .expect("the snapshot is the origin, not the path");
    assert_eq!(
        window,
        tril(8),
        "an external modification must not reach a consumer"
    );
    assert_eq!(set.payload(0).unwrap(), tril(8).as_slice());
    assert_eq!(digest_hex(&window), set.masks()[0].sha256);

    // The second mask is untouched on disk and still reads from its own snapshot.
    let mut second = vec![0_u8; 64];
    set.read_window(1, 0, &mut second).expect("reads");
    assert_eq!(second, tril(8));
    let _ = std::fs::remove_file(&path);
}

// --------------------------------------------------------------------------
// 2. Validate, then truncate the original file
// --------------------------------------------------------------------------

#[test]
fn a_verified_set_ignores_a_later_truncation_of_the_file() {
    let raw = raw_container("bound.hpsi");
    let (path, set) = verified_copy("truncated");

    // Cut the file inside the first mask payload: half of it is gone.
    let (start, end) = span(&raw, LAYER_0);
    let keep = start + (end - start) / 2;
    std::fs::File::options()
        .write(true)
        .open(&path)
        .and_then(|file| file.set_len(keep))
        .expect("truncate");

    let mut window = vec![0_u8; 64];
    set.read_window(0, 0, &mut window)
        .expect("a truncated file is irrelevant to a taken snapshot");
    assert_eq!(window, tril(8));
    let _ = std::fs::remove_file(&path);
}

// --------------------------------------------------------------------------
// 3. Validate, then substitute the payload with another one
// --------------------------------------------------------------------------

#[test]
fn a_verified_set_ignores_a_substituted_payload_with_a_recomputed_crc() {
    let raw = raw_container("bound.hpsi");
    let (path, set) = verified_copy("substituted");

    // Replace both mask payloads with a different-but-valid triangular mask of a
    // different side is impossible at a fixed side (see test 10), so the hostile
    // substitution is the strongest one available: an inverted mask whose CRC32C
    // and integrity records are refreshed, exactly what a producer that rewrote
    // the file would ship.
    let (start, end) = span(&raw, LAYER_0);
    let mut bytes = raw.clone();
    for byte in &mut bytes[start as usize..end as usize] {
        *byte = 1 - *byte;
    }
    // Refresh the CRC32C of every integrity record that covers a mask block.
    refresh_mask_crcs(&mut bytes, LAYER_0);
    refresh_mask_crcs(&mut bytes, LAYER_1);
    std::fs::write(&path, &bytes).expect("substitute");

    // The substituted file is still integrity-clean for `hpsi verify`.
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(bytes.clone()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    assert!(
        reader.verify_all().is_ok(),
        "the substitution is CRC-clean, so only an immutable origin protects the consumer"
    );

    let mut window = vec![0_u8; 64];
    set.read_window(0, 0, &mut window).expect("reads");
    assert_eq!(
        window,
        tril(8),
        "the substituted payload must not be consumed"
    );
    let _ = std::fs::remove_file(&path);
}

// --------------------------------------------------------------------------
// 4 and 5. Modify blocks that have not been consumed, and blocks that have
// --------------------------------------------------------------------------

#[test]
fn modifying_unconsumed_and_consumed_blocks_after_verification_changes_nothing() {
    let raw = raw_container("bound.hpsi");
    let source = MutableSource::new(raw.clone());
    let set = verified_over(&source);
    let (start, end) = span(&raw, LAYER_0);

    // Consume the first row first, then modify the payload, then consume every
    // row again: neither the already-consumed row nor the not-yet-consumed ones
    // may change.
    let mut before = vec![0_u8; 8];
    set.read_row(0, 0, &mut before).unwrap();
    assert_eq!(before, [1, 0, 0, 0, 0, 0, 0, 0]);

    let mut hostile = raw.clone();
    for byte in &mut hostile[start as usize..end as usize] {
        *byte = 1 - *byte;
    }
    // The "unconsumed" rows are the other seven; the "consumed" row is row 0.
    source.overwrite(start, &hostile[start as usize..end as usize]);

    let mut after = vec![0_u8; 8];
    set.read_row(0, 0, &mut after).unwrap();
    assert_eq!(after, before, "an already consumed row is stable");

    for row in 1..8_u64 {
        let mut window = vec![0_u8; 8];
        set.read_row(0, row, &mut window).unwrap();
        let expected: Vec<u8> = (0..8).map(|column| u8::from(column <= row)).collect();
        assert_eq!(window, expected, "row {row} is served from the snapshot");
    }
}

// --------------------------------------------------------------------------
// 6. Concurrent reads
// --------------------------------------------------------------------------

#[test]
fn concurrent_reads_from_a_shared_set_agree_while_the_origin_is_rewritten() {
    let raw = raw_container("bound.hpsi");
    let source = MutableSource::new(raw.clone());
    let set = Arc::new(verified_over(&source));
    let (start, end) = span(&raw, LAYER_0);

    let mut handles = Vec::new();
    for _ in 0..8 {
        let set = set.clone();
        handles.push(std::thread::spawn(move || {
            let expected = tril(8);
            let mut window = vec![0_u8; 64];
            for _ in 0..32 {
                set.read_window(0, 0, &mut window).expect("reads");
                assert_eq!(window, expected);
                let mut row = vec![0_u8; 8];
                set.read_row(1, 3, &mut row).expect("reads");
                assert_eq!(row, vec![1, 1, 1, 1, 0, 0, 0, 0]);
            }
        }));
    }

    // Rewrite the origin while the readers are running. The mutation is not
    // timed: it is simply applied before the join, and every read must be
    // unaffected whether it happened before or after.
    let mut hostile = raw.clone();
    for byte in &mut hostile[start as usize..end as usize] {
        *byte = 1 - *byte;
    }
    source.overwrite(start, &hostile[start as usize..end as usize]);

    for handle in handles {
        handle.join().expect("no reader may panic");
    }
    assert_eq!(set.payload(0).unwrap(), tril(8).as_slice());
}

// --------------------------------------------------------------------------
// 7. Clones
// --------------------------------------------------------------------------

#[test]
fn a_clone_keeps_the_same_immutable_bytes_when_the_origin_changes() {
    let raw = raw_container("bound.hpsi");
    let source = MutableSource::new(raw.clone());
    let set = verified_over(&source);
    let clone = set.clone();
    assert_eq!(
        set.snapshot_bytes(),
        clone.snapshot_bytes(),
        "a clone shares the snapshot, it does not double it"
    );

    let (start, end) = span(&raw, LAYER_0);
    let mut hostile = raw.clone();
    for byte in &mut hostile[start as usize..end as usize] {
        *byte = 1 - *byte;
    }
    source.overwrite(start, &hostile[start as usize..end as usize]);
    source.truncate(start as usize);
    source.replace(vec![0_u8; 32]);

    let mut from_set = vec![0_u8; 64];
    let mut from_clone = vec![0_u8; 64];
    set.read_window(0, 0, &mut from_set).expect("reads");
    clone.read_window(0, 0, &mut from_clone).expect("reads");
    assert_eq!(from_set, tril(8));
    assert_eq!(from_set, from_clone);
    // `MaskSet::payload` hands out a slice, so sharing is proved by address:
    // one allocation, two owners, no copy and no mutable state between them.
    let original = set.payload(0).expect("a snapshot per mask");
    let shared = clone.payload(0).expect("a snapshot per mask");
    assert_eq!(original.as_ptr(), shared.as_ptr());
    assert_eq!(original.len(), shared.len());
}

// --------------------------------------------------------------------------
// 8. A read failure in the middle of a window
// --------------------------------------------------------------------------

#[test]
fn an_io_failure_during_verification_produces_no_set_and_no_partial_buffer() {
    let raw = raw_container("bound.hpsi");

    // A failure anywhere in the mask region is seen by the four-plane
    // verification first, because it reads the payload before the mask layer
    // does. Either way the outcome is a refusal, never a set.
    let source = MutableSource::new(raw.clone());
    *source.poison_from.lock().unwrap() = Some(span(&raw, LAYER_0).0);
    let error = MaskSet::verify(
        &document(),
        &container_over(&source),
        Some(&config()),
        Some(2),
    )
    .expect_err("a failed read must refuse the set");
    assert!(
        matches!(
            error.failure,
            MaskFailure::Origin | MaskFailure::ManifestUnverified
        ),
        "{}",
        error.failure.as_str()
    );
    // The four-plane report names the tensor it could not read; the mask layer's
    // own refusal is checked below.
    assert!(error.detail.contains(LAYER_0), "{error}");

    // Now fail exactly the mask layer's own first read, after the four-plane
    // verification has already succeeded over the same range. The verifier's
    // digest and the mask layer's snapshot are both one read of the whole
    // payload, so the mask layer's is the second match. The refusal is `origin`,
    // and no set is produced: a partially filled snapshot never becomes
    // observable.
    let (start, end) = span(&raw, LAYER_0);
    let already_read = matching_reads_before_the_mask_layer(&raw, start, (end - start) as usize);
    let source = MutableSource::new(raw.clone());
    source.poison_nth_match(start, (end - start) as usize, already_read);
    let error = MaskSet::verify(
        &document(),
        &container_over(&source),
        Some(&config()),
        Some(2),
    )
    .expect_err("the mask layer must refuse a payload it could not read");
    assert_eq!(error.failure, MaskFailure::Origin);
    assert!(error.detail.contains("could not be read"), "{error}");
}

#[test]
fn a_failed_window_leaves_the_callers_buffer_untouched() {
    let set = MaskSet::verify(
        &document(),
        &hpsi_ops::manifest_v3::ContainerSource::open(&container_path("bound.hpsi"))
            .expect("opens"),
        Some(&config()),
        Some(2),
    )
    .expect("verifies");

    // Consume is infallible once a set exists, so every reachable refusal is an
    // argument error. None of them may write into the buffer.
    let mut buffer = vec![0xAA_u8; 9];
    assert!(set.read_window(0, 0, &mut buffer).is_err());
    assert!(buffer.iter().all(|byte| *byte == 0xAA));

    let mut buffer = vec![0xAA_u8; 16];
    assert!(set.read_window(0, 7, &mut buffer).is_err());
    assert!(buffer.iter().all(|byte| *byte == 0xAA));

    let mut buffer = vec![0xAA_u8; 8];
    assert!(set.read_row(2, 0, &mut buffer).is_err());
    assert!(buffer.iter().all(|byte| *byte == 0xAA));

    let mut buffer = vec![0xAA_u8; 8];
    assert!(set.read_row(0, 8, &mut buffer).is_err());
    assert!(buffer.iter().all(|byte| *byte == 0xAA));
}

// --------------------------------------------------------------------------
// 9. No modified byte is ever consumed
// --------------------------------------------------------------------------

#[test]
fn no_byte_of_a_modified_origin_reaches_a_window() {
    let raw = raw_container("bound.hpsi");
    let source = MutableSource::new(raw.clone());
    let set = verified_over(&source);
    let (start, _) = span(&raw, LAYER_0);

    // Each mask byte is overwritten with a value that no 0/1 mask may contain,
    // one at a time, and every row is read after each rewrite.
    for offset in 0..64_u64 {
        source.overwrite(start + offset, &[0xFF]);
        for row in 0..8_u64 {
            let mut window = vec![0_u8; 8];
            set.read_row(0, row, &mut window).expect("reads");
            let expected: Vec<u8> = (0..8).map(|column| u8::from(column <= row)).collect();
            assert_eq!(
                window, expected,
                "row {row} after overwriting byte {offset}"
            );
            assert!(!window.contains(&0xFF));
        }
    }
}

// --------------------------------------------------------------------------
// 10. Repeated reads are identical, and the predicate is what makes a
//     substitution self-defeating
// --------------------------------------------------------------------------

#[test]
fn repeated_reads_are_identical_after_the_origin_changes() {
    let raw = raw_container("bound.hpsi");
    let source = MutableSource::new(raw.clone());
    let set = verified_over(&source);

    let mut first = vec![0_u8; 64];
    set.read_window(0, 0, &mut first).unwrap();

    let (start, end) = span(&raw, LAYER_0);
    let mut hostile = raw.clone();
    for byte in &mut hostile[start as usize..end as usize] {
        *byte = 1 - *byte;
    }
    source.overwrite(start, &hostile[start as usize..end as usize]);

    for _ in 0..32 {
        let mut again = vec![0_u8; 64];
        set.read_window(0, 0, &mut again).unwrap();
        assert_eq!(again, first);
    }
}

#[test]
fn the_triangular_predicate_admits_exactly_one_payload_per_side() {
    // The lemma the audit relies on: at a fixed side, the predicate that
    // `check_pattern` enforces is total and injective, so a payload that passes
    // it *is* the validated payload. Enumerated exhaustively for side 4.
    let side = 4_usize;
    let mut conforming = Vec::new();
    let mut buffer = vec![0_u8; side * side];
    for index in 0..(1_u64 << (side * side)) {
        for (position, byte) in buffer.iter_mut().enumerate() {
            *byte = ((index >> position) & 1) as u8;
        }
        let matches = buffer
            .iter()
            .enumerate()
            .all(|(position, byte)| *byte == u8::from(position % side <= position / side));
        if matches {
            conforming.push(buffer.clone());
        }
    }
    assert_eq!(conforming.len(), 1, "side {side}: {conforming:?}");
    assert_eq!(conforming[0], tril(side));
}

// --------------------------------------------------------------------------
// 11. A failed read never exposes a partially valid window
// --------------------------------------------------------------------------

#[test]
fn a_window_is_validated_before_it_is_written() {
    // Property: for every argument combination, either the whole window is
    // written from the snapshot, or the caller's buffer is left exactly as it
    // was. No third outcome exists, and no failure can leave a half-written
    // window behind.
    let set = MaskSet::verify(
        &document(),
        &hpsi_ops::manifest_v3::ContainerSource::open(&container_path("bound.hpsi"))
            .expect("opens"),
        Some(&config()),
        Some(2),
    )
    .expect("verifies");
    let side = set.side() as usize;

    for index in 0..3_usize {
        for start_row in 0..10_u64 {
            for length in [0_usize, 7, 8, 9, 16, 64, 65, 128] {
                let mut buffer = vec![0x5A_u8; length];
                let outcome = set.read_window(index, start_row, &mut buffer);
                match expected_window(&set, index, start_row, length) {
                    Err(failure) => {
                        assert_eq!(
                            outcome.as_ref().err().map(|error| error.failure),
                            Some(failure),
                            "mask {index} row {start_row} length {length}"
                        );
                        assert!(
                            buffer.iter().all(|byte| *byte == 0x5A),
                            "a refused window wrote into the buffer: mask {index} row {start_row} length {length}"
                        );
                    }
                    Ok(()) => {
                        outcome.expect("an accepted window must succeed");
                        if length > 0 {
                            let payload = set.payload(index).expect("a snapshot per mask");
                            let start = start_row as usize * side;
                            assert_eq!(buffer, payload[start..start + length]);
                        }
                    }
                }
            }
        }
    }
}

/// What `read_window` must do for these arguments: `Ok(())` when the request is
/// inside the mask and a whole number of rows, otherwise the refusal category.
fn expected_window(
    set: &MaskSet,
    index: usize,
    start: u64,
    length: usize,
) -> Result<(), MaskFailure> {
    let side = set.side() as usize;
    if index >= set.len() {
        return Err(MaskFailure::Consumption);
    }
    if length == 0 {
        return if start <= set.side() {
            Ok(())
        } else {
            Err(MaskFailure::Consumption)
        };
    }
    if length % side != 0 {
        return Err(MaskFailure::Consumption);
    }
    let rows = length / side;
    if rows as u64 > set.side() || start + rows as u64 > set.side() {
        return Err(MaskFailure::Consumption);
    }
    Ok(())
}

// --------------------------------------------------------------------------
// 12. Memory is inside the declared bound
// --------------------------------------------------------------------------

#[test]
fn the_snapshot_is_bounded_by_the_declared_constant_and_holds_only_the_masks() {
    let raw = raw_container("bound.hpsi");
    let set = MaskSet::verify(
        &document(),
        &hpsi_ops::manifest_v3::ContainerSource::open(&container_path("bound.hpsi"))
            .expect("opens"),
        Some(&config()),
        Some(2),
    )
    .expect("verifies");

    // Exactly the masks, never the container.
    assert_eq!(set.snapshot_bytes(), 2 * 64);
    assert!(set.snapshot_bytes() < raw.len() as u64);
    for index in 0..set.len() {
        assert_eq!(
            set.payload(index).unwrap().len() as u64,
            set.side() * set.side()
        );
    }
    assert!(set.snapshot_bytes() <= MAX_SNAPSHOT_BYTES);

    // The real model: six masks of side 2048 is 24 MiB, still under the bound.
    // `black_box` keeps the figure a runtime value, so this stays a real
    // assertion instead of a constant the compiler folds away.
    let real_side = std::hint::black_box(2048_u64);
    assert_eq!(real_side * real_side * 6, 24 * 1024 * 1024);
    assert!(real_side * real_side * 6 <= MAX_SNAPSHOT_BYTES);
    // The largest GPT-NeoX-class mask set the roadmap contemplates: 44 layers.
    assert!(real_side * real_side * 44 <= MAX_SNAPSHOT_BYTES);
    // A 2048-wide mask with 65 layers needs more than the declared bound.
    assert!(real_side * real_side * 65 > MAX_SNAPSHOT_BYTES);
}

// The budget refusal itself is a unit test in the module, where the private
// `expect_snapshot_budget` lives: `a_snapshot_above_the_declared_bound_is_refused`.

// --------------------------------------------------------------------------
// The real artifact: 64 blocks per mask, so a mid-window failure is reachable
// --------------------------------------------------------------------------

fn pythia_artifact() -> Option<PathBuf> {
    let path = repository().join(".tmp-phase4/phaseV3R/pythia94.hpsi");
    path.is_file().then_some(path)
}

#[test]
fn a_failure_on_a_late_block_of_a_real_mask_still_leaves_no_partial_window() {
    let Some(artifact) = pythia_artifact() else {
        eprintln!(
            "skipped: `.tmp-phase4/phaseV3R/pythia94.hpsi` is not present; a mid-window block failure needs a multi-block mask and is never downloaded by a test"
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
    let raw = std::fs::read(&artifact).expect("artifact");
    let blocks = layout_of(&raw, LAYER_0);
    assert_eq!(blocks.len(), 64, "the real masks are 64 blocks each");

    // Fail the fortieth block of the first mask during verification.
    let source = MutableSource::new(raw.clone());
    *source.poison_from.lock().unwrap() = Some(blocks[39].0);
    let error = MaskSet::verify(&document, &container_over(&source), Some(&config), Some(6))
        .expect_err("a partial payload must refuse the set");
    assert!(
        matches!(
            error.failure,
            MaskFailure::Origin | MaskFailure::ManifestUnverified
        ),
        "{}",
        error.failure.as_str()
    );

    // Fail the fortieth block of the mask layer's *own* read, after the
    // four-plane verification has already passed over that block. The verifier's
    // digest and the mask layer's snapshot both read the payload block by block,
    // so the mask layer's read of block 39 is the second match of that range.
    let (block_offset, block_length) = blocks[39];
    let artifact_bytes = std::fs::read(&artifact).expect("artifact");
    let already_read = {
        let counting = MutableSource::new(artifact_bytes.clone());
        let container = container_over(&counting);
        counting.reset_reads();
        let report = hpsi_ops::manifest_v3::verify_container(
            &document,
            &container,
            Some(&config),
            hpsi_ops::manifest_v3::BindingMode::Required,
        );
        assert_eq!(report.exit_code(), 0);
        counting
            .reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(offset, length)| *offset == block_offset && *length == block_length as usize)
            .count()
    };
    let source = MutableSource::new(artifact_bytes);
    source.poison_nth_match(block_offset, block_length as usize, already_read);
    let error = MaskSet::verify(&document, &container_over(&source), Some(&config), Some(6))
        .expect_err("a block failure must refuse the set");
    assert_eq!(error.failure, MaskFailure::Origin);
    assert!(error.detail.contains("could not be read"), "{error}");

    // And with an intact origin, the same mask verifies and every window is
    // served without touching the file again.
    let source = MutableSource::new(std::fs::read(&artifact).expect("artifact"));
    let set = MaskSet::verify(&document, &container_over(&source), Some(&config), Some(6))
        .expect("the six real masks must verify");
    assert_eq!(set.snapshot_bytes(), 6 * 4 * 1024 * 1024);
    source.reset_reads();
    let mut row = vec![0_u8; 2048];
    set.read_row(5, 2047, &mut row).expect("reads");
    assert!(row.iter().all(|byte| *byte == 1));
    assert_eq!(source.reads_of(0, u64::MAX), 0);
}

// --------------------------------------------------------------------------
// CRC32C refresh, so a substitution is what a producer would actually ship
// --------------------------------------------------------------------------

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

/// Refresh the CRC32C record of every block of one tensor, in place.
fn refresh_mask_crcs(bytes: &mut [u8], tensor: &str) {
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(bytes.to_vec()));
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
    let descriptor = reader
        .tensor(tensor_id.expect("the mask"))
        .expect("descriptor");
    let integrity_offset = reader.header.integrity_directory.offset as usize;
    for block_id in 0..descriptor.block_count {
        let block = reader.block(descriptor.tensor_id, block_id).expect("block");
        let Some(record_index) = block.checksum_index else {
            continue;
        };
        let start = block.payload_offset as usize;
        let end = start + block.payload_length as usize;
        let crc = crc32c(&bytes[start..end]);
        let record = integrity_offset + record_index as usize * 32;
        bytes[record + 12..record + 16].copy_from_slice(&crc.to_le_bytes());
    }
}
