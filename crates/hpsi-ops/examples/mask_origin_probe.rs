//! B2.4 — probe of the origin of the bytes a verified mask set consumes.
//!
//! Audit evidence, not product code. It answers with a running program what the
//! B2.4 threat audit asks about the window between "verified" and "consumed":
//!
//! * **A** how many times verification reads one mask payload, and whether the
//!   bytes that reach the digest are the bytes that reach the scan;
//! * **B** whether a source that answers the first read honestly and later reads
//!   dishonestly can produce a set whose identity and scan disagree;
//! * **C** what a consumer reads after the container is modified in place;
//! * **D** what a consumer reads after the container is truncated;
//! * **E** what the caller's buffer holds when a read fails part-way through a
//!   window;
//! * **F** whether repeated reads after the origin changed are identical;
//! * **G** whether a payload changed after a passing `verify_container` can still
//!   yield a `MaskSet`;
//! * **H** how many byte strings of a given side satisfy the triangular
//!   predicate at all — the lemma that decides whether content substitution is
//!   exploitable;
//! * **I** whether an I/O failure during verification can yield a usable set.
//!
//! Every case is deterministic: no sleeps, no timing assumptions, no reliance on
//! scheduling. Mutation happens through a source shared with the container at a
//! point chosen by the probe, or on a temporary copy of the file; nothing
//! tracked is ever written.
//!
//! ```text
//! cargo run --release -p hpsi-ops --example mask_origin_probe -- \
//!   --document <manifest.json> --container <model.hpsi> [--config <config.json>] [--expected N]
//! ```

use hpsi_format::{
    FormatError, ModelReader, RandomAccessSource, ReaderLimits, Result as FormatResult,
};
use hpsi_ops::attention_mask::MaskSet;
use hpsi_ops::manifest_v3::{BindingMode, ContainerSource, verify_container};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

// --------------------------------------------------------------------------
// A source whose answer can be changed after the container was opened
// --------------------------------------------------------------------------

struct MutableSource {
    bytes: Mutex<Vec<u8>>,
    reads: Mutex<Vec<(u64, usize)>>,
    /// Reads whose range starts at or after this offset fail.
    poison_from: Mutex<Option<u64>>,
    /// The first `honest_reads` reads that fall entirely inside `window` are
    /// answered from `honest`, later ones from `bytes`.
    honest: Mutex<Option<Vec<u8>>>,
    honest_reads: Mutex<usize>,
    window: Mutex<(u64, u64)>,
}

impl MutableSource {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            bytes: Mutex::new(bytes),
            reads: Mutex::new(Vec::new()),
            poison_from: Mutex::new(None),
            honest: Mutex::new(None),
            honest_reads: Mutex::new(0),
            window: Mutex::new((0, 0)),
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

    fn bytes_of(&self, start: u64, end: u64) -> u64 {
        self.reads
            .lock()
            .unwrap()
            .iter()
            .filter(|(offset, length)| *offset >= start && offset + *length as u64 <= end)
            .map(|(_, length)| *length as u64)
            .sum()
    }

    fn overwrite(&self, offset: u64, bytes: &[u8]) {
        let mut guard = self.bytes.lock().unwrap();
        let start = offset as usize;
        guard[start..start + bytes.len()].copy_from_slice(bytes);
    }

    fn poison_from(&self, offset: Option<u64>) {
        *self.poison_from.lock().unwrap() = offset;
    }

    fn two_faced(&self, honest: Vec<u8>, reads: usize, start: u64, end: u64) {
        *self.honest.lock().unwrap() = Some(honest);
        *self.honest_reads.lock().unwrap() = reads;
        *self.window.lock().unwrap() = (start, end);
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
        self.reads.lock().unwrap().push((offset, buffer.len()));
        let start = usize::try_from(offset).map_err(|_| FormatError::InvalidRegion("probe"))?;
        let end = start
            .checked_add(buffer.len())
            .ok_or(FormatError::InvalidRegion("probe"))?;
        let (window_start, window_end) = *self.window.lock().unwrap();
        let inside = offset >= window_start && offset + buffer.len() as u64 <= window_end;
        if inside {
            let mut remaining = self.honest_reads.lock().unwrap();
            let honest = self.honest.lock().unwrap();
            if let Some(honest) = honest.as_ref().filter(|_| *remaining > 0) {
                *remaining -= 1;
                let slice = honest
                    .get(start..end)
                    .ok_or(FormatError::InvalidRegion("probe"))?;
                buffer.copy_from_slice(slice);
                return Ok(());
            }
        }
        let bytes = self.bytes.lock().unwrap();
        let slice = bytes
            .get(start..end)
            .ok_or(FormatError::InvalidRegion("probe"))?;
        buffer.copy_from_slice(slice);
        Ok(())
    }
}

// --------------------------------------------------------------------------
// Container helpers
// --------------------------------------------------------------------------

fn value_of(arguments: &[String], flag: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .and_then(|index| arguments.get(index + 1))
        .cloned()
}

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("hpsi-b24-{}-{name}", std::process::id()))
}

struct Layout {
    side: u64,
    blocks: Vec<(u64, u64)>,
}

impl Layout {
    fn start(&self) -> u64 {
        self.blocks.first().map_or(0, |block| block.0)
    }

    fn end(&self) -> u64 {
        self.blocks.last().map_or(0, |block| block.0 + block.1)
    }
}

/// The block payload spans of one tensor, in `block_id` order.
fn layout_of(raw: &[u8], tensor: &str) -> Layout {
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(raw.to_vec()));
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
    Layout {
        side: descriptor.dimensions[2],
        blocks,
    }
}

fn mask_names(raw: &[u8]) -> Vec<String> {
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::MemorySource::new(raw.to_vec()));
    let reader = ModelReader::open(source, &ReaderLimits::default()).expect("reader");
    let mut names = Vec::new();
    for descriptor in reader.tensors() {
        if let Some(name) = reader
            .metadata
            .tensor_names
            .get(descriptor.name_ref as usize)
        {
            if name.ends_with(".attention.bias") {
                names.push(name.clone());
            }
        }
    }
    names.sort();
    names
}

/// The canonical lower-triangular mask of a side.
fn tril(side: usize) -> Vec<u8> {
    (0..side)
        .flat_map(|row| (0..side).map(move |column| u8::from(column <= row)))
        .collect()
}

/// The predicate `read_window` applies, reimplemented here so the probe does not
/// depend on the module it is auditing.
fn is_tril(payload: &[u8], side: usize) -> bool {
    payload.len() == side * side
        && payload
            .iter()
            .enumerate()
            .all(|(position, byte)| *byte == u8::from(position % side <= position / side))
}

fn open_over(source: &Arc<MutableSource>) -> ContainerSource {
    let data: Arc<dyn RandomAccessSource> = source.clone();
    let reader = ModelReader::open(data.clone(), &ReaderLimits::default()).expect("reader");
    ContainerSource::from_reader(reader, data)
}

fn outcome_text<T>(result: &Result<T, hpsi_ops::MaskError>) -> String {
    match result {
        Ok(_) => "accepted".to_owned(),
        Err(error) => error.failure.as_str().to_owned(),
    }
}

fn detail_text<T>(result: &Result<T, hpsi_ops::MaskError>) -> Option<String> {
    match result {
        Ok(_) => None,
        Err(error) => Some(error.detail.clone()),
    }
}

// --------------------------------------------------------------------------

fn main() -> Result<(), String> {
    let arguments: Vec<String> = std::env::args().collect();
    let document_path =
        value_of(&arguments, "--document").ok_or("--document <manifest.json> is required")?;
    let container_path =
        value_of(&arguments, "--container").ok_or("--container <model.hpsi> is required")?;
    let config_path = value_of(&arguments, "--config");
    let expected = value_of(&arguments, "--expected")
        .map(|token| {
            token
                .parse::<usize>()
                .map_err(|_| format!("--expected takes an integer, not `{token}`"))
        })
        .transpose()?;

    let document = std::fs::read(&document_path).map_err(|error| error.to_string())?;
    let config = match config_path.as_deref() {
        Some(path) => Some(std::fs::read(path).map_err(|error| error.to_string())?),
        None => None,
    };
    let raw = std::fs::read(&container_path).map_err(|error| error.to_string())?;

    let names = mask_names(&raw);
    let target = names
        .first()
        .cloned()
        .ok_or("the container carries no mask")?;
    let layout = layout_of(&raw, &target);
    let side = layout.side;
    let canonical = tril(side as usize);

    let mut record = json!({
        "document": Path::new(&document_path).file_name().map(|name| name.to_string_lossy().to_string()),
        "container": Path::new(&container_path).file_name().map(|name| name.to_string_lossy().to_string()),
        "container_bytes": raw.len(),
        "target": target,
        "mask_count": names.len(),
        "side": side,
        "target_payload_start": layout.start(),
        "target_payload_end": layout.end(),
        "target_payload_bytes": layout.end() - layout.start(),
        "target_blocks": layout.blocks.len(),
    });

    // ----------------------------------------------------------------------
    // A. How many times verification reads one payload, and does the mask layer
    //    separate the digest read from the scan reads?
    // ----------------------------------------------------------------------
    {
        let v3_source = MutableSource::new(raw.clone());
        let v3_container = open_over(&v3_source);
        v3_source.reset_reads();
        let report = verify_container(
            &document,
            &v3_container,
            config.as_deref(),
            BindingMode::Required,
        );
        let v3_reads = v3_source.reads_of(layout.start(), layout.end());

        let shapes: Vec<(u64, usize, usize)> = {
            let mut sorted = v3_source.reads.lock().unwrap().clone();
            sorted.sort();
            let mut out: Vec<(u64, usize, usize)> = Vec::new();
            for (offset, length) in sorted {
                if offset >= layout.start() && offset + length as u64 <= layout.end() {
                    match out
                        .iter_mut()
                        .find(|entry| entry.0 == offset && entry.1 == length)
                    {
                        Some(entry) => entry.2 += 1,
                        None => out.push((offset, length, 1)),
                    }
                }
            }
            out
        };

        let mask_source = MutableSource::new(raw.clone());
        let mask_container = open_over(&mask_source);
        mask_source.reset_reads();
        let outcome = MaskSet::verify(&document, &mask_container, config.as_deref(), expected);
        let total_reads = mask_source.reads_of(layout.start(), layout.end());

        let mask_layer_bytes = mask_source
            .bytes_of(layout.start(), layout.end())
            .saturating_sub(v3_source.bytes_of(layout.start(), layout.end()));
        let payload_bytes = layout.end() - layout.start();

        let mut window = vec![0_u8; (side * side) as usize];
        let window_outcome = outcome
            .as_ref()
            .map_err(|error| error.detail.clone())
            .and_then(|set| set.read_window(0, 0, &mut window).map_err(|e| e.detail));
        let window_reads = mask_source.reads_of(layout.start(), layout.end()) - total_reads;

        record["A_reads_of_one_payload"] = json!({
            "v3_verification_alone": v3_reads,
            "v3_exit_on_original": report.exit_code(),
            "mask_set_verify_total": total_reads,
            "rows_plus_one_digest": side + 1,
            "first_window_after_verify": window_reads,
            "window_outcome": window_outcome.err(),
            "mask_layer_own_read_calls": total_reads.saturating_sub(v3_reads),
            "mask_layer_own_bytes": mask_layer_bytes,
            "payload_bytes": payload_bytes,
            "mask_layer_reads_the_payload_once": mask_layer_bytes == payload_bytes,
            "v3_read_shapes_inside_the_payload": shapes,
        });
    }

    // ----------------------------------------------------------------------
    // B. The verifier's reads honest, the mask layer's own read dishonest: the
    //    single read that is hashed is the single read that is scanned, so a
    //    source that changes between reads cannot split identity from content.
    // ----------------------------------------------------------------------
    {
        // How many in-window reads the four-plane verification makes, so the
        // mask layer's own read can be identified by counting and not by race.
        let counting = MutableSource::new(raw.clone());
        let counting_container = open_over(&counting);
        counting.reset_reads();
        let report = verify_container(
            &document,
            &counting_container,
            config.as_deref(),
            BindingMode::Required,
        );
        let honest_reads = counting.reads_of(layout.start(), layout.end());

        // One upper-triangle cell, so the payload is no longer triangular.
        let mut hostile = raw.clone();
        let start = layout.start() as usize;
        let hostile_cell = if side > 1 { start + 1 } else { start };
        hostile[hostile_cell] = 1;

        let source = MutableSource::new(hostile);
        source.two_faced(raw.clone(), honest_reads, layout.start(), layout.end());
        let container = open_over(&source);
        source.reset_reads();
        let outcome = MaskSet::verify(&document, &container, config.as_deref(), expected);
        record["B_identity_and_scan_share_one_read"] = json!({
            "v3_exit_on_the_honest_reads": report.exit_code(),
            "honest_reads_before_the_mask_layer": honest_reads,
            "outcome": outcome_text(&outcome),
            "accepted": outcome.is_ok(),
            "note": "every verifier read is honest; the mask layer's one read is not",
        });
    }

    // ----------------------------------------------------------------------
    // C. Modify the file in place after verification, same length.
    // ----------------------------------------------------------------------
    {
        let path = scratch("modified.hpsi");
        std::fs::write(&path, &raw).map_err(|error| error.to_string())?;
        let container = ContainerSource::open(&path).map_err(|error| error.to_string())?;
        let set = MaskSet::verify(&document, &container, config.as_deref(), expected)
            .map_err(|error| format!("case C verify: {error}"))?;

        let mut hostile = raw.clone();
        let start = layout.start() as usize;
        let end = layout.end() as usize;
        for byte in &mut hostile[start..end] {
            *byte = 1 - *byte;
        }
        std::fs::write(&path, &hostile).map_err(|error| error.to_string())?;

        let mut window = vec![0_u8; (side * side) as usize];
        let outcome = set.read_window(0, 0, &mut window);
        record["C_modified_in_place_after_verify"] = json!({
            "outcome": outcome_text(&outcome),
            "detail": detail_text(&outcome),
            "bytes_equal_to_validated": outcome.is_ok() && window == canonical,
            "bytes_silently_different_from_validated": outcome.is_ok() && window != canonical,
        });
        let _ = std::fs::remove_file(&path);
    }

    // ----------------------------------------------------------------------
    // D. Truncate the file after verification.
    // ----------------------------------------------------------------------
    {
        let path = scratch("truncated.hpsi");
        std::fs::write(&path, &raw).map_err(|error| error.to_string())?;
        let container = ContainerSource::open(&path).map_err(|error| error.to_string())?;
        let set = MaskSet::verify(&document, &container, config.as_deref(), expected)
            .map_err(|error| format!("case D verify: {error}"))?;

        // Half of the mask payload: for a single-block mask this cuts a block
        // in the middle, which is the only way a short read can happen there.
        let keep = layout.start() + (layout.end() - layout.start()) / 2;
        std::fs::File::options()
            .write(true)
            .open(&path)
            .and_then(|file| file.set_len(keep))
            .map_err(|error| error.to_string())?;

        let mut window = vec![0xAA_u8; (side * side) as usize];
        let outcome = set.read_window(0, 0, &mut window);
        let written = window.iter().take_while(|byte| **byte != 0xAA).count();
        record["D_truncated_after_verify"] = json!({
            "outcome": outcome_text(&outcome),
            "detail": detail_text(&outcome),
            "buffer_bytes_written": written,
            "buffer_left_partially_written": outcome.is_err() && written > 0,
            "bytes_equal_to_validated": window == canonical,
        });
        let _ = std::fs::remove_file(&path);
    }

    // ----------------------------------------------------------------------
    // E. Fail one block in the middle of a window: what does the buffer hold?
    // ----------------------------------------------------------------------
    {
        let source = MutableSource::new(raw.clone());
        let container = open_over(&source);
        let set = MaskSet::verify(&document, &container, config.as_deref(), expected)
            .map_err(|error| format!("case E verify: {error}"))?;
        let boundary = layout
            .blocks
            .get(1)
            .map(|block| block.0)
            .unwrap_or_else(|| layout.start());
        source.poison_from(Some(boundary));
        let mut window = vec![0xAA_u8; (side * side) as usize];
        let outcome = set.read_window(0, 0, &mut window);
        let written = window.iter().take_while(|byte| **byte != 0xAA).count();
        record["E_io_failure_mid_window"] = json!({
            "poison_from": boundary,
            "outcome": outcome_text(&outcome),
            "detail": detail_text(&outcome),
            "buffer_bytes_written": written,
            "buffer_left_partially_written": outcome.is_err() && written > 0,
            "bytes_equal_to_validated": window == canonical,
        });
        source.poison_from(None);
    }

    // ----------------------------------------------------------------------
    // F. Repeated reads after the origin changed.
    // ----------------------------------------------------------------------
    {
        let source = MutableSource::new(raw.clone());
        let container = open_over(&source);
        let set = MaskSet::verify(&document, &container, config.as_deref(), expected)
            .map_err(|error| format!("case F verify: {error}"))?;
        let mut first = vec![0_u8; (side * side) as usize];
        let first_outcome = set.read_window(0, 0, &mut first);

        let start = layout.start() as usize;
        let end = layout.end() as usize;
        let mut hostile = raw.clone();
        for byte in &mut hostile[start..end] {
            *byte = 1 - *byte;
        }
        source.overwrite(layout.start(), &hostile[start..end]);

        let mut second = vec![0_u8; (side * side) as usize];
        let second_outcome = set.read_window(0, 0, &mut second);
        record["F_repeated_reads_after_change"] = json!({
            "first_outcome": outcome_text(&first_outcome),
            "second_outcome": outcome_text(&second_outcome),
            "second_equals_first": second == first,
            "second_matches_validated_payload": second == canonical,
        });
    }

    // ----------------------------------------------------------------------
    // G. Pass `verify_container`, change the payload, then ask for a set.
    // ----------------------------------------------------------------------
    {
        let source = MutableSource::new(raw.clone());
        let container = open_over(&source);
        let report = verify_container(
            &document,
            &container,
            config.as_deref(),
            BindingMode::Required,
        );

        let start = layout.start() as usize;
        let end = layout.end() as usize;
        let mut hostile = raw.clone();
        for byte in &mut hostile[start..end] {
            *byte = 1 - *byte;
        }
        source.overwrite(layout.start(), &hostile[start..end]);

        let outcome = MaskSet::verify(&document, &container, config.as_deref(), expected);
        record["G_v3_then_change_then_maskset"] = json!({
            "v3_exit_on_original": report.exit_code(),
            "mask_verify_after_change": outcome_text(&outcome),
            "accepted": outcome.is_ok(),
        });
    }

    // ----------------------------------------------------------------------
    // H. How many byte strings satisfy the triangular predicate? A total,
    //    injective predicate makes content substitution self-defeating.
    // ----------------------------------------------------------------------
    {
        let small = 4_usize;
        let mut conforming = 0_u64;
        let mut buffer = vec![0_u8; small * small];
        for index in 0..(1_u64 << (small * small)) {
            for (position, byte) in buffer.iter_mut().enumerate() {
                *byte = ((index >> position) & 1) as u8;
            }
            if is_tril(&buffer, small) {
                conforming += 1;
            }
        }
        record["H_triangular_payloads_of_side_4"] = json!({
            "enumerated": 1_u64 << (small * small),
            "conforming": conforming,
            "predicate_is_unique_for_a_side": conforming == 1,
        });
    }

    // ----------------------------------------------------------------------
    // I. I/O failure during verification: is any set produced?
    // ----------------------------------------------------------------------
    {
        let source = MutableSource::new(raw.clone());
        let container = open_over(&source);
        let boundary = layout
            .blocks
            .get(1)
            .map(|block| block.0)
            .unwrap_or_else(|| layout.start());
        source.poison_from(Some(boundary));
        let outcome = MaskSet::verify(&document, &container, config.as_deref(), expected);
        record["I_io_failure_during_verify"] = json!({
            "outcome": outcome_text(&outcome),
            "detail": detail_text(&outcome),
            "set_produced": outcome.is_ok(),
        });
    }

    // ----------------------------------------------------------------------
    // J. Is the recorded identity the digest of the bytes that are consumed?
    // ----------------------------------------------------------------------
    {
        let source = MutableSource::new(raw.clone());
        let container = open_over(&source);
        let set = MaskSet::verify(&document, &container, config.as_deref(), expected)
            .map_err(|error| format!("case J verify: {error}"))?;

        // Change the origin after verification: the snapshot is already taken.
        let start = layout.start() as usize;
        let end = layout.end() as usize;
        let mut hostile = raw.clone();
        for byte in &mut hostile[start..end] {
            *byte = 1 - *byte;
        }
        source.overwrite(layout.start(), &hostile[start..end]);
        source.reset_reads();

        let mut digests_agree = true;
        let mut consumed_equals_recorded = true;
        for (index, mask) in set.masks().iter().enumerate() {
            let payload = set.payload(index).expect("a snapshot per mask");
            digests_agree &= hpsi_ops::sha256::digest_hex(payload) == mask.sha256;
            let mut window = vec![0_u8; (side * side) as usize];
            set.read_window(index, 0, &mut window)
                .map_err(|error| format!("case J window: {error}"))?;
            consumed_equals_recorded &= window == payload;
        }
        record["J_identity_of_consumed_bytes"] = json!({
            "snapshot_digest_equals_recorded_sha256": digests_agree,
            "consumed_bytes_equal_snapshot_bytes": consumed_equals_recorded,
            "consumed_equals_canonical": set.payload(0).map(|payload| payload == canonical.as_slice()).unwrap_or(false),
            "source_reads_during_reads": source.reads_of(layout.start(), layout.end()),
            "snapshot_bytes": set.snapshot_bytes(),
        });
    }

    // ----------------------------------------------------------------------
    // K. A clone shares the immutable snapshot: changing the origin after the
    //    clone cannot make the two disagree.
    // ----------------------------------------------------------------------
    {
        let source = MutableSource::new(raw.clone());
        let container = open_over(&source);
        let set = MaskSet::verify(&document, &container, config.as_deref(), expected)
            .map_err(|error| format!("case K verify: {error}"))?;
        let clone = set.clone();

        let start = layout.start() as usize;
        let end = layout.end() as usize;
        let mut hostile = raw.clone();
        for byte in &mut hostile[start..end] {
            *byte = 1 - *byte;
        }
        source.overwrite(layout.start(), &hostile[start..end]);

        let mut from_set = vec![0_u8; (side * side) as usize];
        let mut from_clone = vec![0_u8; (side * side) as usize];
        let a = set.read_window(0, 0, &mut from_set);
        let b = clone.read_window(0, 0, &mut from_clone);
        record["K_clone_shares_immutable_snapshot"] = json!({
            "set_outcome": outcome_text(&a),
            "clone_outcome": outcome_text(&b),
            "clones_agree": from_set == from_clone,
            "clone_bytes_equal_validated": from_clone == canonical,
            "clone_snapshot_bytes": clone.snapshot_bytes(),
            "shares_one_allocation": set.snapshot_bytes() == clone.snapshot_bytes(),
        });
    }

    // ----------------------------------------------------------------------
    // L. Concurrent reads from a shared `&MaskSet` after the origin changed.
    // ----------------------------------------------------------------------
    {
        let source = MutableSource::new(raw.clone());
        let container = open_over(&source);
        let set = MaskSet::verify(&document, &container, config.as_deref(), expected)
            .map_err(|error| format!("case L verify: {error}"))?;

        let start = layout.start() as usize;
        let end = layout.end() as usize;
        let mut hostile = raw.clone();
        for byte in &mut hostile[start..end] {
            *byte = 1 - *byte;
        }
        source.overwrite(layout.start(), &hostile[start..end]);

        let set = Arc::new(set);
        let mut handles = Vec::new();
        for _ in 0..8 {
            let set = set.clone();
            let canonical = canonical.clone();
            handles.push(std::thread::spawn(move || {
                let mut window = vec![0_u8; canonical.len()];
                let mut mismatches = 0_u32;
                for _ in 0..16 {
                    if set.read_window(0, 0, &mut window).is_err() || window != canonical {
                        mismatches += 1;
                    }
                }
                mismatches
            }));
        }
        let mismatches: u32 = handles
            .into_iter()
            .map(|handle| handle.join().expect("reader thread"))
            .sum();
        record["L_concurrent_reads"] = json!({
            "threads": 8,
            "reads_per_thread": 16,
            "mismatching_reads": mismatches,
            "all_reads_identical": mismatches == 0,
        });
    }

    let text = serde_json::to_string_pretty(&record).map_err(|error| error.to_string())?;
    println!("{text}");
    Ok(())
}
