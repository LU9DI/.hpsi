//! Evidence dump for B2.3 mask validation, consumed by the Python parity driver.
//!
//! Reads a document and a container, runs the same entry point a consumer must
//! use (`MaskSet::verify`, which performs the complete four-plane verification
//! before any mask-specific check), then records:
//!
//! * the outcome of the v3 verification on its own (`v3_exit`), so a driver can
//!   distinguish "the manifest refused it" from "the manifest accepted it and the
//!   mask layer refused it" — the gap B2.3 exists to close;
//! * the per-tensor identity of every mask, including its own `tensor_id`, block
//!   range, payload span, SHA-256 and population count, so independence can be
//!   checked instead of assumed;
//! * the bytes of a deterministic set of windows, so an implementation in another
//!   language can compare them against the container payload directly;
//! * how many payload bytes each phase read, so "a window costs a window" is
//!   measured rather than claimed.
//!
//! ```text
//! cargo run --release -p hpsi-ops --example mask_evidence -- \
//!   --document manifest.json --container model.hpsi --config config.json \
//!   --expected 6 --out evidence.json
//! ```

use hpsi_format::{
    FormatError, ModelReader, RandomAccessSource, ReaderLimits, Result as FormatResult,
};
use hpsi_ops::attention_mask::MaskSet;
use hpsi_ops::manifest_v3::{BindingMode, ContainerSource, verify_container};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct TrackingSource {
    bytes: Vec<u8>,
    reads: Mutex<u64>,
}

impl TrackingSource {
    fn new(bytes: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            bytes,
            reads: Mutex::new(0),
        })
    }

    fn reset(&self) {
        *self.reads.lock().unwrap() = 0;
    }

    fn read(&self) -> u64 {
        *self.reads.lock().unwrap()
    }
}

impl RandomAccessSource for TrackingSource {
    fn len(&self) -> FormatResult<u64> {
        Ok(self.bytes.len() as u64)
    }

    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> FormatResult<()> {
        *self.reads.lock().unwrap() += buffer.len() as u64;
        let start =
            usize::try_from(offset).map_err(|_| FormatError::InvalidRegion("evidence offset"))?;
        let end = start
            .checked_add(buffer.len())
            .ok_or(FormatError::InvalidRegion("evidence range"))?;
        let slice = self
            .bytes
            .get(start..end)
            .ok_or(FormatError::InvalidRegion("evidence range"))?;
        buffer.copy_from_slice(slice);
        Ok(())
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut text, byte| {
        let _ = write!(text, "{byte:02x}");
        text
    })
}

fn windows(side: u64) -> Vec<(u64, u64)> {
    let mut plan = Vec::new();
    for (start, rows) in [
        (0, side.min(4)),
        (side / 2, side.saturating_sub(side / 2).min(4)),
        (side.saturating_sub(2), side.min(2)),
    ] {
        if rows > 0 && !plan.contains(&(start, rows)) {
            plan.push((start, rows));
        }
    }
    plan
}

fn value_of(arguments: &[String], flag: &str) -> Option<String> {
    arguments
        .iter()
        .position(|argument| argument == flag)
        .and_then(|index| arguments.get(index + 1))
        .cloned()
}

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
    let out_path = value_of(&arguments, "--out");
    // `--file-backed` measures the module over the real I/O path instead of an
    // in-memory copy, which is what a peak-working-set measurement has to see.
    let file_backed = arguments.iter().any(|argument| argument == "--file-backed");

    let document = std::fs::read(&document_path).map_err(|error| error.to_string())?;
    let config = match config_path.as_deref() {
        Some(path) => Some(std::fs::read(path).map_err(|error| error.to_string())?),
        None => None,
    };
    let (container, source) = if file_backed {
        let container = ContainerSource::open(Path::new(&container_path))
            .map_err(|error| format!("{container_path}: {error}"))?;
        (container, None)
    } else {
        let bytes = std::fs::read(&container_path).map_err(|error| error.to_string())?;
        let source = TrackingSource::new(bytes);
        let data: Arc<dyn RandomAccessSource> = source.clone();
        let reader = ModelReader::open(data.clone(), &ReaderLimits::default())
            .map_err(|error| format!("{container_path}: {error}"))?;
        (ContainerSource::from_reader(reader, data), Some(source))
    };
    let tracked =
        |source: &Option<Arc<TrackingSource>>| source.as_ref().map_or(0, |source| source.read());
    let reset = |source: &Option<Arc<TrackingSource>>| {
        if let Some(source) = source {
            source.reset();
        }
    };

    let started = Instant::now();
    let v3_timer = Instant::now();
    let report = verify_container(
        &document,
        &container,
        config.as_deref(),
        BindingMode::Required,
    );
    let v3_exit = report.exit_code();
    let v3_violations: Vec<String> = report
        .lines
        .iter()
        .filter(|line| line.severity == hpsi_ops::manifest_v3::Severity::Violation)
        .map(|line| format!("{} {}", line.code, line.name))
        .collect();
    let v3_ms = v3_timer.elapsed().as_secs_f64() * 1000.0;
    let verified_bytes = tracked(&source);

    reset(&source);
    let verified = Instant::now();
    let outcome = MaskSet::verify(&document, &container, config.as_deref(), expected);
    let verify_ms = verified.elapsed().as_secs_f64() * 1000.0;
    let verify_bytes = tracked(&source);

    let mut record = json!({
        "document": Path::new(&document_path).file_name().map(|name| name.to_string_lossy().to_string()),
        "container": Path::new(&container_path).file_name().map(|name| name.to_string_lossy().to_string()),
        "expected": expected,
        "v3_exit": v3_exit,
        "v3_violations": v3_violations,
        "v3_payload_bytes_read": verified_bytes,
        "elapsed_ms_v3": v3_ms,
        "elapsed_ms_total": started.elapsed().as_secs_f64() * 1000.0,
    });

    let set = match outcome {
        Ok(set) => set,
        Err(error) => {
            record["verified"] = json!(false);
            record["failure"] = json!(error.failure.as_str());
            record["name"] = json!(error.name);
            record["detail"] = json!(error.detail);
            emit(record, out_path.as_deref())?;
            return Ok(());
        }
    };

    let masks: Vec<Value> = set
        .masks()
        .iter()
        .map(|mask| {
            json!({
                "name": mask.name,
                "layer_index": mask.layer_index,
                "tensor_id": mask.tensor_id,
                "first_block": mask.first_block,
                "block_count": mask.block_count,
                "payload_start": mask.payload_start,
                "payload_end": mask.payload_end,
                "payload_bytes": mask.payload_end - mask.payload_start,
                "sha256": mask.sha256,
                "ones": mask.ones,
            })
        })
        .collect();

    reset(&source);
    let windows_timer = Instant::now();
    let mut reads = Vec::new();
    for (index, mask) in set.masks().iter().enumerate() {
        for (start_row, rows) in windows(set.side()) {
            let mut buffer = vec![0_u8; (rows * set.side()) as usize];
            set.read_window(index, start_row, &mut buffer)
                .map_err(|error| format!("window read failed: {error}"))?;
            reads.push(json!({
                "mask": index,
                "name": mask.name,
                "start_row": start_row,
                "rows": rows,
                "hex": hex(&buffer),
            }));
        }
    }
    let window_bytes = tracked(&source);
    let windows_ms = windows_timer.elapsed().as_secs_f64() * 1000.0;

    record["verified"] = json!(true);
    record["group"] = json!(set.group());
    record["fingerprint"] = json!(set.fingerprint());
    record["manifest_sha256"] = json!(set.manifest_sha256());
    record["side"] = json!(set.side());
    record["masks"] = json!(masks);
    record["windows"] = json!(reads);
    record["mask_verify_payload_bytes_read"] = json!(verify_bytes);
    record["snapshot_payload_bytes"] = json!(set.snapshot_bytes());
    // B2.4: windows are served from the immutable snapshot the set owns, so a
    // window costs zero container reads. The key keeps its meaning — payload
    // bytes read from the source while serving the windows — and is now 0.
    record["window_payload_bytes_read"] = json!(window_bytes);
    record["file_backed"] = json!(file_backed);
    record["elapsed_ms_verify"] = json!(verify_ms);
    record["elapsed_ms_windows"] = json!(windows_ms);
    emit(record, out_path.as_deref())
}

fn emit(record: Value, out_path: Option<&str>) -> Result<(), String> {
    let text = serde_json::to_string_pretty(&record).map_err(|error| error.to_string())?;
    match out_path {
        Some(path) => std::fs::write(path, text).map_err(|error| error.to_string()),
        None => {
            println!("{text}");
            Ok(())
        }
    }
}
