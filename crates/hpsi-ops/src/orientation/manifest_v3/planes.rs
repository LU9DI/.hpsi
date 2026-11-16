//! Planes 3 and 4: document ↔ source, and source ↔ profile (contract §9.1).
//!
//! Plane 4 is the only one that survives an internally coherent forged document:
//! a document can declare the digest of whatever it wants, but it cannot make a
//! weight payload satisfy `causal_mask_tril`. That is why the predicates are
//! declarative and frozen (§7) and why nothing here ever evaluates an expression
//! taken from the manifest.
//!
//! Payload bytes are streamed: the digest is computed in bounded chunks and the
//! mask predicate reads one row at a time, so a 4 MiB mask or a falsely declared
//! huge tensor never causes an allocation proportional to the declared size.

use super::codes;
use super::profile::{Profile, ROPE_INV_FREQ_BYTES, ROPE_INV_FREQ_DIM};
use super::schema::{DType, Document, Entry, Failure, Predicate};
use crate::sha256::Sha256;
use hpsi_format::{FileSource, RandomAccessSource};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
const CHUNK: usize = 64 * 1024;

/// A Safetensors file read by offset. Only the header is parsed; payloads are
/// never loaded whole.
pub struct Source {
    data: Arc<FileSource>,
    tensors: BTreeMap<String, SourceTensor>,
    digests: std::cell::RefCell<HashMap<String, String>>,
}

#[derive(Debug, Clone)]
pub struct SourceTensor {
    pub dtype: DType,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

impl Source {
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let data = Arc::new(FileSource::open(path).map_err(|error| error.to_string())?);
        let header = crate::SafeTensorFile::open(data.clone(), MAX_HEADER_BYTES)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        // `SafeTensorInfo` reports offsets relative to the data region, so the
        // region's own start (8 + header) has to be added back.
        let mut prefix = [0_u8; 8];
        data.read_exact_at(0, &mut prefix)
            .map_err(|error| format!("{}: {error}", path.display()))?;
        let region = 8_u64 + u64::from_le_bytes(prefix);
        let mut tensors = BTreeMap::new();
        for info in header.tensors() {
            let dtype = DType::from_safetensors(&info.dtype)
                .ok_or_else(|| format!("{}: unsupported dtype {}", path.display(), info.dtype))?;
            tensors.insert(
                info.name.clone(),
                SourceTensor {
                    dtype,
                    shape: info.shape.clone(),
                    start: region + info.data_start,
                    end: region + info.data_end,
                },
            );
        }
        Ok(Self {
            data,
            tensors,
            digests: std::cell::RefCell::new(HashMap::new()),
        })
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn tensor(&self, name: &str) -> Option<&SourceTensor> {
        self.tensors.get(name)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    fn read(&self, offset: u64, buffer: &mut [u8]) -> Result<(), Failure> {
        self.data.read_exact_at(offset, buffer).map_err(|error| {
            Failure::new(
                "v3.source.missing",
                "",
                format!("source read failed at offset {offset}: {error}"),
            )
        })
    }

    /// Streaming SHA-256 of one payload, computed once and cached.
    pub fn digest(&self, name: &str) -> Option<String> {
        if let Some(cached) = self.digests.borrow().get(name) {
            return Some(cached.clone());
        }
        let tensor = self.tensors.get(name)?;
        if tensor.end < tensor.start {
            return None;
        }
        let mut hasher = Sha256::new();
        let mut buffer = vec![0_u8; CHUNK.min((tensor.end - tensor.start) as usize).max(1)];
        let mut offset = tensor.start;
        while offset < tensor.end {
            let take = ((tensor.end - offset) as usize).min(buffer.len());
            self.data.read_exact_at(offset, &mut buffer[..take]).ok()?;
            hasher.update(&buffer[..take]);
            offset += take as u64;
        }
        let digest = crate::sha256::hex(&hasher.finish());
        self.digests
            .borrow_mut()
            .insert(name.to_owned(), digest.clone());
        Some(digest)
    }

    /// Read a payload slice, used by the scalar predicates.
    fn read_payload(&self, name: &str) -> Option<Vec<u8>> {
        let tensor = self.tensors.get(name)?;
        let length = usize::try_from(tensor.end.checked_sub(tensor.start)?).ok()?;
        let mut buffer = vec![0_u8; length];
        self.data.read_exact_at(tensor.start, &mut buffer).ok()?;
        Some(buffer)
    }
}

fn shape_text(shape: &[u64]) -> String {
    let inner = shape
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    format!("[{inner}]")
}

fn source_failure(code: &'static str, name: &str, detail: String) -> Failure {
    Failure::new(code, name.to_owned(), detail)
}

/// Plane 3. Every occurrence is accumulated (§9.2).
pub fn check_source(
    document: &Document,
    profile: &Profile,
    source: &Source,
    config_file: Option<&[u8]>,
) -> Vec<Failure> {
    let mut failures = Vec::new();

    for entry in &document.tensors {
        let Some(tensor) = source.tensor(&entry.name) else {
            failures.push(source_failure(
                "v3.source.missing",
                &entry.name,
                format!(
                    "`{}` is described but not present in the source",
                    entry.name
                ),
            ));
            continue;
        };
        if tensor.shape != entry.shape {
            failures.push(source_failure(
                "v3.source.shape_mismatch",
                &entry.name,
                format!(
                    "`{}`: source shape {} differs from declared {}",
                    entry.name,
                    shape_text(&tensor.shape),
                    shape_text(&entry.shape)
                ),
            ));
        }
        if tensor.dtype != entry.dtype {
            failures.push(source_failure(
                "v3.source.dtype_mismatch",
                &entry.name,
                format!(
                    "`{}`: source dtype {} differs from declared {}",
                    entry.name,
                    tensor.dtype.as_str(),
                    entry.dtype.as_str()
                ),
            ));
        }
        if let Some(declared) = &entry.sha256 {
            match source.digest(&entry.name) {
                Some(observed) if &observed != declared => {
                    failures.push(source_failure(
                        "v3.source.sha256_mismatch",
                        &entry.name,
                        format!(
                            "`{}`: payload sha256 is `{observed}`, declared `{declared}`",
                            entry.name
                        ),
                    ));
                }
                Some(_) => {}
                None => failures.push(source_failure(
                    "v3.source.missing",
                    &entry.name,
                    format!("`{}`: payload could not be read", entry.name),
                )),
            }
        }
    }

    let described = document.names();
    for name in source.names() {
        if described.contains(name.as_str()) {
            continue;
        }
        failures.push(source_failure(
            "v3.source.omitted",
            name,
            format!("`{name}` is present in the source but not described"),
        ));
    }

    for absent in &document.absent {
        if source.tensor(&absent.name).is_some() {
            failures.push(source_failure(
                "v3.source.absent_present",
                &absent.name,
                format!(
                    "`{}` is declared absent ({}) but present in the source",
                    absent.name, absent.reason
                ),
            ));
        }
    }

    for (label, members) in shared_groups(document) {
        let first = members[0];
        let Some(reference) = source.digest(first) else {
            continue;
        };
        for member in &members[1..] {
            let Some(digest) = source.digest(member) else {
                continue;
            };
            if digest != reference {
                failures.push(source_failure(
                    "v3.source.shared_group_unequal",
                    member,
                    format!(
                        "`{member}`: payload sha256 is `{digest}`, but shared_group `{label}` requires `{reference}`"
                    ),
                ));
            }
        }
    }

    if !profile.tie_word_embeddings {
        let input = "gpt_neox.embed_in.weight";
        let output = "embed_out.weight";
        if let (Some(left), Some(right)) = (source.digest(input), source.digest(output)) {
            if left == right {
                failures.push(source_failure(
                    "v3.source.tied_payload_equal",
                    output,
                    format!(
                        "`{output}`: payload sha256 equals `{input}`, but the configuration declares untied embeddings"
                    ),
                ));
            }
        }
    }

    match config_file {
        None => failures.push(Failure::new(
            codes::CONFIG_FILE_UNVERIFIED,
            &document.architecture.config_file.path,
            format!(
                "`{}`: the configuration file was not supplied, so `architecture.config_file` was not verified",
                document.architecture.config_file.path
            ),
        )),
        Some(bytes) => {
            let observed = crate::sha256::digest_hex(bytes);
            let declared = &document.architecture.config_file;
            if bytes.len() as u64 != declared.bytes {
                failures.push(source_failure(
                    "v3.source.sha256_mismatch",
                    &declared.path,
                    format!(
                        "`{}`: configuration file is {} bytes, declared {}",
                        declared.path,
                        bytes.len(),
                        declared.bytes
                    ),
                ));
            }
            if observed != declared.sha256 {
                failures.push(source_failure(
                    "v3.source.sha256_mismatch",
                    &declared.path,
                    format!(
                        "`{}`: configuration file sha256 is `{observed}`, declared `{}`",
                        declared.path, declared.sha256
                    ),
                ));
            }
            if let Ok(parsed) = serde_json::from_slice::<serde_json::Value>(bytes) {
                if let Err(mut failure) =
                    super::profile::compare_config(&document.architecture.config, &parsed, super::profile::CONSUMED_KEYS)
                {
                    failure.name = declared.path.clone();
                    failures.push(failure);
                }
            } else {
                failures.push(source_failure(
                    "v3.source.sha256_mismatch",
                    &declared.path,
                    format!("`{}`: configuration file is not valid JSON", declared.path),
                ));
            }
        }
    }

    failures
}

fn shared_groups(document: &Document) -> Vec<(String, Vec<&str>)> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&str>> = HashMap::new();
    for entry in &document.tensors {
        if let Some(label) = &entry.shared_group {
            if !groups.contains_key(label) {
                order.push(label.clone());
            }
            groups.entry(label.clone()).or_default().push(&entry.name);
        }
    }
    order
        .into_iter()
        .map(|label| {
            let members = groups.remove(&label).unwrap_or_default();
            (label, members)
        })
        .collect()
}

// --------------------------------------------------------------------------
// Plane 4
// --------------------------------------------------------------------------

/// Plane 4. Only the payload can falsify a document that lies coherently.
pub fn check_content(document: &Document, source: &Source) -> Vec<Failure> {
    let mut failures = Vec::new();
    for entry in &document.tensors {
        let Some(predicate) = &entry.predicate else {
            continue;
        };
        if let Err(detail) = check_predicate(entry, predicate, source) {
            failures.push(source_failure(
                "v3.content.predicate",
                &entry.name,
                format!(
                    "`{}`: predicate `{}` failed: {detail}",
                    entry.name, predicate.kind
                ),
            ));
        }
    }
    failures
}

fn check_predicate(entry: &Entry, predicate: &Predicate, source: &Source) -> Result<(), String> {
    match predicate.kind.as_str() {
        "causal_mask_tril" => {
            let side = *entry.shape.get(2).ok_or("shape is not rank 4")?;
            if entry.shape.len() != 4 || side == 0 || entry.shape[3] != side {
                return Err(format!(
                    "shape is {}, expected [1, 1, R, R]",
                    shape_text(&entry.shape)
                ));
            }
            if entry.dtype != DType::U8 {
                return Err(format!("dtype is {}, expected U8", entry.dtype.as_str()));
            }
            let tensor = source.tensor(&entry.name).ok_or("payload is not present")?;
            let length = tensor.end.saturating_sub(tensor.start);
            let expected = side.checked_mul(side).ok_or("mask length overflows")?;
            if length != expected {
                return Err(format!(
                    "payload is {length} bytes, expected exactly {expected}"
                ));
            }
            if side > 1_048_576 {
                return Err(format!("mask side {side} exceeds the readable bound"));
            }
            let mut row = vec![0_u8; side as usize];
            for index in 0..side {
                let offset = tensor.start + index * side;
                source
                    .read(offset, &mut row)
                    .map_err(|_| "payload could not be read".to_owned())?;
                let ones = (index + 1) as usize;
                for (column, byte) in row.iter().enumerate() {
                    let expected = if column < ones { 1 } else { 0 };
                    if *byte != expected {
                        return Err(format!(
                            "row {index} column {column} is {byte}, expected {expected} (lower triangle inclusive)"
                        ));
                    }
                }
            }
            Ok(())
        }
        "negative_infinity_scalar" => {
            if !entry.shape.is_empty() {
                return Err(format!(
                    "shape is {}, expected [] (rank 0)",
                    shape_text(&entry.shape)
                ));
            }
            let expected: &[u8] = match entry.dtype {
                DType::F16 => &[0x00, 0xfc],
                DType::Bf16 => &[0x00, 0xff],
                DType::F32 => &[0x00, 0x00, 0x80, 0xff],
                DType::U8 => return Err("dtype U8 is not a float type".to_owned()),
            };
            let payload = source
                .read_payload(&entry.name)
                .ok_or("payload is not present")?;
            if payload.len() != expected.len() {
                return Err(format!(
                    "payload is {} bytes, expected exactly {}",
                    payload.len(),
                    expected.len()
                ));
            }
            if payload != expected {
                return Err(format!(
                    "payload bits are {}, expected {}",
                    hex_bytes(&payload),
                    hex_bytes(expected)
                ));
            }
            Ok(())
        }
        "rope_inv_freq" => {
            let dim = predicate.dim.unwrap_or(ROPE_INV_FREQ_DIM);
            let base = predicate.base.unwrap_or(super::profile::ROPE_INV_FREQ_BASE);
            if dim != ROPE_INV_FREQ_DIM || base != super::profile::ROPE_INV_FREQ_BASE {
                return Err(format!(
                    "no frozen reference is registered for base {base}, dim {dim}"
                ));
            }
            if entry.dtype != DType::F16 {
                return Err(format!("dtype is {}, expected F16", entry.dtype.as_str()));
            }
            let itemsize = entry.dtype.itemsize();
            let expected: Vec<u8> = ROPE_INV_FREQ_BYTES.to_vec();
            let expected_length = (dim / 2) * itemsize;
            if expected.len() as u64 != expected_length {
                return Err("frozen reference length disagrees with the declared dim".to_owned());
            }
            let payload = source
                .read_payload(&entry.name)
                .ok_or("payload is not present")?;
            if payload.len() != expected.len() {
                return Err(format!(
                    "payload is {} bytes, expected exactly {}",
                    payload.len(),
                    expected.len()
                ));
            }
            if payload != expected {
                let index = payload
                    .iter()
                    .zip(expected.iter())
                    .position(|(left, right)| left != right)
                    .unwrap_or(0);
                return Err(format!(
                    "element {} differs: payload {} vs frozen {}",
                    index / itemsize as usize,
                    hex_bytes(&payload[index..(index + 1)]),
                    hex_bytes(&expected[index..(index + 1)])
                ));
            }
            Ok(())
        }
        other => Err(format!("unknown predicate `{other}`")),
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}
