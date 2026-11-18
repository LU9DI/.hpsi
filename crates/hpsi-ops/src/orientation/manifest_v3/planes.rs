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
//!
//! Two sources implement [`TensorSource`] (P0-4Q B1.1): a Safetensors file, which
//! is the historical mode, and an HPSI container, which adds the binding and the
//! provenance of §5. Nothing else in this module branches on which one it got,
//! except the four places where the contract itself distinguishes them: the
//! `assurance=` label of a digest line, `v3.source.codec_unsupported`,
//! `v3.source.disposition_incompatible` and `v3.source.sha256_unverifiable`.

use super::codes;
use super::container::{ContainerSource, Identity};
use super::profile::{Profile, ROPE_INV_FREQ_BYTES, ROPE_INV_FREQ_DIM};
use super::schema::{Class, DType, Document, Entry, Failure, Predicate};
use crate::sha256::Sha256;
use hpsi_format::{FileSource, RandomAccessSource};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
const CHUNK: usize = 64 * 1024;

/// What a source states about one tensor, in the vocabulary the document uses.
#[derive(Debug, Clone)]
pub struct SourceTensor {
    /// The dtype token a diagnostic prints. In Safetensors mode this is always a
    /// document token; a container may name a type the document cannot express.
    pub dtype: String,
    pub shape: Vec<u64>,
    pub start: u64,
    pub end: u64,
}

/// The source abstraction of B1.1: four reads and an identity.
pub trait TensorSource {
    fn names(&self) -> Vec<String>;

    fn tensor(&self, name: &str) -> Option<&SourceTensor>;

    /// §5.4: which digest, if any, can be compared for this tensor.
    fn identity(&self, name: &str) -> Option<Identity>;

    /// Read logical payload bytes, joining blocks by their declared offsets.
    fn read_logical(&self, name: &str, offset: u64, buffer: &mut [u8]) -> Result<(), Failure>;

    fn read_payload(&self, name: &str) -> Option<Vec<u8>>;

    /// `Some` only when the source is a container, which is what makes the
    /// `binding`, `vinculo:` and `identidade:` surfaces exist at all.
    fn container(&self) -> Option<&ContainerSource> {
        None
    }
}

/// A Safetensors file read by offset. Only the header is parsed; payloads are
/// never loaded whole.
pub struct Source {
    data: Arc<FileSource>,
    tensors: BTreeMap<String, SourceTensor>,
    digests: std::cell::RefCell<HashMap<String, String>>,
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
                    dtype: dtype.as_str().to_owned(),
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

    pub fn tensor(&self, name: &str) -> Option<&SourceTensor> {
        self.tensors.get(name)
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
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
}

impl TensorSource for Source {
    fn names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    fn tensor(&self, name: &str) -> Option<&SourceTensor> {
        self.tensors.get(name)
    }

    fn identity(&self, name: &str) -> Option<Identity> {
        self.digest(name)
            .map(|digest| Identity::Recomputed { digest })
    }

    fn read_logical(&self, name: &str, offset: u64, buffer: &mut [u8]) -> Result<(), Failure> {
        let tensor = self.tensors.get(name).ok_or_else(|| {
            Failure::new(
                "v3.source.missing",
                name.to_owned(),
                format!("`{name}`: the source could not be read"),
            )
        })?;
        let at = tensor.start + offset;
        self.data.read_exact_at(at, buffer).map_err(|error| {
            Failure::new(
                "v3.source.missing",
                name.to_owned(),
                format!("`{name}`: source read failed at offset {at}: {error}"),
            )
        })
    }

    fn read_payload(&self, name: &str) -> Option<Vec<u8>> {
        let tensor = self.tensors.get(name)?;
        let length = usize::try_from(tensor.end.checked_sub(tensor.start)?).ok()?;
        let mut buffer = vec![0_u8; length];
        self.data.read_exact_at(tensor.start, &mut buffer).ok()?;
        Some(buffer)
    }
}

impl TensorSource for ContainerSource {
    fn names(&self) -> Vec<String> {
        self.source_names().cloned().collect()
    }

    fn tensor(&self, name: &str) -> Option<&SourceTensor> {
        self.source_tensor(name)
    }

    fn identity(&self, name: &str) -> Option<Identity> {
        ContainerSource::identity(self, name)
    }

    fn read_logical(&self, name: &str, offset: u64, buffer: &mut [u8]) -> Result<(), Failure> {
        ContainerSource::read_logical(self, name, offset, buffer)
    }

    fn read_payload(&self, name: &str) -> Option<Vec<u8>> {
        ContainerSource::read_payload(self, name)
    }

    fn container(&self) -> Option<&ContainerSource> {
        Some(self)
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

/// The `assurance=` label of §5.4, appended only in container mode: the 74 golden
/// lines of the Safetensors mode are byte-frozen (§9.1, §11.2) and that mode has
/// exactly one possible label, so printing it there would change lines whose
/// meaning already cannot vary.
fn label(container: bool, kind: &str) -> String {
    if container {
        format!(" (assurance={kind})")
    } else {
        String::new()
    }
}

/// Plane 3. Every occurrence is accumulated (§9.2).
pub fn check_source(
    document: &Document,
    profile: &Profile,
    source: &dyn TensorSource,
    config_file: Option<&[u8]>,
) -> Vec<Failure> {
    let mut failures = Vec::new();
    let container = source.container().is_some();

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
        if tensor.dtype != entry.dtype.as_str() {
            failures.push(source_failure(
                "v3.source.dtype_mismatch",
                &entry.name,
                format!(
                    "`{}`: source dtype {} differs from declared {}",
                    entry.name,
                    tensor.dtype,
                    entry.dtype.as_str()
                ),
            ));
        }
        if let Some(declared) = &entry.sha256 {
            match source.identity(&entry.name) {
                Some(Identity::Recomputed { digest }) => {
                    if &digest != declared {
                        failures.push(source_failure(
                            "v3.source.sha256_mismatch",
                            &entry.name,
                            format!(
                                "`{}`: payload sha256 is `{digest}`, declared `{declared}`{}",
                                entry.name,
                                label(container, "recomputed")
                            ),
                        ));
                    }
                }
                Some(Identity::Declared { digest }) => {
                    if &digest != declared {
                        failures.push(source_failure(
                            "v3.source.sha256_mismatch",
                            &entry.name,
                            format!(
                                "`{}`: declared source_sha256 is `{digest}`, the document declares `{declared}`{}",
                                entry.name,
                                label(container, "declared")
                            ),
                        ));
                    }
                }
                Some(Identity::Unavailable) => {
                    failures.push(source_failure(
                        codes::SHA256_UNVERIFIABLE,
                        &entry.name,
                        format!(
                            "`{}`: the tensor is `quantize_vq` and the container records no `source_sha256`, so the document's digest `{declared}` cannot be compared{}",
                            entry.name,
                            label(container, "unavailable")
                        ),
                    ));
                }
                None => failures.push(source_failure(
                    "v3.source.missing",
                    &entry.name,
                    format!("`{}`: payload could not be read", entry.name),
                )),
            }
        }
    }

    if let Some(container_source) = source.container() {
        failures.extend(container_source_failures(document, container_source));
    }

    let described: std::collections::HashSet<String> =
        document.names().into_iter().map(str::to_owned).collect();
    for name in source.names() {
        if described.contains(name.as_str()) {
            continue;
        }
        failures.push(source_failure(
            "v3.source.omitted",
            &name,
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
        let Some(reference) = source.identity(first).and_then(recomputed_digest) else {
            continue;
        };
        for member in &members[1..] {
            let Some(digest) = source.identity(member).and_then(recomputed_digest) else {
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
        let left = source.identity(input).and_then(recomputed_digest);
        let right = source.identity(output).and_then(recomputed_digest);
        if let (Some(left), Some(right)) = (left, right) {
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
                if let Err(mut failure) = super::profile::compare_config(
                    &document.architecture.config,
                    &parsed,
                    super::profile::CONSUMED_KEYS,
                ) {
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

fn recomputed_digest(identity: Identity) -> Option<String> {
    match identity {
        Identity::Recomputed { digest } => Some(digest),
        _ => None,
    }
}

/// The three source conditions that only a container can raise (P0-4Q §8.1
/// lines 15, 16 and 10.2). `sha256_unverifiable` is raised per described tensor
/// in `check_source`; these two are properties of the artifact set.
fn container_source_failures(document: &Document, container: &ContainerSource) -> Vec<Failure> {
    let mut failures = Vec::new();

    // §8.1 line 15 / D24: only the RAW codec has a decoder, so a payload under
    // any other codec can be neither hashed nor submitted to a predicate.
    for name in container.source_names() {
        if let Some(codec) = container.codec(name) {
            if codec != 1 {
                failures.push(source_failure(
                    "v3.source.codec_unsupported",
                    name,
                    format!(
                        "`{name}`: codec is {codec}, and only the RAW codec (1) can be verified"
                    ),
                ));
            }
        }
    }

    // §8.1 line 16: a non-matrix class may not be quantized. The document is the
    // architectural authority, so it decides what the tensor is; the container's
    // own class is consulted only when the document does not describe the tensor.
    for entry in container.provenance_entries() {
        let class = document
            .entry(&entry.name)
            .map(|described| described.class)
            .or(entry.class);
        let Some(class) = class else {
            continue;
        };
        if entry.disposition.as_deref() != Some("quantize_vq") {
            continue;
        }
        if !is_matrix_class(class) {
            failures.push(source_failure(
                "v3.source.disposition_incompatible",
                &entry.name,
                format!(
                    "`{}`: class `{}` must be `preserve_raw`, but the container records `quantize_vq`",
                    entry.name,
                    class.as_str()
                ),
            ));
        }
    }

    failures
}

pub fn is_matrix_class(class: Class) -> bool {
    matches!(class, Class::Matrix | Class::EmbeddingMatrix)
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
pub fn check_content(document: &Document, source: &dyn TensorSource) -> Vec<Failure> {
    let mut failures = Vec::new();
    for entry in &document.tensors {
        let Some(predicate) = &entry.predicate else {
            continue;
        };
        // A tensor the source does not carry was already reported as
        // `v3.source.missing`. Evaluating its predicate would report the same
        // absence a second time, in a plane whose question is what the bytes
        // *are*, not whether they exist (§9.2).
        //
        // Scoped to container mode on purpose: §9.1 freezes the Safetensors mode
        // and its 74 golden lines "em nada", so the historical behaviour of that
        // mode is preserved even here.
        if source.container().is_some() && source.tensor(&entry.name).is_none() {
            continue;
        }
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

fn check_predicate(
    entry: &Entry,
    predicate: &Predicate,
    source: &dyn TensorSource,
) -> Result<(), String> {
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
                let offset = index * side;
                source
                    .read_logical(&entry.name, offset, &mut row)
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
