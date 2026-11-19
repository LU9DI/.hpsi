//! The container as a verification source (P0-4Q §3–§5, §9.1).
//!
//! A container is *not* a second kind of document and it is not a second way of
//! stating architecture: it is an untrusted metadata object plus opaque payload
//! blocks. Three things are read from it and nothing else:
//!
//! 1. `metadata.model.architecture` — the declaration (§3), four keys, no path,
//!    no instant, no host;
//! 2. `user.source_tensors[]` — the provenance (§4.1, §5.3), one entry per source
//!    tensor, carrying an optional `class`, an optional `source_sha256` and the
//!    recorded disposition;
//! 3. the directories and payload blocks — the only bytes that can falsify either
//!    of the above.
//!
//! Everything here treats (1) and (2) as claims. `class_assurance` is computed
//! per run (§4.2) and never read back from a container: a container that stores
//! it is non-conforming, and §4.3 makes that a declaration defect.

use super::planes::SourceTensor;
use super::schema::{Class, Document, Failure};
use crate::sha256::{Sha256, hex};
use hpsi_format::{
    DType as ContainerDType, FileSource, ModelReader, RandomAccessSource, ReaderLimits,
};
use serde_json::Value;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// The two explicit execution modes of P0-4Q §2.2 (D23).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindingMode {
    Optional,
    Required,
}

impl BindingMode {
    pub fn parse(token: &str) -> Option<Self> {
        match token {
            "optional" => Some(BindingMode::Optional),
            "required" => Some(BindingMode::Required),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            BindingMode::Optional => "optional",
            BindingMode::Required => "required",
        }
    }
}

/// The four keys of §3.2, and the size bound the contract states for the
/// document they describe.
pub const MAX_MANIFEST_BYTES: u64 = 67_108_864;

/// A well-formed declaration: the container's single claim about its origin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Declaration {
    pub fingerprint: String,
    pub schema_version: i64,
    pub manifest_bytes: u64,
    pub manifest_sha256: String,
}

#[derive(Debug, Clone)]
pub enum DeclarationState {
    /// No `model.architecture` key at all.
    Absent,
    /// Present but not conforming (§3.2). Carries the precise defect.
    Malformed(Failure),
    Present(Declaration),
}

impl DeclarationState {
    pub fn present(&self) -> bool {
        matches!(self, DeclarationState::Present(_))
    }
}

/// One `user.source_tensors[]` entry, parsed without trusting it.
#[derive(Debug, Clone, Default)]
pub struct Provenance {
    pub name: String,
    pub class: Option<Class>,
    /// The raw token, kept so a diagnostic can name what was written.
    pub class_token: Option<String>,
    pub disposition: Option<String>,
    pub source_sha256: Option<String>,
    pub source_dtype: Option<String>,
    pub source_shape: Option<Vec<u64>>,
    pub tensor_role: Option<String>,
}

impl Provenance {
    fn quantized(&self) -> bool {
        self.disposition.as_deref() == Some("quantize_vq")
    }
}

/// One payload-bearing tensor of the container, as the directories describe it.
#[derive(Debug, Clone)]
pub struct Artifact {
    pub dtype: ContainerDType,
    pub shape: Vec<u64>,
    pub codec: u16,
    /// `(logical_offset, logical_length, payload_offset, payload_length)`, in
    /// `block_id` order.
    pub blocks: Vec<(u64, u64, u64, u64)>,
}

impl Artifact {
    pub fn logical_nbytes(&self) -> u64 {
        self.blocks.iter().map(|block| block.1).sum()
    }
}

/// What the source plane is allowed to compare for one source identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Identity {
    /// Recomputable from the container's own bytes (§5.1, §5.4 `recomputed`).
    Recomputed { digest: String },
    /// Only the producer's claim exists (§5.3, §5.4 `declared`).
    Declared { digest: String },
    /// The document declares a digest and nothing in the container compares to it.
    Unavailable,
}

/// The per-tensor class state of §4.2, computed for one execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassState {
    None,
    ContainerDeclared,
    ManifestDeclared,
    Confirmed,
}

/// A container opened for verification: directories, provenance and declaration.
pub struct ContainerSource {
    reader: ModelReader,
    data: Arc<dyn RandomAccessSource>,
    artifacts: BTreeMap<String, Artifact>,
    tensors: BTreeMap<String, SourceTensor>,
    codecs: BTreeMap<String, u16>,
    provenance: BTreeMap<String, Provenance>,
    duplicates: Vec<String>,
    unparsed: Vec<Failure>,
    declaration: DeclarationState,
    digests: RefCell<HashMap<String, String>>,
}

impl ContainerSource {
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let data = Arc::new(FileSource::open(path).map_err(|error| error.to_string())?);
        let reader = ModelReader::open(data.clone(), &ReaderLimits::default())
            .map_err(|error| format!("{}: {error}", path.display()))?;
        Ok(Self::from_reader(reader, data))
    }

    /// Open an artifact that is already in memory.
    ///
    /// The verifier never needs a path: every read goes through the same
    /// `RandomAccessSource` the file-backed constructor uses, so the container
    /// fuzz target can exercise the whole binding plane in process instead of
    /// writing a temporary file per input.
    pub fn from_memory(bytes: Vec<u8>) -> Result<Self, String> {
        let data: Arc<dyn RandomAccessSource> = Arc::new(hpsi_format::MemorySource::new(bytes));
        let reader = ModelReader::open(data.clone(), &ReaderLimits::default())
            .map_err(|error| error.to_string())?;
        Ok(Self::from_reader(reader, data))
    }

    pub fn from_reader(reader: ModelReader, data: Arc<dyn RandomAccessSource>) -> Self {
        let mut artifacts = BTreeMap::new();
        for tensor in reader.tensors() {
            let Some(name) = reader
                .metadata
                .tensor_names
                .get(tensor.name_ref as usize)
                .cloned()
            else {
                continue;
            };
            let mut blocks = Vec::with_capacity(tensor.block_count as usize);
            for block_id in 0..tensor.block_count {
                if let Ok(block) = reader.block(tensor.tensor_id, block_id) {
                    blocks.push((
                        block.logical_offset,
                        block.logical_length,
                        block.payload_offset,
                        block.payload_length,
                    ));
                }
            }
            artifacts.insert(
                name,
                Artifact {
                    dtype: tensor.dtype,
                    shape: tensor.dimensions[..usize::from(tensor.rank)].to_vec(),
                    codec: tensor.codec,
                    blocks,
                },
            );
        }

        let mut unparsed = Vec::new();
        let declaration = parse_declaration(reader.metadata.value.get("model"), &mut unparsed);
        let (provenance, duplicates) =
            parse_provenance(reader.metadata.value.get("user"), &mut unparsed);

        // The source identities the container advertises: every payload tensor by
        // its own name — except the generated VQ payloads, which belong to a
        // quantized source tensor and have no source identity of their own — plus
        // every quantized source name, which has no payload of its own but is
        // still a tensor the document may describe.
        //
        // Skipping the generated payloads is what keeps `v3.source.omitted` and
        // `v3.source.codec_unsupported` from firing on a conforming VQ import:
        // `.hpsi_vq.codebook` is not a tensor the document describes, and its
        // codec is not RAW because there is nothing to decode.
        let mut tensors = BTreeMap::new();
        let mut codecs = BTreeMap::new();
        for (name, artifact) in &artifacts {
            if generated_payload(name, &provenance) {
                continue;
            }
            codecs.insert(name.clone(), artifact.codec);
            tensors.insert(
                name.clone(),
                SourceTensor {
                    dtype: dtype_label(artifact.dtype),
                    shape: artifact.shape.clone(),
                    start: artifact.blocks.first().map(|block| block.2).unwrap_or(0),
                    end: artifact
                        .blocks
                        .last()
                        .map(|block| block.2 + block.3)
                        .unwrap_or(0),
                },
            );
        }
        for entry in provenance.values() {
            if !entry.quantized() {
                continue;
            }
            // No codec entry: a quantized source tensor has no payload this
            // verifier can decode, and D24's RAW requirement is about payloads
            // that are hashed or submitted to a predicate.
            tensors.insert(
                entry.name.clone(),
                SourceTensor {
                    dtype: entry.source_dtype.clone().unwrap_or_default(),
                    shape: entry.source_shape.clone().unwrap_or_default(),
                    start: 0,
                    end: 0,
                },
            );
        }

        Self {
            reader,
            data,
            artifacts,
            tensors,
            codecs,
            provenance,
            duplicates,
            unparsed,
            declaration,
            digests: RefCell::new(HashMap::new()),
        }
    }

    /// The underlying reader, for callers that need the integrity records.
    pub fn reader(&self) -> &ModelReader {
        &self.reader
    }

    pub fn declaration(&self) -> &DeclarationState {
        &self.declaration
    }

    pub fn provenance(&self, name: &str) -> Option<&Provenance> {
        self.provenance.get(name)
    }

    pub fn provenance_entries(&self) -> impl Iterator<Item = &Provenance> {
        self.provenance.values()
    }

    pub fn duplicate_names(&self) -> &[String] {
        &self.duplicates
    }

    /// Defects found while reading the declaration or the provenance. They are
    /// binding-plane diagnostics, because both objects are part of the claim.
    pub fn unparsed(&self) -> &[Failure] {
        &self.unparsed
    }

    pub fn source_names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// The identity the source plane compares against the document.
    pub fn source_tensor(&self, name: &str) -> Option<&SourceTensor> {
        self.tensors.get(name)
    }

    pub fn artifact(&self, name: &str) -> Option<&Artifact> {
        self.artifacts.get(name)
    }

    /// The codec of the artifact behind a source identity, when it has one.
    pub fn codec(&self, name: &str) -> Option<u16> {
        self.codecs.get(name).copied()
    }

    /// Rank of the tensor this container claims to hold under `name`.
    pub fn rank(&self, name: &str) -> Option<usize> {
        if let Some(entry) = self.provenance.get(name) {
            if entry.quantized() {
                return entry.source_shape.as_ref().map(Vec::len);
            }
        }
        if let Some(artifact) = self.artifacts.get(name) {
            return Some(artifact.shape.len());
        }
        self.provenance
            .get(name)
            .and_then(|entry| entry.source_shape.as_ref())
            .map(Vec::len)
    }

    /// §4.2/§5.4: what can be compared for this source identity.
    pub fn identity(&self, name: &str) -> Option<Identity> {
        if let Some(entry) = self.provenance.get(name) {
            if entry.quantized() {
                return Some(match &entry.source_sha256 {
                    Some(digest) => Identity::Declared {
                        digest: digest.clone(),
                    },
                    None => Identity::Unavailable,
                });
            }
        }
        self.digest(name)
            .map(|digest| Identity::Recomputed { digest })
    }

    /// `payload_sha256` (§5.1): the SHA-256 of the concatenated block payloads in
    /// increasing `block_id` order, streamed so a 4 MiB mask never becomes a 4 MiB
    /// allocation here.
    pub fn digest(&self, name: &str) -> Option<String> {
        if let Some(cached) = self.digests.borrow().get(name) {
            return Some(cached.clone());
        }
        let artifact = self.artifacts.get(name)?;
        if artifact.blocks.is_empty() {
            return None;
        }
        let mut hasher = Sha256::new();
        let mut buffer = vec![0_u8; 64 * 1024];
        for (_, _, payload_offset, payload_length) in &artifact.blocks {
            let mut offset = *payload_offset;
            let mut remaining = *payload_length;
            while remaining > 0 {
                let take = (remaining as usize).min(buffer.len());
                self.data.read_exact_at(offset, &mut buffer[..take]).ok()?;
                hasher.update(&buffer[..take]);
                offset += take as u64;
                remaining -= take as u64;
            }
        }
        let digest = hex(&hasher.finish());
        self.digests
            .borrow_mut()
            .insert(name.to_owned(), digest.clone());
        Some(digest)
    }

    /// Read `buffer.len()` logical bytes starting at `offset` inside the tensor's
    /// payload, joining blocks by their declared logical offsets.
    pub fn read_logical(&self, name: &str, offset: u64, buffer: &mut [u8]) -> Result<(), Failure> {
        let artifact = self.artifacts.get(name).ok_or_else(|| {
            Failure::new(
                "v3.source.missing",
                name.to_owned(),
                format!("`{name}`: payload could not be read"),
            )
        })?;
        let mut written = 0_usize;
        let mut cursor = offset;
        while written < buffer.len() {
            let block = artifact
                .blocks
                .iter()
                .find(|block| cursor >= block.0 && cursor < block.0 + block.1)
                .ok_or_else(|| {
                    Failure::new(
                        "v3.source.missing",
                        name.to_owned(),
                        format!("`{name}`: payload could not be read"),
                    )
                })?;
            let inside = cursor - block.0;
            let available = block.1 - inside;
            let take = ((buffer.len() - written) as u64).min(available) as usize;
            self.data
                .read_exact_at(block.2 + inside, &mut buffer[written..written + take])
                .map_err(|_| {
                    Failure::new(
                        "v3.source.missing",
                        name.to_owned(),
                        format!("`{name}`: payload could not be read"),
                    )
                })?;
            written += take;
            cursor += take as u64;
        }
        Ok(())
    }

    pub fn read_payload(&self, name: &str) -> Option<Vec<u8>> {
        let artifact = self.artifacts.get(name)?;
        let length = usize::try_from(artifact.logical_nbytes()).ok()?;
        let mut buffer = vec![0_u8; length];
        self.read_logical(name, 0, &mut buffer).ok()?;
        Some(buffer)
    }

    /// §4.2: the class state of one compared tensor for this run.
    ///
    /// `confirmed` additionally requires the container to carry a well-formed
    /// declaration, because a document does not confirm itself: "para obter
    /// `confirmed` é preciso reimportar com um documento v3" (§4.2). A container
    /// that states a class but no declaration is `container_declared`, which is
    /// exactly what Q8 measures.
    pub fn class_state(
        &self,
        document: &Document,
        name: &str,
        identity_verified: bool,
    ) -> ClassState {
        let container_class = self.provenance.get(name).and_then(|entry| entry.class);
        let document_class = document.entry(name).map(|entry| entry.class);
        match (container_class, document_class) {
            (None, None) => ClassState::None,
            (None, Some(_)) => ClassState::ManifestDeclared,
            (Some(_), None) => ClassState::ContainerDeclared,
            (Some(container), Some(manifest)) => {
                if container != manifest {
                    // A conflict is reported as a violation and no assurance is
                    // assigned to the tensor (§4.4); it is counted as neither.
                    ClassState::None
                } else if identity_verified && self.declaration.present() {
                    ClassState::Confirmed
                } else {
                    ClassState::ContainerDeclared
                }
            }
        }
    }
}

/// The label a diagnostic prints for a container dtype.
///
/// A type the document vocabulary can express keeps that exact token, so a
/// `dtype_mismatch` reads the same in both modes; anything else prints the
/// container's own name, because a diagnostic must be able to name a type the
/// document cannot describe instead of pretending it is one.
fn dtype_label(dtype: ContainerDType) -> String {
    match dtype {
        ContainerDType::F16 => "F16".to_owned(),
        ContainerDType::Bf16 => "BF16".to_owned(),
        ContainerDType::F32 => "F32".to_owned(),
        ContainerDType::U8 => "U8".to_owned(),
        ContainerDType::I8 => "I8".to_owned(),
        ContainerDType::F64 => "F64".to_owned(),
        ContainerDType::I16 => "I16".to_owned(),
        ContainerDType::I32 => "I32".to_owned(),
        ContainerDType::I64 => "I64".to_owned(),
        ContainerDType::PackedU4 => "PackedU4".to_owned(),
        ContainerDType::PackedI4 => "PackedI4".to_owned(),
        ContainerDType::PackedU2 => "PackedU2".to_owned(),
        ContainerDType::PackedI2 => "PackedI2".to_owned(),
        ContainerDType::PackedU1 => "PackedU1".to_owned(),
        ContainerDType::PackedI1 => "PackedI1".to_owned(),
        ContainerDType::Opaque => "Opaque".to_owned(),
    }
}

fn parse_declaration(model: Option<&Value>, unparsed: &mut Vec<Failure>) -> DeclarationState {
    let Some(model) = model.and_then(Value::as_object) else {
        return DeclarationState::Absent;
    };
    let Some(value) = model.get("architecture") else {
        return DeclarationState::Absent;
    };
    match parse_declaration_object(value) {
        Ok(declaration) => DeclarationState::Present(declaration),
        Err(failure) => {
            unparsed.push(failure.clone());
            DeclarationState::Malformed(failure)
        }
    }
}

const DECLARATION_KEYS: [&str; 4] = [
    "fingerprint",
    "schema_version",
    "manifest_bytes",
    "manifest_sha256",
];

/// §3.2 and §5.3 both say "64 lowercase hexadecimal digits", and the difference
/// from the document grammar is deliberate: an uppercase digest is not a digest
/// that failed to match, it is a malformed declaration, and the contract gives
/// the two different codes.
fn is_lower_sha256(token: &str) -> bool {
    token.len() == 64
        && token
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

fn declaration_failure(detail: String) -> Failure {
    Failure::new("v3.binding.declaration", "", detail)
}

fn parse_declaration_object(value: &Value) -> Result<Declaration, Failure> {
    let Some(object) = value.as_object() else {
        return Err(declaration_failure(
            "`metadata.model.architecture` must be an object with exactly the four keys `fingerprint`, `schema_version`, `manifest_bytes` and `manifest_sha256`".to_owned(),
        ));
    };
    for key in object.keys() {
        if !DECLARATION_KEYS.contains(&key.as_str()) {
            return Err(declaration_failure(format!(
                "`metadata.model.architecture` has unexpected key `{key}`; the object is closed to the four keys of the binding contract"
            )));
        }
    }
    for key in DECLARATION_KEYS {
        match object.get(key) {
            None => {
                return Err(declaration_failure(format!(
                    "`metadata.model.architecture` is missing `{key}`"
                )));
            }
            Some(Value::Null) => {
                return Err(declaration_failure(format!(
                    "`metadata.model.architecture.{key}` must not be null"
                )));
            }
            Some(_) => {}
        }
    }
    let fingerprint = match object.get("fingerprint").and_then(Value::as_str) {
        Some(token) => token.to_owned(),
        None => {
            return Err(declaration_failure(
                "`metadata.model.architecture.fingerprint` must be a string".to_owned(),
            ));
        }
    };
    if !super::schema::valid_fingerprint(&fingerprint) {
        return Err(declaration_failure(format!(
            "`metadata.model.architecture.fingerprint` is `{fingerprint}`, which is not `hpsi-fp/<family>/<major>`"
        )));
    }
    let schema_version = match object.get("schema_version").and_then(Value::as_i64) {
        Some(value) => value,
        None => {
            return Err(declaration_failure(
                "`metadata.model.architecture.schema_version` must be an integer".to_owned(),
            ));
        }
    };
    let manifest_bytes = match object.get("manifest_bytes").and_then(Value::as_u64) {
        Some(value) if (1..=MAX_MANIFEST_BYTES).contains(&value) => value,
        Some(value) => {
            return Err(declaration_failure(format!(
                "`metadata.model.architecture.manifest_bytes` is {value}, outside 1..={MAX_MANIFEST_BYTES}"
            )));
        }
        None => {
            return Err(declaration_failure(
                "`metadata.model.architecture.manifest_bytes` must be an integer".to_owned(),
            ));
        }
    };
    let manifest_sha256 = match object.get("manifest_sha256").and_then(Value::as_str) {
        Some(token) if is_lower_sha256(token) => token.to_owned(),
        Some(token) => {
            return Err(declaration_failure(format!(
                "`metadata.model.architecture.manifest_sha256` is `{token}`, which is not 64 lowercase hexadecimal digits"
            )));
        }
        None => {
            return Err(declaration_failure(
                "`metadata.model.architecture.manifest_sha256` must be a string".to_owned(),
            ));
        }
    };
    Ok(Declaration {
        fingerprint,
        schema_version,
        manifest_bytes,
        manifest_sha256,
    })
}

fn parse_provenance(
    user: Option<&Value>,
    unparsed: &mut Vec<Failure>,
) -> (BTreeMap<String, Provenance>, Vec<String>) {
    let mut entries: BTreeMap<String, Provenance> = BTreeMap::new();
    let mut duplicates = Vec::new();
    let Some(array) = user
        .and_then(Value::as_object)
        .and_then(|object| object.get("source_tensors"))
        .and_then(Value::as_array)
    else {
        return (entries, duplicates);
    };
    for value in array {
        let Some(object) = value.as_object() else {
            unparsed.push(declaration_failure(
                "`user.source_tensors` must be an array of objects".to_owned(),
            ));
            continue;
        };
        let Some(name) = object.get("name").and_then(Value::as_str) else {
            unparsed.push(declaration_failure(
                "every `user.source_tensors` entry needs a string `name`".to_owned(),
            ));
            continue;
        };
        let mut entry = Provenance {
            name: name.to_owned(),
            ..Provenance::default()
        };
        match object.get("class") {
            None => {}
            Some(Value::String(token)) => {
                entry.class_token = Some(token.clone());
                match Class::parse(token) {
                    Some(class) => entry.class = Some(class),
                    None if token == "unknown" => unparsed.push(Failure::new(
                        "v3.binding.declaration",
                        name.to_owned(),
                        format!(
                            "`{name}`: `class` is `unknown`, which the contract reserves and forbids in a container"
                        ),
                    )),
                    None => unparsed.push(Failure::new(
                        "v3.binding.declaration",
                        name.to_owned(),
                        format!(
                            "`{name}`: `class` is `{token}`, outside the vocabulary `matrix`, `embedding_matrix`, `norm`, `bias`, `mask`, `constant`, `auxiliary`"
                        ),
                    )),
                }
            }
            Some(_) => unparsed.push(Failure::new(
                "v3.binding.declaration",
                name.to_owned(),
                format!("`{name}`: `class` must be a string"),
            )),
        }
        if let Some(token) = object.get("disposition").and_then(Value::as_str) {
            entry.disposition = Some(token.to_owned());
        }
        match object.get("source_sha256") {
            None => {}
            Some(Value::String(token)) if is_lower_sha256(token) => {
                entry.source_sha256 = Some(token.clone());
            }
            Some(Value::String(token)) => unparsed.push(Failure::new(
                "v3.binding.declaration",
                name.to_owned(),
                format!(
                    "`{name}`: `source_sha256` is `{token}`, which is not 64 lowercase hexadecimal digits"
                ),
            )),
            Some(_) => unparsed.push(Failure::new(
                "v3.binding.declaration",
                name.to_owned(),
                format!("`{name}`: `source_sha256` must be a string"),
            )),
        }
        if let Some(token) = object.get("source_dtype").and_then(Value::as_str) {
            entry.source_dtype = Some(token.to_owned());
        }
        if let Some(array) = object.get("source_shape").and_then(Value::as_array) {
            let shape: Option<Vec<u64>> = array.iter().map(Value::as_u64).collect();
            entry.source_shape = shape;
        }
        if let Some(token) = object.get("tensor_role").and_then(Value::as_str) {
            entry.tensor_role = Some(token.to_owned());
        }
        if entries.contains_key(name) {
            if !duplicates.iter().any(|item| item == name) {
                duplicates.push(name.to_owned());
            }
            continue;
        }
        entries.insert(name.to_owned(), entry);
    }
    (entries, duplicates)
}

/// True when `name` is a payload this import generated for a quantized tensor.
fn generated_payload(name: &str, provenance: &BTreeMap<String, Provenance>) -> bool {
    for suffix in [".hpsi_vq.codebook", ".hpsi_vq.indices"] {
        if let Some(prefix) = name.strip_suffix(suffix) {
            return provenance.get(prefix).is_some_and(Provenance::quantized);
        }
    }
    false
}

/// Everything the binding plane needs that is not a diagnostic by itself.
pub struct BindingContext {
    pub mode: BindingMode,
    pub document_bytes: usize,
    pub document_sha256: String,
}

/// P0-4Q §9.1 plane `binding`: *does this document describe this container?*
///
/// Every occurrence is accumulated (§9.2). A violation here stops the run before
/// `profile`, `source` and `content`, so that a document belonging to another
/// container does not produce 94 `v3.source.missing` lines.
pub fn check_binding(
    document: &Document,
    container: &ContainerSource,
    context: &BindingContext,
) -> Vec<Failure> {
    let mut failures = Vec::new();

    for failure in container.unparsed() {
        failures.push(failure.clone());
    }

    for name in container.duplicate_names() {
        failures.push(Failure::new(
            "v3.binding.metadata_duplicate",
            name.clone(),
            format!(
                "`user.source_tensors` has more than one entry named `{name}`; the verifier does not choose between them"
            ),
        ));
    }

    match container.declaration() {
        DeclarationState::Absent => {
            let (code, detail) = match context.mode {
                BindingMode::Optional => (
                    "v3.binding.undeclared",
                    "the container declares no `metadata.model.architecture`, and `--binding optional` treats that as a finding".to_owned(),
                ),
                BindingMode::Required => (
                    "v3.binding.required",
                    "the container declares no `metadata.model.architecture`, and `--binding required` requires one".to_owned(),
                ),
            };
            failures.push(Failure::new(code, "", detail));
        }
        DeclarationState::Malformed(_) => {
            // Already reported through `unparsed`, with the precise trigger.
        }
        DeclarationState::Present(declaration) => {
            if declaration.manifest_bytes != context.document_bytes as u64 {
                failures.push(Failure::new(
                    "v3.binding.manifest_bytes",
                    "",
                    format!(
                        "`manifest_bytes` is {}, the document is {} bytes",
                        declaration.manifest_bytes, context.document_bytes
                    ),
                ));
            }
            if declaration.manifest_sha256 != context.document_sha256 {
                failures.push(Failure::new(
                    "v3.binding.manifest_sha256",
                    "",
                    format!(
                        "`manifest_sha256` is `{}`, the document's SHA-256 is `{}`",
                        declaration.manifest_sha256, context.document_sha256
                    ),
                ));
            }
            if declaration.schema_version != super::schema::VERSION {
                failures.push(Failure::new(
                    "v3.binding.schema_version",
                    "",
                    format!(
                        "`schema_version` is {}, expected {}",
                        declaration.schema_version,
                        super::schema::VERSION
                    ),
                ));
            }
            if declaration.fingerprint != document.architecture.fingerprint {
                failures.push(Failure::new(
                    "v3.binding.fingerprint",
                    "",
                    format!(
                        "`fingerprint` is `{}`, the document declares `{}`",
                        declaration.fingerprint, document.architecture.fingerprint
                    ),
                ));
            }
        }
    }

    let tensor_names: std::collections::HashSet<&str> = container
        .reader()
        .metadata
        .tensor_names
        .iter()
        .map(String::as_str)
        .collect();

    for entry in container.provenance_entries() {
        // §8.1 line 9. A quantized source tensor has no payload tensor named after
        // itself by construction — its bytes live in `<name>.hpsi_vq.codebook`
        // and `<name>.hpsi_vq.indices` — so "present in `tensor_names`" would
        // declare every conforming VQ import an orphan. The entry counts as
        // present when those two generated payloads exist.
        let present = if tensor_names.contains(entry.name.as_str()) {
            true
        } else if entry.quantized() {
            let codebook = format!("{}.hpsi_vq.codebook", entry.name);
            let indices = format!("{}.hpsi_vq.indices", entry.name);
            container.artifact(&codebook).is_some() && container.artifact(&indices).is_some()
        } else {
            false
        };
        if !present {
            failures.push(Failure::new(
                "v3.binding.metadata_orphan",
                entry.name.clone(),
                format!(
                    "`{}` has a `user.source_tensors` entry but is not in the container's `tensor_names`",
                    entry.name
                ),
            ));
        }
        if let Some(class) = entry.class {
            if let Some(rank) = container.rank(&entry.name) {
                if !class_matches_rank(class, rank) {
                    failures.push(Failure::new(
                        "v3.binding.class_rank",
                        entry.name.clone(),
                        format!(
                            "`{}`: class `{}` requires {}, the container's tensor has rank {rank}",
                            entry.name,
                            class.as_str(),
                            rank_requirement(class)
                        ),
                    ));
                }
            }
        }
        if entry.source_sha256.is_some() && !entry.quantized() {
            failures.push(Failure::new(
                "v3.binding.declaration",
                entry.name.clone(),
                format!(
                    "`{}`: `source_sha256` must not be recorded for a `preserve_raw` tensor, where it is recomputable",
                    entry.name
                ),
            ));
        }
        let Some(described) = document.entry(&entry.name) else {
            continue;
        };
        if let Some(class) = entry.class {
            if class != described.class {
                failures.push(Failure::new(
                    "v3.binding.class_conflict",
                    entry.name.clone(),
                    format!(
                        "`{}`: the container declares class `{}`, the document declares `{}`",
                        entry.name,
                        class.as_str(),
                        described.class.as_str()
                    ),
                ));
            }
        }
        if let Some(role) = entry.tensor_role.as_deref() {
            let container_role = role.trim();
            let document_roles: Vec<&str> = described
                .tensor_role
                .iter()
                .map(String::as_str)
                .filter(|token| *token != "unknown")
                .collect();
            if !container_role.is_empty()
                && container_role != "unknown"
                && !document_roles.is_empty()
                && !document_roles.contains(&container_role)
            {
                failures.push(Failure::new(
                    "v3.binding.role_conflict",
                    entry.name.clone(),
                    format!(
                        "`{}`: the container declares tensor_role `{container_role}`, the document declares [{}]",
                        entry.name,
                        document_roles
                            .iter()
                            .map(|token| format!("`{token}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ),
                ));
            }
        }
    }

    failures
}

/// §4.1: which ranks a class admits.
pub fn class_matches_rank(class: Class, rank: usize) -> bool {
    match class {
        Class::Matrix | Class::EmbeddingMatrix => rank == 2,
        Class::Norm | Class::Bias => rank == 1,
        Class::Mask => (1..=8).contains(&rank),
        Class::Constant | Class::Auxiliary => rank <= 8,
    }
}

fn rank_requirement(class: Class) -> &'static str {
    match class {
        Class::Matrix | Class::EmbeddingMatrix => "rank 2",
        Class::Norm | Class::Bias => "rank 1",
        Class::Mask => "rank 1..=8",
        Class::Constant | Class::Auxiliary => "rank 0..=8",
    }
}

#[cfg(test)]
mod tests {
    //! The binding plane's pure decisions, tested without a container.
    //!
    //! Every function here reads untrusted metadata, so each test is a case the
    //! contract names explicitly: a vocabulary, a rank table, or a shape the
    //! declaration and the provenance are allowed to take. The end-to-end cases
    //! live in `tests/manifest_v3_container.rs`; these are the pieces that would
    //! be impossible to reach from a fixture without writing a hundred artifacts.

    use super::*;
    use serde_json::json;

    const DIGEST: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    /// `parse_declaration` reads the `model` object, so the helper wraps the
    /// architecture value the way a container's metadata does.
    fn declaration(value: Value) -> (DeclarationState, Vec<Failure>) {
        let mut unparsed = Vec::new();
        let model = json!({"architecture": value});
        let state = parse_declaration(Some(&model), &mut unparsed);
        (state, unparsed)
    }

    fn provenance(value: Value) -> (BTreeMap<String, Provenance>, Vec<String>, Vec<Failure>) {
        let mut unparsed = Vec::new();
        let (entries, duplicates) = parse_provenance(Some(&value), &mut unparsed);
        (entries, duplicates, unparsed)
    }

    fn valid_declaration() -> Value {
        json!({
            "fingerprint": "hpsi-fp/gpt_neox/1",
            "schema_version": 3,
            "manifest_bytes": 1024,
            "manifest_sha256": DIGEST,
        })
    }

    #[test]
    fn a_lowercase_sha256_is_sixty_four_hexadecimal_digits() {
        assert!(is_lower_sha256(DIGEST));
        assert!(is_lower_sha256(&"0".repeat(64)));
    }

    #[test]
    fn an_uppercase_sha256_is_not_a_token() {
        // §3.2 and §5.3 both say lowercase, and `quppercase-sha.hpsi` is the
        // fixture: the token is refused rather than normalised.
        assert!(!is_lower_sha256(&DIGEST.to_uppercase()));
        assert!(!is_lower_sha256(&format!("{DIGEST}0")));
        assert!(!is_lower_sha256(&DIGEST[..63]));
        assert!(!is_lower_sha256(&format!("g{}", &DIGEST[1..])));
        assert!(!is_lower_sha256(""));
    }

    #[test]
    fn a_matrix_class_admits_rank_two_only() {
        assert!(class_matches_rank(Class::Matrix, 2));
        assert!(!class_matches_rank(Class::Matrix, 0));
        assert!(!class_matches_rank(Class::Matrix, 1));
        assert!(!class_matches_rank(Class::Matrix, 3));
    }

    #[test]
    fn an_embedding_matrix_admits_rank_two_only() {
        assert!(class_matches_rank(Class::EmbeddingMatrix, 2));
        assert!(!class_matches_rank(Class::EmbeddingMatrix, 1));
    }

    #[test]
    fn norm_and_bias_admit_rank_one_only() {
        for class in [Class::Norm, Class::Bias] {
            assert!(class_matches_rank(class, 1), "{class:?}");
            assert!(!class_matches_rank(class, 0), "{class:?}");
            assert!(!class_matches_rank(class, 2), "{class:?}");
        }
    }

    #[test]
    fn a_mask_admits_rank_one_to_eight() {
        assert!(!class_matches_rank(Class::Mask, 0));
        for rank in 1..=8 {
            assert!(class_matches_rank(Class::Mask, rank), "rank {rank}");
        }
        assert!(!class_matches_rank(Class::Mask, 9));
    }

    #[test]
    fn constant_and_auxiliary_admit_rank_zero() {
        for class in [Class::Constant, Class::Auxiliary] {
            assert!(class_matches_rank(class, 0), "{class:?}");
            assert!(class_matches_rank(class, 8), "{class:?}");
            assert!(!class_matches_rank(class, 9), "{class:?}");
        }
    }

    #[test]
    fn every_class_states_the_rank_it_requires() {
        assert_eq!(rank_requirement(Class::Matrix), "rank 2");
        assert_eq!(rank_requirement(Class::EmbeddingMatrix), "rank 2");
        assert_eq!(rank_requirement(Class::Norm), "rank 1");
        assert_eq!(rank_requirement(Class::Bias), "rank 1");
        assert_eq!(rank_requirement(Class::Mask), "rank 1..=8");
        assert_eq!(rank_requirement(Class::Constant), "rank 0..=8");
        assert_eq!(rank_requirement(Class::Auxiliary), "rank 0..=8");
    }

    #[test]
    fn a_missing_model_object_is_an_absent_declaration() {
        let mut unparsed = Vec::new();
        let state = parse_declaration(None, &mut unparsed);
        assert!(matches!(state, DeclarationState::Absent));
        assert!(unparsed.is_empty());
    }

    #[test]
    fn a_model_object_without_architecture_is_absent() {
        let mut unparsed = Vec::new();
        let state = parse_declaration(Some(&json!({"family": "gpt_neox"})), &mut unparsed);
        assert!(matches!(state, DeclarationState::Absent));
        assert!(unparsed.is_empty());
    }

    #[test]
    fn a_complete_declaration_is_accepted() {
        let (state, unparsed) = declaration(valid_declaration());
        assert!(unparsed.is_empty(), "{unparsed:?}");
        match state {
            DeclarationState::Present(declaration) => {
                assert_eq!(declaration.fingerprint, "hpsi-fp/gpt_neox/1");
                assert_eq!(declaration.schema_version, 3);
                assert_eq!(declaration.manifest_bytes, 1024);
                assert_eq!(declaration.manifest_sha256, DIGEST);
            }
            other => panic!("expected a present declaration, got {other:?}"),
        }
    }

    #[test]
    fn a_declaration_that_is_not_an_object_is_malformed() {
        let (state, unparsed) = declaration(json!(["hpsi-fp/gpt_neox/1"]));
        assert!(matches!(state, DeclarationState::Malformed(_)));
        assert_eq!(unparsed.len(), 1);
        assert_eq!(unparsed[0].code, "v3.binding.declaration");
    }

    #[test]
    fn an_extra_declaration_key_is_malformed() {
        // The object is closed: `producer` is not one of the four keys.
        let mut value = valid_declaration();
        value["producer"] = json!("hpsi");
        let (state, unparsed) = declaration(value);
        assert!(matches!(state, DeclarationState::Malformed(_)));
        assert_eq!(unparsed.len(), 1);
        assert!(unparsed[0].detail.contains("producer"), "{:?}", unparsed[0]);
    }

    #[test]
    fn every_required_declaration_key_is_required() {
        for key in [
            "fingerprint",
            "schema_version",
            "manifest_bytes",
            "manifest_sha256",
        ] {
            let mut value = valid_declaration();
            value.as_object_mut().expect("object").remove(key);
            let (state, unparsed) = declaration(value);
            assert!(matches!(state, DeclarationState::Malformed(_)), "{key}");
            assert_eq!(unparsed.len(), 1, "{key}");
            assert!(unparsed[0].detail.contains(key), "{key}: {:?}", unparsed[0]);
        }
    }

    #[test]
    fn a_null_declaration_value_is_malformed() {
        for key in [
            "fingerprint",
            "schema_version",
            "manifest_bytes",
            "manifest_sha256",
        ] {
            let mut value = valid_declaration();
            value[key] = Value::Null;
            let (state, unparsed) = declaration(value);
            assert!(matches!(state, DeclarationState::Malformed(_)), "{key}");
            assert_eq!(unparsed.len(), 1, "{key}");
        }
    }

    #[test]
    fn a_fingerprint_outside_the_grammar_is_malformed() {
        for token in ["gpt_neox", "hpsi-fp/gpt_neox", "hpsi-fp/gpt_neox/one", ""] {
            let mut value = valid_declaration();
            value["fingerprint"] = json!(token);
            let (state, unparsed) = declaration(value);
            assert!(matches!(state, DeclarationState::Malformed(_)), "{token}");
            assert_eq!(unparsed.len(), 1, "{token}");
        }
    }

    #[test]
    fn a_non_string_fingerprint_is_malformed() {
        let mut value = valid_declaration();
        value["fingerprint"] = json!(1);
        let (state, _) = declaration(value);
        assert!(matches!(state, DeclarationState::Malformed(_)));
    }

    #[test]
    fn a_schema_version_that_is_not_an_integer_is_malformed() {
        for token in [json!("3"), json!(3.5), json!(true)] {
            let mut value = valid_declaration();
            value["schema_version"] = token.clone();
            let (state, _) = declaration(value);
            assert!(matches!(state, DeclarationState::Malformed(_)), "{token}");
        }
    }

    #[test]
    fn manifest_bytes_must_be_a_positive_integer_within_the_limit() {
        for token in [json!(0), json!(-1), json!(67_108_865), json!("1024")] {
            let mut value = valid_declaration();
            value["manifest_bytes"] = token.clone();
            let (state, _) = declaration(value);
            assert!(matches!(state, DeclarationState::Malformed(_)), "{token}");
        }
        let mut value = valid_declaration();
        value["manifest_bytes"] = json!(67_108_864);
        let (state, unparsed) = declaration(value);
        assert!(unparsed.is_empty(), "{unparsed:?}");
        assert!(matches!(state, DeclarationState::Present(_)));
    }

    #[test]
    fn an_uppercase_manifest_sha256_is_malformed() {
        let mut value = valid_declaration();
        value["manifest_sha256"] = json!(DIGEST.to_uppercase());
        let (state, unparsed) = declaration(value);
        assert!(matches!(state, DeclarationState::Malformed(_)));
        assert_eq!(unparsed.len(), 1);
        assert_eq!(unparsed[0].code, "v3.binding.declaration");
    }

    #[test]
    fn a_provenance_that_is_not_an_array_is_ignored() {
        let (entries, duplicates, unparsed) = provenance(json!({"source_tensors": {}}));
        assert!(entries.is_empty());
        assert!(duplicates.is_empty());
        assert!(unparsed.is_empty());
    }

    #[test]
    fn a_provenance_entry_that_is_not_an_object_is_reported() {
        let (entries, _, unparsed) = provenance(json!({"source_tensors": [7]}));
        assert!(entries.is_empty());
        assert_eq!(unparsed.len(), 1);
        assert_eq!(unparsed[0].code, "v3.binding.declaration");
    }

    #[test]
    fn a_provenance_entry_needs_a_name() {
        let (entries, _, unparsed) = provenance(json!({"source_tensors": [{"class": "norm"}]}));
        assert!(entries.is_empty());
        assert_eq!(unparsed.len(), 1);
        assert!(unparsed[0].detail.contains("name"), "{:?}", unparsed[0]);
    }

    #[test]
    fn every_class_of_the_vocabulary_is_accepted() {
        for token in [
            "matrix",
            "embedding_matrix",
            "norm",
            "bias",
            "mask",
            "constant",
            "auxiliary",
        ] {
            let (entries, _, unparsed) = provenance(json!({
                "source_tensors": [{"name": "t", "class": token}],
            }));
            assert!(unparsed.is_empty(), "{token}: {unparsed:?}");
            let entry = entries.get("t").expect("entry");
            assert_eq!(entry.class_token.as_deref(), Some(token));
            assert!(entry.class.is_some(), "{token}");
        }
    }

    #[test]
    fn the_reserved_class_unknown_is_refused() {
        // `unknown` is what a manifest may say when it does not know; a container
        // that says it is claiming nothing while looking like a claim.
        let (entries, _, unparsed) = provenance(json!({
            "source_tensors": [{"name": "t", "class": "unknown"}],
        }));
        assert_eq!(unparsed.len(), 1);
        assert!(entries.get("t").and_then(|entry| entry.class).is_none());
    }

    #[test]
    fn a_class_outside_the_vocabulary_is_refused() {
        let (entries, _, unparsed) = provenance(json!({
            "source_tensors": [{"name": "t", "class": "weights"}],
        }));
        assert_eq!(unparsed.len(), 1);
        assert!(unparsed[0].detail.contains("weights"), "{:?}", unparsed[0]);
        assert!(entries.get("t").expect("entry").class.is_none());
    }

    #[test]
    fn a_class_that_is_not_a_string_is_refused() {
        let (_, _, unparsed) = provenance(json!({
            "source_tensors": [{"name": "t", "class": 3}],
        }));
        assert_eq!(unparsed.len(), 1);
    }

    #[test]
    fn a_source_sha256_must_be_a_lowercase_token() {
        let (entries, _, unparsed) = provenance(json!({
            "source_tensors": [{"name": "t", "source_sha256": DIGEST}],
        }));
        assert!(unparsed.is_empty(), "{unparsed:?}");
        assert_eq!(
            entries.get("t").expect("entry").source_sha256.as_deref(),
            Some(DIGEST)
        );

        for token in [json!(DIGEST.to_uppercase()), json!(7), json!("abc")] {
            let (_, _, unparsed) = provenance(json!({
                "source_tensors": [{"name": "t", "source_sha256": token.clone()}],
            }));
            assert_eq!(unparsed.len(), 1, "{token}");
            assert_eq!(unparsed[0].code, "v3.binding.declaration", "{token}");
        }
    }

    #[test]
    fn a_source_shape_that_is_not_all_integers_is_dropped() {
        let (entries, _, unparsed) = provenance(json!({
            "source_tensors": [{"name": "t", "source_shape": [2, 3]}],
        }));
        assert!(unparsed.is_empty());
        assert_eq!(
            entries.get("t").expect("entry").source_shape.as_deref(),
            Some(&[2_u64, 3][..])
        );

        let (entries, _, _) = provenance(json!({
            "source_tensors": [{"name": "t", "source_shape": [2, "3"]}],
        }));
        assert!(entries.get("t").expect("entry").source_shape.is_none());
    }

    #[test]
    fn a_duplicate_entry_is_reported_once_and_the_first_one_wins() {
        let (entries, duplicates, unparsed) = provenance(json!({
            "source_tensors": [
                {"name": "t", "class": "norm"},
                {"name": "t", "class": "matrix"},
                {"name": "t", "class": "bias"},
            ],
        }));
        assert!(unparsed.is_empty());
        assert_eq!(duplicates, vec!["t".to_owned()]);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries["t"].class, Some(Class::Norm));
    }

    #[test]
    fn a_disposition_of_quantize_vq_is_what_makes_a_tensor_quantized() {
        for (token, expected) in [
            ("quantize_vq", true),
            ("preserve_raw", false),
            ("QUANTIZE_VQ", false),
        ] {
            let (entries, _, _) = provenance(json!({
                "source_tensors": [{"name": "t", "disposition": token}],
            }));
            assert_eq!(entries["t"].quantized(), expected, "disposition `{token}`");
        }
        let (entries, _, _) = provenance(json!({"source_tensors": [{"name": "t"}]}));
        assert!(!entries["t"].quantized());
    }

    #[test]
    fn a_generated_payload_belongs_to_a_quantized_tensor_only() {
        let (quantized, _, _) = provenance(json!({
            "source_tensors": [{"name": "w", "disposition": "quantize_vq"}],
        }));
        assert!(generated_payload("w.hpsi_vq.codebook", &quantized));
        assert!(generated_payload("w.hpsi_vq.indices", &quantized));
        assert!(!generated_payload("w", &quantized));

        let (raw, _, _) = provenance(json!({
            "source_tensors": [{"name": "w", "disposition": "preserve_raw"}],
        }));
        assert!(!generated_payload("w.hpsi_vq.codebook", &raw));
        assert!(!generated_payload("other.hpsi_vq.codebook", &raw));
    }

    #[test]
    fn the_declaration_state_reports_whether_it_is_present() {
        let (present, _) = declaration(valid_declaration());
        assert!(present.present());
        let (absent, _) = declaration(json!({}));
        assert!(!absent.present());
        let (malformed, _) = declaration(json!({"architecture": 1}));
        assert!(!malformed.present());
    }
}
