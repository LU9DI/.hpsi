//! Structural validation of a version 3 manifest (contract §3, §4, §5, §8).
//!
//! The schema plane is the only plane that can say "this is not a v3 document".
//! It therefore runs first and stops at the first failure (§9.2): reporting a
//! semantic disagreement about a value whose shape is still unknown would be
//! inventing meaning.
//!
//! Traversal order is fixed by §9.3 — root keys in §3.1 order, `absent` in array
//! order, `tensors` in array order, entry fields in §5.1 order — with one
//! documented refinement: the class×field matrix of §5.3 is checked immediately
//! after `class` is parsed, because the matrix asks about presence, and presence
//! is known before the optional fields are interpreted. That keeps `grouping` on
//! a `norm` (field 10) reported before a malformed `predicate` (field 15), which
//! is what §5.1 order means.

use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet};

pub const MAX_DOCUMENT_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_ENTRIES: usize = 1_000_000;
pub const MAX_ABSENT: usize = 1024;
pub const MAX_ALIASES: usize = 64;
pub const MAX_EVIDENCE: usize = 64;
pub const MAX_FILES: usize = 64;
pub const MAX_DERIVED_FROM: usize = 16;
pub const MAX_TEXT: usize = 1024;
pub const MAX_PATH: usize = 512;
pub const MAX_LAYERS: u64 = 512;
pub const MAX_DIMENSIONS: usize = 8;

pub const FORMAT_TOKEN: &str = "hpsi-architecture-manifest";
pub const VERSION: i64 = 3;

/// A single diagnostic under construction. `name` participates in the report
/// ordering (§9.3), `detail` is the rendered text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub code: &'static str,
    pub name: String,
    pub detail: String,
}

impl Failure {
    pub fn new(code: &'static str, name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            code,
            name: name.into(),
            detail: detail.into(),
        }
    }
}

type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Matrix,
    EmbeddingMatrix,
    Norm,
    Bias,
    Mask,
    Constant,
    Auxiliary,
}

impl Class {
    pub fn parse(token: &str) -> Option<Self> {
        Some(match token {
            "matrix" => Class::Matrix,
            "embedding_matrix" => Class::EmbeddingMatrix,
            "norm" => Class::Norm,
            "bias" => Class::Bias,
            "mask" => Class::Mask,
            "constant" => Class::Constant,
            "auxiliary" => Class::Auxiliary,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Class::Matrix => "matrix",
            Class::EmbeddingMatrix => "embedding_matrix",
            Class::Norm => "norm",
            Class::Bias => "bias",
            Class::Mask => "mask",
            Class::Constant => "constant",
            Class::Auxiliary => "auxiliary",
        }
    }

    pub fn is_buffer(self) -> bool {
        matches!(self, Class::Mask | Class::Constant | Class::Auxiliary)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F16,
    Bf16,
    F32,
    U8,
}

impl DType {
    pub fn parse(token: &str) -> Option<Self> {
        Some(match token {
            "F16" => DType::F16,
            "BF16" => DType::Bf16,
            "F32" => DType::F32,
            "U8" => DType::U8,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            DType::F16 => "F16",
            DType::Bf16 => "BF16",
            DType::F32 => "F32",
            DType::U8 => "U8",
        }
    }

    pub fn itemsize(self) -> u64 {
        match self {
            DType::F16 | DType::Bf16 => 2,
            DType::F32 => 4,
            DType::U8 => 1,
        }
    }

    /// Safetensors spells the same types this way.
    pub fn from_safetensors(token: &str) -> Option<Self> {
        Some(match token {
            "F16" => DType::F16,
            "BF16" => DType::Bf16,
            "F32" => DType::F32,
            "U8" => DType::U8,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileRef {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerRef {
    pub index: u64,
    pub block: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fusion {
    pub components: Vec<String>,
    pub axis: u64,
    pub splits: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Grouping {
    pub selectors: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Predicate {
    pub kind: String,
    pub base: Option<f64>,
    pub dim: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub aliases: Vec<String>,
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub sha256: Option<String>,
    pub class: Class,
    pub tensor_role: Vec<String>,
    pub orientation: Option<String>,
    pub index_axis: Option<u8>,
    pub layer: Option<LayerRef>,
    pub grouping: Option<Grouping>,
    pub fusion: Option<Fusion>,
    pub norm_component: Option<String>,
    pub shared_group: Option<String>,
    pub predicate: Option<Predicate>,
}

impl Entry {
    pub fn declared_predicate(&self) -> Option<Value> {
        self.predicate.as_ref().map(|predicate| {
            let mut object = Map::new();
            object.insert("kind".to_owned(), Value::String(predicate.kind.clone()));
            if let Some(base) = predicate.base {
                object.insert("base".to_owned(), number_value(base));
            }
            if let Some(dim) = predicate.dim {
                object.insert("dim".to_owned(), Value::from(dim));
            }
            Value::Object(object)
        })
    }
}

pub fn number_value(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 9.007_199_254_740_992e15 {
        Value::from(value as i64)
    } else {
        serde_json::Number::from_f64(value)
            .map(Value::Number)
            .unwrap_or(Value::Null)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Rules {
    pub unknown_tensors_reject: bool,
    pub require_sha256: bool,
    pub require_all_source_tensors: bool,
}

#[derive(Debug, Clone)]
pub struct Absent {
    pub name: String,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct Architecture {
    pub class: String,
    pub model_type: String,
    pub fingerprint: String,
    pub config: Value,
    pub config_file: FileRef,
}

#[derive(Debug, Clone)]
pub struct Document {
    pub model_files: Vec<FileRef>,
    pub architecture: Architecture,
    pub rules: Rules,
    pub absent: Vec<Absent>,
    pub tensors: Vec<Entry>,
}

impl Document {
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.tensors.iter().find(|entry| entry.name == name)
    }

    pub fn names(&self) -> HashSet<&str> {
        let mut names = HashSet::new();
        for entry in &self.tensors {
            names.insert(entry.name.as_str());
            for alias in &entry.aliases {
                names.insert(alias.as_str());
            }
        }
        names
    }
}

// --------------------------------------------------------------------------
// Small typed readers. Each one returns the precise §10 code for its failure.
// --------------------------------------------------------------------------

fn fail(code: &'static str, detail: String) -> Failure {
    Failure::new(code, "", detail)
}

fn entry_fail(code: &'static str, label: &str, message: impl AsRef<str>) -> Failure {
    Failure::new(
        code,
        label.to_owned(),
        format!("{label}: {}", message.as_ref()),
    )
}

fn as_object<'a>(
    value: &'a Value,
    code: &'static str,
    context: &str,
) -> Result<&'a Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| fail(code, format!("`{context}` must be an object")))
}

fn deny_unknown(object: &Map<String, Value>, allowed: &[&str], context: &str) -> Result<()> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(fail(
                "v3.schema.unknown_field",
                format!("unknown field `{key}` in {context}"),
            ));
        }
    }
    Ok(())
}

fn require<'a>(object: &'a Map<String, Value>, key: &str, context: &str) -> Result<&'a Value> {
    object.get(key).ok_or_else(|| {
        fail(
            "v3.schema.missing_field",
            format!("missing field `{key}` in {context}"),
        )
    })
}

fn text_at(value: &Value, code: &'static str, context: &str) -> Result<String> {
    value
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| fail(code, format!("`{context}` must be a string")))
}

fn bounded_text(value: &Value, code: &'static str, context: &str) -> Result<String> {
    let token = text_at(value, code, context)?;
    if token.is_empty() || token.len() > MAX_TEXT {
        return Err(fail(
            "v3.schema.limit",
            format!(
                "`{context}` is {} bytes, allowed range is 1..={MAX_TEXT}",
                token.len()
            ),
        ));
    }
    Ok(token)
}

pub fn valid_name(token: &str) -> bool {
    !token.is_empty()
        && token.len() <= MAX_TEXT
        && !token.chars().any(|ch| ch <= '\u{001f}' || ch == '\u{007f}')
}

pub fn is_sha256(token: &str) -> bool {
    token.len() == 64 && token.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn is_revision(token: &str) -> bool {
    token.len() == 40 && token.bytes().all(|byte| byte.is_ascii_hexdigit())
}

pub fn valid_relative_path(token: &str) -> bool {
    if token.is_empty() || token.len() > MAX_PATH || token.starts_with('/') || token.contains('\\')
    {
        return false;
    }
    token
        .split('/')
        .all(|part| !part.is_empty() && part != "." && part != "..")
}

fn file_ref(value: &Value, code: &'static str, context: &str) -> Result<FileRef> {
    let object = as_object(value, code, context)?;
    deny_unknown(object, &["path", "bytes", "sha256"], context)?;
    let path = require(object, "path", context)?;
    let path = bounded_text(path, code, &format!("{context}.path"))?;
    if !valid_relative_path(&path) {
        return Err(fail(
            code,
            format!("`{context}.path` must be a relative POSIX path without `.` or `..`"),
        ));
    }
    let bytes = require(object, "bytes", context)?;
    let bytes = bytes.as_u64().filter(|value| *value > 0).ok_or_else(|| {
        fail(
            code,
            format!("`{context}.bytes` must be a positive integer"),
        )
    })?;
    let sha = require(object, "sha256", context)?;
    let sha = bounded_text(sha, code, &format!("{context}.sha256"))?;
    if !is_sha256(&sha) {
        return Err(fail(
            code,
            format!("`{context}.sha256` must be 64 hexadecimal characters"),
        ));
    }
    Ok(FileRef {
        path,
        bytes,
        sha256: sha.to_ascii_lowercase(),
    })
}

// --------------------------------------------------------------------------
// Blocks
// --------------------------------------------------------------------------

fn model_block(value: &Value) -> Result<Vec<FileRef>> {
    const CODE: &str = "v3.schema.model";
    let object = as_object(value, CODE, "model")?;
    deny_unknown(object, &["id", "revision", "license", "files"], "model")?;
    let id = require(object, "id", "model")?;
    bounded_text(id, CODE, "model.id")?;
    let revision = require(object, "revision", "model")?;
    let revision = text_at(revision, CODE, "model.revision")?;
    if !is_revision(&revision) {
        return Err(fail(
            CODE,
            "`model.revision` must be exactly 40 hexadecimal characters".to_owned(),
        ));
    }
    let license = require(object, "license", "model")?;
    bounded_text(license, CODE, "model.license")?;
    let files = require(object, "files", "model")?;
    let files = files
        .as_array()
        .ok_or_else(|| fail(CODE, "`model.files` must be an array".to_owned()))?;
    if files.is_empty() || files.len() > MAX_FILES {
        return Err(fail(
            "v3.schema.limit",
            format!(
                "`model.files` has {} entries, allowed range is 1..={MAX_FILES}",
                files.len()
            ),
        ));
    }
    files
        .iter()
        .enumerate()
        .map(|(index, value)| file_ref(value, CODE, &format!("model.files[{index}]")))
        .collect()
}

fn architecture_block(value: &Value) -> Result<Architecture> {
    let object = as_object(value, "v3.schema.type", "architecture")?;
    deny_unknown(
        object,
        &[
            "class",
            "model_type",
            "fingerprint",
            "config",
            "config_file",
        ],
        "architecture",
    )?;
    let class = require(object, "class", "architecture")?;
    let class = bounded_text(class, "v3.schema.type", "architecture.class")?;
    let model_type = require(object, "model_type", "architecture")?;
    let model_type = bounded_text(model_type, "v3.schema.type", "architecture.model_type")?;
    let fingerprint = require(object, "fingerprint", "architecture")?;
    let fingerprint = text_at(
        fingerprint,
        "v3.schema.fingerprint",
        "architecture.fingerprint",
    )?;
    if !valid_fingerprint(&fingerprint) {
        return Err(fail(
            "v3.schema.fingerprint",
            format!(
                "`architecture.fingerprint` is `{fingerprint}`, expected `hpsi-fp/<family>/<major>`"
            ),
        ));
    }
    let config = require(object, "config", "architecture")?;
    if !config.is_object() {
        return Err(fail(
            "v3.schema.config",
            "`architecture.config` must be an object".to_owned(),
        ));
    }
    let config_file = require(object, "config_file", "architecture")?;
    let config_file = file_ref(config_file, "v3.schema.config", "architecture.config_file")?;
    Ok(Architecture {
        class,
        model_type,
        fingerprint,
        config: config.clone(),
        config_file,
    })
}

pub fn valid_fingerprint(token: &str) -> bool {
    let Some(rest) = token.strip_prefix("hpsi-fp/") else {
        return false;
    };
    let Some((family, major)) = rest.split_once('/') else {
        return false;
    };
    if family.is_empty() || family.len() > 32 || major.is_empty() || major.len() > 4 {
        return false;
    }
    let mut family_chars = family.chars();
    let Some(first) = family_chars.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    if !family_chars.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_') {
        return false;
    }
    let major_first = major.as_bytes()[0];
    if !(b'1'..=b'9').contains(&major_first) || !major.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    true
}

fn rules_block(value: &Value) -> Result<Rules> {
    const CODE: &str = "v3.schema.rules";
    let object = as_object(value, CODE, "rules")?;
    deny_unknown(
        object,
        &[
            "unknown_tensors",
            "require_sha256",
            "require_all_source_tensors",
            "require_predicates",
        ],
        "rules",
    )?;
    let unknown = require(object, "unknown_tensors", "rules")?;
    let unknown = text_at(unknown, CODE, "rules.unknown_tensors")?;
    let unknown_tensors_reject = match unknown.as_str() {
        "reject" => true,
        "report" => false,
        _ => {
            return Err(fail(
                CODE,
                format!("`rules.unknown_tensors` is `{unknown}`, expected `reject` or `report`"),
            ));
        }
    };
    let bool_at = |key: &str| -> Result<bool> {
        require(object, key, "rules")?
            .as_bool()
            .ok_or_else(|| fail(CODE, format!("`rules.{key}` must be a boolean")))
    };
    let require_sha256 = bool_at("require_sha256")?;
    let require_all_source_tensors = bool_at("require_all_source_tensors")?;
    let require_predicates = bool_at("require_predicates")?;
    if !require_predicates {
        return Err(fail(
            CODE,
            "`rules.require_predicates` must be true".to_owned(),
        ));
    }
    Ok(Rules {
        unknown_tensors_reject,
        require_sha256,
        require_all_source_tensors,
    })
}

fn provenance_block(value: &Value) -> Result<()> {
    const CODE: &str = "v3.schema.provenance";
    let object = as_object(value, CODE, "provenance")?;
    deny_unknown(object, &["generator", "derived_from"], "provenance")?;
    let generator = require(object, "generator", "provenance")?;
    bounded_text(generator, CODE, "provenance.generator")?;
    let derived = require(object, "derived_from", "provenance")?;
    let derived = derived.as_array().ok_or_else(|| {
        fail(
            CODE,
            "`provenance.derived_from` must be an array".to_owned(),
        )
    })?;
    if derived.is_empty() || derived.len() > MAX_DERIVED_FROM {
        return Err(fail(
            "v3.schema.limit",
            format!(
                "`provenance.derived_from` has {} entries, allowed range is 1..={MAX_DERIVED_FROM}",
                derived.len()
            ),
        ));
    }
    for (index, item) in derived.iter().enumerate() {
        let token = item.as_str().ok_or_else(|| {
            fail(
                CODE,
                format!("`provenance.derived_from[{index}]` must be a string"),
            )
        })?;
        if token.is_empty() || token.len() > MAX_TEXT {
            return Err(fail(
                CODE,
                format!("`provenance.derived_from[{index}]` must be 1..={MAX_TEXT} bytes"),
            ));
        }
    }
    Ok(())
}

fn absent_block(value: &Value) -> Result<Vec<Absent>> {
    let items = value
        .as_array()
        .ok_or_else(|| fail("v3.schema.type", "`absent` must be an array".to_owned()))?;
    if items.len() > MAX_ABSENT {
        return Err(fail(
            "v3.schema.limit",
            format!(
                "`absent` has {} entries, allowed range is 0..={MAX_ABSENT}",
                items.len()
            ),
        ));
    }
    let mut seen = HashSet::new();
    let mut entries = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let context = format!("absent[{index}]");
        let object = as_object(item, "v3.schema.absent", &context)?;
        deny_unknown(object, &["name", "reason"], &context)?;
        let name = require(object, "name", &context)?;
        let name = text_at(name, "v3.schema.absent", &format!("{context}.name"))?;
        if !valid_name(&name) {
            return Err(fail(
                "v3.schema.name",
                format!("`{context}.name` must be 1..={MAX_TEXT} bytes without control characters"),
            ));
        }
        let reason = require(object, "reason", &context)?;
        let reason = text_at(reason, "v3.schema.absent", &format!("{context}.reason"))?;
        if reason != "tied_embedding" && reason != "runtime_derived" {
            return Err(fail(
                "v3.schema.absent",
                format!(
                    "`{context}.reason` is `{reason}`, expected `tied_embedding` or `runtime_derived`"
                ),
            ));
        }
        if !seen.insert(name.clone()) {
            return Err(fail(
                "v3.schema.absent",
                format!("`{context}.name` repeats `{name}` in `absent`"),
            ));
        }
        entries.push(Absent { name, reason });
    }
    Ok(entries)
}

// --------------------------------------------------------------------------
// Entries
// --------------------------------------------------------------------------

const ENTRY_FIELDS: &[&str] = &[
    "name",
    "aliases",
    "shape",
    "dtype",
    "sha256",
    "class",
    "tensor_role",
    "orientation",
    "index_axis",
    "layer",
    "grouping",
    "fusion",
    "norm_component",
    "shared_group",
    "predicate",
    "role_evidence",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Presence {
    Forbidden,
    Required,
    Optional,
}

/// Contract §5.3. "P" = forbidden, "O" = required, "F" = optional.
fn matrix(field: &str, class: Class) -> Presence {
    use Class::{Auxiliary, Bias, Constant, EmbeddingMatrix, Mask, Matrix as Projection, Norm};
    use Presence::{Forbidden as P, Optional as F, Required as O};
    let columns = |projection: Presence,
                   embedding: Presence,
                   norm: Presence,
                   bias: Presence,
                   mask: Presence,
                   constant: Presence,
                   auxiliary: Presence| {
        match class {
            Projection => projection,
            EmbeddingMatrix => embedding,
            Norm => norm,
            Bias => bias,
            Mask => mask,
            Constant => constant,
            Auxiliary => auxiliary,
        }
    };
    match field {
        "tensor_role" => columns(F, O, P, P, P, P, P),
        "orientation" => columns(F, P, P, P, P, P, P),
        "index_axis" => columns(P, O, P, P, P, P, P),
        "layer" => columns(F, P, F, F, F, F, F),
        "grouping" => columns(F, F, P, P, P, P, P),
        "fusion" => columns(F, P, P, F, P, P, P),
        "norm_component" => columns(P, P, O, P, P, P, P),
        "shared_group" => columns(P, P, P, P, F, F, F),
        "predicate" => columns(P, P, P, P, O, O, P),
        _ => F,
    }
}

fn present(object: &Map<String, Value>, key: &str) -> bool {
    object.get(key).is_some_and(|value| !value.is_null())
}

fn entry_label(object: &Map<String, Value>, index: usize) -> String {
    match object.get("name").and_then(Value::as_str) {
        Some(name) => name.to_owned(),
        None => format!("tensors[{index}]"),
    }
}

fn check_matrix(object: &Map<String, Value>, class: Class, label: &str) -> Result<()> {
    for field in [
        "tensor_role",
        "orientation",
        "index_axis",
        "layer",
        "grouping",
        "fusion",
        "norm_component",
        "shared_group",
        "predicate",
    ] {
        match (matrix(field, class), present(object, field)) {
            (Presence::Forbidden, true) => {
                return Err(entry_fail(
                    "v3.schema.field_not_allowed",
                    label,
                    format!("`{field}` is not allowed for class `{}`", class.as_str()),
                ));
            }
            (Presence::Required, false) => {
                return Err(entry_fail(
                    "v3.schema.field_required",
                    label,
                    format!("`{field}` is required for class `{}`", class.as_str()),
                ));
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_entry(
    value: &Value,
    index: usize,
    rules: Rules,
    names: &mut HashSet<String>,
    alias_owner: &mut HashMap<String, String>,
    absent_names: &HashSet<String>,
) -> Result<Entry> {
    let object = as_object(value, "v3.schema.type", &format!("tensors[{index}]"))?;
    let label = entry_label(object, index);
    let at = |code: &'static str, message: String| entry_fail(code, &label, message);
    deny_unknown(object, ENTRY_FIELDS, &format!("tensor `{label}`"))?;

    let name_value = require(object, "name", &format!("tensor `{label}`"))
        .map_err(|_| at("v3.schema.missing_field", "missing field `name`".to_owned()))?;
    let name = text_at(name_value, "v3.schema.type", "name")
        .map_err(|_| at("v3.schema.type", "`name` must be a string".to_owned()))?;
    if !valid_name(&name) {
        return Err(at(
            "v3.schema.name",
            format!("`name` must be 1..={MAX_TEXT} bytes without control characters"),
        ));
    }
    if absent_names.contains(&name) {
        return Err(at(
            "v3.schema.absent",
            "`name` also appears in `absent`".to_owned(),
        ));
    }
    // A repeated `name` is `duplicate_name`; only an alias colliding with a name
    // is `duplicate_alias`. Keeping the two maps separate is what makes the two
    // codes distinguishable at the position where they are detected.
    if !names.insert(name.clone()) {
        return Err(at(
            "v3.schema.duplicate_name",
            "`name` is declared more than once".to_owned(),
        ));
    }

    let mut aliases = Vec::new();
    if let Some(value) = object.get("aliases") {
        if !value.is_null() {
            let items = value
                .as_array()
                .ok_or_else(|| at("v3.schema.type", "`aliases` must be an array".to_owned()))?;
            if items.len() > MAX_ALIASES {
                return Err(at(
                    "v3.schema.limit",
                    format!(
                        "`aliases` has {} entries, allowed range is 0..={MAX_ALIASES}",
                        items.len()
                    ),
                ));
            }
            let mut local: HashSet<String> = HashSet::new();
            for (alias_index, item) in items.iter().enumerate() {
                let alias = item.as_str().ok_or_else(|| {
                    at(
                        "v3.schema.type",
                        format!("`aliases[{alias_index}]` must be a string"),
                    )
                })?;
                if !valid_name(alias) {
                    return Err(at(
                        "v3.schema.name",
                        format!(
                            "`aliases[{alias_index}]` must be 1..={MAX_TEXT} bytes without control characters"
                        ),
                    ));
                }
                if alias == name || !local.insert(alias.to_owned()) {
                    return Err(at(
                        "v3.schema.duplicate_alias",
                        format!(
                            "alias `{alias}` collides with the name or another alias of this entry"
                        ),
                    ));
                }
                if let Some(owner) = alias_owner.get(alias) {
                    return Err(at(
                        "v3.schema.duplicate_alias",
                        format!("alias `{alias}` already belongs to `{owner}`"),
                    ));
                }
                alias_owner.insert(alias.to_owned(), name.clone());
                aliases.push(alias.to_owned());
            }
        }
    }
    if let Some(owner) = alias_owner.get(&name) {
        return Err(at(
            "v3.schema.duplicate_alias",
            format!("name `{name}` collides with an alias of `{owner}`"),
        ));
    }
    alias_owner.insert(name.clone(), name.clone());

    let shape_value = require(object, "shape", &label).map_err(|_| {
        at(
            "v3.schema.missing_field",
            "missing field `shape`".to_owned(),
        )
    })?;
    let shape_items = shape_value
        .as_array()
        .ok_or_else(|| at("v3.schema.type", "`shape` must be an array".to_owned()))?;
    if shape_items.len() > MAX_DIMENSIONS {
        return Err(at(
            "v3.schema.shape",
            format!(
                "`shape` has {} dimensions, allowed range is 0..={MAX_DIMENSIONS}",
                shape_items.len()
            ),
        ));
    }
    let mut shape = Vec::with_capacity(shape_items.len());
    for (dimension, item) in shape_items.iter().enumerate() {
        let size = item.as_u64().filter(|value| *value > 0).ok_or_else(|| {
            at(
                "v3.schema.shape",
                format!("`shape[{dimension}]` must be a positive integer"),
            )
        })?;
        shape.push(size);
    }

    let dtype_value = require(object, "dtype", &label).map_err(|_| {
        at(
            "v3.schema.missing_field",
            "missing field `dtype`".to_owned(),
        )
    })?;
    let dtype_token = dtype_value
        .as_str()
        .ok_or_else(|| at("v3.schema.type", "`dtype` must be a string".to_owned()))?;
    let dtype = DType::parse(dtype_token).ok_or_else(|| {
        at(
            "v3.schema.dtype",
            format!("unknown dtype `{dtype_token}`, expected F16, BF16, F32 or U8"),
        )
    })?;

    let sha256 = match object.get("sha256") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let token = value.as_str().ok_or_else(|| {
                at(
                    "v3.schema.sha256",
                    "`sha256` must be a string or null".to_owned(),
                )
            })?;
            if !is_sha256(token) {
                return Err(at(
                    "v3.schema.sha256",
                    "`sha256` must be 64 hexadecimal characters".to_owned(),
                ));
            }
            Some(token.to_ascii_lowercase())
        }
    };
    if rules.require_sha256 && sha256.is_none() {
        return Err(at(
            "v3.schema.sha256",
            "`sha256` is required when `rules.require_sha256` is true".to_owned(),
        ));
    }

    let class_value = require(object, "class", &label).map_err(|_| {
        at(
            "v3.schema.missing_field",
            "missing field `class`".to_owned(),
        )
    })?;
    let class_token = class_value
        .as_str()
        .ok_or_else(|| at("v3.schema.type", "`class` must be a string".to_owned()))?;
    if class_token == "unknown" {
        return Err(at(
            "v3.schema.class",
            "`class` is `unknown`, which is reserved and forbidden in version 3".to_owned(),
        ));
    }
    let class = Class::parse(class_token).ok_or_else(|| {
        at(
            "v3.schema.class",
            format!(
                "unknown class `{class_token}`, expected matrix, embedding_matrix, norm, bias, mask, constant or auxiliary"
            ),
        )
    })?;

    if shape.is_empty() && !class.is_buffer() {
        return Err(at(
            "v3.schema.shape",
            format!(
                "rank 0 is allowed only for `constant` and `auxiliary`, not `{}`",
                class.as_str()
            ),
        ));
    }
    let dtype_ok = match class {
        Class::Mask => dtype == DType::U8,
        Class::Constant => dtype != DType::U8,
        _ => dtype != DType::U8,
    };
    if !dtype_ok {
        return Err(at(
            "v3.schema.dtype",
            format!(
                "dtype `{}` is not allowed for class `{}`",
                dtype.as_str(),
                class.as_str()
            ),
        ));
    }
    check_matrix(object, class, &label)?;

    let mut tensor_role = Vec::new();
    if let Some(value) = object.get("tensor_role") {
        if !value.is_null() {
            let items = value.as_array().ok_or_else(|| {
                at(
                    "v3.schema.type",
                    "`tensor_role` must be an array".to_owned(),
                )
            })?;
            if items.len() > MAX_DIMENSIONS {
                return Err(at(
                    "v3.schema.limit",
                    format!(
                        "`tensor_role` has {} entries, allowed range is 0..={MAX_DIMENSIONS}",
                        items.len()
                    ),
                ));
            }
            let mut seen = HashSet::new();
            for (role_index, item) in items.iter().enumerate() {
                let role = item.as_str().ok_or_else(|| {
                    at(
                        "v3.schema.type",
                        format!("`tensor_role[{role_index}]` must be a string"),
                    )
                })?;
                if !matches!(
                    role,
                    "linear_projection"
                        | "conv1d_projection"
                        | "embedding_table"
                        | "output_embedding"
                        | "other"
                        | "unknown"
                ) {
                    return Err(at(
                        "v3.schema.type",
                        format!("unknown tensor role `{role}`"),
                    ));
                }
                if !seen.insert(role) {
                    return Err(at(
                        "v3.schema.type",
                        format!("`tensor_role` repeats `{role}`"),
                    ));
                }
                tensor_role.push(role.to_owned());
            }
        }
    }

    let orientation = match object.get("orientation") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let token = value.as_str().ok_or_else(|| {
                at(
                    "v3.schema.type",
                    "`orientation` must be a string or null".to_owned(),
                )
            })?;
            if token != "linear_out_in" && token != "conv1d_in_out" {
                return Err(at(
                    "v3.schema.orientation",
                    format!(
                        "unknown orientation `{token}`, expected linear_out_in or conv1d_in_out"
                    ),
                ));
            }
            Some(token.to_owned())
        }
    };

    let index_axis = match object.get("index_axis") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let axis = value.as_u64().ok_or_else(|| {
                at(
                    "v3.schema.type",
                    "`index_axis` must be 0, 1 or null".to_owned(),
                )
            })?;
            if axis > 1 {
                return Err(at(
                    "v3.schema.index_axis",
                    format!("`index_axis` is {axis}, expected 0 or 1"),
                ));
            }
            Some(axis as u8)
        }
    };

    let layer = match object.get("layer") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let layer = as_object(value, "v3.schema.layer", "layer")?;
            deny_unknown(layer, &["index", "block"], "layer")?;
            let index = require(layer, "index", "layer")
                .and_then(|value| {
                    value.as_u64().ok_or_else(|| {
                        fail(
                            "v3.schema.layer",
                            "`layer.index` must be a non-negative integer".to_owned(),
                        )
                    })
                })
                .map_err(|failure| at("v3.schema.layer", failure.detail))?;
            let block = require(layer, "block", "layer")
                .and_then(|value| {
                    value.as_str().ok_or_else(|| {
                        fail(
                            "v3.schema.layer",
                            "`layer.block` must be a string".to_owned(),
                        )
                    })
                })
                .map_err(|failure| at("v3.schema.layer", failure.detail))?;
            if block.is_empty() || block.len() > MAX_TEXT {
                return Err(at(
                    "v3.schema.layer",
                    format!("`layer.block` must be 1..={MAX_TEXT} bytes"),
                ));
            }
            Some(LayerRef {
                index,
                block: block.to_owned(),
            })
        }
    };

    let grouping = match object.get("grouping") {
        None | Some(Value::Null) => None,
        Some(value) => Some(parse_grouping(value, &label, &shape)?),
    };

    let fusion = match object.get("fusion") {
        None | Some(Value::Null) => None,
        Some(value) => Some(parse_fusion(value, &label, &shape)?),
    };

    let norm_component = match object.get("norm_component") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let token = value.as_str().ok_or_else(|| {
                at(
                    "v3.schema.type",
                    "`norm_component` must be a string or null".to_owned(),
                )
            })?;
            if token != "weight" && token != "bias" {
                return Err(at(
                    "v3.schema.type",
                    format!("unknown norm component `{token}`, expected weight or bias"),
                ));
            }
            Some(token.to_owned())
        }
    };

    let shared_group = match object.get("shared_group") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let token = value.as_str().ok_or_else(|| {
                at(
                    "v3.schema.type",
                    "`shared_group` must be a string or null".to_owned(),
                )
            })?;
            if !valid_shared_group(token) {
                return Err(at(
                    "v3.schema.shared_group",
                    format!(
                        "`shared_group` is `{token}`, expected 1..=64 bytes matching ^[a-z][a-z0-9_]*$"
                    ),
                ));
            }
            Some(token.to_owned())
        }
    };

    let predicate = match object.get("predicate") {
        None | Some(Value::Null) => None,
        Some(value) => Some(parse_predicate(value, &label)?),
    };

    if let Some(value) = object.get("role_evidence") {
        if !value.is_null() {
            let items = value.as_array().ok_or_else(|| {
                at(
                    "v3.schema.type",
                    "`role_evidence` must be an array".to_owned(),
                )
            })?;
            if items.len() > MAX_EVIDENCE {
                return Err(at(
                    "v3.schema.limit",
                    format!(
                        "`role_evidence` has {} entries, allowed range is 0..={MAX_EVIDENCE}",
                        items.len()
                    ),
                ));
            }
        }
    }

    Ok(Entry {
        name,
        aliases,
        shape,
        dtype,
        sha256,
        class,
        tensor_role,
        orientation,
        index_axis,
        layer,
        grouping,
        fusion,
        norm_component,
        shared_group,
        predicate,
    })
}

pub fn valid_shared_group(token: &str) -> bool {
    if token.is_empty() || token.len() > 64 {
        return false;
    }
    let mut chars = token.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_lowercase()
        && chars.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_')
}

fn parse_grouping(value: &Value, label: &str, shape: &[u64]) -> Result<Grouping> {
    let at = |message: String| entry_fail("v3.schema.grouping", label, message);
    let object = as_object(value, "v3.schema.grouping", "grouping")?;
    deny_unknown(
        object,
        &[
            "scheme",
            "group_size",
            "codebook_count",
            "codebook_shape",
            "selectors",
            "selector_layout",
        ],
        "grouping",
    )
    .map_err(|failure| at(failure.detail))?;
    let scheme = require(object, "scheme", "grouping")
        .and_then(|value| {
            value.as_str().ok_or_else(|| {
                fail(
                    "v3.schema.grouping",
                    "`grouping.scheme` must be a string".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if scheme != "hpsi_vq_v1" {
        return Err(at(format!("unsupported grouping scheme `{scheme}`")));
    }
    let group_size = require(object, "group_size", "grouping")
        .and_then(|value| {
            value.as_u64().ok_or_else(|| {
                fail(
                    "v3.schema.grouping",
                    "`grouping.group_size` must be a positive integer".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if group_size != 8 {
        return Err(at("`grouping.group_size` must be 8".to_owned()));
    }
    let codebook_count = require(object, "codebook_count", "grouping")
        .and_then(|value| {
            value.as_u64().ok_or_else(|| {
                fail(
                    "v3.schema.grouping",
                    "`grouping.codebook_count` must be an integer".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if !(1..=4).contains(&codebook_count) {
        return Err(at("`grouping.codebook_count` must be 1..=4".to_owned()));
    }
    let shape_value = require(object, "codebook_shape", "grouping")
        .and_then(|value| {
            value.as_array().ok_or_else(|| {
                fail(
                    "v3.schema.grouping",
                    "`grouping.codebook_shape` must be an array".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if shape_value.len() != 3 {
        return Err(at(
            "`grouping.codebook_shape` must have three dimensions".to_owned()
        ));
    }
    let mut codebook_shape = [0_u64; 3];
    for (index, item) in shape_value.iter().enumerate() {
        codebook_shape[index] = item.as_u64().filter(|value| *value > 0).ok_or_else(|| {
            at("`grouping.codebook_shape` entries must be positive integers".to_owned())
        })?;
    }
    if codebook_shape != [codebook_count, 16, 8] {
        return Err(at(format!(
            "`grouping.codebook_shape` must be [{codebook_count}, 16, 8]"
        )));
    }
    let selectors = require(object, "selectors", "grouping")
        .and_then(|value| {
            value.as_u64().ok_or_else(|| {
                fail(
                    "v3.schema.grouping",
                    "`grouping.selectors` must be an integer".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    let layout = require(object, "selector_layout", "grouping")
        .and_then(|value| {
            value.as_str().ok_or_else(|| {
                fail(
                    "v3.schema.grouping",
                    "`grouping.selector_layout` must be a string".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if layout != "nibble_low_first" {
        return Err(at(
            "`grouping.selector_layout` must be \"nibble_low_first\"".to_owned(),
        ));
    }
    if shape.len() != 2 {
        return Err(at("`grouping` requires a rank-2 tensor".to_owned()));
    }
    let (rows, cols) = (shape[0], shape[1]);
    if cols % 8 != 0 {
        return Err(at(
            "`grouping` requires the column count to be a multiple of 8".to_owned(),
        ));
    }
    let expected = rows
        .checked_mul(cols / 8)
        .and_then(|value| value.checked_mul(codebook_count))
        .ok_or_else(|| at("`grouping.selectors` overflows".to_owned()))?;
    if selectors != expected {
        return Err(at(format!(
            "`grouping.selectors` is {selectors}, expected {expected}"
        )));
    }
    Ok(Grouping { selectors })
}

const COMPONENTS: &[&str] = &[
    "query", "key", "value", "gate", "up", "down", "input", "output",
];

fn parse_fusion(value: &Value, label: &str, shape: &[u64]) -> Result<Fusion> {
    let at = |message: String| entry_fail("v3.schema.fusion", label, message);
    let object = as_object(value, "v3.schema.fusion", "fusion")?;
    deny_unknown(object, &["kind", "components", "axis", "splits"], "fusion")
        .map_err(|failure| at(failure.detail))?;
    let kind = require(object, "kind", "fusion")
        .and_then(|value| {
            value.as_str().ok_or_else(|| {
                fail(
                    "v3.schema.fusion",
                    "`fusion.kind` must be a string".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if kind != "fused_projection" {
        return Err(at(format!(
            "`fusion.kind` is `{kind}`, expected `fused_projection`"
        )));
    }
    let components_value = require(object, "components", "fusion")
        .and_then(|value| {
            value.as_array().ok_or_else(|| {
                fail(
                    "v3.schema.fusion",
                    "`fusion.components` must be an array".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if !(2..=8).contains(&components_value.len()) {
        return Err(at(format!(
            "`fusion.components` has {} entries, allowed range is 2..=8",
            components_value.len()
        )));
    }
    let mut components = Vec::with_capacity(components_value.len());
    let mut seen = HashSet::new();
    for (index, item) in components_value.iter().enumerate() {
        let token = item
            .as_str()
            .ok_or_else(|| at(format!("`fusion.components[{index}]` must be a string")))?;
        if !COMPONENTS.contains(&token) {
            return Err(at(format!("unknown fusion component `{token}`")));
        }
        if !seen.insert(token) {
            return Err(at(format!("`fusion.components` repeats `{token}`")));
        }
        components.push(token.to_owned());
    }
    let axis = require(object, "axis", "fusion")
        .and_then(|value| {
            value.as_u64().ok_or_else(|| {
                fail(
                    "v3.schema.fusion",
                    "`fusion.axis` must be an integer".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if shape.is_empty() || axis >= shape.len() as u64 {
        return Err(at(format!(
            "`fusion.axis` is {axis}, expected 0..{}",
            shape.len().saturating_sub(1)
        )));
    }
    let splits_value = require(object, "splits", "fusion")
        .and_then(|value| {
            value.as_array().ok_or_else(|| {
                fail(
                    "v3.schema.fusion",
                    "`fusion.splits` must be an array".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    if splits_value.len() != components.len() {
        return Err(at(format!(
            "`fusion.splits` has {} entries but `fusion.components` has {}",
            splits_value.len(),
            components.len()
        )));
    }
    let mut splits = Vec::with_capacity(splits_value.len());
    for (index, item) in splits_value.iter().enumerate() {
        let size = item.as_u64().filter(|value| *value > 0).ok_or_else(|| {
            at(format!(
                "`fusion.splits[{index}]` must be a positive integer"
            ))
        })?;
        splits.push(size);
    }
    let total: u64 = splits
        .iter()
        .try_fold(0_u64, |sum, value| sum.checked_add(*value))
        .ok_or_else(|| at("`fusion.splits` overflows".to_owned()))?;
    if total != shape[axis as usize] {
        return Err(at(format!(
            "`fusion.splits` sums to {total} but `shape[{axis}]` is {}",
            shape[axis as usize]
        )));
    }
    Ok(Fusion {
        components,
        axis,
        splits,
    })
}

fn parse_predicate(value: &Value, label: &str) -> Result<Predicate> {
    let at = |message: String| entry_fail("v3.schema.predicate", label, message);
    let object = as_object(value, "v3.schema.predicate", "predicate")?;
    let kind = require(object, "kind", "predicate")
        .and_then(|value| {
            value.as_str().ok_or_else(|| {
                fail(
                    "v3.schema.predicate",
                    "`predicate.kind` must be a string".to_owned(),
                )
            })
        })
        .map_err(|failure| at(failure.detail))?;
    match kind {
        "causal_mask_tril" => {
            deny_unknown(object, &["kind"], "predicate").map_err(|failure| at(failure.detail))?;
            Ok(Predicate {
                kind: kind.to_owned(),
                base: None,
                dim: None,
            })
        }
        "negative_infinity_scalar" => {
            deny_unknown(object, &["kind"], "predicate").map_err(|failure| at(failure.detail))?;
            Ok(Predicate {
                kind: kind.to_owned(),
                base: None,
                dim: None,
            })
        }
        "rope_inv_freq" => {
            deny_unknown(object, &["kind", "base", "dim"], "predicate")
                .map_err(|failure| at(failure.detail))?;
            let base = match object.get("base") {
                None | Some(Value::Null) => 10_000.0_f64,
                Some(value) => value
                    .as_f64()
                    .filter(|number| number.is_finite() && *number > 0.0)
                    .ok_or_else(|| {
                        at("`predicate.base` must be a finite number greater than 0".to_owned())
                    })?,
            };
            let dim = require(object, "dim", "predicate")
                .and_then(|value| {
                    value.as_u64().ok_or_else(|| {
                        fail(
                            "v3.schema.predicate",
                            "`predicate.dim` must be an integer".to_owned(),
                        )
                    })
                })
                .map_err(|failure| at(failure.detail))?;
            if dim < 2 || dim % 2 != 0 {
                return Err(at(format!(
                    "`predicate.dim` is {dim}, expected an even integer ≥ 2"
                )));
            }
            Ok(Predicate {
                kind: kind.to_owned(),
                base: Some(base),
                dim: Some(dim),
            })
        }
        _ => Err(at(format!(
            "unknown predicate `{kind}`, expected causal_mask_tril, negative_infinity_scalar or rope_inv_freq"
        ))),
    }
}

fn check_shared_groups(entries: &[Entry]) -> Result<()> {
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&Entry>> = HashMap::new();
    for entry in entries {
        if let Some(label) = &entry.shared_group {
            if !groups.contains_key(label) {
                order.push(label.clone());
            }
            groups.entry(label.clone()).or_default().push(entry);
        }
    }
    for label in order {
        let members = &groups[&label];
        if members.len() < 2 {
            let entry = members[0];
            return Err(entry_fail(
                "v3.schema.shared_group",
                &entry.name,
                format!("shared_group `{label}` has 1 member, expected at least 2"),
            ));
        }
        let first = members[0];
        for other in &members[1..] {
            let mismatch = if first.class != other.class {
                Some(("class", first.class.as_str(), other.class.as_str()))
            } else if first.shape != other.shape {
                Some(("shape", "", ""))
            } else if first.dtype != other.dtype {
                Some(("dtype", first.dtype.as_str(), other.dtype.as_str()))
            } else if first.predicate != other.predicate {
                Some(("predicate", "", ""))
            } else if first.sha256 != other.sha256 {
                Some(("sha256", "", ""))
            } else {
                None
            };
            if let Some((field, left, right)) = mismatch {
                let values = if left.is_empty() {
                    String::new()
                } else {
                    format!(" (`{left}` vs `{right}`)")
                };
                return Err(entry_fail(
                    "v3.schema.shared_group",
                    &other.name,
                    format!("shared_group `{label}` members differ in `{field}`{values}"),
                ));
            }
        }
    }
    Ok(())
}

/// Parse and validate a whole document. The caller has already enforced the
/// byte limit, because it must be enforced before the bytes are decoded.
pub fn parse(bytes: &[u8]) -> Result<Document> {
    if bytes.len() > MAX_DOCUMENT_BYTES {
        return Err(fail(
            "v3.schema.limit",
            format!(
                "document is {} bytes, limit is {MAX_DOCUMENT_BYTES}",
                bytes.len()
            ),
        ));
    }
    let text = std::str::from_utf8(bytes)
        .map_err(|_| fail("v3.schema.type", "document is not valid UTF-8".to_owned()))?;
    if text.starts_with('\u{feff}') {
        return Err(fail(
            "v3.schema.type",
            "document starts with a byte-order mark".to_owned(),
        ));
    }
    let value: Value = serde_json::from_str(text)
        .map_err(|_| fail("v3.schema.type", "document is not valid JSON".to_owned()))?;
    let object = as_object(&value, "v3.schema.type", "document")?;

    deny_unknown(
        object,
        &[
            "format",
            "version",
            "model",
            "architecture",
            "rules",
            "provenance",
            "absent",
            "tensors",
        ],
        "root",
    )?;

    let format = require(object, "format", "root")?;
    let format = text_at(format, "v3.schema.format", "format")?;
    if format != FORMAT_TOKEN {
        return Err(fail(
            "v3.schema.format",
            format!("`format` is `{format}`, expected `{FORMAT_TOKEN}`"),
        ));
    }
    let version = require(object, "version", "root")?;
    let version = version.as_i64().ok_or_else(|| {
        fail(
            "v3.schema.version",
            "`version` must be an integer".to_owned(),
        )
    })?;
    if version != VERSION {
        return Err(fail(
            "v3.schema.version",
            format!("`version` is {version}, expected {VERSION}"),
        ));
    }

    let model_files = model_block(require(object, "model", "root")?)?;
    let architecture = architecture_block(require(object, "architecture", "root")?)?;
    let rules = rules_block(require(object, "rules", "root")?)?;
    provenance_block(require(object, "provenance", "root")?)?;
    let absent = absent_block(require(object, "absent", "root")?)?;

    let tensors = require(object, "tensors", "root")?;
    let tensors = tensors
        .as_array()
        .ok_or_else(|| fail("v3.schema.type", "`tensors` must be an array".to_owned()))?;
    if tensors.is_empty() || tensors.len() > MAX_ENTRIES {
        return Err(fail(
            "v3.schema.limit",
            format!(
                "`tensors` has {} entries, allowed range is 1..={MAX_ENTRIES}",
                tensors.len()
            ),
        ));
    }
    let absent_names: HashSet<String> = absent.iter().map(|item| item.name.clone()).collect();
    let mut alias_owner: HashMap<String, String> = HashMap::new();
    let mut names: HashSet<String> = HashSet::new();
    let mut entries = Vec::with_capacity(tensors.len());
    for (index, value) in tensors.iter().enumerate() {
        let entry = parse_entry(
            value,
            index,
            rules,
            &mut names,
            &mut alias_owner,
            &absent_names,
        )?;
        entries.push(entry);
    }
    check_shared_groups(&entries)?;

    Ok(Document {
        model_files,
        architecture,
        rules,
        absent,
        tensors: entries,
    })
}
