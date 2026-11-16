//! External architectural manifest, version 2.
//!
//! Version 2 adds model identity, per-tensor cryptographic identity, declared
//! shape/dtype, parameter classes, layer slots, quantization groupings and a
//! structural fingerprint derived from the model configuration. It is validated
//! here and then reduced to the version-1 expectations that the audit consumes,
//! so the orientation/role rules keep a single implementation.
//!
//! The fingerprint never trusts tensor names: slots come from `layer.block`,
//! shapes must satisfy the formulas derived from `architecture.config`, and the
//! entry set must cover every expected slot exactly once. A name is a label; a
//! transposed or renamed manifest fails on structure.

use super::{
    ArchitectureFacts, ManifestIdentity, ManifestRules, OrientationError, RoleEvidence,
    RoleResolutionPolicy, TensorRole, UnknownTensorPolicy, WeightOrientation,
};
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};

const MAX_ENTRIES: usize = 1_000_000;
const MAX_ALIASES: usize = 64;
const MAX_EVIDENCE: usize = 64;
const MAX_FILES: usize = 64;
const MAX_DERIVED_FROM: usize = 16;
const MAX_TEXT: usize = 1024;
const MAX_PATH: usize = 512;

fn fail(message: impl Into<String>) -> OrientationError {
    OrientationError(message.into())
}

fn deny_unknown(
    object: &Map<String, Value>,
    allowed: &[&str],
    context: &str,
) -> Result<(), OrientationError> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(fail(format!(
                "{context}: unknown field {key:?}; version 2 rejects unknown critical fields"
            )));
        }
    }
    Ok(())
}

fn as_object<'a>(
    value: &'a Value,
    context: &str,
) -> Result<&'a Map<String, Value>, OrientationError> {
    value
        .as_object()
        .ok_or_else(|| fail(format!("{context} must be an object")))
}

fn text(object: &Map<String, Value>, key: &str, context: &str) -> Result<String, OrientationError> {
    let value = object
        .get(key)
        .and_then(Value::as_str)
        .filter(|item| !item.trim().is_empty())
        .ok_or_else(|| fail(format!("{context} must be a non-empty string")))?;
    if value.len() > MAX_TEXT {
        return Err(fail(format!("{context} exceeds {MAX_TEXT} bytes")));
    }
    Ok(value.to_owned())
}

fn optional_bool(
    object: &Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<Option<bool>, OrientationError> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(fail(format!("{context} must be a boolean"))),
    }
}

fn required_bool(
    object: &Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<bool, OrientationError> {
    optional_bool(object, key, context)?.ok_or_else(|| fail(format!("{context} is required")))
}

fn unsigned(
    object: &Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<u64, OrientationError> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .filter(|value| *value > 0)
        .ok_or_else(|| fail(format!("{context} must be a positive integer")))
}

fn non_negative(
    object: &Map<String, Value>,
    key: &str,
    context: &str,
) -> Result<u64, OrientationError> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| fail(format!("{context} must be a non-negative integer")))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn is_revision(value: &str) -> bool {
    value.len() == 40 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn validate_path(path: &str, context: &str) -> Result<(), OrientationError> {
    if path.is_empty() || path.len() > MAX_PATH {
        return Err(fail(format!("{context} must be 1..={MAX_PATH} bytes")));
    }
    if path.starts_with('/') || path.contains('\\') {
        return Err(fail(format!(
            "{context} must be a relative POSIX path without backslashes"
        )));
    }
    if path.split('/').any(|part| part == ".." || part.is_empty()) {
        return Err(fail(format!(
            "{context} must not contain empty or parent components"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParameterClass {
    Matrix,
    EmbeddingMatrix,
    Norm,
    Bias,
    Auxiliary,
    Unknown,
}

impl ParameterClass {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "matrix" => Some(Self::Matrix),
            "embedding_matrix" => Some(Self::EmbeddingMatrix),
            "norm" => Some(Self::Norm),
            "bias" => Some(Self::Bias),
            "auxiliary" => Some(Self::Auxiliary),
            "unknown" => Some(Self::Unknown),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Matrix => "matrix",
            Self::EmbeddingMatrix => "embedding_matrix",
            Self::Norm => "norm",
            Self::Bias => "bias",
            Self::Auxiliary => "auxiliary",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone)]
struct LayerSlot {
    index: u64,
    block: String,
}

#[derive(Debug, Clone)]
struct Grouping {
    scheme: String,
    group_size: u64,
    codebook_count: u64,
    codebook_shape: [u64; 3],
    selectors: u64,
    selector_layout: String,
}

#[derive(Debug, Clone)]
struct Entry {
    name: String,
    aliases: Vec<String>,
    shape: Vec<u64>,
    dtype: String,
    sha256: Option<String>,
    class: ParameterClass,
    roles: Vec<TensorRole>,
    orientation: Option<WeightOrientation>,
    index_axis: Option<usize>,
    layer: Option<LayerSlot>,
    grouping: Option<Grouping>,
    role_evidence: Vec<RoleEvidence>,
}

fn parse_shape(object: &Map<String, Value>, name: &str) -> Result<Vec<u64>, OrientationError> {
    let items = object
        .get("shape")
        .and_then(Value::as_array)
        .ok_or_else(|| fail(format!("{name}: `shape` must be an array")))?;
    if items.is_empty() || items.len() > 8 {
        return Err(fail(format!("{name}: `shape` must have 1..=8 dimensions")));
    }
    items
        .iter()
        .map(|item| {
            item.as_u64()
                .filter(|value| *value > 0)
                .ok_or_else(|| fail(format!("{name}: `shape` entries must be positive integers")))
        })
        .collect()
}

fn parse_layer(
    object: &Map<String, Value>,
    name: &str,
) -> Result<Option<LayerSlot>, OrientationError> {
    let Some(value) = object.get("layer") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let layer = as_object(value, &format!("{name}: `layer`"))?;
    deny_unknown(layer, &["index", "block"], &format!("{name}: layer"))?;
    let index = non_negative(layer, "index", &format!("{name}: layer.index"))?;
    let block = text(layer, "block", &format!("{name}: layer.block"))?;
    Ok(Some(LayerSlot { index, block }))
}

fn parse_grouping(
    object: &Map<String, Value>,
    name: &str,
) -> Result<Option<Grouping>, OrientationError> {
    let Some(value) = object.get("grouping") else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let grouping = as_object(value, &format!("{name}: `grouping`"))?;
    deny_unknown(
        grouping,
        &[
            "scheme",
            "group_size",
            "codebook_count",
            "codebook_shape",
            "selectors",
            "selector_layout",
        ],
        &format!("{name}: grouping"),
    )?;
    let scheme = text(grouping, "scheme", &format!("{name}: grouping.scheme"))?;
    let group_size = unsigned(
        grouping,
        "group_size",
        &format!("{name}: grouping.group_size"),
    )?;
    let codebook_count = unsigned(
        grouping,
        "codebook_count",
        &format!("{name}: grouping.codebook_count"),
    )?;
    let shape_items = grouping
        .get("codebook_shape")
        .and_then(Value::as_array)
        .ok_or_else(|| fail(format!("{name}: grouping.codebook_shape must be an array")))?;
    if shape_items.len() != 3 {
        return Err(fail(format!(
            "{name}: grouping.codebook_shape must have exactly three dimensions"
        )));
    }
    let mut codebook_shape = [0_u64; 3];
    for (index, item) in shape_items.iter().enumerate() {
        codebook_shape[index] = item.as_u64().filter(|value| *value > 0).ok_or_else(|| {
            fail(format!(
                "{name}: grouping.codebook_shape entries must be positive integers"
            ))
        })?;
    }
    let selectors = unsigned(
        grouping,
        "selectors",
        &format!("{name}: grouping.selectors"),
    )?;
    let selector_layout = text(
        grouping,
        "selector_layout",
        &format!("{name}: grouping.selector_layout"),
    )?;
    Ok(Some(Grouping {
        scheme,
        group_size,
        codebook_count,
        codebook_shape,
        selectors,
        selector_layout,
    }))
}

fn parse_entry(value: &Value) -> Result<Entry, OrientationError> {
    let object = as_object(value, "architecture manifest tensor entry")?;
    deny_unknown(
        object,
        &[
            "name",
            "aliases",
            "shape",
            "dtype",
            "sha256",
            "parameter_class",
            "tensor_role",
            "orientation",
            "index_axis",
            "layer",
            "grouping",
            "role_evidence",
        ],
        "architecture manifest tensor entry (version 2)",
    )?;
    let name = text(object, "name", "manifest entry `name`")?;
    let shape = parse_shape(object, &name)?;
    let dtype = text(object, "dtype", &format!("{name}: `dtype`"))?;
    let sha256 = match object.get("sha256") {
        None => None,
        Some(value) => {
            let token = value
                .as_str()
                .ok_or_else(|| fail(format!("{name}: `sha256` must be a string")))?;
            if !is_sha256(token) {
                return Err(fail(format!(
                    "{name}: `sha256` must be 64 hexadecimal characters"
                )));
            }
            Some(token.to_ascii_lowercase())
        }
    };
    let class_token = text(
        object,
        "parameter_class",
        &format!("{name}: `parameter_class`"),
    )?;
    let class = ParameterClass::parse(&class_token).ok_or_else(|| {
        fail(format!(
            "{name}: unknown parameter_class {class_token:?}; expected matrix, embedding_matrix, norm, bias, auxiliary or unknown"
        ))
    })?;
    let mut roles = match object.get("tensor_role") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(values)) => {
            let mut parsed = Vec::new();
            for value in values {
                let token = value.as_str().ok_or_else(|| {
                    fail(format!("{name}: `tensor_role` entries must be strings"))
                })?;
                parsed.push(
                    TensorRole::parse_token(token)
                        .map_err(|(violation, detail)| fail(violation.render(&name, &detail)))?,
                );
            }
            parsed
        }
        Some(value) => {
            let token = value
                .as_str()
                .ok_or_else(|| fail(format!("{name}: `tensor_role` must be a string or array")))?;
            vec![
                TensorRole::parse_token(token)
                    .map_err(|(violation, detail)| fail(violation.render(&name, &detail)))?,
            ]
        }
    };
    roles.sort_by_key(|role| role.as_str());
    roles.dedup();
    if matches!(
        class,
        ParameterClass::Norm | ParameterClass::Bias | ParameterClass::Auxiliary
    ) && !roles.is_empty()
    {
        return Err(fail(format!(
            "{name}: parameter_class {} must not carry a tensor_role",
            class.as_str()
        )));
    }
    let orientation = match object.get("orientation") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let token = value
                .as_str()
                .ok_or_else(|| fail(format!("{name}: `orientation` must be a string")))?;
            Some(
                WeightOrientation::parse(token)
                    .map_err(|_| fail(format!("{name}: unknown manifest orientation {token:?}")))?,
            )
        }
    };
    let index_axis = match object.get("index_axis") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let axis = value
                .as_u64()
                .ok_or_else(|| fail(format!("{name}: `index_axis` must be 0 or 1")))?;
            if axis > 1 {
                return Err(fail(format!(
                    "{name}: `index_axis` must be 0 or 1, found {axis}"
                )));
            }
            Some(axis as usize)
        }
    };
    if index_axis.is_some() && !roles.contains(&TensorRole::EmbeddingTable) {
        return Err(fail(format!(
            "{name}: `index_axis` is only meaningful with the embedding_table role"
        )));
    }
    if matches!(class, ParameterClass::Norm | ParameterClass::Bias) && orientation.is_some() {
        return Err(fail(format!(
            "{name}: parameter_class {} must not declare an orientation",
            class.as_str()
        )));
    }
    let layer = parse_layer(object, &name)?;
    let grouping = parse_grouping(object, &name)?;
    if grouping.is_some()
        && !matches!(
            class,
            ParameterClass::Matrix | ParameterClass::EmbeddingMatrix
        )
    {
        return Err(fail(format!(
            "{name}: only matrix-like parameters can carry a grouping"
        )));
    }
    let mut aliases = match object.get("aliases") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => {
            let items = value
                .as_array()
                .ok_or_else(|| fail(format!("{name}: `aliases` must be an array")))?;
            if items.len() > MAX_ALIASES {
                return Err(fail(format!(
                    "{name}: `aliases` exceeds {MAX_ALIASES} entries"
                )));
            }
            let mut parsed = Vec::new();
            for item in items {
                let alias = item
                    .as_str()
                    .filter(|text| !text.trim().is_empty())
                    .ok_or_else(|| fail(format!("{name}: aliases must be non-empty strings")))?;
                if alias.len() > MAX_TEXT {
                    return Err(fail(format!("{name}: alias exceeds {MAX_TEXT} bytes")));
                }
                parsed.push(alias.to_owned());
            }
            parsed.sort();
            parsed.dedup();
            parsed
        }
    };
    aliases.retain(|alias| alias != &name);
    let role_evidence = match object.get("role_evidence") {
        None | Some(Value::Null) => Vec::new(),
        Some(value) => {
            let items = value
                .as_array()
                .ok_or_else(|| fail(format!("{name}: `role_evidence` must be an array")))?;
            if items.len() > MAX_EVIDENCE {
                return Err(fail(format!(
                    "{name}: `role_evidence` exceeds {MAX_EVIDENCE} entries"
                )));
            }
            let mut parsed = Vec::new();
            for item in items {
                parsed.push(RoleEvidence::from_json(&name, item)?);
            }
            parsed
        }
    };
    Ok(Entry {
        name,
        aliases,
        shape,
        dtype,
        sha256,
        class,
        roles,
        orientation,
        index_axis,
        layer,
        grouping,
        role_evidence,
    })
}

fn validate_identity(entries: &[Entry], require_sha256: bool) -> Result<(), OrientationError> {
    let mut names: HashSet<&str> = HashSet::new();
    let mut aliases: HashMap<&str, &str> = HashMap::new();
    for entry in entries {
        if !names.insert(entry.name.as_str()) {
            return Err(fail(format!(
                "{}: architecture manifest declares the same tensor twice",
                entry.name
            )));
        }
        if require_sha256 && entry.sha256.is_none() {
            return Err(fail(format!(
                "{}: `sha256` is required when rules.require_sha256 is true",
                entry.name
            )));
        }
        for alias in &entry.aliases {
            if names.contains(alias.as_str()) || aliases.contains_key(alias.as_str()) {
                return Err(fail(format!(
                    "{}: alias {alias:?} is declared more than once",
                    entry.name
                )));
            }
            aliases.insert(alias.as_str(), entry.name.as_str());
        }
    }
    for entry in entries {
        for alias in &entry.aliases {
            if names.contains(alias.as_str()) {
                return Err(fail(format!(
                    "{}: alias {alias:?} names another manifest entry",
                    entry.name
                )));
            }
        }
    }
    // Duplicate payloads are two tensors with the same bytes. They are allowed
    // only when their structural slot differs; otherwise the manifest cannot
    // say which entry describes which array.
    let mut by_hash: HashMap<&str, Vec<&Entry>> = HashMap::new();
    for entry in entries {
        if let Some(hash) = entry.sha256.as_deref() {
            by_hash.entry(hash).or_default().push(entry);
        }
    }
    for (hash, group) in by_hash {
        if group.len() < 2 {
            continue;
        }
        let mut slots: HashSet<(Option<u64>, Option<&str>, Vec<u64>)> = HashSet::new();
        for entry in &group {
            let slot = (
                entry.layer.as_ref().map(|layer| layer.index),
                entry.layer.as_ref().map(|layer| layer.block.as_str()),
                entry.shape.clone(),
            );
            if !slots.insert(slot) {
                return Err(fail(format!(
                    "{hash}: duplicate payload appears twice in the same structural slot; identity is ambiguous"
                )));
            }
        }
    }
    Ok(())
}

fn validate_groupings(entries: &[Entry]) -> Result<(), OrientationError> {
    for entry in entries {
        let Some(grouping) = &entry.grouping else {
            continue;
        };
        if grouping.scheme != "hpsi_vq_v1" {
            return Err(fail(format!(
                "{}: unsupported grouping scheme {:?}",
                entry.name, grouping.scheme
            )));
        }
        if grouping.group_size != 8 {
            return Err(fail(format!(
                "{}: grouping.group_size must be 8",
                entry.name
            )));
        }
        if !(1..=4).contains(&grouping.codebook_count) {
            return Err(fail(format!(
                "{}: grouping.codebook_count must be 1..=4",
                entry.name
            )));
        }
        if grouping.codebook_shape != [grouping.codebook_count, 16, 8] {
            return Err(fail(format!(
                "{}: grouping.codebook_shape must be [{}, 16, 8]",
                entry.name, grouping.codebook_count
            )));
        }
        if grouping.selector_layout != "nibble_low_first" {
            return Err(fail(format!(
                "{}: grouping.selector_layout must be \"nibble_low_first\"",
                entry.name
            )));
        }
        if entry.shape.len() != 2 {
            return Err(fail(format!(
                "{}: quantized tensors must be rank 2",
                entry.name
            )));
        }
        let (rows, cols) = (entry.shape[0], entry.shape[1]);
        if cols % grouping.group_size != 0 {
            return Err(fail(format!(
                "{}: columns {cols} are not a multiple of the group size",
                entry.name
            )));
        }
        if !matches!(entry.dtype.as_str(), "F16" | "BF16" | "F32") {
            return Err(fail(format!(
                "{}: dtype {} is not eligible for VQ grouping",
                entry.name, entry.dtype
            )));
        }
        let expected = rows
            .checked_mul(cols / grouping.group_size)
            .and_then(|groups| groups.checked_mul(grouping.codebook_count))
            .ok_or_else(|| fail(format!("{}: selector count overflow", entry.name)))?;
        if grouping.selectors != expected {
            return Err(fail(format!(
                "{}: grouping declares {} selectors, the shape requires {expected}",
                entry.name, grouping.selectors
            )));
        }
    }
    Ok(())
}

struct LlamaConfig {
    hidden: u64,
    intermediate: u64,
    layers: u64,
    kv_dim: u64,
    vocab: u64,
    dtype: String,
}

fn llama_config(architecture: &Map<String, Value>) -> Result<LlamaConfig, OrientationError> {
    deny_unknown(
        architecture,
        &["class", "model_type", "config"],
        "manifest architecture",
    )?;
    let class = text(architecture, "class", "architecture.class")?;
    let model_type = text(architecture, "model_type", "architecture.model_type")?;
    if class != "LlamaForCausalLM" || model_type != "llama" {
        return Err(fail(format!(
            "unsupported architecture for the structural fingerprint: {class}/{model_type}; only LlamaForCausalLM/llama is implemented"
        )));
    }
    let config = as_object(
        architecture
            .get("config")
            .ok_or_else(|| fail("architecture.config is required"))?,
        "architecture.config",
    )?;
    let hidden = unsigned(config, "hidden_size", "architecture.config.hidden_size")?;
    let intermediate = unsigned(
        config,
        "intermediate_size",
        "architecture.config.intermediate_size",
    )?;
    let layers = unsigned(
        config,
        "num_hidden_layers",
        "architecture.config.num_hidden_layers",
    )?;
    if layers > 512 {
        return Err(fail("architecture.config.num_hidden_layers exceeds 512"));
    }
    let heads = unsigned(
        config,
        "num_attention_heads",
        "architecture.config.num_attention_heads",
    )?;
    let kv_heads = unsigned(
        config,
        "num_key_value_heads",
        "architecture.config.num_key_value_heads",
    )?;
    let vocab = unsigned(config, "vocab_size", "architecture.config.vocab_size")?;
    if hidden % heads != 0 {
        return Err(fail(
            "architecture.config.hidden_size is not divisible by num_attention_heads",
        ));
    }
    if kv_heads > heads {
        return Err(fail(
            "architecture.config.num_key_value_heads exceeds num_attention_heads",
        ));
    }
    if optional_bool(
        config,
        "attention_bias",
        "architecture.config.attention_bias",
    )? == Some(true)
        || optional_bool(config, "mlp_bias", "architecture.config.mlp_bias")? == Some(true)
    {
        return Err(fail(
            "unsupported fingerprint: models with attention or MLP bias are not implemented",
        ));
    }
    let tied = required_bool(
        config,
        "tie_word_embeddings",
        "architecture.config.tie_word_embeddings",
    )?;
    if !tied {
        return Err(fail(
            "unsupported fingerprint: untied output heads are not implemented",
        ));
    }
    let torch_dtype = config
        .get("torch_dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| fail("architecture.config.torch_dtype must be a string"))?;
    let dtype = match torch_dtype {
        "bfloat16" => "BF16",
        "float16" => "F16",
        "float32" => "F32",
        _ => {
            return Err(fail(format!(
                "unsupported architecture.config.torch_dtype {torch_dtype:?}"
            )));
        }
    };
    let head_dim = hidden / heads;
    Ok(LlamaConfig {
        hidden,
        intermediate,
        layers,
        kv_dim: head_dim * kv_heads,
        vocab,
        dtype: dtype.to_owned(),
    })
}

const MATRIX_BLOCKS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
const NORM_BLOCKS: [&str; 2] = ["input_layernorm", "post_attention_layernorm"];

fn expected_matrix_shape(block: &str, config: &LlamaConfig) -> Option<[u64; 2]> {
    match block {
        "self_attn.q_proj" | "self_attn.o_proj" => Some([config.hidden, config.hidden]),
        "self_attn.k_proj" | "self_attn.v_proj" => Some([config.kv_dim, config.hidden]),
        "mlp.gate_proj" | "mlp.up_proj" => Some([config.intermediate, config.hidden]),
        "mlp.down_proj" => Some([config.hidden, config.intermediate]),
        _ => None,
    }
}

fn validate_llama_fingerprint(
    entries: &[Entry],
    config: &LlamaConfig,
) -> Result<(), OrientationError> {
    let mut slots: HashSet<String> = HashSet::new();
    let mut embedding_seen = 0_usize;
    let mut final_norm_seen = 0_usize;
    for entry in entries {
        if entry.dtype != config.dtype {
            return Err(fail(format!(
                "{}: dtype {} does not match architecture.config.torch_dtype ({})",
                entry.name, entry.dtype, config.dtype
            )));
        }
        match entry.class {
            ParameterClass::EmbeddingMatrix => {
                embedding_seen += 1;
                if entry.shape != vec![config.vocab, config.hidden] {
                    return Err(fail(format!(
                        "{}: embedding shape {:?} is not [{}, {}]",
                        entry.name, entry.shape, config.vocab, config.hidden
                    )));
                }
                if !entry.roles.contains(&TensorRole::EmbeddingTable) {
                    return Err(fail(format!(
                        "{}: embedding_matrix must declare the embedding_table role",
                        entry.name
                    )));
                }
                if entry.index_axis != Some(0) {
                    return Err(fail(format!(
                        "{}: the Llama embedding indexes axis 0",
                        entry.name
                    )));
                }
                if !slots.insert("embed".to_owned()) {
                    return Err(fail(
                        "architecture manifest declares more than one embedding",
                    ));
                }
            }
            ParameterClass::Norm => {
                if entry.shape != vec![config.hidden] {
                    return Err(fail(format!(
                        "{}: norm shape {:?} is not [{}]",
                        entry.name, entry.shape, config.hidden
                    )));
                }
                match &entry.layer {
                    None => {
                        final_norm_seen += 1;
                        if !slots.insert("final_norm".to_owned()) {
                            return Err(fail(
                                "architecture manifest declares more than one final norm",
                            ));
                        }
                    }
                    Some(layer) => {
                        if !NORM_BLOCKS.contains(&layer.block.as_str()) {
                            return Err(fail(format!(
                                "{}: unknown norm block {:?}",
                                entry.name, layer.block
                            )));
                        }
                        if layer.index >= config.layers {
                            return Err(fail(format!(
                                "{}: layer index {} is outside 0..{}",
                                entry.name, layer.index, config.layers
                            )));
                        }
                        if !slots.insert(format!("{}:{}", layer.index, layer.block)) {
                            return Err(fail(format!(
                                "{}: duplicate structural slot {}:{}",
                                entry.name, layer.index, layer.block
                            )));
                        }
                    }
                }
            }
            ParameterClass::Matrix => {
                let layer = entry.layer.as_ref().ok_or_else(|| {
                    fail(format!(
                        "{}: matrix entries must declare their layer slot",
                        entry.name
                    ))
                })?;
                let expected = expected_matrix_shape(&layer.block, config).ok_or_else(|| {
                    fail(format!(
                        "{}: unknown matrix block {:?}",
                        entry.name, layer.block
                    ))
                })?;
                if layer.index >= config.layers {
                    return Err(fail(format!(
                        "{}: layer index {} is outside 0..{}",
                        entry.name, layer.index, config.layers
                    )));
                }
                if entry.shape != expected.to_vec() {
                    return Err(fail(format!(
                        "{}: shape {:?} does not match the [{}, {}] required by {}",
                        entry.name, entry.shape, expected[0], expected[1], layer.block
                    )));
                }
                if entry.orientation != Some(WeightOrientation::LinearOutIn) {
                    return Err(fail(format!(
                        "{}: Llama projections must declare linear_out_in",
                        entry.name
                    )));
                }
                if !slots.insert(format!("{}:{}", layer.index, layer.block)) {
                    return Err(fail(format!(
                        "{}: duplicate structural slot {}:{}",
                        entry.name, layer.index, layer.block
                    )));
                }
            }
            other => {
                return Err(fail(format!(
                    "{}: parameter_class {} is not part of the Llama fingerprint",
                    entry.name,
                    other.as_str()
                )));
            }
        }
    }
    if embedding_seen != 1 || final_norm_seen != 1 {
        return Err(fail(
            "architecture manifest must declare exactly one embedding and one final norm",
        ));
    }
    for index in 0..config.layers {
        for block in MATRIX_BLOCKS {
            let slot = format!("{index}:{block}");
            if !slots.contains(&slot) {
                return Err(fail(format!(
                    "architecture manifest is missing layer slot {slot}"
                )));
            }
        }
        for block in NORM_BLOCKS {
            let slot = format!("{index}:{block}");
            if !slots.contains(&slot) {
                return Err(fail(format!(
                    "architecture manifest is missing layer slot {slot}"
                )));
            }
        }
    }
    Ok(())
}

fn build_v1_facts(
    entries: &[Entry],
    model_type: &str,
) -> Result<ArchitectureFacts, OrientationError> {
    let mut tensors = Vec::new();
    for entry in entries {
        if entry.orientation.is_none() && entry.roles.is_empty() {
            continue;
        }
        let mut object = Map::new();
        object.insert("name".to_owned(), Value::String(entry.name.clone()));
        if let Some(orientation) = entry.orientation {
            object.insert(
                "weight_orientation".to_owned(),
                Value::String(orientation.as_str().to_owned()),
            );
        }
        if !entry.roles.is_empty() {
            object.insert(
                "tensor_role".to_owned(),
                Value::Array(
                    entry
                        .roles
                        .iter()
                        .map(|role| Value::String(role.as_str().to_owned()))
                        .collect(),
                ),
            );
        }
        if let Some(axis) = entry.index_axis {
            object.insert("index_axis".to_owned(), json!(axis));
        }
        if entry.shape.len() == 2 {
            object.insert(
                "source_shape".to_owned(),
                json!([entry.shape[0], entry.shape[1]]),
            );
        }
        if !entry.aliases.is_empty() {
            object.insert("aliases".to_owned(), json!(entry.aliases));
        }
        if !entry.role_evidence.is_empty() {
            let rows: Vec<Value> = entry
                .role_evidence
                .iter()
                .map(|evidence| {
                    json!({
                        "alias": evidence.alias,
                        "module": evidence.module,
                        "module_class": evidence.module_class,
                        "tensor_role": evidence.role.as_str(),
                        "weight_orientation": evidence.orientation.map(|item| item.as_str()),
                        "index_axis": evidence.index_axis,
                    })
                })
                .collect();
            object.insert("role_evidence".to_owned(), Value::Array(rows));
        }
        tensors.push(Value::Object(object));
    }
    let v1 = json!({
        "format": super::ARCHITECTURE_MANIFEST_FORMAT,
        "version": 1,
        "model_type": model_type,
        "tensors": tensors,
    });
    ArchitectureFacts::from_json(&v1.to_string())
}

pub(crate) fn facts_from_object(
    manifest: &Map<String, Value>,
) -> Result<ArchitectureFacts, OrientationError> {
    deny_unknown(
        manifest,
        &[
            "format",
            "version",
            "model",
            "architecture",
            "tensors",
            "rules",
            "provenance",
        ],
        "architecture manifest (version 2)",
    )?;

    let model = as_object(
        manifest
            .get("model")
            .ok_or_else(|| fail("architecture manifest lacks `model`"))?,
        "manifest.model",
    )?;
    deny_unknown(
        model,
        &["id", "revision", "license", "files"],
        "manifest.model",
    )?;
    let _model_id = text(model, "id", "manifest.model.id")?;
    let revision = text(model, "revision", "manifest.model.revision")?;
    if !is_revision(&revision) {
        return Err(fail(
            "manifest.model.revision must be a 40-character hexadecimal commit",
        ));
    }
    let _license = text(model, "license", "manifest.model.license")?;
    let files = model
        .get("files")
        .and_then(Value::as_array)
        .ok_or_else(|| fail("manifest.model.files must be an array"))?;
    if files.is_empty() || files.len() > MAX_FILES {
        return Err(fail(format!(
            "manifest.model.files must have 1..={MAX_FILES} entries"
        )));
    }
    for file in files {
        let file = as_object(file, "manifest.model.files[]")?;
        deny_unknown(file, &["path", "bytes", "sha256"], "manifest.model.files[]")?;
        let path = text(file, "path", "manifest.model.files[].path")?;
        validate_path(&path, "manifest.model.files[].path")?;
        let _bytes = unsigned(file, "bytes", "manifest.model.files[].bytes")?;
        let hash = text(file, "sha256", "manifest.model.files[].sha256")?;
        if !is_sha256(&hash) {
            return Err(fail(
                "manifest.model.files[].sha256 must be 64 hexadecimal characters",
            ));
        }
    }

    let architecture = as_object(
        manifest
            .get("architecture")
            .ok_or_else(|| fail("architecture manifest lacks `architecture`"))?,
        "manifest.architecture",
    )?;
    let config = llama_config(architecture)?;
    let model_type = text(architecture, "model_type", "architecture.model_type")?;

    let rules = as_object(
        manifest
            .get("rules")
            .ok_or_else(|| fail("architecture manifest lacks `rules`"))?,
        "manifest.rules",
    )?;
    deny_unknown(
        rules,
        &[
            "unknown_tensors",
            "require_sha256",
            "require_all_source_tensors",
        ],
        "manifest.rules",
    )?;
    let unknown_policy = text(rules, "unknown_tensors", "manifest.rules.unknown_tensors")?;
    let unknown_tensors = UnknownTensorPolicy::parse(&unknown_policy)
        .ok_or_else(|| fail("manifest.rules.unknown_tensors must be \"reject\" or \"report\""))?;
    let require_sha256 = required_bool(rules, "require_sha256", "manifest.rules.require_sha256")?;
    // Both remaining rules are kept, not read and dropped: they decide whether a
    // manifest applies to an artifact, and the audit applies them in
    // `check_manifest_rules`.
    let require_all_source_tensors = required_bool(
        rules,
        "require_all_source_tensors",
        "manifest.rules.require_all_source_tensors",
    )?;
    let declared_rules = ManifestRules {
        unknown_tensors,
        require_sha256,
        require_all_source_tensors,
    };

    let provenance = as_object(
        manifest
            .get("provenance")
            .ok_or_else(|| fail("architecture manifest lacks `provenance`"))?,
        "manifest.provenance",
    )?;
    deny_unknown(
        provenance,
        &["generator", "derived_from"],
        "manifest.provenance",
    )?;
    let _generator = text(provenance, "generator", "manifest.provenance.generator")?;
    let derived = provenance
        .get("derived_from")
        .and_then(Value::as_array)
        .ok_or_else(|| fail("manifest.provenance.derived_from must be an array"))?;
    if derived.is_empty() || derived.len() > MAX_DERIVED_FROM {
        return Err(fail(format!(
            "manifest.provenance.derived_from must have 1..={MAX_DERIVED_FROM} entries"
        )));
    }
    for item in derived {
        let token = item
            .as_str()
            .filter(|text| !text.trim().is_empty())
            .ok_or_else(|| {
                fail("manifest.provenance.derived_from entries must be non-empty strings")
            })?;
        if token.len() > MAX_TEXT {
            return Err(fail("manifest.provenance.derived_from entry is too long"));
        }
    }

    let raw_entries = manifest
        .get("tensors")
        .and_then(Value::as_array)
        .ok_or_else(|| fail("architecture manifest lacks a `tensors` array"))?;
    if raw_entries.is_empty() || raw_entries.len() > MAX_ENTRIES {
        return Err(fail(format!(
            "architecture manifest tensors must have 1..={MAX_ENTRIES} entries"
        )));
    }
    let mut entries = Vec::with_capacity(raw_entries.len());
    for item in raw_entries {
        entries.push(parse_entry(item)?);
    }
    validate_identity(&entries, require_sha256)?;
    validate_groupings(&entries)?;
    validate_llama_fingerprint(&entries, &config)?;
    let mut facts = build_v1_facts(&entries, &model_type)?;
    // The policy is versioned by the manifest, not by the container: a reader
    // that is handed a version 2 manifest applies the role-resolution rules of
    // version 2, and a version 1 manifest keeps the original reading.
    facts.role_policy = RoleResolutionPolicy::V2;
    facts.identity = ManifestIdentity {
        structural_fingerprint: true,
        // Identity by content, not by name or shape: every entry must declare a
        // payload hash. A manifest without them keeps the version 1 reading for
        // role substitution, because a name plus a shape cannot prove identity.
        payload_sha256: entries.iter().all(|entry| entry.sha256.is_some()),
    };
    facts.rules = Some(declared_rules);
    // Every entry the document describes, including the ones the audit reduces
    // away (a norm states neither an orientation nor a role). The rules apply to
    // the document, so they are checked against all of it.
    facts.entry_names = entries.iter().map(|entry| entry.name.clone()).collect();
    Ok(facts)
}
