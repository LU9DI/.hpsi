//! Fingerprint profiles: the closed table that turns a `config.json` into slots.
//!
//! Contract §5.1 registers exactly one profile, `hpsi-fp/gpt_neox/1`. Everything
//! it knows about GPT-NeoX came from measuring `EleutherAI/pythia-70m-deduped`
//! (P0-4J): 94 tensors, 6 of them byte-identical causal masks, two of them
//! independent embedding payloads, 37 biases in a configuration that declares no
//! bias flags. A profile is therefore a *measurement*, not an inference from the
//! architecture family, and D11 forbids extrapolating it to sizes nobody measured
//! — which is why the rotary envelope below is exact and not a formula.

use super::schema::{Class, DType, Failure, Fusion, LayerRef, MAX_LAYERS, Predicate};
use serde_json::Value;
use std::collections::HashMap;

pub const GPT_NEOX: &str = "hpsi-fp/gpt_neox/1";

/// Contract §7.3: the frozen reference vector, as F16 bytes.
///
/// Derivation, recorded as §7.3 requires: element `i` is `1 / 10000^(2i/16)` in
/// real arithmetic rounded to F16, for `i = 0..8`. sha256 of these bytes is
/// `bc1eefad23c5747bfeb45b2b15d8fd8b2c9b1680d8bb36d6d7eebbf673b3f7d0`.
/// Verification compares bytes to this constant; it never calls `pow`.
pub const ROPE_INV_FREQ_BASE: f64 = 10_000.0;
pub const ROPE_INV_FREQ_DIM: u64 = 16;
pub const ROPE_INV_FREQ_BYTES: [u8; 16] = [
    0x00, 0x3c, 0x0f, 0x35, 0x66, 0x2e, 0x0c, 0x28, 0x1f, 0x21, 0x7a, 0x1a, 0x19, 0x14, 0x2e, 0x0d,
];

#[derive(Debug, Clone, PartialEq)]
pub struct Slot {
    /// Stable identity used in diagnostics and in the slot enumeration.
    pub key: String,
    pub name: String,
    pub class: Class,
    pub shape: Vec<u64>,
    pub dtype: DType,
    pub tensor_role: Vec<String>,
    pub index_axis: Option<u8>,
    pub layer: Option<LayerRef>,
    pub fusion: Option<Fusion>,
    pub norm_component: Option<String>,
    pub shared_group: Option<String>,
    pub predicate: Option<Predicate>,
}

#[derive(Debug, Clone)]
pub struct Profile {
    pub id: String,
    pub class: String,
    pub model_type: String,
    pub tie_word_embeddings: bool,
    /// Sorted by `name` in byte order, which is the order slots are compared in.
    pub slots: Vec<Slot>,
    /// Names the profile requires to be declared absent, with the reason.
    pub absent: Vec<(String, String)>,
    /// The closed set of configuration keys this profile consumes.
    pub config_keys: Vec<&'static str>,
}

pub const CONSUMED_KEYS: &[&str] = &[
    "architectures",
    "hidden_size",
    "intermediate_size",
    "max_position_embeddings",
    "model_type",
    "num_attention_heads",
    "num_hidden_layers",
    "rotary_emb_base",
    "rotary_pct",
    "tie_word_embeddings",
    "vocab_size",
];

fn config_key(name: &str, detail: impl AsRef<str>) -> Failure {
    Failure::new(
        "v3.profile.config_key",
        name.to_owned(),
        format!("`config.{name}`: {}", detail.as_ref()),
    )
}

fn integer(config: &Value, key: &str) -> Result<u64, Failure> {
    let Some(value) = config.get(key) else {
        return Err(config_key(key, "missing"));
    };
    value
        .as_u64()
        .filter(|number| *number > 0)
        .ok_or_else(|| config_key(key, "must be a positive integer"))
}

fn number(config: &Value, key: &str) -> Result<f64, Failure> {
    let Some(value) = config.get(key) else {
        return Err(config_key(key, "missing"));
    };
    value
        .as_f64()
        .filter(|number| number.is_finite())
        .ok_or_else(|| config_key(key, "must be a finite number"))
}

fn string(config: &Value, key: &str) -> Result<String, Failure> {
    let Some(value) = config.get(key) else {
        return Err(config_key(key, "missing"));
    };
    value
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| config_key(key, "must be a string"))
}

fn boolean(config: &Value, key: &str) -> Result<bool, Failure> {
    let Some(value) = config.get(key) else {
        return Err(config_key(key, "missing"));
    };
    value
        .as_bool()
        .ok_or_else(|| config_key(key, "must be a boolean"))
}

/// Derive the profile for a document's embedded configuration object.
pub fn resolve(fingerprint: &str, config: &Value) -> Result<Profile, Failure> {
    match fingerprint {
        GPT_NEOX => gpt_neox(config),
        other => Err(Failure::new(
            "v3.profile.not_registered",
            "",
            format!("fingerprint `{other}` is not registered"),
        )),
    }
}

fn gpt_neox(config: &Value) -> Result<Profile, Failure> {
    if !config.is_object() {
        return Err(config_key("(root)", "must be an object"));
    }
    for key in CONSUMED_KEYS {
        if config.get(key).is_none() {
            return Err(config_key(key, "missing"));
        }
    }

    let architectures = config
        .get("architectures")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .ok_or_else(|| config_key("architectures", "must be a non-empty array of strings"))?;
    let class = architectures[0]
        .as_str()
        .ok_or_else(|| config_key("architectures", "must be a non-empty array of strings"))?
        .to_owned();
    let model_type = string(config, "model_type")?;
    let hidden = integer(config, "hidden_size")?;
    let heads = integer(config, "num_attention_heads")?;
    let intermediate = integer(config, "intermediate_size")?;
    let layers = integer(config, "num_hidden_layers")?;
    let positions = integer(config, "max_position_embeddings")?;
    let vocab = integer(config, "vocab_size")?;
    let rotary_pct = number(config, "rotary_pct")?;
    let rotary_base = number(config, "rotary_emb_base")?;
    let tie_word_embeddings = boolean(config, "tie_word_embeddings")?;

    if layers > MAX_LAYERS {
        return Err(config_key(
            "num_hidden_layers",
            format!("is {layers}, allowed range is 1..={MAX_LAYERS}"),
        ));
    }
    if hidden % heads != 0 {
        return Err(config_key(
            "num_attention_heads",
            format!("does not divide `hidden_size` ({hidden})"),
        ));
    }
    if !(rotary_pct > 0.0 && rotary_pct <= 1.0) {
        return Err(config_key(
            "rotary_pct",
            format!("is {rotary_pct}, allowed range is (0, 1]"),
        ));
    }
    let head_dim = hidden / heads;
    let rotary_dim = head_dim as f64 * rotary_pct;
    if rotary_dim.fract() != 0.0 {
        return Err(config_key(
            "rotary_pct",
            format!("derives a fractional rotary dimension from head_dim {head_dim}"),
        ));
    }
    let rotary_dim = rotary_dim as u64;
    if rotary_dim < 2 || rotary_dim % 2 != 0 {
        return Err(config_key(
            "rotary_pct",
            format!("derives rotary dimension {rotary_dim}, expected an even integer ≥ 2"),
        ));
    }
    if rotary_dim != ROPE_INV_FREQ_DIM {
        return Err(config_key(
            "rotary_pct",
            format!(
                "derives rotary dimension {rotary_dim}; this profile registers only {ROPE_INV_FREQ_DIM}"
            ),
        ));
    }
    if rotary_base != ROPE_INV_FREQ_BASE {
        return Err(config_key(
            "rotary_emb_base",
            format!("is {rotary_base}; this profile registers only {ROPE_INV_FREQ_BASE}"),
        ));
    }

    let mut slots = Vec::new();
    slots.push(Slot {
        key: "input_embedding".to_owned(),
        name: "gpt_neox.embed_in.weight".to_owned(),
        class: Class::EmbeddingMatrix,
        shape: vec![vocab, hidden],
        dtype: DType::F16,
        tensor_role: vec!["embedding_table".to_owned()],
        index_axis: Some(0),
        layer: None,
        fusion: None,
        norm_component: None,
        shared_group: None,
        predicate: None,
    });
    if !tie_word_embeddings {
        slots.push(Slot {
            key: "output_head".to_owned(),
            name: "embed_out.weight".to_owned(),
            class: Class::EmbeddingMatrix,
            shape: vec![vocab, hidden],
            dtype: DType::F16,
            tensor_role: vec!["output_embedding".to_owned()],
            index_axis: Some(0),
            layer: None,
            fusion: None,
            norm_component: None,
            shared_group: None,
            predicate: None,
        });
    }
    slots.push(Slot {
        key: "final_norm.weight".to_owned(),
        name: "gpt_neox.final_layer_norm.weight".to_owned(),
        class: Class::Norm,
        shape: vec![hidden],
        dtype: DType::F16,
        tensor_role: Vec::new(),
        index_axis: None,
        layer: None,
        fusion: None,
        norm_component: Some("weight".to_owned()),
        shared_group: None,
        predicate: None,
    });
    slots.push(Slot {
        key: "final_norm.bias".to_owned(),
        name: "gpt_neox.final_layer_norm.bias".to_owned(),
        class: Class::Norm,
        shape: vec![hidden],
        dtype: DType::F16,
        tensor_role: Vec::new(),
        index_axis: None,
        layer: None,
        fusion: None,
        norm_component: Some("bias".to_owned()),
        shared_group: None,
        predicate: None,
    });

    for index in 0..layers {
        let base = format!("gpt_neox.layers.{index}");
        let block = |name: &str| LayerRef {
            index,
            block: name.to_owned(),
        };
        let fused = || Fusion {
            components: vec!["query".to_owned(), "key".to_owned(), "value".to_owned()],
            axis: 0,
            splits: vec![hidden, hidden, hidden],
        };
        let plain = |key: String, name: String, class: Class, shape: Vec<u64>| Slot {
            key,
            name,
            class,
            shape,
            dtype: DType::F16,
            tensor_role: Vec::new(),
            index_axis: None,
            layer: None,
            fusion: None,
            norm_component: None,
            shared_group: None,
            predicate: None,
        };

        slots.push(Slot {
            fusion: Some(fused()),
            layer: Some(block("self_attn.qkv")),
            ..plain(
                format!("{index}:self_attn.qkv.weight"),
                format!("{base}.attention.query_key_value.weight"),
                Class::Matrix,
                vec![3 * hidden, hidden],
            )
        });
        slots.push(Slot {
            fusion: Some(fused()),
            layer: Some(block("self_attn.qkv")),
            ..plain(
                format!("{index}:self_attn.qkv.bias"),
                format!("{base}.attention.query_key_value.bias"),
                Class::Bias,
                vec![3 * hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("self_attn.o_proj")),
            ..plain(
                format!("{index}:self_attn.o_proj"),
                format!("{base}.attention.dense.weight"),
                Class::Matrix,
                vec![hidden, hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("self_attn.o_proj")),
            ..plain(
                format!("{index}:self_attn.o_proj.bias"),
                format!("{base}.attention.dense.bias"),
                Class::Bias,
                vec![hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("mlp.up_proj")),
            ..plain(
                format!("{index}:mlp.up_proj"),
                format!("{base}.mlp.dense_h_to_4h.weight"),
                Class::Matrix,
                vec![intermediate, hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("mlp.up_proj")),
            ..plain(
                format!("{index}:mlp.up_proj.bias"),
                format!("{base}.mlp.dense_h_to_4h.bias"),
                Class::Bias,
                vec![intermediate],
            )
        });
        slots.push(Slot {
            layer: Some(block("mlp.down_proj")),
            ..plain(
                format!("{index}:mlp.down_proj"),
                format!("{base}.mlp.dense_4h_to_h.weight"),
                Class::Matrix,
                vec![hidden, intermediate],
            )
        });
        slots.push(Slot {
            layer: Some(block("mlp.down_proj")),
            ..plain(
                format!("{index}:mlp.down_proj.bias"),
                format!("{base}.mlp.dense_4h_to_h.bias"),
                Class::Bias,
                vec![hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("input_layernorm")),
            norm_component: Some("weight".to_owned()),
            ..plain(
                format!("{index}:input_layernorm.weight"),
                format!("{base}.input_layernorm.weight"),
                Class::Norm,
                vec![hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("input_layernorm")),
            norm_component: Some("bias".to_owned()),
            ..plain(
                format!("{index}:input_layernorm.bias"),
                format!("{base}.input_layernorm.bias"),
                Class::Norm,
                vec![hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("post_attention_layernorm")),
            norm_component: Some("weight".to_owned()),
            ..plain(
                format!("{index}:post_attention_layernorm.weight"),
                format!("{base}.post_attention_layernorm.weight"),
                Class::Norm,
                vec![hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("post_attention_layernorm")),
            norm_component: Some("bias".to_owned()),
            ..plain(
                format!("{index}:post_attention_layernorm.bias"),
                format!("{base}.post_attention_layernorm.bias"),
                Class::Norm,
                vec![hidden],
            )
        });
        slots.push(Slot {
            layer: Some(block("attention.causal_mask")),
            shared_group: Some("causal_mask".to_owned()),
            predicate: Some(Predicate {
                kind: "causal_mask_tril".to_owned(),
                base: None,
                dim: None,
            }),
            ..plain(
                format!("{index}:causal_mask"),
                format!("{base}.attention.bias"),
                Class::Mask,
                vec![1, 1, positions, positions],
            )
        });
        let mask_index = slots.len() - 1;
        slots[mask_index].dtype = DType::U8;
        slots.push(Slot {
            layer: Some(block("attention.masked_bias")),
            predicate: Some(Predicate {
                kind: "negative_infinity_scalar".to_owned(),
                base: None,
                dim: None,
            }),
            ..plain(
                format!("{index}:masked_bias"),
                format!("{base}.attention.masked_bias"),
                Class::Constant,
                Vec::new(),
            )
        });
        slots.push(Slot {
            layer: Some(block("attention.rotary_inv_freq")),
            predicate: Some(Predicate {
                kind: "rope_inv_freq".to_owned(),
                base: Some(ROPE_INV_FREQ_BASE),
                dim: Some(ROPE_INV_FREQ_DIM),
            }),
            ..plain(
                format!("{index}:inv_freq"),
                format!("{base}.attention.rotary_emb.inv_freq"),
                Class::Constant,
                vec![ROPE_INV_FREQ_DIM / 2],
            )
        });
    }

    slots.sort_by(|left, right| left.name.as_bytes().cmp(right.name.as_bytes()));
    let mut names: HashMap<&str, usize> = HashMap::new();
    for slot in &slots {
        *names.entry(slot.name.as_str()).or_default() += 1;
    }
    debug_assert!(names.values().all(|count| *count == 1));

    let absent = if tie_word_embeddings {
        vec![("embed_out.weight".to_owned(), "tied_embedding".to_owned())]
    } else {
        Vec::new()
    };

    Ok(Profile {
        id: GPT_NEOX.to_owned(),
        class,
        model_type,
        tie_word_embeddings,
        slots,
        absent,
        config_keys: CONSUMED_KEYS.to_vec(),
    })
}

/// Compare the document's declared config identity with a provided file (§3.3).
///
/// The comparison is over parsed values, key by key, for the closed set the
/// profile consumes: integers by exact equality, booleans by equality, strings by
/// bytes, fractional numbers by their IEEE-754 bit pattern. Re-serializing the
/// text is forbidden by the contract, and this function never does it.
pub fn compare_config(
    embedded: &Value,
    file: &Value,
    keys: &[&'static str],
) -> Result<(), Failure> {
    for key in keys {
        let left = embedded.get(*key);
        let right = file.get(*key);
        let same = match (left, right) {
            (Some(Value::Number(left)), Some(Value::Number(right))) => {
                if left.is_i64() || left.is_u64() {
                    left.as_u64() == right.as_u64() && left.as_i64() == right.as_i64()
                } else {
                    left.as_f64().map(f64::to_bits) == right.as_f64().map(f64::to_bits)
                }
            }
            (Some(Value::String(left)), Some(Value::String(right))) => left == right,
            (Some(Value::Bool(left)), Some(Value::Bool(right))) => left == right,
            (Some(Value::Array(left)), Some(Value::Array(right))) => left == right,
            (None, None) => true,
            _ => false,
        };
        if !same {
            return Err(Failure::new(
                "v3.source.sha256_mismatch",
                (*key).to_owned(),
                format!("`config.{key}` differs between the document and the configuration file"),
            ));
        }
    }
    Ok(())
}
