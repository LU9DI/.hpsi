#![no_main]

//! Exercises the metadata contract rules of `hpsi-ops` directly: architecture
//! manifest parsing and the layout/role rule table, for both the container-entry
//! and manifest contexts.
//!
//! The input is arbitrary JSON. No container is opened here; this target reaches
//! `validate_entry_layout` with field combinations an attacker cannot always
//! express through a container, so the rule table is checked for panics
//! independently of the reader's structural validation.

use hpsi_ops::{
    ArchitectureFacts, EntryLayout, LayoutContext, TensorRole, WeightOrientation,
    validate_entry_layout,
};
use libfuzzer_sys::fuzz_target;
use serde_json::Value;

const MAX_INPUT: usize = 256 * 1024;
const MAX_DIMENSION: u64 = 1 << 20;

fn u64_field(object: &serde_json::Map<String, Value>, key: &str) -> Option<u64> {
    object
        .get(key)
        .and_then(Value::as_u64)
        .map(|v| v.min(MAX_DIMENSION))
}

fn shape_field(object: &serde_json::Map<String, Value>, key: &str) -> Vec<u64> {
    object
        .get(key)
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .take(4)
                .map(|item| item.as_u64().unwrap_or(0).min(MAX_DIMENSION))
                .collect()
        })
        .unwrap_or_default()
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT {
        return;
    }
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let _ = ArchitectureFacts::from_json(text);

    let Ok(value) = serde_json::from_str::<Value>(text) else {
        return;
    };
    let Some(object) = value.as_object() else {
        return;
    };
    let orientation = match object.get("weight_orientation").and_then(Value::as_str) {
        Some("linear_out_in") => Some(WeightOrientation::LinearOutIn),
        Some("conv1d_in_out") => Some(WeightOrientation::Conv1DInOut),
        _ => None,
    };
    let role = object
        .get("tensor_role")
        .and_then(Value::as_str)
        .and_then(|token| TensorRole::parse(token).ok());
    let index_axis = object
        .get("index_axis")
        .and_then(Value::as_u64)
        .filter(|axis| *axis <= 3)
        .map(|axis| axis as usize);
    let logical_shape = object
        .get("logical_shape")
        .and_then(Value::as_array)
        .filter(|items| items.len() == 2)
        .map(|items| {
            [
                items[0].as_u64().unwrap_or(0).min(MAX_DIMENSION),
                items[1].as_u64().unwrap_or(0).min(MAX_DIMENSION),
            ]
        });
    for context in [LayoutContext::SourceEntry, LayoutContext::Manifest] {
        let layout = EntryLayout {
            source_shape: shape_field(object, "source_shape"),
            orientation,
            logical_shape,
            role,
            index_axis,
            context,
            quantized: object
                .get("disposition")
                .and_then(Value::as_str)
                .is_some_and(|value| value == "quantize_vq"),
            codebook_count: u64_field(object, "codebook_count").unwrap_or(0).min(8),
            stored_index_bytes: u64_field(object, "stored_index_bytes").unwrap_or(0),
            calibrated: object.get("calibration").is_some(),
        };
        let _ = validate_entry_layout(&layout);
    }
});
