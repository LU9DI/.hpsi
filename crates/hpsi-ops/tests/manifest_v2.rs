use hpsi_ops::{ArchitectureFacts, TensorRole, WeightOrientation};
use serde_json::{Value, json};

const SMOLLM2: &str =
    include_str!("../../../tests/fixtures/smollm2-135m-instruct.manifest.v2.json");

fn fixture() -> Value {
    serde_json::from_str(SMOLLM2).expect("fixture must be valid JSON")
}

#[test]
fn smollm2_manifest_v2_parses_with_structural_expectations() {
    let facts = ArchitectureFacts::from_json(SMOLLM2).expect("SmolLM2 v2 manifest must parse");
    assert_eq!(facts.model_type.as_deref(), Some("llama"));
    // The 61 norms carry no orientation or role, so they do not produce
    // architecture expectations; the 211 matrices do.
    // 210 projections plus the role-only embedding expectation.
    assert_eq!(facts.expectations.len(), 211);
    let matrices: Vec<_> = facts
        .expectations
        .iter()
        .filter(|item| item.roles == vec![TensorRole::LinearProjection])
        .collect();
    assert_eq!(matrices.len(), 210);
    assert!(
        matrices
            .iter()
            .all(|item| item.orientation == Some(WeightOrientation::LinearOutIn))
    );
    let q = facts
        .expectation("model.layers.7.self_attn.q_proj.weight")
        .expect("q projection");
    assert_eq!(q.source_shape, Some([576, 576]));
    let embedding = facts
        .expectation("model.embed_tokens.weight")
        .expect("embedding");
    assert_eq!(embedding.roles, vec![TensorRole::EmbeddingTable]);
    assert_eq!(embedding.index_axis, Some(0));
    assert_eq!(embedding.source_shape, Some([49_152, 576]));
}

fn mutated(edit: impl FnOnce(&mut Value)) -> String {
    let mut value = fixture();
    edit(&mut value);
    value.to_string()
}

fn error_of(text: &str) -> String {
    ArchitectureFacts::from_json(text)
        .expect_err("manifest must be rejected")
        .0
}

#[test]
fn version_two_rejects_duplicate_names() {
    let text = mutated(|value| {
        let entries = value["tensors"].as_array_mut().expect("tensors");
        let mut duplicate = entries[0].clone();
        duplicate["name"] = json!("model.layers.0.input_layernorm.weight");
        entries.push(duplicate);
    });
    assert!(error_of(&text).contains("declares the same tensor twice"));
}

#[test]
fn version_two_rejects_malformed_hashes() {
    let text = mutated(|value| {
        value["tensors"][0]["sha256"] = json!("abc");
    });
    assert!(error_of(&text).contains("64 hexadecimal"));
    let text = mutated(|value| {
        value["model"]["files"][0]["sha256"] = json!("zz");
    });
    assert!(error_of(&text).contains("64 hexadecimal"));
    let text = mutated(|value| {
        value["model"]["revision"] = json!("main");
    });
    assert!(error_of(&text).contains("40-character hexadecimal"));
}

#[test]
fn version_two_rejects_unknown_critical_fields() {
    let text = mutated(|value| {
        value["mystery"] = json!(1);
    });
    assert!(error_of(&text).contains("unknown field"));
    let text = mutated(|value| {
        value["tensors"][0]["extra_claim"] = json!(true);
    });
    assert!(error_of(&text).contains("unknown field"));
    let text = mutated(|value| {
        value["rules"]["allow_anything"] = json!(true);
    });
    assert!(error_of(&text).contains("unknown field"));
}

#[test]
fn version_two_rejects_transposed_or_wrong_shapes() {
    // A transposed rectangular projection whose grouping is made consistent
    // with the transposed shape must still fail on the structural fingerprint.
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.0.self_attn.k_proj.weight") {
                entry["shape"] = json!([576, 192]);
                entry["grouping"]["selectors"] = json!(576 * 24);
            }
        }
    });
    assert!(error_of(&text).contains("does not match"));
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.0.mlp.down_proj.weight") {
                entry["shape"] = json!([1536, 576]);
            }
        }
    });
    assert!(error_of(&text).contains("does not match"));
}

#[test]
fn version_two_rejects_missing_or_extra_slots() {
    let text = mutated(|value| {
        let entries = value["tensors"].as_array_mut().expect("tensors");
        let position = entries
            .iter()
            .position(|entry| {
                entry["name"] == json!("model.layers.3.post_attention_layernorm.weight")
            })
            .expect("layer norm");
        entries.remove(position);
    });
    assert!(error_of(&text).contains("missing layer slot 3:post_attention_layernorm"));
    let text = mutated(|value| {
        value["tensors"]
            .as_array_mut()
            .expect("tensors")
            .push(json!({
                "name": "model.layers.0.extra.weight",
                "shape": [576, 576],
                "dtype": "BF16",
                "sha256": "0".repeat(64),
                "parameter_class": "matrix",
                "tensor_role": ["linear_projection"],
                "orientation": "linear_out_in",
                "layer": {"index": 0, "block": "self_attn.unknown_proj"}
            }));
    });
    assert!(error_of(&text).contains("unknown matrix block"));
}

#[test]
fn version_two_rejects_grouping_that_disagrees_with_the_shape() {
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.2.self_attn.v_proj.weight") {
                let selectors = entry["grouping"]["selectors"].as_u64().expect("selectors");
                entry["grouping"]["selectors"] = json!(selectors - 1);
            }
        }
    });
    assert!(error_of(&text).contains("selectors"));
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.2.self_attn.v_proj.weight") {
                entry["dtype"] = json!("I8");
            }
        }
    });
    assert!(error_of(&text).contains("not eligible for VQ"));
}

#[test]
fn version_two_rejects_identity_and_class_conflicts() {
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.1.input_layernorm.weight") {
                entry["tensor_role"] = json!(["linear_projection"]);
            }
        }
    });
    assert!(error_of(&text).contains("must not carry a tensor_role"));
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.1.input_layernorm.weight") {
                entry["orientation"] = json!("linear_out_in");
            }
        }
    });
    assert!(error_of(&text).contains("must not declare an orientation"));
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.1.input_layernorm.weight") {
                entry["parameter_class"] = json!("mystery");
            }
        }
    });
    assert!(error_of(&text).contains("unknown parameter_class"));
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.embed_tokens.weight") {
                entry["index_axis"] = Value::Null;
            }
        }
    });
    assert!(error_of(&text).contains("embedding indexes axis 0"));
}

#[test]
fn version_two_rejects_alias_collisions() {
    let text = mutated(|value| {
        for entry in value["tensors"].as_array_mut().expect("tensors") {
            if entry["name"] == json!("model.layers.0.mlp.up_proj.weight") {
                entry["aliases"] = json!(["model.layers.0.mlp.gate_proj.weight"]);
            }
        }
    });
    assert!(error_of(&text).contains("declared more than once"));
}

#[test]
fn version_two_rejects_unsupported_architectures() {
    let text = mutated(|value| {
        value["architecture"]["model_type"] = json!("gpt2");
        value["architecture"]["class"] = json!("GPT2LMHeadModel");
    });
    assert!(error_of(&text).contains("unsupported architecture"));
    let text = mutated(|value| {
        value["architecture"]["config"]["tie_word_embeddings"] = json!(false);
    });
    assert!(error_of(&text).contains("untied output heads"));
}

#[test]
fn version_one_manifests_keep_working_and_still_reject_duplicates() {
    let v1 = json!({
        "format": "hpsi-architecture-manifest",
        "version": 1,
        "model_type": "fixture",
        "tensors": [
            {"name": "a.weight", "weight_orientation": "linear_out_in"},
            {"name": "b.weight", "tensor_role": "embedding_table", "index_axis": 0}
        ]
    });
    let facts = ArchitectureFacts::from_json(&v1.to_string()).expect("v1 must still parse");
    assert_eq!(facts.expectations.len(), 2);
    let mut duplicate = v1.clone();
    duplicate["tensors"]
        .as_array_mut()
        .expect("tensors")
        .push(json!({"name": "a.weight", "weight_orientation": "linear_out_in"}));
    let error = ArchitectureFacts::from_json(&duplicate.to_string())
        .expect_err("v1 duplicates must be rejected");
    assert!(error.0.contains("declares the same tensor twice"));
}
