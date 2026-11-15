"""Tests for the versioned architectural-manifest generator (P0-4H).

The generator turns a Safetensors file plus the model configuration into the
version-2 manifest the auditors consume. These tests pin the properties that make
the artifact reviewable: identical inputs produce identical bytes, the field order
and tensor order are canonical, the environment and the current directory do not
leak into the output, invalid inputs are refused by name, and the committed
SmolLM2 fixture is reproduced byte for byte when the same data is supplied.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import architecture_manifest_from_safetensors as gen  # noqa: E402
import audit_hpsi_container as hpsi  # noqa: E402

GENERATOR_SCRIPT = REPO_ROOT / "tools" / "architecture_manifest_from_safetensors.py"
SMOLLM2_MANIFEST = (
    REPO_ROOT / "tests" / "fixtures" / "smollm2-135m-instruct.manifest.v2.json"
)
SMOLLM2_FIXTURE_SHA256 = "e324854dad56f9b62bed516aa8afe91f70837f86ac0894506685b52010b659da"
SMOLLM2_SNAPSHOT = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "Temp" / "hpsi-p04d-smollm2"
)
SMOLLM2_SOURCE = SMOLLM2_SNAPSHOT / "model.safetensors"

# --------------------------------------------------------------- synthetic model

# hidden=8, 2 heads (head_dim 4), 1 KV head (kv_dim 4), intermediate=16, vocab=4.
_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "attention_bias": False,
    "hidden_size": 8,
    "intermediate_size": 16,
    "mlp_bias": False,
    "model_type": "llama",
    "num_attention_heads": 2,
    "num_hidden_layers": 1,
    "num_key_value_heads": 1,
    "rms_norm_eps": 1e-05,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "vocab_size": 4,
}

_TENSORS = {
    "model.embed_tokens.weight": (4, 8),
    "model.layers.0.self_attn.q_proj.weight": (8, 8),
    "model.layers.0.self_attn.k_proj.weight": (4, 8),
    "model.layers.0.self_attn.v_proj.weight": (4, 8),
    "model.layers.0.self_attn.o_proj.weight": (8, 8),
    "model.layers.0.mlp.gate_proj.weight": (16, 8),
    "model.layers.0.mlp.up_proj.weight": (16, 8),
    "model.layers.0.mlp.down_proj.weight": (8, 16),
    "model.layers.0.input_layernorm.weight": (8,),
    "model.layers.0.post_attention_layernorm.weight": (8,),
    "model.norm.weight": (8,),
}

IDENTITY = {
    "model_id": "fixture/tiny-llama",
    "revision": "a" * 40,
    "license": "apache-2.0",
}


def write_safetensors(
    path: Path, tensors: dict[str, tuple[int, ...]], *, reverse_header: bool = False
) -> Path:
    """Write a minimal BF16 Safetensors file whose payloads are deterministic."""
    names = list(tensors)
    if reverse_header:
        names.reverse()
    header: dict[str, dict] = {}
    offset = 0
    payload = bytearray()
    for name in names:
        shape = tensors[name]
        elements = 1
        for dimension in shape:
            elements *= dimension
        size = elements * 2
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [offset, offset + size],
        }
        # Content derived from the name, not from the position: reordering the
        # header must not change any tensor's bytes (only their offsets).
        filler = hashlib.sha256(name.encode("utf-8")).digest()
        payload.extend((filler * (size // len(filler) + 1))[:size])
        offset += size
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))
    return path


def write_config(path: Path, **overrides) -> Path:
    config = dict(_CONFIG)
    config.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


def make_model(directory: Path, **config_overrides) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    source = write_safetensors(directory / "model.safetensors", _TENSORS)
    config = write_config(directory / "config.json", **config_overrides)
    return source, config


def run_cli(*arguments: str, cwd: Path | None = None, env: dict[str, str] | None = None):
    return subprocess.run(
        [sys.executable, str(GENERATOR_SCRIPT), *arguments],
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
    )


def generate_document(directory: Path, **config_overrides):
    source, config = make_model(directory, **config_overrides)
    document, payload = gen.generate(
        safetensors=source, config_path=config, **IDENTITY
    )
    return document, payload


# ------------------------------------------------------------ determinism (A-D)


def test_two_runs_in_different_directories_are_byte_identical(tmp_path):
    source, config = make_model(tmp_path / "model")
    first = tmp_path / "out-a"
    second = tmp_path / "out-b"
    first.mkdir()
    second.mkdir()
    common = (
        "--safetensors",
        str(source),
        "--config",
        str(config),
        "--model-id",
        IDENTITY["model_id"],
        "--revision",
        IDENTITY["revision"],
        "--license",
        IDENTITY["license"],
    )
    first_run = run_cli(*common, "--output", "manifest.json", cwd=first)
    second_run = run_cli(*common, "--output", "manifest.json", cwd=second)
    assert first_run.returncode == 0, first_run.stderr
    assert second_run.returncode == 0, second_run.stderr
    first_bytes = (first / "manifest.json").read_bytes()
    second_bytes = (second / "manifest.json").read_bytes()
    assert first_bytes == second_bytes
    assert hashlib.sha256(first_bytes).hexdigest() == hashlib.sha256(second_bytes).hexdigest()


def test_the_current_directory_and_hash_seed_do_not_reach_the_output(tmp_path):
    source, config = make_model(tmp_path / "model")
    outputs = []
    for seed in ("0", "1", "12345"):
        output = tmp_path / f"seed-{seed}.json"
        environment = {
            "PYTHONHASHSEED": seed,
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""),
        }
        completed = run_cli(
            "--safetensors",
            str(source),
            "--config",
            str(config),
            "--model-id",
            IDENTITY["model_id"],
            "--revision",
            IDENTITY["revision"],
            "--license",
            IDENTITY["license"],
            "--output",
            str(output),
            cwd=tmp_path,
            env=environment,
        )
        assert completed.returncode == 0, completed.stderr
        outputs.append(output.read_bytes())
    assert outputs[0] == outputs[1] == outputs[2]


def test_output_is_canonical_and_carries_no_local_path(tmp_path):
    document, payload = generate_document(tmp_path)
    # One space per level, ASCII escapes, LF only, no trailing newline.
    assert payload == json.dumps(json.loads(payload), indent=1).encode("utf-8")
    assert payload.startswith(b'{\n "format": "hpsi-architecture-manifest",\n "version": 2,\n')
    assert b"\r" not in payload
    assert not payload.endswith(b"\n")
    assert str(tmp_path).replace("\\", "/") not in payload.decode("utf-8")
    assert str(tmp_path) not in payload.decode("utf-8")
    # Fixed key order at the top and inside every entry.
    assert list(document) == [
        "format",
        "version",
        "model",
        "architecture",
        "rules",
        "provenance",
        "tensors",
    ]
    assert [entry["name"] for entry in document["tensors"]] == sorted(_TENSORS)
    for entry in document["tensors"]:
        expected = [
            "name",
            "aliases",
            "shape",
            "dtype",
            "sha256",
            "parameter_class",
            "tensor_role",
            "orientation",
        ]
        expected += ["index_axis"] if entry["parameter_class"] == "embedding_matrix" else []
        expected += ["layer"] if "layer" in entry else []
        expected += ["grouping"]
        assert list(entry) == expected, entry["name"]
    # The recorded source path is the relative name, never a host path.
    assert document["model"]["files"][0]["path"] == "model.safetensors"


def test_header_order_does_not_change_the_tensor_entries(tmp_path):
    forward = write_safetensors(tmp_path / "forward" / "model.safetensors", _TENSORS)
    reversed_source = write_safetensors(
        tmp_path / "reversed" / "model.safetensors", _TENSORS, reverse_header=True
    )
    config = write_config(tmp_path / "config.json")
    forward_document, _ = gen.generate(
        safetensors=forward, config_path=config, **IDENTITY
    )
    reversed_document, _ = gen.generate(
        safetensors=reversed_source, config_path=config, **IDENTITY
    )
    # Same shapes and same payload bytes per name, so the entries are identical in
    # the same canonical order even though the header was written backwards.
    assert forward_document["tensors"] == reversed_document["tensors"]


def test_payload_hashes_are_recomputed_from_the_source(tmp_path):
    source, config = make_model(tmp_path)
    document, _ = gen.generate(safetensors=source, config_path=config, **IDENTITY)
    reader = hpsi.SafeTensorFile(source)
    for entry in document["tensors"]:
        expected = hashlib.sha256(reader.raw_payload(entry["name"])).hexdigest()
        assert entry["sha256"] == expected, entry["name"]
    file_entry = document["model"]["files"][0]
    assert file_entry["bytes"] == len(reader.raw)
    assert file_entry["sha256"] == hashlib.sha256(reader.raw).hexdigest()


def test_the_generated_manifest_is_accepted_by_the_existing_parser(tmp_path):
    document, payload = generate_document(tmp_path)
    path = tmp_path / "manifest.json"
    path.write_bytes(payload)
    oracle = hpsi.ArchitectureOracle.load(path)
    assert oracle.version == 2
    assert oracle.role_policy == "v2" if hasattr(oracle, "role_policy") else True
    # 7 projections plus the embedding (the norms state no role).
    assert len(oracle.expectations) == 8
    assert oracle.expectation("model.layers.0.self_attn.q_proj.weight")["tensor_roles"] == (
        "linear_projection",
    )
    # Nothing has been verified against a source yet, so no role may be supplied.
    assert oracle.identity_verified() is False


# ---------------------------------------------------- input sensitivity (F, G)


def test_a_configuration_change_that_matters_changes_the_manifest(tmp_path):
    _, baseline = generate_document(tmp_path / "baseline")
    _, changed = generate_document(tmp_path / "changed", rms_norm_eps=1e-6)
    assert baseline != changed
    baseline_document = json.loads(baseline)
    changed_document = json.loads(changed)
    # Only the embedded configuration moved: the tensors are the same.
    assert baseline_document["tensors"] == changed_document["tensors"]
    assert (
        baseline_document["architecture"]["config"]["rms_norm_eps"]
        != changed_document["architecture"]["config"]["rms_norm_eps"]
    )


def test_a_configuration_change_that_contradicts_the_source_is_refused(tmp_path):
    source, config = make_model(tmp_path, hidden_size=16)
    with pytest.raises(gen.ManifestGenerationError) as caught:
        gen.generate(safetensors=source, config_path=config, **IDENTITY)
    message = str(caught.value)
    assert "generated manifest is invalid" in message
    # The existing parser owns the architecture rules, so its own message is what
    # the operator sees: the source no longer satisfies the config.
    assert "embedding shape" in message and "is not [4, 16]" in message


def test_missing_tensors_are_refused_instead_of_dropped(tmp_path):
    tensors = dict(_TENSORS)
    tensors.pop("model.layers.0.post_attention_layernorm.weight")
    source = write_safetensors(tmp_path / "model.safetensors", tensors)
    config = write_config(tmp_path / "config.json")
    with pytest.raises(gen.ManifestGenerationError) as caught:
        gen.generate(safetensors=source, config_path=config, **IDENTITY)
    assert "missing layer slot 0:post_attention_layernorm" in str(caught.value)


@pytest.mark.parametrize(
    "name, shape, message",
    [
        ("model.layers.0.mlp.extra_proj.weight", (8, 8), "unsupported block"),
        ("model.layers.0.mlp.up_proj.bias", (16,), "unsupported tensor name"),
        ("model.layers.0.self_attn.q_proj.weight", (2, 8, 8), "must be rank 2"),
        ("model.norm.weight", (4, 4), "must be rank 1"),
    ],
)
def test_unsupported_tensors_are_refused_by_name(tmp_path, name, shape, message):
    tensors = dict(_TENSORS)
    tensors[name] = shape
    if name.endswith(".bias"):
        tensors.pop("model.layers.0.mlp.up_proj.weight")
    source = write_safetensors(tmp_path / "model.safetensors", tensors)
    config = write_config(tmp_path / "config.json")
    with pytest.raises(gen.ManifestGenerationError) as caught:
        gen.generate(safetensors=source, config_path=config, **IDENTITY)
    assert message in str(caught.value), str(caught.value)


@pytest.mark.parametrize(
    "override, message",
    [
        ({"revision": "main"}, "does not match"),
        ({"revision": "A" * 39}, "does not match"),
        ({"codebook_count": 5}, "codebook count must be one of"),
        ({"file_path": "/absolute/model.safetensors"}, "relative POSIX path"),
        ({"file_path": "C:/absolute/model.safetensors"}, "must not contain ':'"),
        ({"file_path": "C:\\absolute\\model.safetensors"}, "without backslashes"),
        ({"file_path": "nested/../model.safetensors"}, "must not contain"),
        ({"model_id": "   "}, "non-empty string"),
        ({"license": ""}, "non-empty string"),
    ],
)
def test_invalid_identity_and_parameters_are_refused(tmp_path, override, message):
    source, config = make_model(tmp_path)
    arguments = dict(IDENTITY)
    arguments.update(override)
    with pytest.raises(gen.ManifestGenerationError) as caught:
        gen.generate(safetensors=source, config_path=config, **arguments)
    assert message in str(caught.value), str(caught.value)


@pytest.mark.parametrize(
    "document, message",
    [
        ("not json", "not valid UTF-8 JSON"),
        ("[]", "must contain a JSON object"),
        (json.dumps({"model_type": "llama"}), "`architectures` must name exactly one"),
        (
            json.dumps({"model_type": "llama", "architectures": ["X"], "num_hidden_layers": 0}),
            "num_hidden_layers must be an integer",
        ),
    ],
)
def test_configurations_are_validated_before_anything_is_written(tmp_path, document, message):
    source, _ = make_model(tmp_path / "model")
    config = tmp_path / "config.json"
    config.write_text(document, encoding="utf-8")
    with pytest.raises(gen.ManifestGenerationError) as caught:
        gen.generate(safetensors=source, config_path=config, **IDENTITY)
    assert message in str(caught.value), str(caught.value)


def test_an_absolute_recorded_path_is_refused_by_the_cli(tmp_path):
    source, config = make_model(tmp_path / "model")
    completed = run_cli(
        "--safetensors",
        str(source),
        "--config",
        str(config),
        "--model-id",
        IDENTITY["model_id"],
        "--revision",
        IDENTITY["revision"],
        "--license",
        IDENTITY["license"],
        "--file-path",
        "/abs/model.safetensors",
        "--output",
        str(tmp_path / "manifest.json"),
    )
    assert completed.returncode == 2
    assert "relative POSIX path" in completed.stderr
    assert not (tmp_path / "manifest.json").exists()


# ------------------------------------------------------------- verify mode (H)


def test_verify_mode_reports_reproduction_and_difference(tmp_path):
    source, config = make_model(tmp_path / "model")
    manifest = tmp_path / "manifest.json"
    common = (
        "--safetensors",
        str(source),
        "--config",
        str(config),
        "--model-id",
        IDENTITY["model_id"],
        "--revision",
        IDENTITY["revision"],
        "--license",
        IDENTITY["license"],
    )
    written = run_cli(*common, "--output", str(manifest))
    assert written.returncode == 0, written.stderr
    verified = run_cli(*common, "--verify", str(manifest))
    assert verified.returncode == 0, verified.stderr
    assert "byte for byte" in verified.stdout

    tampered = tmp_path / "tampered.json"
    tampered.write_bytes(manifest.read_bytes().replace(b'"apache-2.0"', b'"mit"'))
    mismatch = run_cli(*common, "--verify", str(tampered))
    assert mismatch.returncode == 1
    assert "byte mismatch" in mismatch.stderr


def test_verify_mode_explains_a_crlf_checkout(tmp_path):
    source, config = make_model(tmp_path / "model")
    manifest = tmp_path / "manifest.json"
    common = (
        "--safetensors",
        str(source),
        "--config",
        str(config),
        "--model-id",
        IDENTITY["model_id"],
        "--revision",
        IDENTITY["revision"],
        "--license",
        IDENTITY["license"],
    )
    assert run_cli(*common, "--output", str(manifest)).returncode == 0
    crlf = tmp_path / "crlf.json"
    crlf.write_bytes(manifest.read_bytes().replace(b"\n", b"\r\n"))
    completed = run_cli(*common, "--verify", str(crlf))
    assert completed.returncode == 1
    assert "CRLF line endings" in completed.stderr


def test_output_and_verify_are_mutually_exclusive(tmp_path):
    completed = run_cli("--output", "a.json", "--verify", "b.json")
    assert completed.returncode == 2


def test_unreadable_and_unwritable_paths_are_reported_not_raised(tmp_path):
    source, config = make_model(tmp_path / "model")
    common = (
        "--safetensors",
        str(source),
        "--config",
        str(config),
        "--model-id",
        IDENTITY["model_id"],
        "--revision",
        IDENTITY["revision"],
        "--license",
        IDENTITY["license"],
    )
    missing = run_cli(*common, "--verify", str(tmp_path / "absent.json"))
    assert missing.returncode == 2
    assert "cannot read" in missing.stderr
    assert "Traceback" not in missing.stderr

    unwritable = run_cli(*common, "--output", str(tmp_path / "absent" / "manifest.json"))
    assert unwritable.returncode == 2
    assert "cannot write" in unwritable.stderr
    assert "Traceback" not in unwritable.stderr


# ------------------------------------------------- real fixture (H, exact)


@pytest.mark.skipif(
    not SMOLLM2_SOURCE.exists(),
    reason="the SmolLM2 snapshot is not present",
)
def test_the_committed_smollm2_fixture_is_reproduced_byte_for_byte(tmp_path):
    """The versioned fixture is exactly what the generator emits for its data."""
    fixture = json.loads(SMOLLM2_MANIFEST.read_text(encoding="utf-8"))
    # The snapshot keeps model.safetensors but not config.json, so the recorded
    # configuration is taken from the fixture itself: it is the value the manifest
    # embeds, and the generator receives it as an explicit input.
    config = tmp_path / "config.json"
    config.write_text(json.dumps(fixture["architecture"]["config"], indent=2), encoding="utf-8")
    document, payload = gen.generate(
        safetensors=SMOLLM2_SOURCE,
        config_path=config,
        model_id=fixture["model"]["id"],
        revision=fixture["model"]["revision"],
        license=fixture["model"]["license"],
        file_path=fixture["model"]["files"][0]["path"],
        config_name="config.json",
    )
    assert hashlib.sha256(payload).hexdigest() == SMOLLM2_FIXTURE_SHA256
    assert len(document["tensors"]) == 272
    committed = SMOLLM2_MANIFEST.read_bytes()
    # The committed blob is canonical (LF); a Windows checkout may add CRLF.
    canonical = committed.replace(b"\r\n", b"\n")
    assert payload == canonical
