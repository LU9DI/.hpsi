//! B2.6 — evidence for the experimental vertical integration.
//!
//! This example is the instrument, not a test: it prints what the integration
//! actually did, measured inside the stages that did it. Nothing here is a
//! performance gate, and nothing here downloads a model.
//!
//! ```text
//! cargo run -q --release -p hpsi-ops --example integration_evidence -- matrix
//! cargo run -q --release -p hpsi-ops --example integration_evidence -- matrix fixture
//! cargo run -q --release -p hpsi-ops --example integration_evidence -- path
//! cargo run -q --release -p hpsi-ops --example integration_evidence -- lookup
//! cargo run -q --release -p hpsi-ops --example integration_evidence -- bench
//! ```
//!
//! `pythia` needs the pinned artifact at `.tmp-phase4/phaseV3R/pythia94.hpsi`,
//! which this example never downloads and never writes. `fixture` uses the
//! committed `bound.hpsi`, which is a tied tiny GPT-NeoX container.

use hpsi_ops::integration::{
    CheckpointExpectation, ExperimentalIntegration, IntegrationLimits, MAX_LOOKUP_ROWS,
    coverage_matrix,
};
use hpsi_ops::manifest_v3::parse;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const PYTHIA_ID: &str = "EleutherAI/pythia-70m-deduped";
const PYTHIA_REVISION: &str = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c";

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn pythia_expectation() -> CheckpointExpectation {
    CheckpointExpectation::new(
        PYTHIA_ID,
        PYTHIA_REVISION,
        "hpsi-fp/gpt_neox/1",
        "GPTNeoXForCausalLM",
        "gpt_neox",
    )
}

fn fixture_expectation() -> CheckpointExpectation {
    CheckpointExpectation::new(
        "hpsi-fixture/gpt-neox-tiny-tied",
        "0000000000000000000000000000000000000000",
        "hpsi-fp/gpt_neox/1",
        "GPTNeoXForCausalLM",
        "gpt_neox",
    )
}

struct Target {
    label: &'static str,
    document: Vec<u8>,
    config: Vec<u8>,
    container: PathBuf,
    expectation: CheckpointExpectation,
}

fn target(which: &str) -> Target {
    let repo = repository();
    match which {
        "pythia" => {
            let container = repo.join(".tmp-phase4/phaseV3R/pythia94.hpsi");
            assert!(
                container.is_file(),
                "the pinned artifact is not present; this example never downloads it"
            );
            Target {
                label: "pythia-70m-deduped",
                document: std::fs::read(
                    repo.join("tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"),
                )
                .expect("pythia document"),
                config: std::fs::read(
                    repo.join("tests/fixtures/manifest_v3/real-pythia70m/config.json"),
                )
                .expect("pythia config"),
                container,
                expectation: pythia_expectation(),
            }
        }
        "fixture" => {
            let base = repo.join("tests/fixtures/manifest_v3/container");
            Target {
                label: "bound.hpsi",
                document: std::fs::read(base.join("documents/manifest-clean.json"))
                    .expect("fixture document"),
                config: std::fs::read(base.join("documents/config.json")).expect("fixture config"),
                container: base.join("containers/bound.hpsi"),
                expectation: fixture_expectation(),
            }
        }
        other => panic!("unknown target `{other}`; use `pythia` or `fixture`"),
    }
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

fn open(target: &Target) -> (ExperimentalIntegration, hpsi_ops::IntegrationPhases) {
    ExperimentalIntegration::open_path(
        &target.document,
        &target.config,
        &target.container,
        &target.expectation,
        IntegrationLimits::default(),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", target.label))
}

fn main() {
    let mode = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "matrix".to_owned());
    match mode.as_str() {
        "matrix" => matrix(
            std::env::args()
                .nth(2)
                .unwrap_or_else(|| "pythia".to_owned()),
        ),
        "path" => path(),
        "lookup" => lookup(
            &std::env::args()
                .nth(2)
                .unwrap_or_else(|| "pythia".to_owned()),
        ),
        "bench" => bench(),
        other => panic!("unknown mode `{other}`; use matrix, path, lookup or bench"),
    }
}

// --------------------------------------------------------------------------
// matrix
// --------------------------------------------------------------------------

/// The subsystem a tensor belongs to, derived from the document and from what the
/// integration did — never from a name pattern alone.
fn subsystem(name: &str, class: &str, coverage: &str) -> &'static str {
    match coverage {
        "loaded_mask" => "attention_mask",
        "quantized_consumed" => "embedding_lookup",
        "quantized_not_consumed" => {
            if name.contains("query_key_value.weight") {
                "attention_qkv_fused"
            } else if name == "embed_out.weight" {
                "output_embedding"
            } else {
                "linear_matrix"
            }
        }
        "absent_by_design" => "tied_embedding",
        _ => match class {
            "norm" => "layer_norm",
            "bias" => "bias",
            "constant" => {
                if name.contains("rotary") {
                    "rope_constant"
                } else {
                    "scalar_constant"
                }
            }
            _ => "payload",
        },
    }
}

fn matrix(which: String) {
    let target = target(&which);
    let (integration, phases) = open(&target);
    let document = parse(&target.document).expect("v3 document");
    let rows = coverage_matrix(&document, &integration);
    let mut response = std::io::stdout();
    writeln!(response, "{{").unwrap();
    writeln!(response, "  \"target\": \"{}\",", escape(target.label)).unwrap();
    writeln!(
        response,
        "  \"identity\": {{\"model_id\": \"{}\", \"revision\": \"{}\", \"fingerprint\": \"{}\", \"tie_word_embeddings\": {}}},",
        escape(&integration.identity().model_id),
        escape(&integration.identity().revision),
        escape(&integration.identity().fingerprint),
        integration
            .identity()
            .tie_word_embeddings
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_owned())
    )
    .unwrap();
    writeln!(
        response,
        "  \"snapshot\": \"{}\",",
        match integration.snapshot() {
            hpsi_ops::ContainerSnapshot::Owned { bytes } => format!("owned:{bytes}bytes"),
            hpsi_ops::ContainerSnapshot::CallerProvided => "caller-provided".to_owned(),
        }
    )
    .unwrap();
    writeln!(
        response,
        "  \"binding\": {{\"name\": \"{}\", \"rows\": {}, \"cols\": {}, \"codebooks\": {}, \"codebook_bytes\": {}, \"indices_bytes\": {}, \"codebook_sha256\": \"{}\", \"indices_sha256\": \"{}\", \"declared_source_sha256\": \"{}\", \"config_vocab_size\": {}, \"config_hidden_size\": {}}},",
        escape(&integration.binding().name),
        integration.binding().rows,
        integration.binding().cols,
        integration.binding().codebook_count,
        integration.binding().codebook_bytes,
        integration.binding().indices_bytes,
        integration.binding().codebook_sha256,
        integration.binding().indices_sha256,
        integration
            .binding()
            .declared_source_sha256
            .clone()
            .unwrap_or_default(),
        integration
            .binding()
            .config_vocab_size
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_owned()),
        integration
            .binding()
            .config_hidden_size
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_owned())
    )
    .unwrap();
    writeln!(
        response,
        "  \"counts\": {{\"document_entries\": {}, \"loaded_payload\": {}, \"loaded_mask\": {}, \"quantized_consumed\": {}, \"quantized_not_consumed\": {}, \"absent_by_design\": {}, \"missing\": {}, \"quantized_reported_by_loader\": {}}},",
        rows.len(),
        count(&rows, "loaded_payload"),
        count(&rows, "loaded_mask"),
        count(&rows, "quantized_consumed"),
        count(&rows, "quantized_not_consumed"),
        count(&rows, "absent_by_design"),
        count(&rows, "missing"),
        integration.model().quantized().len()
    )
    .unwrap();
    writeln!(
        response,
        "  \"resident\": {{\"model_bytes\": {}, \"mask_snapshot_bytes\": {}, \"tensor_payload_bytes\": {}, \"container_owned_bytes\": {}}},",
        integration.model().resident_bytes(),
        integration
            .model()
            .mask_set()
            .map_or(0, hpsi_ops::MaskSet::snapshot_bytes),
        integration
            .model()
            .tensors()
            .iter()
            .map(|tensor| tensor.len() as u64)
            .sum::<u64>(),
        match integration.snapshot() {
            hpsi_ops::ContainerSnapshot::Owned { bytes } => *bytes,
            hpsi_ops::ContainerSnapshot::CallerProvided => 0,
        }
    )
    .unwrap();
    writeln!(response, "  \"phases\": {{").unwrap();
    writeln!(
        response,
        "    \"document_nanos\": {},",
        phases.document_nanos
    )
    .unwrap();
    writeln!(
        response,
        "    \"identity_nanos\": {},",
        phases.identity_nanos
    )
    .unwrap();
    writeln!(
        response,
        "    \"snapshot_nanos\": {},",
        phases.snapshot_nanos
    )
    .unwrap();
    writeln!(response, "    \"load_nanos\": {},", phases.load_nanos).unwrap();
    writeln!(response, "    \"binding_nanos\": {},", phases.binding_nanos).unwrap();
    writeln!(response, "    \"total_nanos\": {}", phases.total_nanos).unwrap();
    writeln!(response, "  }},").unwrap();
    writeln!(response, "  \"tensors\": [").unwrap();
    for (index, row) in rows.iter().enumerate() {
        let comma = if index + 1 == rows.len() { "" } else { "," };
        let subsystem = subsystem(&row.name, &row.class, row.coverage.as_str());
        writeln!(
            response,
            "    {{\"name\": \"{}\", \"class\": \"{}\", \"dtype\": \"{}\", \"shape\": {:?}, \"coverage\": \"{}\", \"subsystem\": \"{}\", \"evidence\": \"{}\"}}{comma}",
            escape(&row.name),
            row.class,
            row.dtype,
            row.shape,
            row.coverage.as_str(),
            subsystem,
            escape(&row.evidence)
        )
        .unwrap();
    }
    writeln!(response, "  ]").unwrap();
    writeln!(response, "}}").unwrap();
}

fn count(rows: &[hpsi_ops::CoverageRow], coverage: &str) -> usize {
    rows.iter()
        .filter(|row| row.coverage.as_str() == coverage)
        .count()
}

// --------------------------------------------------------------------------
// path
// --------------------------------------------------------------------------

fn path() {
    let target = target("pythia");
    let (integration, phases) = open(&target);
    // Deterministic ids: first and last row, a repeated id, and a spread.
    let ids: [u32; 8] = [0, 1, 42, 255, 1023, 12_345, 50_303, 0];
    let values = integration
        .lookup_embeddings(&ids)
        .expect("the embedding lookup must succeed");
    let cols = integration.binding().cols;
    let mut out = std::io::stdout();
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"target\": \"{}\",", escape(target.label)).unwrap();
    writeln!(out, "  \"ids\": {ids:?},").unwrap();
    writeln!(out, "  \"cols\": {cols},").unwrap();
    writeln!(out, "  \"values\": {},", values.len()).unwrap();
    writeln!(
        out,
        "  \"repeated_row_is_bit_identical\": {},",
        values[..cols] == values[7 * cols..8 * cols]
    )
    .unwrap();
    writeln!(
        out,
        "  \"first_row_first_four_bits\": {:?},",
        values[..4]
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    )
    .unwrap();
    let masks = integration.model().mask_set().expect("six masks");
    let mut mask_rows = Vec::new();
    for row in [0_u64, 1, 7, masks.side() - 1] {
        let window = integration.mask_row(0, row).expect("mask row");
        mask_rows.push(window.len());
    }
    writeln!(out, "  \"mask_rows_read\": {mask_rows:?},").unwrap();
    writeln!(out, "  \"masks\": {},", masks.len()).unwrap();
    let evidence = integration.audit_boundaries().expect("boundaries");
    // G-9: opening no longer hashes the container. Ask for the digest explicitly
    // and measure what the request costs, separately from the open phases.
    let digest_start = Instant::now();
    let container_sha256 = integration.container_digest().expect("digest");
    let digest_nanos = digest_start.elapsed().as_nanos() as u64;
    writeln!(out, "  \"container_sha256\": \"{container_sha256}\",").unwrap();
    writeln!(
        out,
        "  \"boundaries\": {{\"masks_hashed\": {}, \"mask_bytes\": {}, \"tensors_hashed\": {}, \"tensor_bytes\": {}, \"document_sha256\": \"{}\", \"config_sha256\": \"{}\"}},",
        evidence.masks_hashed,
        evidence.mask_bytes,
        evidence.tensors_hashed,
        evidence.tensor_bytes,
        evidence.document_sha256,
        evidence.config_sha256
    )
    .unwrap();
    writeln!(out, "  \"phases\": {{").unwrap();
    writeln!(out, "    \"document_nanos\": {},", phases.document_nanos).unwrap();
    writeln!(out, "    \"identity_nanos\": {},", phases.identity_nanos).unwrap();
    writeln!(out, "    \"snapshot_nanos\": {},", phases.snapshot_nanos).unwrap();
    writeln!(
        out,
        "    \"container_digest_nanos\": {},",
        phases.container_digest_nanos
    )
    .unwrap();
    writeln!(
        out,
        "    \"container_digest_request_nanos\": {digest_nanos},"
    )
    .unwrap();
    writeln!(out, "    \"load_nanos\": {},", phases.load_nanos).unwrap();
    writeln!(out, "    \"verify_nanos\": {},", phases.load.verify_nanos).unwrap();
    writeln!(out, "    \"mask_nanos\": {},", phases.load.mask_nanos).unwrap();
    writeln!(out, "    \"payload_nanos\": {},", phases.load.payload_nanos).unwrap();
    writeln!(out, "    \"binding_nanos\": {},", phases.binding_nanos).unwrap();
    writeln!(out, "    \"total_nanos\": {}", phases.total_nanos).unwrap();
    writeln!(out, "  }},").unwrap();
    writeln!(
        out,
        "  \"resident\": {{\"model_bytes\": {}, \"container_bytes\": {}}}",
        integration.model().resident_bytes(),
        match integration.snapshot() {
            hpsi_ops::ContainerSnapshot::Owned { bytes } => *bytes,
            hpsi_ops::ContainerSnapshot::CallerProvided => 0,
        }
    )
    .unwrap();
    writeln!(out, "}}").unwrap();
}

// --------------------------------------------------------------------------
// lookup — the vector file the Python parity test reads
// --------------------------------------------------------------------------

fn lookup(which: &str) {
    let target = target(which);
    let (integration, _) = open(&target);
    // Deliberate coverage: first, last, a repeat, and a spread. The Pythia ids are
    // pinned so the report and the parity test describe the same batch; the fixture
    // ids are the whole tiny table.
    let ids: Vec<u32> = if integration.binding().rows >= 50_304 {
        vec![0, 1, 7, 8, 42, 255, 256, 1_023, 12_345, 50_303, 0, 50_303]
    } else {
        (0..integration.binding().rows as u32).collect()
    };
    let values = integration.lookup_embeddings(&ids).expect("lookup");
    let bits: Vec<u32> = values.iter().map(|value| value.to_bits()).collect();
    let mut out = std::io::stdout();
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"target\": \"{}\",", escape(target.label)).unwrap();
    writeln!(out, "  \"ids\": {ids:?},").unwrap();
    writeln!(out, "  \"cols\": {},", integration.binding().cols).unwrap();
    writeln!(
        out,
        "  \"codebook_tensor_id\": {},",
        integration.binding().codebook_tensor_id
    )
    .unwrap();
    writeln!(
        out,
        "  \"indices_tensor_id\": {},",
        integration.binding().indices_tensor_id
    )
    .unwrap();
    writeln!(
        out,
        "  \"codebook_sha256\": \"{}\",",
        integration.binding().codebook_sha256
    )
    .unwrap();
    writeln!(
        out,
        "  \"indices_sha256\": \"{}\",",
        integration.binding().indices_sha256
    )
    .unwrap();
    writeln!(
        out,
        "  \"container_sha256\": \"{}\",",
        integration
            .container_digest()
            .expect("the owned snapshot has a digest")
    )
    .unwrap();
    writeln!(
        out,
        "  \"declared_source_sha256\": \"{}\",",
        integration
            .binding()
            .declared_source_sha256
            .clone()
            .unwrap_or_default()
    )
    .unwrap();
    writeln!(out, "  \"bits\": [").unwrap();
    for (index, chunk) in bits.chunks(16).enumerate() {
        let comma = if (index + 1) * 16 >= bits.len() {
            ""
        } else {
            ","
        };
        let rendered = chunk
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        writeln!(out, "    {rendered}{comma}").unwrap();
    }
    writeln!(out, "  ]").unwrap();
    writeln!(out, "}}").unwrap();
}

// --------------------------------------------------------------------------
// bench
// --------------------------------------------------------------------------

fn statistics(samples: &mut [u64]) -> (u64, u64, u64, u64, u64, usize) {
    samples.sort_unstable();
    let at = |fraction: f64| {
        let index = ((samples.len() as f64 - 1.0) * fraction).round() as usize;
        samples[index]
    };
    (
        samples[samples.len() / 2],
        samples[0],
        samples[samples.len() - 1],
        at(0.1),
        at(0.9),
        samples.len(),
    )
}

fn bench() {
    let target = target("pythia");
    let mut out = std::io::stdout();
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"target\": \"{}\",", escape(target.label)).unwrap();

    // --- load: one warm-up discarded, then 11 measured opens -----------------
    let warm = Instant::now();
    let (integration, _) = open(&target);
    let warm_nanos = warm.elapsed().as_nanos() as u64;
    let mut loads = Vec::new();
    let mut stages: Vec<[u64; 9]> = Vec::new();
    // The previously opened model is dropped *outside* the timed region: freeing
    // 54 MiB is not part of a load, and measuring it as one would be an artifact.
    let mut previous: Option<ExperimentalIntegration> = None;
    for _ in 0..11 {
        drop(previous.take());
        let start = Instant::now();
        let (model, phases) = open(&target);
        loads.push(start.elapsed().as_nanos() as u64);
        std::hint::black_box(model.model().resident_bytes());
        stages.push([
            phases.document_nanos,
            phases.identity_nanos,
            phases.snapshot_nanos,
            phases.container_digest_nanos,
            phases.load_nanos,
            phases.binding_nanos,
            phases.load.verify_nanos,
            phases.load.mask_nanos,
            phases.load.payload_nanos,
        ]);
        previous = Some(model);
    }
    let (median, min, max, p10, p90, n) = statistics(&mut loads);
    writeln!(out, "  \"load\": {{\"warmup_nanos\": {warm_nanos}, \"samples\": {n}, \"median_nanos\": {median}, \"min_nanos\": {min}, \"max_nanos\": {max}, \"p10_nanos\": {p10}, \"p90_nanos\": {p90}}},").unwrap();
    let names = [
        "document",
        "identity",
        "snapshot",
        "container_digest",
        "load",
        "binding",
        "load_verify",
        "load_mask",
        "load_payload",
    ];
    writeln!(out, "  \"load_stages\": {{").unwrap();
    for (position, name) in names.iter().enumerate() {
        let mut column: Vec<u64> = stages.iter().map(|sample| sample[position]).collect();
        let (median, min, max, p10, p90, n) = statistics(&mut column);
        let comma = if position + 1 == names.len() { "" } else { "," };
        writeln!(
            out,
            "    \"{name}\": {{\"samples\": {n}, \"median_nanos\": {median}, \"min_nanos\": {min}, \"max_nanos\": {max}, \"p10_nanos\": {p10}, \"p90_nanos\": {p90}}}{comma}"
        )
        .unwrap();
    }
    writeln!(out, "  }},").unwrap();

    // --- digest on request (G-9): absent from the open and paid only here ----
    // `open` no longer hashes the container, so the `container_digest` stage above
    // is 0 ns by construction. These samples separate the one-off hash, the cache
    // hit, and a load that requests the digest, which is the comparable number to
    // B2.6's unconditional digest.
    let bytes = match integration.snapshot() {
        hpsi_ops::ContainerSnapshot::Owned { bytes } => *bytes,
        hpsi_ops::ContainerSnapshot::CallerProvided => 0,
    };
    let mut digest_first = Vec::new();
    let mut digest_cached = Vec::new();
    let mut loads_with_digest = Vec::new();
    for _ in 0..3 {
        drop(previous.take());
        let start = Instant::now();
        let (model, _) = open(&target);
        let open_nanos = start.elapsed().as_nanos() as u64;
        let digest_start = Instant::now();
        let digest = model.container_digest().expect("digest");
        let digest_nanos = digest_start.elapsed().as_nanos() as u64;
        loads_with_digest.push(open_nanos + digest_nanos);
        digest_first.push(digest_nanos);
        std::hint::black_box(digest.len());
        previous = Some(model);
    }
    let model = previous.as_ref().expect("the last sample is still open");
    for _ in 0..21 {
        let start = Instant::now();
        let digest = model.container_digest().expect("digest");
        digest_cached.push(start.elapsed().as_nanos() as u64);
        std::hint::black_box(digest.len());
    }
    drop(previous);
    let (first_median, first_min, first_max, first_p10, first_p90, first_n) =
        statistics(&mut digest_first);
    let (cached_median, cached_min, cached_max, cached_p10, cached_p90, cached_n) =
        statistics(&mut digest_cached);
    let (
        digest_load_median,
        digest_load_min,
        digest_load_max,
        digest_load_p10,
        digest_load_p90,
        digest_load_n,
    ) = statistics(&mut loads_with_digest);
    writeln!(out, "  \"load_with_digest\": {{\"samples\": {digest_load_n}, \"median_nanos\": {digest_load_median}, \"min_nanos\": {digest_load_min}, \"max_nanos\": {digest_load_max}, \"p10_nanos\": {digest_load_p10}, \"p90_nanos\": {digest_load_p90}}},").unwrap();
    writeln!(out, "  \"container_digest\": {{\"bytes\": {bytes}, \"first\": {{\"samples\": {first_n}, \"median_nanos\": {first_median}, \"min_nanos\": {first_min}, \"max_nanos\": {first_max}, \"p10_nanos\": {first_p10}, \"p90_nanos\": {first_p90}}}, \"cached\": {{\"samples\": {cached_n}, \"median_nanos\": {cached_median}, \"min_nanos\": {cached_min}, \"max_nanos\": {cached_max}, \"p10_nanos\": {cached_p10}, \"p90_nanos\": {cached_p90}}}}},").unwrap();

    let document = parse(&target.document).expect("document");
    let mut identities = Vec::new();
    for _ in 0..21 {
        let start = Instant::now();
        let identity = hpsi_ops::CheckpointIdentity::read(
            &target.document,
            &document,
            &target.config,
            &IntegrationLimits::default(),
        )
        .expect("identity");
        identity
            .require(&target.expectation)
            .expect("pinned checkpoint");
        identities.push(start.elapsed().as_nanos() as u64);
    }
    let (median, min, max, p10, p90, n) = statistics(&mut identities);
    writeln!(out, "  \"identity\": {{\"samples\": {n}, \"median_nanos\": {median}, \"min_nanos\": {min}, \"max_nanos\": {max}, \"p10_nanos\": {p10}, \"p90_nanos\": {p90}}},").unwrap();

    // --- executor init: codebook decode + block partition walk --------------
    let mut inits = Vec::new();
    for _ in 0..101 {
        let start = Instant::now();
        let executor = integration.embedding_executor().expect("executor");
        inits.push(start.elapsed().as_nanos() as u64);
        std::hint::black_box(executor);
    }
    let (median, min, max, p10, p90, n) = statistics(&mut inits);
    writeln!(out, "  \"executor_init\": {{\"samples\": {n}, \"median_nanos\": {median}, \"min_nanos\": {min}, \"max_nanos\": {max}, \"p10_nanos\": {p10}, \"p90_nanos\": {p90}}},").unwrap();

    // --- lookup: one warm-up per batch, then a measured batch ---------------
    writeln!(out, "  \"lookup\": [").unwrap();
    let batches: [(usize, usize); 5] = [(1, 201), (16, 101), (256, 51), (4096, 21), (32768, 11)];
    for (position, (size, samples)) in batches.into_iter().enumerate() {
        // Ids spread over the vocabulary, derived deterministically from the
        // batch size: id = (i * 7919) % vocab, a prime stride.
        let vocab = integration.binding().rows as u32;
        let ids: Vec<u32> = (0..size)
            .map(|index| (index as u32).wrapping_mul(7_919) % vocab)
            .collect();
        let _ = integration.lookup_embeddings(&ids).expect("warm-up lookup");
        let mut timings = Vec::new();
        for _ in 0..samples {
            let start = Instant::now();
            let values = integration.lookup_embeddings(&ids).expect("lookup");
            timings.push(start.elapsed().as_nanos() as u64);
            std::hint::black_box(values.len());
        }
        let (median, min, max, p10, p90, n) = statistics(&mut timings);
        let comma = if position + 1 == batches.len() {
            ""
        } else {
            ","
        };
        writeln!(
            out,
            "    {{\"rows\": {size}, \"samples\": {n}, \"median_nanos\": {median}, \"min_nanos\": {min}, \"max_nanos\": {max}, \"p10_nanos\": {p10}, \"p90_nanos\": {p90}}}{comma}"
        )
        .unwrap();
    }
    writeln!(out, "  ],").unwrap();

    // --- mask row read ------------------------------------------------------
    let masks = integration.model().mask_set().expect("masks");
    let side = masks.side();
    let mut rows = Vec::new();
    for _ in 0..201 {
        let start = Instant::now();
        let window = integration.mask_row(0, side - 1).expect("mask row");
        rows.push(start.elapsed().as_nanos() as u64);
        std::hint::black_box(window.len());
    }
    let (median, min, max, p10, p90, n) = statistics(&mut rows);
    writeln!(out, "  \"mask_row\": {{\"rows\": 1, \"side\": {side}, \"samples\": {n}, \"median_nanos\": {median}, \"min_nanos\": {min}, \"max_nanos\": {max}, \"p10_nanos\": {p10}, \"p90_nanos\": {p90}}},").unwrap();

    // --- boundary audit -----------------------------------------------------
    let mut audits = Vec::new();
    for _ in 0..7 {
        let start = Instant::now();
        let evidence = integration.audit_boundaries().expect("boundaries");
        audits.push(start.elapsed().as_nanos() as u64);
        std::hint::black_box(evidence.tensors_hashed);
    }
    let (median, min, max, p10, p90, n) = statistics(&mut audits);
    writeln!(out, "  \"boundary_audit\": {{\"samples\": {n}, \"median_nanos\": {median}, \"min_nanos\": {min}, \"max_nanos\": {max}, \"p10_nanos\": {p10}, \"p90_nanos\": {p90}}},").unwrap();
    writeln!(
        out,
        "  \"identity_pin\": {{\"model_id\": \"{}\", \"revision\": \"{}\"}}",
        PYTHIA_ID, PYTHIA_REVISION
    )
    .unwrap();
    writeln!(out, "}}").unwrap();
    let _ = MAX_LOOKUP_ROWS;
}
