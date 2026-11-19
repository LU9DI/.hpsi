//! Benchmark and cross-language evidence for the CPU lookup kernel (B2.1).
//!
//! Two jobs, both read-only with respect to the repository:
//!
//! * `--dump <path>` writes a JSON vector file: a deterministic synthetic
//!   container's codebook, selector stream, requested ids and the kernel's decoded
//!   output as raw `f32` bits. `tests/test_lookup_kernel_parity.py` decodes the same
//!   bytes with an independent Python implementation and compares bit for bit, so
//!   the kernel is checked by a second language, not only by the Rust reference in
//!   its own test file.
//!
//! * `--bench` times the kernel and a deliberately naive baseline that re-reads and
//!   re-validates a view for every requested row. Numbers are this host's; the
//!   harness is hand-rolled because the workspace takes no benchmark dependency.
//!
//! ```text
//! cargo run --release -p hpsi-ops --example lookup_bench -- --dump /tmp/lookup.json
//! cargo run --release -p hpsi-ops --example lookup_bench -- --bench
//! cargo run --release -p hpsi-ops --example lookup_bench -- --bench \
//!   --container .tmp-phase4/phaseV3R/pythia94.hpsi \
//!   --codebook-id 0 --indices-id 1 --rows 50304 --cols 512 --codebooks 1
//! ```

use hpsi_format::{MemorySource, ModelReader, ModelWriter, ReaderLimits};
use hpsi_ops::{HpsiVqExecutor, HpsiVqLayout, VqConfig, VqMatrix, VqMatrixView};
use serde_json::{Value, json};
use std::io::Cursor;
use std::sync::Arc;
use std::time::{Duration, Instant};

const GROUP: usize = 8;

// ---------------------------------------------------------------------------
// Fixtures

fn synthetic_weights(rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|index| {
            let value = index as f32;
            (value * 0.017).sin() * 0.6 + (value * 0.0031).cos() * 0.2
        })
        .collect()
}

fn build_container(rows: usize, cols: usize, codebook_count: usize, block_rows: usize) -> Vec<u8> {
    let weights = synthetic_weights(rows, cols);
    let matrix = VqMatrix::encode(
        &weights,
        rows,
        cols,
        VqConfig {
            codebook_count,
            iterations: 4,
            ..VqConfig::default()
        },
    )
    .expect("synthetic encode");
    let selector_bytes = block_rows * (cols / GROUP) * codebook_count / 2;
    let tensors = matrix
        .to_hpsi_tensors(10, 11, selector_bytes.max(1))
        .expect("synthetic container tensors");
    let mut artifact = Cursor::new(Vec::new());
    ModelWriter::write(&mut artifact, &tensors).expect("write synthetic container");
    artifact.into_inner()
}

fn open(bytes: Vec<u8>) -> ModelReader {
    ModelReader::open(Arc::new(MemorySource::new(bytes)), &ReaderLimits::default())
        .expect("open synthetic container")
}

fn layout(rows: usize, cols: usize, codebook_count: usize) -> HpsiVqLayout {
    HpsiVqLayout {
        codebook_tensor_id: 10,
        indices_tensor_id: 11,
        rows,
        cols,
        codebook_count,
    }
}

/// Deterministic, non-monotonic row ids: repeats, a reversal and a stride.
fn request_ids(rows: usize, count: usize) -> Vec<u32> {
    (0..count)
        .map(|position| {
            let mixed = (position.wrapping_mul(2_654_435_761).rotate_left(7)) % rows;
            mixed as u32
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Cross-language dump

fn dump(path: &str) -> Result<(), String> {
    let mut cases = Vec::new();
    for (rows, cols, codebook_count, block_rows) in [
        (24usize, 32usize, 1usize, 8usize),
        (16, 64, 3, 4),
        (12, 16, 4, 6),
    ] {
        let reader = open(build_container(rows, cols, codebook_count, block_rows));
        let bytes_per_row = cols / GROUP * codebook_count / 2;

        // Read the representation straight from the container: the Python side must
        // consume the same bytes, not a rendering of them.
        let codebook_tensor = reader.tensor(10).map_err(|error| error.to_string())?;
        let mut codebook_bytes = Vec::new();
        for block in 0..codebook_tensor.block_count {
            codebook_bytes.extend_from_slice(
                &reader
                    .read_block(10, block)
                    .map_err(|error| error.to_string())?
                    .payload,
            );
        }
        let indices_tensor = reader.tensor(11).map_err(|error| error.to_string())?;
        let mut selectors = Vec::new();
        for block in 0..indices_tensor.block_count {
            selectors.extend_from_slice(
                &reader
                    .read_block(11, block)
                    .map_err(|error| error.to_string())?
                    .payload,
            );
        }

        let ids = request_ids(rows, rows + 5);
        let mut executor = HpsiVqExecutor::new(&reader, layout(rows, cols, codebook_count))
            .map_err(|error| error.to_string())?;
        let mut output = vec![0.0_f32; ids.len() * cols];
        executor
            .lookup_rows(&ids, &mut output)
            .map_err(|error| error.to_string())?;

        cases.push(json!({
            "rows": rows,
            "cols": cols,
            "codebook_count": codebook_count,
            "block_rows": block_rows,
            "bytes_per_row": bytes_per_row,
            "codebook_bits": codebook_bytes
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect::<Vec<u32>>(),
            "selectors_hex": selectors.iter().fold(String::new(), |mut text, byte| {
                use std::fmt::Write;
                let _ = write!(text, "{byte:02x}");
                text
            }),
            "ids": ids,
            "output_bits": output.iter().map(|value| value.to_bits()).collect::<Vec<u32>>(),
        }));
    }
    let document = json!({
        "generated_by": "crates/hpsi-ops/examples/lookup_bench.rs --dump",
        "contract": "docs/audits/2026-11-18-hpsi-p04s-b2-architecture-feasibility.md 5.2-5.3",
        "cases": cases,
    });
    std::fs::write(
        path,
        serde_json::to_string(&document).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!("wrote {path}");
    Ok(())
}

// ---------------------------------------------------------------------------
// Benchmark

struct Summary {
    min: Duration,
    p10: Duration,
    median: Duration,
    p90: Duration,
    max: Duration,
    iterations: usize,
}

fn summarise(samples: &[Duration]) -> Summary {
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let at = |percent: usize| sorted[(sorted.len() * percent / 100).min(sorted.len() - 1)];
    Summary {
        min: sorted[0],
        p10: at(10),
        median: at(50),
        p90: at(90),
        max: sorted[sorted.len() - 1],
        iterations: sorted.len(),
    }
}

/// Run `body` at least `iterations` times, discarding one warm-up pass.
///
/// B2.2 requires at least 20 samples per configuration, so the floor is enforced here
/// rather than trusted to the caller.
fn measure(iterations: usize, mut body: impl FnMut()) -> Summary {
    body();
    let iterations = iterations.max(20);
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let started = Instant::now();
        body();
        samples.push(started.elapsed());
    }
    summarise(&samples)
}

fn bench_one(
    label: &str,
    reader: &ModelReader,
    layout: HpsiVqLayout,
    ids: &[u32],
) -> Result<Value, String> {
    let cols = layout.cols;
    let bytes_per_row = cols / GROUP * layout.codebook_count / 2;
    let mut executor = HpsiVqExecutor::new(reader, layout).map_err(|error| error.to_string())?;
    let mut output = vec![0.0_f32; ids.len() * cols];

    // Initialization is measured separately: it pays the codebook read and the whole
    // row-map validation, and a caller can amortise it across many batches.
    let construction = measure(20, || {
        let executor = HpsiVqExecutor::new(reader, layout).unwrap();
        std::hint::black_box(executor);
    });

    let iterations = if ids.len() <= 64 { 200 } else { 20 };
    let per_call = measure(iterations, || {
        executor.lookup_rows(ids, &mut output).unwrap();
    });
    let median = per_call.median;
    let rows_per_second = ids.len() as f64 / median.as_secs_f64();
    let decoded_mib_per_second =
        (ids.len() * cols * 4) as f64 / median.as_secs_f64() / (1024.0 * 1024.0);
    // Checksum keeps the work observable to the optimiser.
    let checksum: f32 = output.iter().step_by(cols.max(1)).sum();

    let block_bytes = reader
        .block(layout.indices_tensor_id, 0)
        .map_err(|error| error.to_string())?
        .logical_length;
    let block_rows = (block_bytes as usize / bytes_per_row).max(1);
    let codebook = load_codebook(reader, layout);
    let mut distinct_blocks: Vec<u64> = ids
        .iter()
        .map(|id| (*id as u64) / block_rows as u64)
        .collect();
    distinct_blocks.sort_unstable();
    distinct_blocks.dedup();

    // Naive baseline: for every requested row, read its block into a fresh buffer
    // and build a freshly validated view over that single block. It decodes with the
    // same core, so the difference measures batching and reuse, not arithmetic.
    let naive = measure(iterations.min(40), || {
        let mut scratch = vec![0.0_f32; cols];
        let mut accumulated = 0.0_f32;
        for id in ids {
            let block = (*id as usize) / block_rows;
            let within = (*id as usize) % block_rows;
            let payload = reader
                .read_block(layout.indices_tensor_id, block as u32)
                .unwrap()
                .payload;
            let view =
                VqMatrixView::new(block_rows, cols, layout.codebook_count, &codebook, &payload)
                    .unwrap();
            view.decode_row(within, &mut scratch).unwrap();
            accumulated += scratch[0];
        }
        std::hint::black_box(accumulated);
    });

    Ok(json!({
        "label": label,
        "rows_requested": ids.len(),
        "cols": cols,
        "codebook_count": layout.codebook_count,
        "bytes_per_row": bytes_per_row,
        "blocks_touched": distinct_blocks.len(),
        "initialization": {
            "iterations": construction.iterations,
            "min_ms": construction.min.as_secs_f64() * 1e3,
            "p10_ms": construction.p10.as_secs_f64() * 1e3,
            "median_ms": construction.median.as_secs_f64() * 1e3,
            "p90_ms": construction.p90.as_secs_f64() * 1e3,
            "max_ms": construction.max.as_secs_f64() * 1e3,
        },
        "batched": {
            "iterations": per_call.iterations,
            "min_ms": per_call.min.as_secs_f64() * 1e3,
            "p10_ms": per_call.p10.as_secs_f64() * 1e3,
            "median_ms": median.as_secs_f64() * 1e3,
            "p90_ms": per_call.p90.as_secs_f64() * 1e3,
            "max_ms": per_call.max.as_secs_f64() * 1e3,
            "rows_per_second": rows_per_second,
            "decoded_mib_per_second": decoded_mib_per_second,
            "checksum": checksum,
        },
        "naive_per_row": {
            "iterations": naive.iterations,
            "min_ms": naive.min.as_secs_f64() * 1e3,
            "median_ms": naive.median.as_secs_f64() * 1e3,
            "p90_ms": naive.p90.as_secs_f64() * 1e3,
        },
        "speedup_vs_naive": naive.median.as_secs_f64() / median.as_secs_f64(),
        "kernel_resident_bytes": {
            "codebook": 4 * 16 * GROUP * layout.codebook_count,
            "index_block_buffer": block_bytes,
            "scratch": 12 * ids.len(),
        },
    }))
}

fn load_codebook(reader: &ModelReader, layout: HpsiVqLayout) -> Vec<f32> {
    let tensor = reader.tensor(layout.codebook_tensor_id).unwrap();
    let mut bytes = Vec::new();
    for block in 0..tensor.block_count {
        bytes.extend_from_slice(
            &reader
                .read_block(layout.codebook_tensor_id, block)
                .unwrap()
                .payload,
        );
    }
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn bench(container: Option<&str>, ids: Option<HpsiVqLayout>) -> Result<(), String> {
    println!("host-dependent timings; median of repeated single-threaded calls\n");
    let mut results = Vec::new();

    // Sweep batch size on one shape.
    let reader = open(build_container(256, 512, 1, 8));
    let base = layout(256, 512, 1);
    for count in [1usize, 16, 256] {
        let batch = request_ids(256, count);
        results.push(bench_one(
            &format!("synthetic cols=512 batch={count}"),
            &reader,
            base,
            &batch,
        )?);
    }

    // Sweep columns at a fixed batch.
    for cols in [64usize, 256, 1024] {
        let rows = 256usize;
        let reader = open(build_container(rows, cols, 1, 8));
        let batch = request_ids(rows, 64);
        results.push(bench_one(
            &format!("synthetic cols={cols} batch=64"),
            &reader,
            layout(rows, cols, 1),
            &batch,
        )?);
    }

    // Additive codebooks cost more decode per row.
    for codebooks in [2usize, 4] {
        let rows = 256usize;
        let cols = 512usize;
        let reader = open(build_container(rows, cols, codebooks, 8));
        let batch = request_ids(rows, 64);
        results.push(bench_one(
            &format!("synthetic cols=512 codebooks={codebooks} batch=64"),
            &reader,
            layout(rows, cols, codebooks),
            &batch,
        )?);
    }

    // The real artifact, when a container and a layout are supplied.
    if let (Some(path), Some(vq)) = (container, ids) {
        let reader = ModelReader::open(
            Arc::new(hpsi_format::FileSource::open(path).map_err(|error| error.to_string())?),
            &ReaderLimits::default(),
        )
        .map_err(|error| error.to_string())?;
        for count in [1usize, 64, 4096, 16384] {
            let batch = request_ids(vq.rows, count);
            results.push(bench_one(
                &format!("container {path} batch={count}"),
                &reader,
                vq,
                &batch,
            )?);
        }
    }

    println!(
        "{}",
        serde_json::to_string_pretty(&results).map_err(|error| error.to_string())?
    );
    Ok(())
}

// ---------------------------------------------------------------------------

fn argument(name: &str) -> Option<String> {
    let arguments: Vec<String> = std::env::args().collect();
    arguments
        .iter()
        .position(|value| value == name)
        .and_then(|index| arguments.get(index + 1))
        .cloned()
}

fn main() -> Result<(), String> {
    let dump_path = argument("--dump");
    let bench_requested = std::env::args().any(|argument| argument == "--bench");
    if dump_path.is_none() && !bench_requested {
        return Err(
            "usage: lookup_bench --dump <path> | --bench [--container <file> --codebook-id N \
             --indices-id N --rows N --cols N --codebooks N]"
                .to_owned(),
        );
    }
    if let Some(path) = dump_path {
        dump(&path)?;
    }
    if bench_requested {
        let layout = match (
            argument("--codebook-id"),
            argument("--indices-id"),
            argument("--rows"),
            argument("--cols"),
        ) {
            (Some(codebook), Some(indices), Some(rows), Some(cols)) => Some(HpsiVqLayout {
                codebook_tensor_id: codebook.parse().map_err(|_| "bad --codebook-id")?,
                indices_tensor_id: indices.parse().map_err(|_| "bad --indices-id")?,
                rows: rows.parse().map_err(|_| "bad --rows")?,
                cols: cols.parse().map_err(|_| "bad --cols")?,
                codebook_count: argument("--codebooks")
                    .unwrap_or_else(|| "1".to_owned())
                    .parse()
                    .map_err(|_| "bad --codebooks")?,
            }),
            _ => None,
        };
        bench(argument("--container").as_deref(), layout)?;
    }
    Ok(())
}
