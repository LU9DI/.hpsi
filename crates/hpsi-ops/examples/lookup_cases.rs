//! Case-matrix dump for the B2.2 differential validation of the lookup kernel.
//!
//! Reads a JSON case list and, for every case, runs the kernel through its public
//! entry point and writes back exactly what it consumed and produced:
//!
//! * the codebook as raw `f32` bits and the selector stream as bytes, so an
//!   independent implementation can decode from the same input rather than from a
//!   rendering of it;
//! * the decoded output as raw `f32` bits, so the comparison is bitwise;
//! * optionally, the `matvec` output for a one-hot input, which is the third opinion
//!   the validation compares against;
//! * the kernel's own error message when the case is one the contract refuses.
//!
//! Nothing here decides whether a case is correct: the Python driver in
//! `tests/test_lookup_b22_differential.py` does. This example only records evidence.
//!
//! ```text
//! cargo run --release -p hpsi-ops --example lookup_cases -- --cases cases.json --out evidence.json
//! ```

use hpsi_format::{MemorySource, ModelReader, ModelWriter, ReaderLimits};
use hpsi_ops::{HpsiVqExecutor, HpsiVqLayout, VqConfig, VqMatrix, VqMatrixView};
use serde_json::{Value, json};
use std::io::Cursor;
use std::sync::Arc;

const GROUP: usize = 8;

struct Case {
    name: String,
    kind: String,
    rows: usize,
    cols: usize,
    codebooks: usize,
    block_rows: usize,
    codebook_bits: Option<Vec<u32>>,
    selectors_hex: Option<String>,
    ids: Vec<u32>,
    matvec: bool,
}

fn parse_case(value: &Value) -> Result<Case, String> {
    let number = |key: &str| -> Result<usize, String> {
        value
            .get(key)
            .and_then(Value::as_u64)
            .map(|raw| raw as usize)
            .ok_or_else(|| format!("case is missing `{key}`"))
    };
    Ok(Case {
        name: value
            .get("name")
            .and_then(Value::as_str)
            .ok_or("case is missing `name`")?
            .to_owned(),
        kind: value
            .get("kind")
            .and_then(Value::as_str)
            .unwrap_or("view")
            .to_owned(),
        rows: number("rows")?,
        cols: number("cols")?,
        codebooks: number("codebooks").unwrap_or(1),
        block_rows: number("block_rows").unwrap_or(8),
        codebook_bits: value
            .get("codebook_bits")
            .and_then(Value::as_array)
            .map(|bits| {
                bits.iter()
                    .filter_map(Value::as_u64)
                    .map(|raw| raw as u32)
                    .collect()
            }),
        selectors_hex: value
            .get("selectors_hex")
            .and_then(Value::as_str)
            .map(str::to_owned),
        ids: value
            .get("ids")
            .and_then(Value::as_array)
            .map(|ids| {
                ids.iter()
                    .filter_map(Value::as_u64)
                    .map(|raw| raw as u32)
                    .collect()
            })
            .unwrap_or_default(),
        matvec: value
            .get("matvec")
            .and_then(Value::as_bool)
            .unwrap_or(false),
    })
}

fn bits_to_floats(bits: &[u32]) -> Vec<f32> {
    bits.iter().map(|value| f32::from_bits(*value)).collect()
}

fn bytes_to_floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn floats_to_bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn hex_to_bytes(hex: &str) -> Result<Vec<u8>, String> {
    if hex.len() % 2 != 0 {
        return Err("selector hex has an odd length".to_owned());
    }
    (0..hex.len())
        .step_by(2)
        .map(|index| {
            u8::from_str_radix(&hex[index..index + 2], 16)
                .map_err(|_| "selector hex is not valid hexadecimal".to_owned())
        })
        .collect()
}

fn encoded_matrix(
    rows: usize,
    cols: usize,
    codebooks: usize,
    block_rows: usize,
) -> Result<Vec<u8>, String> {
    let weights: Vec<f32> = (0..rows * cols)
        .map(|index| {
            let value = index as f32;
            (value * 0.017).sin() * 0.6 + (value * 0.0031).cos() * 0.2
        })
        .collect();
    let matrix = VqMatrix::encode(
        &weights,
        rows,
        cols,
        VqConfig {
            codebook_count: codebooks,
            iterations: 4,
            ..VqConfig::default()
        },
    )
    .map_err(|error| format!("encode failed: {error:?}"))?;
    let selector_bytes = block_rows * (cols / GROUP) * codebooks / 2;
    let tensors = matrix
        .to_hpsi_tensors(10, 11, selector_bytes.max(1))
        .map_err(|error| format!("tensor export failed: {error:?}"))?;
    let mut artifact = Cursor::new(Vec::new());
    ModelWriter::write(&mut artifact, &tensors)
        .map_err(|error| format!("write failed: {error}"))?;
    Ok(artifact.into_inner())
}

fn read_tensor(reader: &ModelReader, tensor_id: u32) -> Result<Vec<u8>, String> {
    let tensor = reader
        .tensor(tensor_id)
        .map_err(|error| format!("missing tensor {tensor_id}: {error}"))?;
    let mut bytes = Vec::new();
    for block in 0..tensor.block_count {
        bytes.extend_from_slice(
            &reader
                .read_block(tensor_id, block)
                .map_err(|error| format!("block read failed: {error}"))?
                .payload,
        );
    }
    Ok(bytes)
}

/// What a case produced: codebook bits, selector bytes, output, and optionally the
/// one-hot `matvec` column.
struct CaseOutput {
    codebook_bits: Vec<u32>,
    selectors: Vec<u8>,
    output: Vec<f32>,
    matvec: Option<Vec<f32>>,
}

/// Run one case, capturing refusal instead of failing the run.
fn run(view_case: &Case) -> Value {
    let mut record = json!({
        "name": view_case.name,
        "kind": view_case.kind,
        "rows": view_case.rows,
        "cols": view_case.cols,
        "codebooks": view_case.codebooks,
        "block_rows": view_case.block_rows,
        "ids": view_case.ids,
    });

    let outcome: Result<CaseOutput, String> = (|| match view_case.kind.as_str() {
        "view" => {
            let (codebook, selectors) = match (&view_case.codebook_bits, &view_case.selectors_hex) {
                (Some(bits), Some(hex)) => (bits_to_floats(bits), hex_to_bytes(hex)?),
                _ => {
                    let artifact = encoded_matrix(
                        view_case.rows,
                        view_case.cols,
                        view_case.codebooks,
                        view_case.block_rows,
                    )?;
                    let reader = ModelReader::open(
                        Arc::new(MemorySource::new(artifact)),
                        &ReaderLimits::default(),
                    )
                    .map_err(|error| format!("open failed: {error}"))?;
                    (
                        bytes_to_floats(&read_tensor(&reader, 10)?),
                        read_tensor(&reader, 11)?,
                    )
                }
            };
            let view = VqMatrixView::new(
                view_case.rows,
                view_case.cols,
                view_case.codebooks,
                &codebook,
                &selectors,
            )
            .map_err(|error| format!("view rejected: {}", error.0))?;
            let mut output = vec![0.0_f32; view_case.ids.len() * view_case.cols];
            view.decode_rows(&view_case.ids, &mut output)
                .map_err(|error| format!("decode rejected: {}", error.0))?;
            let matvec = if view_case.matvec {
                let mut column = vec![0.0_f32; view_case.cols];
                column[0] = 1.0;
                let mut whole = vec![0.0_f32; view_case.rows];
                view.matvec(&column, &mut whole)
                    .map_err(|error| format!("matvec rejected: {}", error.0))?;
                Some(whole)
            } else {
                None
            };
            Ok(CaseOutput {
                codebook_bits: floats_to_bits(&codebook),
                selectors,
                output,
                matvec,
            })
        }
        "container" => {
            let artifact = encoded_matrix(
                view_case.rows,
                view_case.cols,
                view_case.codebooks,
                view_case.block_rows,
            )?;
            let reader = ModelReader::open(
                Arc::new(MemorySource::new(artifact)),
                &ReaderLimits::default(),
            )
            .map_err(|error| format!("open failed: {error}"))?;
            let codebook = read_tensor(&reader, 10)?;
            let selectors = read_tensor(&reader, 11)?;
            let mut executor = HpsiVqExecutor::new(
                &reader,
                HpsiVqLayout {
                    codebook_tensor_id: 10,
                    indices_tensor_id: 11,
                    rows: view_case.rows,
                    cols: view_case.cols,
                    codebook_count: view_case.codebooks,
                },
            )
            .map_err(|error| format!("executor rejected: {}", error.0))?;
            let mut output = vec![0.0_f32; view_case.ids.len() * view_case.cols];
            executor
                .lookup_rows(&view_case.ids, &mut output)
                .map_err(|error| format!("lookup rejected: {}", error.0))?;
            let codebook_bits: Vec<u32> = codebook
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
                .collect();
            Ok(CaseOutput {
                codebook_bits,
                selectors,
                output,
                matvec: None,
            })
        }
        other => Err(format!("unknown case kind `{other}`")),
    })();

    match outcome {
        Ok(CaseOutput {
            codebook_bits,
            selectors,
            output,
            matvec,
        }) => {
            record["codebook_bits"] = json!(codebook_bits);
            record["selectors_hex"] =
                json!(selectors.iter().fold(String::new(), |mut text, byte| {
                    use std::fmt::Write;
                    let _ = write!(text, "{byte:02x}");
                    text
                }));
            record["bytes_per_row"] = json!(view_case.cols / GROUP * view_case.codebooks / 2);
            record["output_bits"] = json!(floats_to_bits(&output));
            if let Some(matvec) = matvec {
                record["matvec_one_hot_bits"] = json!(floats_to_bits(&matvec));
                record["matvec_column"] = json!(0);
            }
            record["error"] = Value::Null;
        }
        Err(message) => {
            record["error"] = json!(message);
        }
    }
    record
}

fn main() -> Result<(), String> {
    let arguments: Vec<String> = std::env::args().collect();
    let value_of = |flag: &str| {
        arguments
            .iter()
            .position(|argument| argument == flag)
            .and_then(|index| arguments.get(index + 1))
            .cloned()
    };
    let cases_path =
        value_of("--cases").ok_or("usage: lookup_cases --cases <json> [--out <json>]")?;
    let output_path = value_of("--out");

    let text = std::fs::read_to_string(&cases_path).map_err(|error| error.to_string())?;
    let document: Value = serde_json::from_str(&text).map_err(|error| error.to_string())?;
    let cases = document
        .get("cases")
        .and_then(Value::as_array)
        .ok_or("case file must contain a `cases` array")?;

    let mut results = Vec::with_capacity(cases.len());
    for value in cases {
        let case = parse_case(value)?;
        results.push(run(&case));
    }
    let rendered = serde_json::to_string_pretty(&json!({ "cases": results }))
        .map_err(|error| error.to_string())?;
    match output_path {
        Some(path) => {
            std::fs::write(path, &rendered).map_err(|error| error.to_string())?;
            println!("wrote {} case records", results.len());
        }
        None => println!("{rendered}"),
    }
    Ok(())
}
