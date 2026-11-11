//! Regression guard for F-01: the provenance audit must not be quadratic in the
//! number of declared entries.
//!
//! The two containers differ by 8x in entry count. The pre-fix audit compared
//! every entry against every previously seen name, so it grew by about 64x;
//! a linear audit grows by about 8x. The 24x threshold separates the two with a
//! 3x margin on either side, which tolerates scheduler noise without encoding
//! an absolute time budget. Each measurement is the minimum of three rounds, so
//! a single stall is discarded.

use hpsi_format::{
    DType, FormatError, MemorySource, ModelReader, ModelWriter, ReaderLimits, StreamingTensorInput,
};
use hpsi_ops::audit_container;
use serde_json::json;
use std::hint::black_box;
use std::io::{Cursor, Write};
use std::sync::Arc;
use std::time::Instant;

const SMALL: usize = 10_000;
const LARGE: usize = 80_000;
const ROUNDS: usize = 3;
const MAX_RATIO: f64 = 24.0;

fn container(entry_count: usize) -> Vec<u8> {
    let inputs = vec![StreamingTensorInput {
        tensor_id: 1,
        name: "w".to_owned(),
        dtype: DType::F32,
        dimensions: vec![1, 1],
        block_lengths: vec![4],
    }];
    let entries: Vec<serde_json::Value> = (0..entry_count)
        .map(|index| json!({ "name": format!("t{index}") }))
        .collect();
    let mut output = Cursor::new(Vec::new());
    ModelWriter::write_streaming_with_metadata(
        &mut output,
        &inputs,
        Some(json!({ "user": { "source_tensors": entries } })),
        |tensor_index, _block_index, sink: &mut dyn Write| {
            if tensor_index != 0 {
                return Err(FormatError::InvalidBlock("unexpected tensor index"));
            }
            sink.write_all(&[0_u8; 4])
                .map_err(|_| FormatError::InvalidBlock("scaling write failed"))?;
            Ok(4)
        },
    )
    .expect("scaling container must write");
    output.into_inner()
}

/// Best-of-rounds audit time, in milliseconds, for one container.
fn best_audit_ms(bytes: &[u8], expected_findings: usize) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..ROUNDS {
        let source = Arc::new(MemorySource::new(bytes.to_vec()));
        let reader = ModelReader::open(source, &ReaderLimits::default()).expect("open");
        let start = Instant::now();
        let audit = audit_container(&reader, None);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        black_box(audit.tensors.len());
        assert_eq!(audit.invalid.len(), expected_findings);
        best = best.min(elapsed);
    }
    best
}

#[test]
fn provenance_audit_grows_linearly_not_quadratically() {
    let small = container(SMALL);
    let large = container(LARGE);
    let small_ms = best_audit_ms(&small, SMALL);
    let large_ms = best_audit_ms(&large, LARGE);
    let ratio = large_ms / small_ms.max(f64::MIN_POSITIVE);
    assert!(
        ratio < MAX_RATIO,
        "8x more entries took {ratio:.1}x the time ({small_ms:.3} ms -> {large_ms:.3} ms); \
         a quadratic audit costs about 64x"
    );
}
