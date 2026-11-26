#![no_main]

//! Exercises the VQ surface of `hpsi-ops` on accepted containers: layout
//! resolution from provenance, companion lookup, executor construction and a
//! bounded row-range matvec.
//!
//! The executor reads payload blocks through the reader, so this target also
//! covers block offsets and lengths once a container passes structural
//! validation. Allocations are capped independently of the declared shape.

use std::sync::Arc;

use hpsi_format::{MemorySource, ModelReader, ReaderLimits};
use hpsi_ops::{ProjectionExecutor, audit_container, resolve_vq_layout};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT: usize = 1024 * 1024;
const MAX_TENSORS: usize = 4;
const MAX_ELEMENTS: usize = 1 << 20;
const MAX_DIMENSION: usize = 1 << 16;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT {
        return;
    }
    let source = Arc::new(MemorySource::new(data.to_vec()));
    let Ok(reader) = ModelReader::open(source, &ReaderLimits::default()) else {
        return;
    };

    let audit = audit_container(&reader, None);
    let mut attempted = 0_usize;
    for facts in &audit.tensors {
        if attempted >= MAX_TENSORS {
            break;
        }
        if facts.disposition != "quantize_vq" || facts.source_shape.len() != 2 {
            continue;
        }
        attempted += 1;
        let Ok(resolved) = resolve_vq_layout(&reader, &facts.name, None, true) else {
            continue;
        };
        let layout = resolved.layout;
        if layout.rows() > MAX_DIMENSION || layout.cols() > MAX_DIMENSION {
            // Construction still validates the pair without allocating the
            // matvec buffers.
            let _ = ProjectionExecutor::new(&reader, layout);
            continue;
        }
        if layout.rows().saturating_mul(layout.cols()) > MAX_ELEMENTS {
            let _ = ProjectionExecutor::new(&reader, layout);
            continue;
        }
        let Ok(executor) = ProjectionExecutor::new(&reader, layout) else {
            continue;
        };
        let input = vec![0.0_f32; layout.cols()];
        let mut rows = vec![0.0_f32; layout.rows().min(4)];
        let _ = executor.matvec_rows(&input, 0, &mut rows);
    }
});
