#![no_main]

//! Exercises the container-facing surface of `hpsi-ops`: opening, provenance
//! audit, tensor-name resolution and projection discovery.
//!
//! The input is an arbitrary HPSI container. Opening already rejects most
//! mutations; accepted containers reach `audit_container`, which parses every
//! provenance entry, resolves tensor names and validates declared layouts. Name
//! resolution is repeated for a bounded sample of names so the audit's
//! set/index paths are fuzzed without turning the target into an accidental
//! quadratic workload.

use std::sync::Arc;

use hpsi_format::{MemorySource, ModelReader, ReaderLimits};
use hpsi_ops::{audit_container, resolve_vq_layout};
use libfuzzer_sys::fuzz_target;

const MAX_INPUT: usize = 1024 * 1024;
const MAX_RESOLUTIONS: usize = 8;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT {
        return;
    }
    let source = Arc::new(MemorySource::new(data.to_vec()));
    let Ok(reader) = ModelReader::open(source, &ReaderLimits::default()) else {
        return;
    };

    let audit = audit_container(&reader, None);
    let mut resolved = 0_usize;
    for facts in &audit.tensors {
        if resolved >= MAX_RESOLUTIONS {
            break;
        }
        if facts.source_shape.len() != 2 {
            continue;
        }
        // Both gates: the strict one rejects unconfirmed layouts, the lenient
        // one continues into companion lookup and physical validation.
        let _ = resolve_vq_layout(&reader, &facts.name, None, false);
        let _ = resolve_vq_layout(&reader, &facts.name, None, true);
        resolved += 1;
    }
    for name in reader
        .metadata
        .tensor_names
        .iter()
        .take(MAX_RESOLUTIONS.saturating_sub(resolved))
    {
        let _ = resolve_vq_layout(&reader, name, None, true);
    }
});
