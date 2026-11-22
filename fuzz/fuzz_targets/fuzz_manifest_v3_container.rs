#![no_main]

//! Exercises the container binding plane on arbitrary bytes (P0-4Q §14.1, QR7).
//!
//! The input is a length-prefixed pair: four little-endian bytes naming the
//! document length, that many document bytes, and the rest is a whole HPSI
//! artifact. Keeping both in one input is what lets the target reach the planes
//! that only exist when the two sides agree about which model this is.
//!
//! Five properties are checked on every input, because each is a claim the
//! verifier makes about itself:
//!
//! * it never panics — the container is untrusted input and a crash would be a
//!   denial of service in the only component that is supposed to distrust it;
//! * when the artifact opens, the exit code is one of the three the contract
//!   defines, every line names a code from the closed catalogue of 71, every line
//!   carries a detail, and the report is sorted by plane and then by code;
//! * the report is identical on a second run, because §9.3 promises both
//!   implementations produce the same sequence of lines;
//! * a schema failure is the only line of the report, and a violation in the
//!   `binding` plane is the last thing the run says (§9.2);
//! * a container that does not open is refused with an error and produces no
//!   report at all, which is the same shape the CLI has.
//!
//! A refusal is never asserted to carry particular wording: the contract fixes
//! codes and ordering, not prose, and freezing prose here would fail on every
//! improvement to a diagnostic.

use hpsi_ops::manifest_v3::{self, BindingMode, ContainerSource, Report, Severity};
use libfuzzer_sys::fuzz_target;
use std::path::PathBuf;

const MAX_INPUT: usize = 1024 * 1024;
const MAX_DOCUMENT: usize = 256 * 1024;

fn fixture(name: &str) -> Option<PathBuf> {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/manifest_v3");
    let path = base.join(name);
    path.exists().then_some(path)
}

fn rank(code: &str) -> u8 {
    match code.split('.').nth(1) {
        Some("schema") => 0,
        Some("binding") => 1,
        Some("profile") => 2,
        Some("source") => 3,
        Some("content") => 4,
        _ => 5,
    }
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT {
        return;
    }
    // The pinned document only pins the *shape* of the search: it is what makes
    // the binding plane reachable, and its bytes are fuzzed like any other input.
    let Some(document) = fixture("real-pythia70m/manifest-v3.json") else {
        return;
    };
    let config = fixture("real-pythia70m/config.json");
    let document_bytes = match std::fs::read(&document) {
        Ok(bytes) => bytes,
        Err(_) => return,
    };
    let config_bytes = config.and_then(|path| std::fs::read(path).ok());

    // A truncated or absent separator means "the whole input is a container".
    let (prefix, container_bytes) = match data.split_at_checked(4) {
        Some((head, rest)) => {
            let length = u32::from_le_bytes([head[0], head[1], head[2], head[3]]) as usize;
            match rest.split_at_checked(length.min(MAX_DOCUMENT)) {
                Some((mutated, tail)) => {
                    // The document segment is fuzzed by XOR-ing it onto the
                    // pinned document: pure noise would never survive the schema
                    // plane, so the search would never reach `binding`.
                    let mut merged = document_bytes.clone();
                    for (slot, byte) in merged.iter_mut().zip(mutated.iter()) {
                        *slot ^= *byte;
                    }
                    (Some(merged), tail)
                }
                None => (None, rest),
            }
        }
        None => (None, data),
    };

    match ContainerSource::from_memory(container_bytes.to_vec()) {
        Ok(source) => {
            let document = prefix.unwrap_or_else(|| document_bytes.clone());
            check(&document, config_bytes.as_deref(), &source);
        }
        Err(_) => {
            // An unreadable artifact must be refused before any report exists.
            assert!(
                ContainerSource::from_memory(container_bytes.to_vec()).is_err(),
                "the same bytes opened twice differently"
            );
        }
    }
});

fn check(document: &[u8], config: Option<&[u8]>, source: &ContainerSource) {
    for mode in [BindingMode::Optional, BindingMode::Required] {
        let first = manifest_v3::verify_container(document, source, config, mode);
        properties(&first, mode);

        let second = manifest_v3::verify_container(document, source, config, mode);
        assert_eq!(
            first.render(),
            second.render(),
            "the same bytes produced two different reports"
        );
    }
}

fn properties(report: &Report, mode: BindingMode) {
    let exit = report.exit_code();
    assert!(
        exit <= 2,
        "exit code {exit} is outside the contract's three values"
    );
    for line in &report.lines {
        assert!(
            manifest_v3::CODES.iter().any(|code| code.id == line.code),
            "code {} is not in the catalogue",
            line.code
        );
        assert!(
            matches!(line.severity, Severity::Violation | Severity::Finding),
            "severity is one of the two"
        );
        assert!(!line.detail.is_empty(), "every line carries a detail");
        // §9.4: the summary lines are not diagnostics and never carry a code.
        assert!(
            !line.code.is_empty(),
            "a line reached the report without a code in {mode:?}"
        );
    }
    for window in report.lines.windows(2) {
        let left = (&window[0].code, window[0].name.as_bytes());
        let right = (&window[1].code, window[1].name.as_bytes());
        if rank(window[0].code) == rank(window[1].code) {
            assert!(left <= right, "the report is not sorted");
        } else {
            assert!(
                rank(window[0].code) < rank(window[1].code),
                "planes are out of order"
            );
        }
    }
    // A document that fails the schema must stop there.
    if report.lines.iter().any(|line| rank(line.code) == 0) {
        assert_eq!(
            report.lines.len(),
            1,
            "a schema failure must be the only line"
        );
    }
    // A violation in `binding` stops the run, so nothing may follow it (§9.2).
    if report
        .lines
        .iter()
        .any(|line| line.code.starts_with("v3.binding.") && line.severity == Severity::Violation)
    {
        assert!(
            report
                .lines
                .iter()
                .all(|line| line.code.starts_with("v3.binding.")),
            "a binding violation did not stop the run"
        );
    }
}
