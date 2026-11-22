#![no_main]

//! Exercises the version 3 verifier on arbitrary document bytes.
//!
//! The source is fixed and valid, so every input reaches the profile, source and
//! content planes as often as the schema allows. Four properties are checked on
//! every input, because each is a claim the verifier makes about itself:
//!
//! * it never panics — a manifest is untrusted input and a crash would be a
//!   denial of service in the only component that is supposed to distrust it;
//! * the exit code is one of the three the contract defines;
//! * every line names a code from the closed catalogue of 71 — a verifier that
//!   invents a code has quietly become a second specification;
//! * the report is identical on a second run and already sorted, because §9.3
//!   promises both implementations produce the same sequence of lines.
//!
//! A rejection is never asserted to carry particular wording: the contract fixes
//! codes and ordering, not prose, and freezing prose here would fail on every
//! improvement to a diagnostic.

use hpsi_ops::manifest_v3::{self, Severity, Source};
use libfuzzer_sys::fuzz_target;
use std::cell::OnceCell;
use std::path::PathBuf;

thread_local! {
    /// Opening the fixed source once keeps the throughput about the document, not
    /// about the file system. libFuzzer runs one thread per process.
    static SOURCE: OnceCell<Source> = const { OnceCell::new() };
}

const MAX_INPUT: usize = 256 * 1024;

fn fixture(name: &str) -> Option<PathBuf> {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/manifest_v3");
    let path = base.join(name);
    path.exists().then_some(path)
}

fn rank(code: &str) -> u8 {
    match code.split('.').nth(1) {
        Some("schema") => 0,
        // `binding` exists only in container mode, which this target never
        // enters, but the catalogue is shared and the ordering must stay total.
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
    let Some(source_path) = fixture("suite/sources/N3.safetensors") else {
        return;
    };
    SOURCE.with(|cell| {
        let source = cell.get_or_init(|| Source::open(&source_path).expect("fixture source opens"));
        check(data, source);
    });
});

fn check(data: &[u8], source: &Source) {
    let first = manifest_v3::verify(data, source, None);

    let exit = first.exit_code();
    assert!(
        exit <= 2,
        "exit code {exit} is outside the contract's three values"
    );
    for line in &first.lines {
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
    }
    for window in first.lines.windows(2) {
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

    let second = manifest_v3::verify(data, source, None);
    assert_eq!(
        first.render(),
        second.render(),
        "the same bytes produced two different reports"
    );

    // A document that fails the schema must stop there: the report carries one
    // schema line and no other plane, because nothing else can be meaningful.
    if first.lines.iter().any(|line| rank(line.code) == 0) {
        assert_eq!(
            first.lines.len(),
            1,
            "a schema failure must be the only line"
        );
    }
}
