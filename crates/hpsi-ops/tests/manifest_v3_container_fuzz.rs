//! Mutation fuzzing of the container binding plane, in process (P0-4Q §14.1, QR7).
//!
//! `fuzz/fuzz_targets/fuzz_manifest_v3_container.rs` is the libFuzzer target: on a
//! machine with an ASan runtime it explores with coverage guidance, and that is
//! what a long campaign should use. This file exists because the campaign also has
//! to be runnable where the sanitizer runtime is absent, and because the
//! properties the target asserts are worth having as a normal regression:
//!
//! * the verifier never panics — the container is untrusted input;
//! * the exit code is one of the three the contract defines;
//! * every line names a code from the closed catalogue, carries the code's plane,
//!   and the report is sorted by plane and then by code;
//! * the same bytes always produce the same report;
//! * a violation in `binding` stops the run, and a schema failure is the only line;
//! * a container whose header does not parse is refused, and the refusal is stable.
//!
//! The mutations are structural, not random: a byte flip in the middle of a payload
//! teaches nothing, while flipping a header count, a directory entry, a declaration
//! field or a provenance class walks the decision tree the plane actually has.
//!
//! The test is `#[ignore]`d so the ordinary matrix stays fast, and it is run with
//! `cargo test -p hpsi-ops --test manifest_v3_container_fuzz -- --ignored --nocapture`.
//! `HPSI_FUZZ_SECONDS` sets the budget (default 90).

use hpsi_ops::manifest_v3::{BindingMode, ContainerSource, Report, Severity, verify_container};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/manifest_v3/container")
}

fn read(path: PathBuf) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

/// The containers the corpus starts from: one per declaration state, plus the
/// artifacts that already carry a defect the mutation can move elsewhere.
const SEEDS: [&str; 8] = [
    "bound.hpsi",
    "legacy.hpsi",
    "class-only.hpsi",
    "no-source-sha.hpsi",
    "qschema-version.hpsi",
    "qclass-conflict.hpsi",
    "qduplicate.hpsi",
    "qtampered-mask.hpsi",
];

/// What each seed must say before any mutation happens.
///
/// This is the part of the campaign that is a specification check rather than a
/// search: a mutation run is only worth its budget if the inputs it starts from
/// already reach the branches the contract names. Each entry is a fixture whose
/// whole purpose is one decision, and the assertion is that the decision has not
/// moved to another plane.
const SEED_EXPECTATIONS: [(&str, &str, &[&str]); 8] = [
    ("bound.hpsi", "declared, fully bound", &[]),
    (
        "legacy.hpsi",
        "pre-B1 artifact, no declaration",
        &["v3.binding.undeclared"],
    ),
    (
        "class-only.hpsi",
        "class without a declaration",
        &["v3.binding.undeclared"],
    ),
    (
        "no-source-sha.hpsi",
        "quantized without a declared digest",
        &["v3.source.sha256_unverifiable"],
    ),
    (
        "qschema-version.hpsi",
        "declaration claims v2",
        &["v3.binding.schema_version"],
    ),
    (
        "qclass-conflict.hpsi",
        "container and document disagree",
        &["v3.binding.class_conflict"],
    ),
    (
        "qduplicate.hpsi",
        "two provenance entries for one name",
        &["v3.binding.metadata_duplicate"],
    ),
    (
        "qtampered-mask.hpsi",
        "one mask byte changed",
        &[
            "v3.source.sha256_mismatch",
            "v3.source.shared_group_unequal",
        ],
    ),
];

/// The codes the mutation campaign must reach, measured rather than assumed.
///
/// A coverage-guided campaign would replace this floor with a coverage report.
/// Here the input generator is a fixed structural mutator, so the honest claim is
/// "this many distinct codes, and these in particular", not "all 71": the schema
/// plane's `v3.schema.limit` needs a document above 64 MiB and `v3.source.missing`
/// needs a container that is missing a tensor the document describes, and neither
/// shape survives a byte-level mutation of these seeds. Both are covered by named
/// cases (QN28 and QN23) instead of by the campaign.
const REACHABLE_FLOOR: [&str; 12] = [
    "v3.binding.class_conflict",
    "v3.binding.declaration",
    "v3.binding.manifest_sha256",
    "v3.binding.metadata_duplicate",
    "v3.binding.metadata_orphan",
    "v3.binding.required",
    "v3.binding.schema_version",
    "v3.binding.undeclared",
    "v3.content.predicate",
    "v3.source.sha256_mismatch",
    "v3.source.sha256_unverifiable",
    "v3.source.shared_group_unequal",
];

/// xorshift64*, so the corpus is reproducible from the seed alone.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next() % bound as u64) as usize
        }
    }
}

/// Where the interesting bytes are, read from the container's own header.
struct Layout {
    metadata: (usize, usize),
    tensors: (usize, usize),
    blocks: (usize, usize),
    integrity: (usize, usize),
    payload: (usize, usize),
}

fn layout(bytes: &[u8]) -> Option<Layout> {
    if bytes.len() < 128 {
        return None;
    }
    let field = |offset: usize| -> u64 {
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("fixed header"))
    };
    let count = |offset: usize| -> usize {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("fixed header")) as usize
    };
    Some(Layout {
        metadata: (field(24) as usize, field(32) as usize),
        tensors: (field(40) as usize, count(48) * 128),
        blocks: (field(56) as usize, count(64) * 64),
        payload: (field(72) as usize, field(80) as usize),
        integrity: (field(88) as usize, count(96) * 32),
    })
}

fn mutate(seed: &[u8], rng: &mut Rng) -> Vec<u8> {
    let mut bytes = seed.to_vec();
    let layout = layout(seed);
    let rounds = 1 + rng.below(4);
    for _ in 0..rounds {
        let choice = rng.below(12);
        match (choice, &layout) {
            // Header fields, which decide how many entries exist and where they are.
            (0, _) => {
                if bytes.len() > 128 {
                    let offset = 16 + rng.below(104);
                    bytes[offset] ^= 1 << rng.below(8);
                }
            }
            // A directory entry: rank, dtype, codec, counts and offsets live here.
            (1, Some(layout)) => {
                let (start, length) = layout.tensors;
                if length > 0 && start + length <= bytes.len() {
                    let at = start + rng.below(length);
                    bytes[at] ^= 1 << rng.below(8);
                }
            }
            // A block entry: logical and payload ranges.
            (2, Some(layout)) => {
                let (start, length) = layout.blocks;
                if length > 0 && start + length <= bytes.len() {
                    let at = start + rng.below(length);
                    bytes[at] ^= 1 << rng.below(8);
                }
            }
            // The declaration and the provenance are JSON inside the metadata region,
            // so a byte flip there is the cheapest way to reach the parser's branches.
            (3, Some(layout)) => {
                let (start, length) = layout.metadata;
                if length > 0 && start + length <= bytes.len() {
                    let at = start + rng.below(length);
                    const JSON: &[u8] = b"{}[]\",:0123456789abcdefghnul truefals";
                    bytes[at] = JSON[rng.below(JSON.len())];
                }
            }
            // Truncation: every directory and region bound is checked against it.
            (4, _) => {
                let keep = rng.below(bytes.len());
                bytes.truncate(keep);
            }
            // Deletion and insertion shift every subsequent offset.
            (5, _) => {
                if bytes.len() > 2 {
                    let at = rng.below(bytes.len());
                    bytes.remove(at);
                }
            }
            (6, _) => {
                let at = rng.below(bytes.len());
                bytes.insert(at, (rng.next() & 0xFF) as u8);
            }
            // A payload byte, so recomputed digests and predicates disagree.
            (7, Some(layout)) => {
                let (start, length) = layout.payload;
                if length > 0 && start + length <= bytes.len() {
                    let at = start + rng.below(length);
                    bytes[at] ^= 0xFF;
                }
            }
            // An integrity record: its CRC or its target.
            (8, Some(layout)) => {
                let (start, length) = layout.integrity;
                if length > 0 && start + length <= bytes.len() {
                    let at = start + rng.below(length);
                    bytes[at] ^= 1 << rng.below(8);
                }
            }
            // A run of zeroes or 0xFF over a region: still shaped like the artifact.
            (9, Some(layout)) => {
                let region = [
                    layout.metadata,
                    layout.tensors,
                    layout.blocks,
                    layout.payload,
                ][rng.below(4)];
                if region.1 > 0 && region.0 + region.1 <= bytes.len() {
                    let fill = if rng.below(2) == 0 { 0 } else { 0xFF };
                    let at = region.0 + rng.below(region.1);
                    let span = (region.0 + region.1 - at).min(1 + rng.below(64));
                    bytes[at..at + span].fill(fill);
                }
            }
            // The whole metadata replaced by a well-formed but unrelated document:
            // the declaration survives, the provenance does not match.
            (10, Some(layout)) => {
                let (start, length) = layout.metadata;
                if length > 2 && start + length <= bytes.len() {
                    let replacement =
                        br#"{"format":"hpsi","metadata_version":1,"tensor_names":[]}"#;
                    let span = replacement.len().min(length);
                    bytes[start..start + span].copy_from_slice(&replacement[..span]);
                }
            }
            // Almost nothing: a single bit, which is the case most likely to pass
            // every check except one.
            (_, _) => {
                if !bytes.is_empty() {
                    let at = rng.below(bytes.len());
                    bytes[at] ^= 1 << rng.below(8);
                }
            }
        }
    }
    bytes
}

fn document_mutations() -> Vec<Vec<u8>> {
    let Some(document) = read(fixtures().join("documents/manifest-clean.json")) else {
        return Vec::new();
    };
    let mut out = vec![document.clone()];
    let mut rng = Rng(0x5DEE_CE66_D1CE_1234);
    // The document side has its own shape: a wrong name, a wrong digest, a
    // truncated JSON, and a document cut in the middle of a key.
    for (needle, replacement) in [
        (
            b"\"class\":\"norm\"".as_slice(),
            b"\"class\":\"bias\"".as_slice(),
        ),
        (
            b"\"disposition\":\"preserve_raw\"".as_slice(),
            b"\"disposition\":\"quantize_vq\"".as_slice(),
        ),
    ] {
        if let Some(at) = find(&document, needle) {
            let mut copy = document.clone();
            let span = replacement.len().min(needle.len());
            copy[at..at + span].copy_from_slice(&replacement[..span]);
            out.push(copy);
        }
    }
    for _ in 0..3 {
        let mut copy = document.clone();
        let at = rng.below(copy.len());
        copy[at] ^= 1 << rng.below(8);
        out.push(copy);
    }
    if document.len() > 8 {
        out.push(document[..document.len() / 2].to_vec());
    }
    out.push(Vec::new());
    out
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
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

/// Every property the verifier promises about one report.
fn properties(report: &Report, mode: BindingMode, seen: &mut Stats) {
    let exit = report.exit_code();
    assert!(
        exit <= 2,
        "exit {exit} is outside the contract's three values in {mode:?}"
    );
    for line in &report.lines {
        assert!(
            hpsi_ops::manifest_v3::CODES
                .iter()
                .any(|code| code.id == line.code),
            "code {} is not in the catalogue",
            line.code
        );
        assert!(!line.detail.is_empty(), "a line reached the report empty");
        assert!(
            matches!(line.severity, Severity::Violation | Severity::Finding),
            "severity is one of the two"
        );
        seen.codes.insert(line.code);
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
    if report.lines.iter().any(|line| rank(line.code) == 0) {
        assert_eq!(
            report.lines.len(),
            1,
            "a schema failure must be the only line"
        );
    }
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
        seen.stopped.insert(());
    }
    if report.lines.is_empty() {
        seen.clean += 1;
    }
}

#[derive(Default)]
struct Stats {
    codes: BTreeSet<&'static str>,
    stopped: BTreeSet<()>,
    clean: usize,
}

#[test]
#[ignore = "the campaign runs on demand; `cargo test` stays fast"]
fn container_mutation_fuzz_campaign() {
    let seconds: u64 = std::env::var("HPSI_FUZZ_SECONDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(90);
    let seeds: Vec<Vec<u8>> = SEEDS
        .iter()
        .filter_map(|name| read(fixtures().join("containers").join(name)))
        .collect();
    assert!(!seeds.is_empty(), "no seed container is present");
    let documents = document_mutations();
    assert!(!documents.is_empty(), "the fixture document is missing");

    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut stats = Stats::default();
    let mut runs = 0_usize;
    let mut refused = 0_usize;
    let mut modes = BTreeSet::new();
    let started = Instant::now();
    let budget = Duration::from_secs(seconds);

    // Before mutating anything: every seed must still produce the defect it was
    // built for, in the plane the contract puts it in.
    let Some(clean) = read(fixtures().join("documents/manifest-clean.json")) else {
        panic!("the fixture document is missing");
    };
    for (name, description, expected) in SEED_EXPECTATIONS {
        let Some(bytes) = read(fixtures().join("containers").join(name)) else {
            continue;
        };
        let source = ContainerSource::from_memory(bytes).expect("fixture opens");
        let report = verify_container(&clean, &source, None, BindingMode::Optional);
        let observed: BTreeSet<&str> = report.lines.iter().map(|line| line.code).collect();
        for code in expected {
            assert!(
                observed.contains(code),
                "{name} ({description}) did not produce {code}; it produced {observed:?}"
            );
        }
    }

    while started.elapsed() < budget {
        let seed = &seeds[rng.below(seeds.len())];
        let bytes = mutate(seed, &mut rng);
        let document = &documents[rng.below(documents.len())];
        let mode = if rng.below(2) == 0 {
            BindingMode::Optional
        } else {
            BindingMode::Required
        };
        modes.insert(format!("{mode:?}"));

        match ContainerSource::from_memory(bytes.clone()) {
            Ok(source) => {
                let first = verify_container(document, &source, None, mode);
                properties(&first, mode, &mut stats);
                let second = verify_container(document, &source, None, mode);
                assert_eq!(
                    first.render(),
                    second.render(),
                    "two runs of one input disagreed"
                );
                assert_eq!(first.exit_code(), second.exit_code());
            }
            Err(_) => {
                refused += 1;
                // A refused artifact must be refused identically on a second read.
                assert!(
                    ContainerSource::from_memory(bytes).is_err(),
                    "the same bytes opened differently"
                );
            }
        }
        runs += 1;
    }

    let elapsed = started.elapsed();
    println!(
        "runs={runs} refused={refused} accepted={} clean_reports={} duration={:.1}s rate={:.0}/s",
        runs - refused,
        stats.clean,
        elapsed.as_secs_f64(),
        runs as f64 / elapsed.as_secs_f64()
    );
    println!("modes={modes:?} binding_stops={} ", stats.stopped.len());
    println!("codes seen ({}):", stats.codes.len());
    for code in &stats.codes {
        println!("  {code}");
    }

    // A campaign that never opened an artifact would still be "green"; these floors
    // are what stops an empty corpus from counting as evidence.
    assert!(runs > 1000, "only {runs} runs in {seconds}s");
    assert!(refused > 0, "no input was ever refused");
    assert!(runs - refused > 0, "no input was ever accepted");
    assert!(
        stats.stopped.len() == 1,
        "the binding stop was never exercised"
    );
    let missing: Vec<&str> = REACHABLE_FLOOR
        .iter()
        .copied()
        .filter(|code| !stats.codes.contains(code))
        .collect();
    assert!(
        missing.is_empty(),
        "the campaign never reached: {missing:?}"
    );
}
