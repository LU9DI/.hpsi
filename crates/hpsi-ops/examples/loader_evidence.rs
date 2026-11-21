//! B2.5 — what a safe load costs, measured rather than estimated.
//!
//! Every figure printed here is taken by the loader itself (`LoadPhases`) or by a
//! source wrapper that counts the reads it performs. Nothing is derived from a
//! different measurement, and nothing is extrapolated: the near-limit cases are
//! actual loads at `needed - 1`, `needed` and `needed + 1` resident bytes.
//!
//! Usage, from the repository root:
//!
//! ```text
//! cargo run -q -p hpsi-ops --example loader_evidence -- fixture
//! cargo run -q -p hpsi-ops --example loader_evidence -- pythia
//! cargo run -q -p hpsi-ops --example loader_evidence -- pythia open|verify|masks|load
//!
//! The optional third argument stops after one stage, so the peak working set of
//! a run can be attributed to a stage instead of to the whole pipeline.
//! ```
//!
//! `pythia` needs the pinned artifact at `.tmp-phase4/phaseV3R/pythia94.hpsi`,
//! which is never downloaded by this example. The peak working set is measured
//! from outside the process (see the audit report for the exact command), because
//! a Rust example cannot read its own high-water mark without a platform call.

use hpsi_format::RandomAccessSource;
use hpsi_ops::loader::{LoadError, LoaderLimits, SafeLoader};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Counts the reads the loader performs, split at the payload boundary.
struct Counting {
    inner: Arc<dyn RandomAccessSource>,
    payload_start: u64,
    reads: AtomicU64,
    bytes: AtomicU64,
    payload_reads: AtomicU64,
    payload_bytes: AtomicU64,
}

impl Counting {
    fn new(inner: Arc<dyn RandomAccessSource>, payload_start: u64) -> Self {
        Self {
            inner,
            payload_start,
            reads: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            payload_reads: AtomicU64::new(0),
            payload_bytes: AtomicU64::new(0),
        }
    }

    fn snapshot(&self) -> (u64, u64, u64, u64) {
        (
            self.reads.load(Ordering::Relaxed),
            self.bytes.load(Ordering::Relaxed),
            self.payload_reads.load(Ordering::Relaxed),
            self.payload_bytes.load(Ordering::Relaxed),
        )
    }
}

impl RandomAccessSource for Counting {
    fn len(&self) -> hpsi_format::Result<u64> {
        self.inner.len()
    }

    fn read_exact_at(&self, offset: u64, buffer: &mut [u8]) -> hpsi_format::Result<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(buffer.len() as u64, Ordering::Relaxed);
        if offset >= self.payload_start {
            self.payload_reads.fetch_add(1, Ordering::Relaxed);
            self.payload_bytes
                .fetch_add(buffer.len() as u64, Ordering::Relaxed);
        }
        self.inner.read_exact_at(offset, buffer)
    }
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn escape(text: &str) -> String {
    text.replace('\\', "\\\\").replace('"', "\\\"")
}

fn failure_name(error: &LoadError) -> String {
    format!("{:?}", error.failure)
}

fn main() {
    let which = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "fixture".to_owned());
    let repo = repository();

    let (document, config, container, label) = match which.as_str() {
        "fixture" => (
            std::fs::read(
                repo.join("tests/fixtures/manifest_v3/container/documents/manifest-clean.json"),
            )
            .expect("fixture document"),
            std::fs::read(repo.join("tests/fixtures/manifest_v3/container/documents/config.json"))
                .expect("fixture config"),
            repo.join("tests/fixtures/manifest_v3/container/containers/bound.hpsi"),
            "bound.hpsi",
        ),
        "pythia" => {
            let artifact = repo.join(".tmp-phase4/phaseV3R/pythia94.hpsi");
            assert!(
                artifact.is_file(),
                "the pinned artifact is not present; this example never downloads it"
            );
            (
                std::fs::read(
                    repo.join("tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"),
                )
                .expect("pythia manifest"),
                std::fs::read(repo.join("tests/fixtures/manifest_v3/real-pythia70m/config.json"))
                    .expect("pythia config"),
                artifact,
                "pythia94.hpsi",
            )
        }
        other => panic!("unknown target `{other}`; use `fixture` or `pythia`"),
    };

    // Read only the eight header bytes this example needs. Loading the whole
    // container here would put its size into the process's high-water mark and
    // make the peak working set a measurement of the instrument.
    let (file_bytes, payload_start) = {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = std::fs::File::open(&container).expect("open container");
        let file_bytes = file.metadata().expect("metadata").len();
        file.seek(SeekFrom::Start(72)).expect("seek");
        let mut header = [0_u8; 8];
        file.read_exact(&mut header).expect("read payload offset");
        (file_bytes, u64::from_le_bytes(header))
    };

    let mut out = std::io::stdout();
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"target\": \"{}\",", escape(label)).unwrap();
    writeln!(out, "  \"file_bytes\": {file_bytes},").unwrap();
    writeln!(out, "  \"payload_region_start\": {payload_start},").unwrap();

    // --- optional: stop after one stage, so the peak working set can be
    // attributed to a stage instead of to the whole pipeline -----------------
    if let Some(until) = std::env::args().nth(2) {
        match until.as_str() {
            "open" => {
                let source: Arc<dyn RandomAccessSource> =
                    Arc::new(hpsi_format::FileSource::open(&container).expect("open"));
                let reader = hpsi_format::ModelReader::open(
                    source.clone(),
                    &hpsi_ops::LoaderLimits::default().reader_limits(),
                )
                .expect("open");
                let container_source =
                    hpsi_ops::manifest_v3::ContainerSource::from_reader(reader, source);
                let parsed = hpsi_ops::manifest_v3::parse(&document).expect("parse");
                writeln!(out, "  \"outcome\": \"ok\",").unwrap();
                writeln!(out, "  \"stage\": \"open\",").unwrap();
                writeln!(
                    out,
                    "  \"sources\": {},",
                    container_source.source_names().count()
                )
                .unwrap();
                writeln!(out, "  \"declared\": {}", parsed.tensors.len()).unwrap();
                writeln!(out, "}}").unwrap();
                return;
            }
            "verify" => {
                let source: Arc<dyn RandomAccessSource> =
                    Arc::new(hpsi_format::FileSource::open(&container).expect("open"));
                let reader = hpsi_format::ModelReader::open(
                    source.clone(),
                    &hpsi_ops::LoaderLimits::default().reader_limits(),
                )
                .expect("open");
                let container_source =
                    hpsi_ops::manifest_v3::ContainerSource::from_reader(reader, source);
                let report = hpsi_ops::manifest_v3::verify_container(
                    &document,
                    &container_source,
                    Some(&config),
                    hpsi_ops::manifest_v3::BindingMode::Required,
                );
                writeln!(out, "  \"outcome\": \"ok\",").unwrap();
                writeln!(out, "  \"stage\": \"verify\",").unwrap();
                writeln!(out, "  \"exit_code\": {},", report.exit_code()).unwrap();
                writeln!(out, "  \"violations\": {}", report.violations()).unwrap();
                writeln!(out, "}}").unwrap();
                return;
            }
            "masks" => {
                let source: Arc<dyn RandomAccessSource> =
                    Arc::new(hpsi_format::FileSource::open(&container).expect("open"));
                let reader = hpsi_format::ModelReader::open(
                    source.clone(),
                    &hpsi_ops::LoaderLimits::default().reader_limits(),
                )
                .expect("open");
                let container_source =
                    hpsi_ops::manifest_v3::ContainerSource::from_reader(reader, source);
                let set = hpsi_ops::attention_mask::MaskSet::verify(
                    &document,
                    &container_source,
                    Some(&config),
                    None,
                )
                .expect("mask set");
                writeln!(out, "  \"outcome\": \"ok\",").unwrap();
                writeln!(out, "  \"stage\": \"masks\",").unwrap();
                writeln!(out, "  \"masks\": {},", set.len()).unwrap();
                writeln!(out, "  \"snapshot_bytes\": {}", set.snapshot_bytes()).unwrap();
                writeln!(out, "}}").unwrap();
                return;
            }
            "load" => {
                // One load and nothing else: the peak working set of this run is
                // the loader's peak, with no second model alive beside it.
                let source: Arc<dyn RandomAccessSource> =
                    Arc::new(hpsi_format::FileSource::open(&container).expect("open"));
                let counter = Arc::new(Counting::new(source.clone(), payload_start));
                let (model, phases) = SafeLoader::new()
                    .load_measured(&document, counter.clone(), Some(&config))
                    .expect("load");
                let (_, _, payload_reads, payload_bytes) = counter.snapshot();
                writeln!(out, "  \"outcome\": \"ok\",").unwrap();
                writeln!(out, "  \"stage\": \"load\",").unwrap();
                writeln!(out, "  \"tensors\": {},", model.len()).unwrap();
                writeln!(
                    out,
                    "  \"masks\": {},",
                    model.mask_set().map_or(0, |set| set.len())
                )
                .unwrap();
                writeln!(out, "  \"resident_bytes\": {},", model.resident_bytes()).unwrap();
                writeln!(out, "  \"origin_payload_reads\": {payload_reads},").unwrap();
                writeln!(out, "  \"origin_payload_bytes\": {payload_bytes},").unwrap();
                writeln!(out, "  \"total_nanos\": {},", phases.total_nanos).unwrap();
                writeln!(out, "  \"payload_reads\": {}", phases.payload_reads).unwrap();
                writeln!(out, "}}").unwrap();
                return;
            }
            "full" => {}
            other => panic!("unknown stage `{other}`; use open, verify, masks or full"),
        }
    }

    // --- the load, with every stage timed by the loader -------------------
    let source: Arc<dyn RandomAccessSource> =
        Arc::new(hpsi_format::FileSource::open(&container).expect("open"));
    let counter = Arc::new(Counting::new(source.clone(), payload_start));
    let measured = SafeLoader::new().load_measured(&document, counter.clone(), Some(&config));
    match measured {
        Ok((model, phases)) => {
            let (reads, bytes, payload_reads, payload_bytes) = counter.snapshot();
            let payloads: u64 = model.tensors().iter().map(|t| t.len() as u64).sum();
            writeln!(out, "  \"outcome\": \"ok\",").unwrap();
            writeln!(out, "  \"tensors\": {},", model.len()).unwrap();
            writeln!(
                out,
                "  \"masks\": {},",
                model.mask_set().map_or(0, |set| set.len())
            )
            .unwrap();
            writeln!(out, "  \"quantized\": {},", model.quantized().len()).unwrap();
            writeln!(out, "  \"resident_bytes\": {},", model.resident_bytes()).unwrap();
            writeln!(
                out,
                "  \"mask_snapshot_bytes\": {},",
                model.mask_set().map_or(0, |set| set.snapshot_bytes())
            )
            .unwrap();
            writeln!(out, "  \"tensor_payload_bytes\": {payloads},").unwrap();
            writeln!(
                out,
                "  \"copies\": {},",
                model.tensors().len() as u64 + model.mask_set().map_or(0, |set| set.len() as u64)
            )
            .unwrap();
            writeln!(out, "  \"origin_reads\": {reads},").unwrap();
            writeln!(out, "  \"origin_bytes\": {bytes},").unwrap();
            writeln!(out, "  \"origin_payload_reads\": {payload_reads},").unwrap();
            writeln!(out, "  \"origin_payload_bytes\": {payload_bytes},").unwrap();
            writeln!(out, "  \"phases\": {{").unwrap();
            writeln!(out, "    \"open_nanos\": {},", phases.open_nanos).unwrap();
            writeln!(out, "    \"plan_nanos\": {},", phases.plan_nanos).unwrap();
            writeln!(out, "    \"verify_nanos\": {},", phases.verify_nanos).unwrap();
            writeln!(out, "    \"mask_nanos\": {},", phases.mask_nanos).unwrap();
            writeln!(out, "    \"payload_nanos\": {},", phases.payload_nanos).unwrap();
            writeln!(out, "    \"total_nanos\": {},", phases.total_nanos).unwrap();
            writeln!(out, "    \"payload_bytes\": {},", phases.payload_bytes).unwrap();
            writeln!(out, "    \"payload_reads\": {},", phases.payload_reads).unwrap();
            writeln!(out, "    \"snapshot_bytes\": {}", phases.snapshot_bytes).unwrap();
            writeln!(out, "  }},").unwrap();

            // --- near-limit behaviour: three actual loads -----------------
            let needed = model.resident_bytes();
            let mut outcomes = Vec::new();
            for (delta, label) in [
                (-1_i64, "needed_minus_one"),
                (0, "needed"),
                (1, "needed_plus_one"),
            ] {
                let budget = (needed as i128 + delta as i128).max(0) as u64;
                let limits = LoaderLimits {
                    max_resident_bytes: budget,
                    ..LoaderLimits::default()
                };
                let source: Arc<dyn RandomAccessSource> =
                    Arc::new(hpsi_format::FileSource::open(&container).expect("open"));
                let counter = Arc::new(Counting::new(source.clone(), payload_start));
                let result = SafeLoader::with_limits(limits).load_measured(
                    &document,
                    counter.clone(),
                    Some(&config),
                );
                let (_, _, payload_reads, payload_bytes) = counter.snapshot();
                let outcome = match result {
                    Ok((model, _)) => format!(
                        "{{\"budget\": {budget}, \"case\": \"{label}\", \"outcome\": \"ok\", \"resident_bytes\": {}, \"payload_reads\": {payload_reads}, \"payload_bytes\": {payload_bytes}}}",
                        model.resident_bytes()
                    ),
                    Err(error) => format!(
                        "{{\"budget\": {budget}, \"case\": \"{label}\", \"outcome\": \"{}\", \"payload_reads\": {payload_reads}, \"payload_bytes\": {payload_bytes}, \"detail\": \"{}\"}}",
                        escape(&failure_name(&error)),
                        escape(&error.detail)
                    ),
                };
                outcomes.push(outcome);
            }
            writeln!(out, "  \"near_limit\": [").unwrap();
            for (index, outcome) in outcomes.iter().enumerate() {
                let comma = if index + 1 == outcomes.len() { "" } else { "," };
                writeln!(out, "    {outcome}{comma}").unwrap();
            }
            writeln!(out, "  ]").unwrap();
        }
        Err(error) => {
            writeln!(out, "  \"outcome\": \"{}\",", escape(&failure_name(&error))).unwrap();
            writeln!(out, "  \"detail\": \"{}\"", escape(&error.detail)).unwrap();
        }
    }
    writeln!(out, "}}").unwrap();
}
