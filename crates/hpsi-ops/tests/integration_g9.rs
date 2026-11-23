//! G-9 — the container digest is optional, lazy and never a guarantee.
//!
//! These tests fix the behaviour the B3.1 decision asked for:
//!
//! * opening a snapshot does not hash it, and nothing that does not ask for the
//!   digest starts to depend on it;
//! * an explicit request returns the SHA-256 of the exact bytes the snapshot owns;
//! * a caller-provided source has no digest, and absence is refused explicitly
//!   rather than reported as an empty string or as proof of integrity;
//! * a rewritten origin does not change the digest of an already-open snapshot;
//! * the whole-container digest stays distinct from the payload and pair digests
//!   the loader and the binding enforce.
//!
//! The committed tiny fixture is used everywhere; the pinned Pythia artifact is
//! optional and never downloaded.

use hpsi_format::{MemorySource, RandomAccessSource};
use hpsi_ops::integration::{
    CheckpointExpectation, ContainerSnapshot, ExperimentalIntegration, IntegrationFailure,
    IntegrationLimits, IntegrationPhases,
};
use std::path::PathBuf;
use std::sync::Arc;

const PYTHIA_ARTIFACT: &str = ".tmp-phase4/phaseV3R/pythia94.hpsi";

fn repository() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixtures() -> PathBuf {
    repository().join("tests/fixtures/manifest_v3/container")
}

fn fixture_document() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/manifest-clean.json")).expect("document")
}

fn fixture_config() -> Vec<u8> {
    std::fs::read(fixtures().join("documents/config.json")).expect("config")
}

fn fixture_container() -> PathBuf {
    fixtures().join("containers/bound.hpsi")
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

fn pythia_expectation() -> CheckpointExpectation {
    CheckpointExpectation::new(
        "EleutherAI/pythia-70m-deduped",
        "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
        "hpsi-fp/gpt_neox/1",
        "GPTNeoXForCausalLM",
        "gpt_neox",
    )
}

fn open_fixture() -> ExperimentalIntegration {
    ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &fixture_container(),
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect("the committed fixture integrates")
    .0
}

// --------------------------------------------------------------------------
// Lazy: opening does not hash, and non-digest operations never ask
// --------------------------------------------------------------------------

#[test]
fn opening_the_snapshot_does_not_compute_the_digest() {
    let (integration, phases) = ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &fixture_container(),
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect("the committed fixture integrates");

    assert_eq!(
        phases.container_digest_nanos, 0,
        "the open must not pay for a SHA-256 of the container"
    );
    assert!(
        integration.container_digest_if_computed().is_none(),
        "the digest exists only after a request"
    );
    assert!(matches!(
        integration.snapshot(),
        ContainerSnapshot::Owned { .. }
    ));
}

#[test]
fn operations_that_need_no_digest_do_not_depend_on_one() {
    let integration = open_fixture();

    let values = integration
        .lookup_embeddings(&[0, 7, 15])
        .expect("lookup without a digest");
    assert_eq!(values.len(), 3 * integration.binding().cols);

    let mask = integration.mask_row(0, 5).expect("mask without a digest");
    assert_eq!(
        mask.len() as u64,
        integration.mask_set().expect("mask set").side()
    );

    let evidence = integration
        .audit_boundaries()
        .expect("the boundary audit is independent of the container digest");
    assert!(evidence.pair_digests_confirmed);
    assert!(evidence.tensors_hashed > 0);

    assert!(
        integration.container_digest_if_computed().is_none(),
        "none of these operations may compute the container digest"
    );
}

// --------------------------------------------------------------------------
// Explicit request: the exact bytes, cached
// --------------------------------------------------------------------------

fn check_digest_names_the_exact_bytes(
    document: &[u8],
    config: &[u8],
    path: &std::path::Path,
    expectation: &CheckpointExpectation,
) {
    let bytes = std::fs::read(path).expect("container bytes");
    let (integration, phases) = ExperimentalIntegration::open_path(
        document,
        config,
        path,
        expectation,
        IntegrationLimits::default(),
    )
    .expect("the container integrates");
    assert_eq!(phases.container_digest_nanos, 0);
    assert!(integration.container_digest_if_computed().is_none());

    let digest = integration.container_digest().expect("digest on request");
    assert_eq!(digest, hpsi_ops::sha256::digest_hex(&bytes));
    assert_eq!(
        integration.container_digest_if_computed(),
        Some(digest.as_str())
    );
    assert_eq!(
        integration.container_digest().expect("cached digest"),
        digest,
        "a repeated request returns the same value"
    );
}

#[test]
fn the_digest_is_the_sha256_of_the_exact_container_bytes() {
    check_digest_names_the_exact_bytes(
        &fixture_document(),
        &fixture_config(),
        &fixture_container(),
        &fixture_expectation(),
    );
}

#[test]
fn the_pinned_pythia_digest_is_the_sha256_of_the_file() {
    let path = repository().join(PYTHIA_ARTIFACT);
    if !path.is_file() {
        eprintln!("skipping: the pinned Pythia artifact is not present");
        return;
    }
    check_digest_names_the_exact_bytes(
        &std::fs::read(
            repository().join("tests/fixtures/manifest_v3/real-pythia70m/manifest-v3.json"),
        )
        .expect("document"),
        &std::fs::read(repository().join("tests/fixtures/manifest_v3/real-pythia70m/config.json"))
            .expect("config"),
        &path,
        &pythia_expectation(),
    );
}

// --------------------------------------------------------------------------
// Absence is explicit, not an empty string and not a validity claim
// --------------------------------------------------------------------------

#[test]
fn a_caller_provided_source_has_no_digest() {
    let bytes = std::fs::read(fixture_container()).expect("container");
    let source: Arc<dyn RandomAccessSource> = Arc::new(MemorySource::new(bytes));
    let mut phases = IntegrationPhases::default();
    let integration = ExperimentalIntegration::open_source(
        &fixture_document(),
        &fixture_config(),
        source,
        &fixture_expectation(),
        IntegrationLimits::default(),
        &mut phases,
    )
    .expect("the source holds a valid container");

    assert_eq!(integration.snapshot(), &ContainerSnapshot::CallerProvided);
    let error = integration
        .container_digest()
        .expect_err("a caller-provided source has no digest to name");
    assert_eq!(error.failure, IntegrationFailure::Source);
    assert!(
        error.detail.contains("caller"),
        "the refusal must say why: {error}"
    );
    assert!(integration.container_digest_if_computed().is_none());

    // The absence of a digest says nothing about validity: the loader and the
    // binding still work over these bytes, and their guarantees are unchanged.
    assert_eq!(
        integration.lookup_embeddings(&[0]).expect("lookup").len(),
        32
    );
    integration
        .audit_boundaries()
        .expect("the loader's mandatory checks still run");
}

#[test]
fn a_cloned_snapshot_carries_no_digest() {
    let integration = open_fixture();
    let snapshot = integration.snapshot().clone();
    assert!(matches!(snapshot, ContainerSnapshot::Owned { .. }));
    assert!(
        integration.container_digest_if_computed().is_none(),
        "cloning the snapshot does not compute a digest"
    );
    // The digest belongs to the integration's immutable buffer, not to the
    // snapshot value: a clone cannot carry a stale one.
    assert_eq!(
        integration.container_digest().expect("digest"),
        hpsi_ops::sha256::digest_hex(&std::fs::read(fixture_container()).expect("container"))
    );
    assert_eq!(snapshot, *integration.snapshot());
}

// --------------------------------------------------------------------------
// The origin may change; the digest names the owned bytes
// --------------------------------------------------------------------------

#[test]
fn the_digest_does_not_follow_a_rewritten_origin() {
    let unique = format!(
        "hpsi-g9-origin-{}-{:?}.hpsi",
        std::process::id(),
        std::thread::current().id()
    );
    let path = std::env::temp_dir().join(unique.replace(['(', ')', ' '], ""));
    let mut bytes = std::fs::read(fixture_container()).expect("container");
    std::fs::write(&path, &bytes).expect("copy");
    let original = hpsi_ops::sha256::digest_hex(&bytes);

    let (integration, _) = ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &path,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect("the copy integrates");

    for byte in bytes.iter_mut() {
        *byte = 0x5A;
    }
    std::fs::write(&path, &bytes).expect("rewrite");

    assert_eq!(
        integration.container_digest().expect("digest"),
        original,
        "the digest must name the bytes that were read, not the path"
    );
    assert_ne!(
        integration.container_digest().expect("digest"),
        hpsi_ops::sha256::digest_hex(&bytes),
        "the rewritten file has a different digest and must not be adopted"
    );

    // The rewrite is real: a fresh open of the same path cannot load.
    assert!(
        ExperimentalIntegration::open_path(
            &fixture_document(),
            &fixture_config(),
            &path,
            &fixture_expectation(),
            IntegrationLimits::default(),
        )
        .is_err(),
        "a rewritten container must not load"
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn a_failed_read_never_produces_a_digest() {
    // The path entry reads the file into the owned buffer before anything else.
    // A missing file is a hard open failure: no integration, and therefore no
    // digest that could be mistaken for evidence of a partial read.
    let path = std::env::temp_dir().join(format!(
        "hpsi-g9-missing-{}-{:?}.hpsi",
        std::process::id(),
        std::thread::current().id()
    ));
    let error = ExperimentalIntegration::open_path(
        &fixture_document(),
        &fixture_config(),
        &path,
        &fixture_expectation(),
        IntegrationLimits::default(),
    )
    .expect_err("a missing container cannot open");
    assert_eq!(error.failure, IntegrationFailure::Container);
}

#[test]
fn a_failing_source_is_refused_at_open_and_yields_no_value() {
    struct FailingSource {
        bytes: Vec<u8>,
    }

    impl RandomAccessSource for FailingSource {
        fn len(&self) -> hpsi_format::Result<u64> {
            Ok(self.bytes.len() as u64)
        }

        fn read_exact_at(&self, _offset: u64, _buffer: &mut [u8]) -> hpsi_format::Result<()> {
            Err(hpsi_format::FormatError::Io(
                "injected read failure".to_owned(),
            ))
        }
    }

    let source: Arc<dyn RandomAccessSource> = Arc::new(FailingSource {
        bytes: std::fs::read(fixture_container()).expect("container"),
    });
    let mut phases = IntegrationPhases::default();
    let error = ExperimentalIntegration::open_source(
        &fixture_document(),
        &fixture_config(),
        source,
        &fixture_expectation(),
        IntegrationLimits::default(),
        &mut phases,
    )
    .expect_err("a source that fails every read cannot produce a value");
    assert!(
        matches!(
            error.failure,
            IntegrationFailure::Load | IntegrationFailure::Container
        ),
        "{error}"
    );
}

// --------------------------------------------------------------------------
// Concurrency and the distinction from the payload digests
// --------------------------------------------------------------------------

#[test]
fn concurrent_requests_agree_on_the_same_immutable_bytes() {
    let integration = open_fixture();
    let expected =
        hpsi_ops::sha256::digest_hex(&std::fs::read(fixture_container()).expect("container"));
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let integration = &integration;
                scope.spawn(move || integration.container_digest().expect("digest"))
            })
            .collect();
        for handle in handles {
            assert_eq!(handle.join().expect("thread"), expected);
        }
    });
    assert_eq!(
        integration.container_digest_if_computed(),
        Some(expected.as_str())
    );
}

#[test]
fn the_container_digest_is_not_a_payload_or_pair_digest() {
    let integration = open_fixture();
    let digest = integration.container_digest().expect("digest");
    let binding = integration.binding();
    assert_ne!(digest, binding.codebook_sha256);
    assert_ne!(digest, binding.indices_sha256);
    assert_ne!(
        digest,
        integration.model().manifest_sha256(),
        "the document digest names the document, not the container"
    );
    // The payloads the loader materialised remain individually digest-checked:
    // those identities are what SafeLoader enforces, not the container digest.
    let evidence = integration.audit_boundaries().expect("boundaries");
    assert!(evidence.tensors_hashed > 0);
}
